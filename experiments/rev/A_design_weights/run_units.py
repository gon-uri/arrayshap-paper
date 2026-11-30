"""Item A units: regressions fitted on the hybrid's own coalitions (design against weights).

Run from the project root with the project's interpreter, one thread (on macOS LightGBM and xgboost
need DYLD_LIBRARY_PATH=.venv/lib/python3.12/site-packages/sklearn/.dylibs, passed through ``env``):

    .venv/bin/python experiments/rev/A_design_weights/run_units.py --list
    .venv/bin/python experiments/rev/A_design_weights/run_units.py --manifest
    .venv/bin/python experiments/rev/A_design_weights/run_units.py --unit e3__bike_sharing__mlp
    .venv/bin/python experiments/rev/A_design_weights/run_units.py --smoke

Units, all in the cluster pool, tier 2:

    e3__<dataset>__<model>                 E3, 30 games (n = 12..16)                       20 units
    e2s__<dataset>__<model>                E2, n = 12..15, 30 games                        20 units
    e2m__breast_cancer__<model>__b<k>      E2, n = 30, instances 10k..10k+9                15 units
    e2l__<dataset>__i<NN>                  E2, n = 79 / 101, one instance, all 5 models    60 units
    validate__<part>                       validation gates too long for the tests (validate.py)

One result file per unit (``results/units/<ID>.csv``; validation units: ``results/validation/<part>.json``),
written atomically (temporary name + os.replace); a unit whose result exists is skipped.  Seeds are
deterministic (E: seed = instance; OddSHAP: common.baseline_seeds).  Exit status: 0 done (or
skipped), 1 failed (nothing written), 3 blocked (inputs/stored_rules.csv missing: run
prepare_inputs.py on the laptop and sync).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import alib as L  # noqa: E402

import numpy as np  # noqa: E402

TIER = 2
WHERE = "cluster"
E2M_BLOCK = 10
# declared peak memory (GB) and estimated seconds per unit (laptop single thread):
# small units measured in the smoke run plus margin; large units: A (20 GB),
# phases measured at reduced size (README of this item)
MEM_GB = {"e3": 2, "e2s": 2, "e2m": 3, "e2l": 11, "validate": 3}   # e2l: 11 GB after 7.8 GB was measured on the cluster
EST_SECONDS = {"e3": {12: 240, 14: 300, 15: 330, 16: 420}, "e2s": {12: 360, 13: 360, 14: 420, 15: 480},
               "e2m": 2400, "e2l": {79: 4200, 101: 5400}}
# e2l: the measured figures give
# 5 OddSHAP-eta5 calls of 8-12 min at n = 101 (40-60 min) plus six full-size kernel factorisations
# (89 s each measured at n = 79 on E under load), OddSHAP-eta10, rules and checks: 55-80 min.
# Only the pool's deadline admission reads this number.
VALIDATION_UNITS = {"validate__check7_n30": 1500, "validate__plumbing_n30": 300}


def rel(path: str) -> str:
    return os.path.relpath(path, L.ROOT)


def all_units() -> list[dict]:
    units = []
    for ds, n in L.E3_DATASETS.items():
        for m in L.E3_MODELS:
            units.append(dict(id=f"e3__{ds}__{m}", group="e3", dataset=ds, n=n, models=[m],
                              instances=list(L.INSTANCES), est=EST_SECONDS["e3"][n]))
    for ds, n in L.E2_DATASETS.items():
        if n <= 15:
            for m in L.E2_MODELS:
                units.append(dict(id=f"e2s__{ds}__{m}", group="e2s", dataset=ds, n=n, models=[m],
                                  instances=list(L.INSTANCES), est=EST_SECONDS["e2s"][n]))
        elif n == 30:
            for m in L.E2_MODELS:
                for k in range(len(L.INSTANCES) // E2M_BLOCK):
                    units.append(dict(id=f"e2m__{ds}__{m}__b{k}", group="e2m", dataset=ds, n=n, models=[m],
                                      instances=L.INSTANCES[k * E2M_BLOCK:(k + 1) * E2M_BLOCK],
                                      est=EST_SECONDS["e2m"]))
        else:
            for i in L.INSTANCES:
                units.append(dict(id=f"e2l__{ds}__i{i:02d}", group="e2l", dataset=ds, n=n, models=list(L.E2_MODELS),
                                  instances=[i], est=EST_SECONDS["e2l"][n]))
    for uid, est in VALIDATION_UNITS.items():
        units.append(dict(id=uid, group="validate", dataset="", n=30, models=[], instances=[], est=est))
    return units


def unit_by_id(uid: str) -> dict:
    for u in all_units():
        if u["id"] == uid:
            return u
    raise SystemExit(f"unknown unit {uid}")


def result_path(uid: str) -> str:
    if uid.startswith("validate__"):          # under results/ so that sync_down.sh brings it back
        return os.path.join(L.RESULTS, "validation", uid.split("__", 1)[1] + ".json")
    return os.path.join(L.UNITS_DIR, uid + ".csv")


def manifest_line(u: dict) -> dict:
    return dict(unit=u["id"], mem_gb=MEM_GB[u["group"]], threads=1, est_seconds=int(u["est"]), where=WHERE,
                tier=TIER, result=rel(result_path(u["id"])))


def write_atomic(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def environment_checks() -> None:
    """Frozen library, LightGBM surrogate, one BLAS thread."""
    import shapcub

    import e3_blackbox as E3

    if not os.path.abspath(shapcub.__file__).startswith(L.VENDOR + os.sep):
        raise RuntimeError("shapcub is not imported from the frozen copy experiments/vendor")
    if E3.vendor_sha256() != E3.VENDOR_SHA256:
        raise RuntimeError("the frozen shapcub copy has been modified")
    from shapiq import approximator as A

    L.POOL.assert_lightgbm_surrogate(A.OddSHAP(12, interaction_factor=10, random_state=0))


def rows_to_csv(rows: list[dict]) -> str:
    import pandas as pd

    return pd.DataFrame(rows, columns=L.COLUMNS).to_csv(index=False)


def run_unit(u: dict) -> list[dict]:
    rows: list[dict] = []
    if u["group"] == "e2l":
        log(f"{u['id']}: n = {u['n']}, instance {u['instances'][0]}, models {u['models']}")
        rows = L.run_large(u["dataset"], u["instances"][0], u["id"], models=u["models"], log=log)
        return rows
    for model in u["models"]:
        for i in u["instances"]:
            t0 = time.perf_counter()
            if u["group"] == "e3":
                ctx = L.e3_context(u["dataset"], model, i)
            else:
                ctx = L.e2_context(u["dataset"], model, i)
            rows += L.run_small_game(ctx, u["id"], i, check_stored=True)
            log(f"{u['id']}: {model} i{i:02d} done in {time.perf_counter() - t0:.1f} s")
    return rows


def unit_summary(rows: list[dict]) -> str:
    st = [str(r["status"]) for r in rows]
    fails = sum(s.startswith("error:check") for s in st)
    errs = sum(s.startswith(("error", "timeout")) for s in st) - fails
    flags = sum(1 for r in rows if r.get("rank_flag") == 1)
    return f"{len(rows)} rows, {fails} failed checks, {errs} failed calls, {flags} rank flags"


def cmd_unit(uid: str) -> int:
    u = unit_by_id(uid)
    path = result_path(uid)
    if os.path.exists(path):
        log(f"{uid}: result exists, skipped")
        return 0
    if u["group"] != "validate" and not os.path.exists(L.STORED_RULES):
        log(f"{uid}: blocked: {rel(L.STORED_RULES)} missing (run prepare_inputs.py and sync)")
        return 3
    t0 = time.time()
    try:
        environment_checks()
        if u["group"] == "validate":
            import validate

            ok = validate.run_part(uid.split("__", 1)[1], out_path=path)
            log(f"{uid}: {'passed' if ok else 'FAILED'} in {time.time() - t0:.0f} s")
            return 0
        rows = run_unit(u)
        write_atomic(path, rows_to_csv(rows))
        log(f"{uid}: {unit_summary(rows)}; {time.time() - t0:.0f} s; maxrss {L._common().maxrss_mb():.0f} MB")
        return 0
    except KeyboardInterrupt:
        raise
    except BaseException as e:  # noqa: BLE001
        log(f"{uid}: FAILED: {type(e).__name__}: {e}")
        traceback.print_exc()
        return 1


# ============================================================================= smoke
def smoke(parts: list[str]) -> int:
    """Under 2 minutes on the laptop.  Synthetic games and instance 30 only (outside the test
    instances); nothing is printed about errors: statuses, checks, counts and seconds only."""
    import e3_blackbox as E3

    from shared import testgames as TG

    t_all = time.time()
    environment_checks()
    out: dict = {}
    allrows: list[dict] = []

    def table_ctx(n, k, inside, order2=False, seed=3):
        g = TG.order_k_game(n, k, seed=seed, n_terms=60)
        t = g(E3.coalition_bits(np.arange(1 << n), n))
        return L.synthetic_context(n, E3.LookupGame(t, n), E3.shapley_direct(t, n), inside, order2,
                                   name=f"synthetic_n{n}_order{k}", table=t)

    def record(name, rows, t0):
        allrows.extend(rows)
        st = [str(r["status"]) for r in rows]
        bad_checks = [f"{r['method']}:{r['checks']}" for r in rows if "FAIL" in str(r["checks"])]
        bad_calls = [f"{r['method']}:{r['status'][:60]}" for r in rows
                     if not str(r["status"]).startswith(("ok", "skipped"))]
        nd_bad = [r["method"] for r in rows if r["kind"] != "reference" and str(r["status"]).startswith("ok")
                  and r["n_distinct"] != r["set_size"]]
        out[name] = dict(rows=len(rows), seconds=round(time.time() - t0, 1), failed_checks=bad_checks,
                         failed_calls=bad_calls, n_distinct_mismatch=nd_bad,
                         statuses=sorted(set(s.split(":")[0] for s in st)))
        log(f"smoke {name}: {len(rows)} rows, {len(bad_checks)} failed checks, {len(bad_calls)} failed calls, "
            f"{len(nd_bad)} count mismatches, {out[name]['seconds']} s")

    if "synthetic" in parts:
        t0 = time.time()
        record("synthetic_n12_order6", L.run_small_game(table_ctx(12, 6, False), "smoke", L.SMOKE_INSTANCE, False), t0)
        t0 = time.time()
        record("synthetic_n16_order4_inside", L.run_small_game(table_ctx(16, 4, True), "smoke", L.SMOKE_INSTANCE,
                                                               False), t0)
        t0 = time.time()
        record("synthetic_n14_order2_inside", L.run_small_game(table_ctx(14, 2, True, order2=True), "smoke",
                                                               L.SMOKE_INSTANCE, False), t0)
    if "large_synthetic" in parts:
        t0 = time.time()
        n = 79
        ctxs = []
        for k, inside in ((4, True), (6, False)):
            g = TG.order_k_game(n, k, seed=k, n_terms=200)
            c = L.synthetic_context(n, g, TG.exact_shapley_terms(n, g.terms), inside, name=f"synthetic_n79_order{k}")
            c["base"]["model"] = f"synthetic_order{k}"
            ctxs.append(c)
        record("large_synthetic_n79_subset", L.run_large("nhanesi", L.SMOKE_INSTANCE, "smoke", models=[c["base"]["model"] for c in ctxs],
                                                         contexts=ctxs, fit_subset=500, check_stored=False,
                                                         log=lambda m: None), t0)
    if "e2_tree" in parts:
        t0 = time.time()
        ctx = L.e2_context("bike_sharing", "xgb6", L.SMOKE_INSTANCE)
        record("e2_bike_sharing_xgb6_i30", L.run_small_game(ctx, "smoke", L.SMOKE_INSTANCE, False), t0)
    if "e3_table" in parts:
        t0 = time.time()
        ctx = L.e3_context("bike_sharing", "mlp", L.SMOKE_INSTANCE, allow_enumerate=True)
        record("e3_bike_sharing_mlp_i30_enumerated_in_memory", L.run_small_game(ctx, "smoke", L.SMOKE_INSTANCE, False), t0)
    if "e2_large" in parts:
        t0 = time.time()
        record("e2_nhanesi_i30_two_models_subset",
               L.run_large("nhanesi", L.SMOKE_INSTANCE, "smoke", models=["xgb2", "rf"], fit_subset=300,
                           check_stored=False, log=lambda m: None), t0)
    out["total_seconds"] = round(time.time() - t_all, 1)
    ok = all(not v["failed_checks"] and not v["failed_calls"] and not v["n_distinct_mismatch"]
             for k, v in out.items() if isinstance(v, dict))
    out["passed"] = ok
    os.makedirs(L.SMOKE_DIR, exist_ok=True)
    write_atomic(os.path.join(L.SMOKE_DIR, "smoke.json"), json.dumps(out, indent=1, default=str))
    write_atomic(os.path.join(L.SMOKE_DIR, "smoke_rows.csv"), rows_to_csv(allrows))
    log(f"smoke {'PASSED' if ok else 'FAILED'} in {out['total_seconds']} s "
        f"(rows in {rel(L.SMOKE_DIR)}; not results)")
    return 0 if ok else 1


SMOKE_PARTS = ["synthetic", "large_synthetic", "e2_tree", "e3_table", "e2_large"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--list", action="store_true")
    g.add_argument("--manifest", action="store_true")
    g.add_argument("--unit")
    g.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-parts", default=",".join(SMOKE_PARTS))
    a = ap.parse_args(argv)
    if a.list:
        for u in all_units():
            done = "done" if os.path.exists(result_path(u["id"])) else "todo"
            print(f"{u['id']}\t{done}\tmem {MEM_GB[u['group']]} GB\test {u['est']} s")
        return 0
    if a.manifest:
        for u in all_units():
            print(json.dumps(manifest_line(u)))
        return 0
    if a.unit:
        return cmd_unit(a.unit)
    return smoke([p for p in a.smoke_parts.split(",") if p])


if __name__ == "__main__":
    sys.exit(main())
