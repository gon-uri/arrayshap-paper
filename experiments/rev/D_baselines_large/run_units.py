"""Item D units.

Run from the project root with the project's interpreter, one thread unless the unit declares more:

    .venv/bin/python experiments/rev/D_baselines_large/run_units.py --list
    .venv/bin/python experiments/rev/D_baselines_large/run_units.py --manifest
    .venv/bin/python experiments/rev/D_baselines_large/run_units.py --unit d1__nhanesi__xgb2__i00
    .venv/bin/python experiments/rev/D_baselines_large/run_units.py --smoke
    .venv/bin/python experiments/rev/D_baselines_large/run_units.py --retry-timeouts UNIT

(on macOS: DYLD_LIBRARY_PATH=.venv/lib/python3.12/site-packages/sklearn/.dylibs, passed through
``env``, or LightGBM and xgboost do not load.)  One CSV per unit, ``results/units/<ID>.csv``
(E3 row schema + extra columns), written atomically; a unit whose file exists is skipped.  Exit
codes: 0 done or skipped, 1 failed (nothing written), 3 blocked (an input is missing: the D2
gate, the PolySHAP gate, or the reference rows of the pruning rule).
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
import d_lib as L  # noqa: E402

import numpy as np  # noqa: E402


def log(msg: str) -> None:
    print(f"[D {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# =========================================================================== checks
def check_environment(need_lightgbm: bool) -> dict:
    """Frozen library, versions, and (if the unit runs OddSHAP) LightGBM as OddSHAP's surrogate."""
    import e3_blackbox as E3
    import shapcub
    import shapiq
    from shared import pool

    vendor = os.path.join(L.EXP, "vendor")
    if not os.path.abspath(shapcub.__file__).startswith(vendor + os.sep):
        raise RuntimeError("shapcub is not imported from the frozen copy")
    if E3.vendor_sha256() != E3.VENDOR_SHA256:
        raise RuntimeError("frozen shapcub hash differs")
    if need_lightgbm:
        from shapiq import approximator as A

        pool.assert_lightgbm_surrogate(A.OddSHAP(8, random_state=0))
    import platform

    import scipy

    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                shapiq=shapiq.__version__)


def d2_gate() -> None:
    from shared import pool

    if not pool.kadd_validated():
        raise L.Blocked("shared kADD-SHAP validation has not passed (shared/validation/kadd_validation.json)")


def polyshap_gate() -> None:
    import validate_polyshap as VP

    if not VP.validated():
        raise L.Blocked("PolySHAP-3 route not validated (polyshap_validation/polyshap_validation.json)")


# =========================================================================== one unit
def unit_rows(u: dict, log=log, units_dir: str | None = None, timeout: float = L.TIMEOUT,
              budgets_override: dict | None = None, seeds_k: int = 3) -> list[dict]:
    """All rows of a unit (does not write).  ``budgets_override`` (smoke only): cls -> budgets."""
    cls, n, ds = u["cls"], u["n"], u["dataset"]
    meta = dict(part=L.PART_OF_CLASS[cls], unit=u["unit"], tier=u["tier"], threads=L.threads_used(),
                code_hash=L.code_hash())
    if cls == "d2":
        d2_gate()
    if cls == "d2p":
        polyshap_gate()
    rows: list[dict] = []
    for model in u["models"]:
        # pruning (above B_hyb) is decided per setting before any game is built
        pruned, timed = {}, set()
        if cls in ("d3lb", "d3lbk", "d3lb5"):
            methods = {"d3lb": L.large_light(n), "d3lbk": ["kADDSHAP-3"], "d3lb5": ["OddSHAP-eta5"]}[cls]
            if cls == "d3lbk":
                d2_gate()
            pruned, med, _ = L.prune_decision(ds, model, methods, units_dir)
            log(f"pruning {ds} {model}: {len(pruned)} of {len(methods)} methods reached the target at B_hyb")
        for inst in u["instances"]:
            ctx = L.build_context(ds, model, inst)
            log(f"{u['unit']}: {ds} {model} instance {inst} (n = {n})")
            if cls in ("d1", "d2", "d2p"):
                methods = {"d1": L.D1_METHODS, "d2": L.D2_METHODS, "d2p": L.D2P_METHODS}[cls]
                if budgets_override and cls in budgets_override:
                    budgets = budgets_override[cls]
                else:
                    budgets = L.rule_budget_list(n, L.e2_rule_budgets(ds, model, inst))
                    if len(budgets) != 5:
                        raise RuntimeError(f"expected 5 rule budgets from E2, got {budgets}")
                seeds = [inst]
            elif cls == "d3s":
                methods = L.small_methods(n)
                budgets = budgets_override.get("d3s") if budgets_override else None
                budgets = budgets or L.small_grid(n)
                import common as C

                seeds = C.baseline_seeds(n, inst, seeds_k)
            elif cls in ("d3la", "d3lh"):
                methods = L.large_light(n) if cls == "d3la" else list(L.HEAVY)
                if budgets_override and cls in budgets_override:
                    budgets = budgets_override[cls]
                else:
                    rb = L.e2_rule_budgets(ds, model, inst)
                    budgets = L.large_below(n, rb["simpson_oa"])
                seeds = [inst]
            elif cls in ("d3lb", "d3lbk", "d3lb5"):
                rb = L.e2_rule_budgets(ds, model, inst)
                above = L.large_above(rb["hybrid"])
                if cls == "d3lb5":
                    want = "grid:1.5xhybrid" if u["unit"].endswith("__1.5x") else "grid:2xhybrid"
                    above = [x for x in above if x[1] == want]
                budgets = above
                seeds = [inst]
                timed = L.timed_out_at_hybrid(ds, model, inst, methods, units_dir)
            else:
                raise ValueError(cls)
            rows += L.run_calls(ctx, budgets, methods, seeds, meta, timeout=timeout, pruned=pruned,
                                timed_out=timed, log=log)
    rows = L.finish_rows(rows)
    bad = [r for r in rows if "SurrogateError" in str(r.get("status", ""))]
    if bad:
        raise RuntimeError(f"OddSHAP surrogate is not LightGBM: {bad[0]['status']}")
    return rows


def write_rows(rows: list[dict], path: str) -> None:
    import pandas as pd

    df = pd.DataFrame(rows)
    for c in L.row_columns():
        if c not in df.columns:
            df[c] = np.nan
    L.write_atomic(path, df[L.row_columns()].to_csv(index=False))


def run_unit(uid: str, out_dir: str | None = None) -> int:
    try:
        u = L.unit_by_id(uid)
    except KeyError:
        print(f"unknown unit {uid!r}; see --list", file=sys.stderr)
        return 1
    path = L.result_path(uid, out_dir)
    if os.path.exists(path):
        log(f"{uid}: result exists, skipped ({os.path.relpath(path, L.ROOT)})")
        return 0
    t0 = time.time()
    try:
        need_lgbm = u["cls"] in ("d1", "d3s", "d3la", "d3lh", "d3lb", "d3lb5")
        versions = check_environment(need_lgbm)
        rows = unit_rows(u, units_dir=out_dir)
    except L.Blocked as e:
        log(f"{uid}: blocked: {e}")
        return L.BLOCKED_EXIT
    except Exception as e:  # noqa: BLE001
        log(f"{uid}: FAILED {type(e).__name__}: {e}\n{traceback.format_exc()[-2000:]}")
        return 1
    write_rows(rows, path)
    import common as C

    meta = dict(unit=uid, rows=len(rows), wall_seconds=time.time() - t0, peak_rss_mb=C.maxrss_mb(),
                threads=L.threads_used(), code_hash=L.code_hash(), versions=versions,
                statuses={s: int(c) for s, c in zip(*np.unique([str(r["status"]).split(":")[0] + ":"
                                                                 + (str(r["status"]).split(":") + [""])[1]
                                                                 for r in rows], return_counts=True))},
                finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    L.write_atomic(os.path.join(L.LOGS_DIR, f"{uid}.json"), json.dumps(meta, indent=1, default=str))
    log(f"{uid}: {len(rows)} rows in {meta['wall_seconds']:.0f} s, peak {meta['peak_rss_mb']:.0f} MB")
    return 0


def retry_timeouts(uid: str) -> int:
    """Run again, once, the calls of a finished unit that timed out (or were skipped after a
    time-out), in budget order; retried rows carry ':retried'."""
    import pandas as pd

    u = L.unit_by_id(uid)
    path = L.result_path(uid)
    if not os.path.exists(path):
        log(f"{uid}: no result to retry")
        return 1
    df = pd.read_csv(path, low_memory=False)
    df["status"] = df.status.astype(str)
    need = df[df.status.str.startswith(("timeout", "skipped:timeout")) & ~df.status.str.contains(":retried")]
    if need.empty:
        log(f"{uid}: nothing to retry")
        return 0
    check_environment(any(m.startswith("OddSHAP") for m in need.method))
    again: dict[tuple, set] = {}
    for (model, inst), g in need.groupby(["model", "instance"]):
        ctx = L.build_context(u["dataset"], model, int(inst))
        failed = again.setdefault((model, inst), set())
        for idx, r in g.sort_values(["budget", "seed"]).iterrows():
            if r.method in failed:
                df.loc[idx, "status"] = "skipped:timeout_at_smaller_budget:retried"
                continue
            res = L.call(ctx, r.method, int(r.budget), int(r.seed))
            if res["status"].startswith("timeout"):
                failed.add(r.method)
            res["status"] = (res["status"] + ":retried_after_timeout" if res["status"].startswith("ok")
                             else res["status"] + ":retried")
            res = L.finish_rows([res])[0]
            for k, v in res.items():
                if k in df.columns:
                    df.loc[idx, k] = v
    L.write_atomic(path, df[L.row_columns()].to_csv(index=False))
    log(f"{uid}: retried {len(need)} rows")
    return 0


# =========================================================================== smoke
def smoke() -> int:
    """< 2 min on the laptop; instances 30 and 31 only; writes results/smoke/; prints statuses,
    distinct coalitions and seconds, never errors."""
    import common as C

    t0 = time.time()
    out = L.SMOKE_DIR
    os.makedirs(out, exist_ok=True)
    versions = check_environment(True)
    log(f"environment ok: {versions}; threads {L.threads_used()}")
    i0, i1 = L.SMOKE_INSTANCES
    n79 = 79
    h11, h21 = (C.rule_count(r, n79, i0) for r in ("hermite(1,1)", "hermite(2,1)"))
    plan = [
        (dict(L.unit_by_id("d1__nhanesi__xgb2__i00"), unit="smoke_d1", instances=[i0]),
         {"d1": [(h11, "hermite(1,1)"), (h21, "hermite(2,1)")]}),
        (dict(L.unit_by_id("d2__nhanesi__xgb2__i00"), unit="smoke_d2", instances=[i0]),
         {"d2": [(h11, "hermite(1,1)")]}),
        (dict(L.unit_by_id("d2p__nhanesi__xgb2__i00"), unit="smoke_d2p", instances=[i0]),
         {"d2p": [(h11, "hermite(1,1)"), (h21, "hermite(2,1)")]}),
        (dict(L.unit_by_id("d3s__bike_sharing__xgb3"), unit="smoke_d3s", instances=[i0, i1]),
         {"d3s": [(60, "grid:5n"), (120, "grid:10n")]}),
        (dict(L.unit_by_id("d3la__nhanesi__xgb2__i00"), unit="smoke_d3la", instances=[i0]),
         {"d3la": [(5 * n79, "grid:5n")]}),
        (dict(L.unit_by_id("d3lh__nhanesi__xgb2__i00"), unit="smoke_d3lh", instances=[i0]),
         {"d3lh": [(5 * n79, "grid:5n")]}),
    ]
    ok = True
    for u, budgets in plan:
        rows = unit_rows(u, budgets_override=budgets, seeds_k=1, timeout=300.0)
        path = os.path.join(out, f"{u['unit']}.csv")
        write_rows(rows, path)
        bad = [r for r in rows if not str(r["status"]).startswith(("ok", "skipped"))]
        ok &= not bad
        sur = sorted({r["surrogate"] for r in rows if r["surrogate"]})
        log(f"{u['unit']}: {len(rows)} rows, {len(bad)} not ok, surrogates {sur}, -> {os.path.relpath(path, L.ROOT)}")
        if any(r["method"].startswith("OddSHAP") and r["status"] == "ok" and r["surrogate"] != "LGBMRegressor"
               for r in rows):
            ok = False
            log("OddSHAP ran without the LightGBM surrogate")
    # schema check of what was written
    import pandas as pd

    cols = list(pd.read_csv(os.path.join(out, "smoke_d1.csv"), nrows=1).columns)
    if cols != L.row_columns():
        ok = False
        log("row schema differs from the E3 schema + extras")
    log(f"smoke {'passed' if ok else 'FAILED'} in {time.time() - t0:.0f} s")
    return 0 if ok else 1


# =========================================================================== main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--list", action="store_true", help="units per class, tier, memory and time")
    g.add_argument("--manifest", action="store_true", help="one JSON line per unit")
    g.add_argument("--unit", help="run one unit (skipped if its result exists)")
    g.add_argument("--smoke", action="store_true", help="smoke run (< 2 min, instances >= 30)")
    g.add_argument("--retry-timeouts", metavar="UNIT", help="retry the timed-out calls of a finished unit once")
    a = ap.parse_args(argv)
    if a.manifest:
        for u in L.all_units():
            print(L.manifest_line(u))
        return 0
    if a.list:
        import collections

        units = L.all_units()
        by = collections.defaultdict(list)
        for u in units:
            by[(u["tier"], u["cls"], u["n"] if u["n"] >= 79 else ("<=15" if u["n"] <= 15 else 30))].append(u)
        print(f"{'tier':>4} {'class':6} {'n':>5} {'units':>6} {'mem_gb':>7} {'threads':>7} {'est_s':>6} "
              f"{'core-h':>7} {'done':>5}")
        tot = 0.0
        for (tier, cls, n), us in sorted(by.items(), key=lambda kv: (kv[0][0], kv[0][1], str(kv[0][2]))):
            ch = sum(x["est_seconds"] * x["threads"] for x in us) / 3600
            tot += ch
            done = sum(os.path.exists(L.result_path(x["unit"])) for x in us)
            print(f"{tier:>4} {cls:6} {str(n):>5} {len(us):>6} {max(x['mem_gb'] for x in us):>7.1f} "
                  f"{us[0]['threads']:>7} {int(np.median([x['est_seconds'] for x in us])):>6} {ch:>7.1f} {done:>5}")
        print(f"total: {len(units)} units, {tot:.0f} core-hours (laptop-speed estimates)")
        return 0
    if a.smoke:
        return smoke()
    if a.retry_timeouts:
        return retry_timeouts(a.retry_timeouts)
    return run_unit(a.unit)


if __name__ == "__main__":
    sys.exit(main())
