#!/usr/bin/env python
"""Item G (noise): unit interface.

Run from the project root with the project's interpreter:

    .venv/bin/python experiments/rev/G_noise/run_units.py --list
    .venv/bin/python experiments/rev/G_noise/run_units.py --manifest
    .venv/bin/python experiments/rev/G_noise/run_units.py --unit A__bike_sharing__mlp__b0
    .venv/bin/python experiments/rev/G_noise/run_units.py --smoke

A unit writes per-game checkpoints to ``results/units/partial/<ID>/``, then
``results/units/<ID>.npz`` (per-draw arrays) and last ``results/units/<ID>.csv`` (the result
file), each atomically.  A unit whose result exists is skipped; an interrupted unit resumes at the
first unfinished game.  Exit status: 0 done (or skipped), 1 error, 3 blocked (an input missing).

The environment is fixed before numpy is imported: one BLAS thread unless OMP_NUM_THREADS is set
(the pool sets it), and on macOS the library path that xgboost and LightGBM need (the script
re-executes itself once with it, as experiments/e2_regime_map.ensure_environment does).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
EXPERIMENTS = os.path.dirname(os.path.dirname(HERE))
ROOT = os.path.dirname(EXPERIMENTS)
THREAD_VARS = ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "NUMEXPR_NUM_THREADS")


def ensure_environment() -> None:
    threads = os.environ.get("OMP_NUM_THREADS") or "1"
    for v in THREAD_VARS:
        os.environ.setdefault(v, threads)
    if sys.platform == "darwin":
        dyld = os.path.join(ROOT, ".venv", "lib", "python3.12", "site-packages", "sklearn", ".dylibs")
        if os.path.isdir(dyld) and dyld not in os.environ.get("DYLD_LIBRARY_PATH", "").split(os.pathsep):
            os.environ["DYLD_LIBRARY_PATH"] = dyld + (
                os.pathsep + os.environ["DYLD_LIBRARY_PATH"] if os.environ.get("DYLD_LIBRARY_PATH") else "")
            if os.environ.get("G_REEXEC") != "1":
                os.environ["G_REEXEC"] = "1"
                os.execv(sys.executable, [sys.executable] + sys.argv)


def log(msg: str) -> None:
    print(f"[G {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def write_atomic_bytes(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


# =========================================================================== list / manifest
def cmd_list() -> int:
    import noise as NZ

    us = NZ.units()
    print(f"{len(us)} units")
    for u in us:
        print(f"{u['id']:45s} block {u['block']} games {len(u['instances']):2d} est {u['est_seconds']:5d} s "
              f"mem {u['mem_gb']:.1f} GB {u['where']:7s} tier {u['tier']}")
    return 0


def cmd_manifest() -> int:
    import noise as NZ

    for u in NZ.units():
        print(json.dumps(dict(unit=u["id"], mem_gb=u["mem_gb"], threads=1, est_seconds=u["est_seconds"],
                              where=u["where"], tier=u["tier"], result=NZ.rel_to_root(NZ.result_path(u["id"])))))
    return 0


# =========================================================================== one unit
def game_context(u: dict, instance: int, table=None):
    import engine as EN

    if u["source"] == "e3":
        return EN.e3_context(u["dataset"], u["model"], instance, table=table)
    return EN.e2_context(u["dataset"], u["model"], instance)


def run_unit(u: dict, out_dir: str, *, instances=None, levels=None, draws=None, light_only=False, tables=None,
             reference: bool = True) -> int:
    import numpy as np
    import pandas as pd

    import engine as EN
    import noise as NZ

    result = NZ.result_path(u["id"], out_dir)
    if os.path.exists(result):
        log(f"{u['id']}: result exists, skipped")
        return 0
    partial = os.path.join(out_dir, "partial", u["id"])
    os.makedirs(partial, exist_ok=True)
    EN.check_frozen()
    if u["source"] == "e3" and tables is None:
        EN.check_e3_key()
    t_unit = time.time()
    instances = list(u["instances"]) if instances is None else list(instances)
    ref = None
    if u["block"] in ("A", "B", "R") and reference:
        try:
            ref = EN.reference_rows(u["source"], u["dataset"], u["n"], u["model"])
        except FileNotFoundError as e:
            log(f"V1 reference missing ({e}): blocked")
            return 3
    if u["block"] in ("A", "B", "R"):
        EN.check_lightgbm()
    games = []
    for inst in instances:
        ck = os.path.join(partial, f"i{inst:03d}.pkl")
        if os.path.exists(ck):
            with open(ck, "rb") as fh:
                games.append(pickle.load(fh))
            log(f"{u['id']} instance {inst}: checkpoint loaded")
            continue
        t0 = time.time()
        ctx = game_context(u, inst, table=None if tables is None else tables[inst])
        if u["block"] == "C":
            import blockc

            out = dict(rows=blockc.run_c_game(ctx), instance=inst)
        else:
            lv = NZ.LEVELS[u["block"]] if levels is None else levels
            out = EN.run_game(u["block"], ctx, lv, light_only=light_only, draws=draws, reference=ref,
                              log=lambda m: None)
        write_atomic_bytes(ck, pickle.dumps(out))
        games.append(out)
        log(f"{u['id']} instance {inst}: {len(out['rows'])} rows in {time.time() - t0:.1f} s")
    # ---- unit files
    if u["block"] == "C":
        import blockc

        df = pd.DataFrame([r for g in games for r in g["rows"]]).reindex(columns=blockc.C_COLUMNS)
    else:
        df = pd.DataFrame([r for g in games for r in g["rows"]]).reindex(columns=EN.COLUMNS)
        df["v1_unit_failed"] = int(any(g.get("v1_failed") for g in games))
        arrays = {}
        keys = ["method", "tau_index", "draw", "seed", "sq_err", "dev_sq", "eff_gap", "seconds", "value_seconds",
                "n_distinct", "ok", "status"]
        for k in keys:
            arrays[k] = np.concatenate([np.asarray(g["draws"][k]) for g in games])
        arrays["instance"] = np.concatenate([np.full(len(g["draws"]["method"]), g["instance"]) for g in games])
        rk, rs, rq, rc, rw, rsig = [], [], [], [], [], []
        for g in games:
            for key, a in g["ruledev"].items():
                rk.append(f"{g['instance']}|{key}")
                rs.append(a["sum"])
                rq.append(a["sumsq"])
                rc.append(a["count"])
                rw.append(a["w2"])
                rsig.append(a["sigma"])
        arrays["ruledev_key"] = np.asarray(rk)
        arrays["ruledev_sum"] = np.asarray(rs)
        arrays["ruledev_sumsq"] = np.asarray(rq)
        arrays["ruledev_count"] = np.asarray(rc)
        arrays["ruledev_w2"] = np.asarray(rw)
        arrays["ruledev_sigma"] = np.asarray(rsig)
        arrays = {k: (v.astype(str) if v.dtype == object else v) for k, v in arrays.items()}
        import io

        buf = io.BytesIO()
        np.savez_compressed(buf, **arrays)
        write_atomic_bytes(os.path.join(out_dir, f"{u['id']}.npz"), buf.getvalue())
    write_atomic_bytes(result, df.to_csv(index=False).encode())
    log(f"{u['id']}: done, {len(df)} rows, {time.time() - t_unit:.1f} s")
    return 0


# =========================================================================== smoke
def cmd_smoke() -> int:
    """Instance 30 (outside the test instances); numbers are not results.  Prints statuses,
    timings and the validation checks only."""
    import shutil

    import numpy as np
    import pandas as pd

    import engine as EN
    import noise as NZ

    out = os.path.join(NZ.RESULTS, "smoke")
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out)
    t_all = time.time()
    fails = []
    log(f"frozen shapcub {EN.check_frozen()}, E3 cache key {EN.check_e3_key()}, surrogate {EN.check_lightgbm()}")
    inst = 30
    # V2 (quick): 10^5 coalitions
    import validate

    v2 = validate.v2_check(100_000, n=40)
    log(f"V2 (1e5): {v2}")
    if not v2["passed"]:
        fails.append("V2")
    v4 = validate.v4_check(200)
    log(f"V4 (200 draws): passed={v4['passed']}")
    if not v4["passed"]:
        fails.append("V4")
    # block A: two games at instance 30, tables enumerated in memory
    for model in ("mlp", "poly3"):
        u = dict(NZ.unit_by_id(f"A__bike_sharing__{model}__b0"))
        u["id"] = f"smoke_A__bike_sharing__{model}"
        tables = {inst: EN.e3_table_in_memory("bike_sharing", model, inst)}
        t0 = time.time()
        run_unit(u, out, instances=[inst], levels=[2, 7, 12], draws=3, tables=tables, reference=True)
        log(f"smoke A {model}: {time.time() - t0:.1f} s")
        uc = dict(NZ.unit_by_id(f"C__e3__bike_sharing__{model}"))
        uc["id"] = f"smoke_C__e3__bike_sharing__{model}"
        run_unit(uc, out, instances=[inst], tables=tables)
    # block B: breast_cancer xgb2, light tier, 2 levels, 2 draws
    t0 = time.time()
    u = dict(NZ.unit_by_id("B__breast_cancer__xgb2__b0"))
    u["id"] = "smoke_B__breast_cancer__xgb2"
    run_unit(u, out, instances=[inst], levels=[0, 8], draws=2, light_only=True)
    log(f"smoke B: {time.time() - t0:.1f} s")
    uc = dict(NZ.unit_by_id("C__e2__breast_cancer__xgb2"))
    uc["id"] = "smoke_C__e2__breast_cancer__xgb2"
    run_unit(uc, out, instances=[inst])
    # block R: breast_cancer xgb6, light tier, 1 level, 1 draw
    t0 = time.time()
    u = dict(NZ.unit_by_id("R__breast_cancer__xgb6__b0"))
    u["id"] = "smoke_R__breast_cancer__xgb6"
    run_unit(u, out, instances=[inst], levels=[8], draws=1, light_only=True)
    log(f"smoke R: {time.time() - t0:.1f} s")
    # checks on the smoke files (statuses, V3, V7, identity, counts); no error values printed
    for f in sorted(os.listdir(out)):
        if not f.endswith(".csv"):
            continue
        d = pd.read_csv(os.path.join(out, f))
        if f.startswith("smoke_C"):
            ok7 = bool((d.v7_ok == 1).all())
            oki = bool((d.identity_ok.dropna() == 1).all()) and d.identity_ok.notna().any()
            log(f"{f}: {len(d)} rows, V7 {'ok' if ok7 else 'FAIL'} (max {d.v7_dev.max():.1e}), identity "
                f"{'ok' if oki else 'FAIL'} (max {d.identity_dev.max():.1e})")
            if not (ok7 and oki):
                fails.append(f)
            continue
        bad = d[~d.status.astype(str).str.startswith(("ok", "skipped"))]
        v3 = d[d.kind != "baseline"].dropna(subset=["v3_ok"])
        v3ok = bool((v3.v3_ok == 1).all()) and len(v3) > 0
        dist = d[(d.kind == "baseline") & d.status.astype(str).str.startswith("ok")]
        budget_dev = float((abs(dist.n_distinct - dist.budget) / dist.budget).max()) if len(dist) else float("nan")
        log(f"{f}: {len(d)} rows, failed statuses {len(bad)}, V3 {'ok' if v3ok else 'FAIL'} "
            f"(max rel dev {v3.max_linear_dev.max():.1e}), V1 {sorted(set(d.v1.dropna().astype(str)))}, "
            f"max |n_distinct/budget - 1| {budget_dev:.3f}, methods {d.method.nunique()}")
        if len(bad) or not v3ok:
            fails.append(f)
    log(f"smoke {'PASSED' if not fails else 'FAILED: ' + ', '.join(fails)} in {time.time() - t_all:.1f} s "
        f"(outputs under {os.path.relpath(out, ROOT)}; not results)")
    return 0 if not fails else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--list", action="store_true")
    g.add_argument("--manifest", action="store_true")
    g.add_argument("--unit")
    g.add_argument("--smoke", action="store_true")
    a = p.parse_args(argv)
    sys.path.insert(0, HERE)
    if a.list:
        return cmd_list()
    if a.manifest:
        return cmd_manifest()
    ensure_environment()
    import engine  # noqa: F401  (paths)
    import noise as NZ

    if a.smoke:
        return cmd_smoke()
    try:
        u = NZ.unit_by_id(a.unit)
    except KeyError as e:
        print(e, file=sys.stderr)
        return 1
    return run_unit(u, NZ.UNITS_DIR)


if __name__ == "__main__":
    sys.exit(main())
