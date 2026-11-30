"""Item D0 units: KernelSHAP-stable and a fresh plain KernelSHAP at every stored KernelSHAP row of
E2 and E3.

Run from the project root with the project's interpreter, one thread:

    .venv/bin/python experiments/rev/D0_kernelshap/run_units.py --list
    .venv/bin/python experiments/rev/D0_kernelshap/run_units.py --manifest
    .venv/bin/python experiments/rev/D0_kernelshap/run_units.py --unit d0__e2__nhanesi__xgb6
    .venv/bin/python experiments/rev/D0_kernelshap/run_units.py --smoke

(on macOS: DYLD_LIBRARY_PATH=.venv/lib/python3.12/site-packages/sklearn/.dylibs, passed through
``env``, or xgboost does not load.)  One CSV per unit, ``results/units/<ID>.csv`` (E3 row schema
+ extra columns), written atomically; a unit whose file exists is skipped.  Exit codes: 0 done or
skipped, 1 failed (nothing written).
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
import d0_lib as L  # noqa: E402

import numpy as np  # noqa: E402


def log(msg: str) -> None:
    print(f"[D0 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def check_environment() -> dict:
    """Frozen library and versions (no OddSHAP in this item, so no LightGBM assertion)."""
    import platform

    import e3_blackbox as E3
    import scipy
    import shapcub
    import shapiq

    vendor = os.path.join(L.EXP, "vendor")
    if not os.path.abspath(shapcub.__file__).startswith(vendor + os.sep):
        raise RuntimeError("shapcub is not imported from the frozen copy")
    if E3.vendor_sha256() != E3.VENDOR_SHA256:
        raise RuntimeError("frozen shapcub hash differs")
    if shapiq.__version__ != "1.8.0":
        raise RuntimeError(f"shapiq {shapiq.__version__}, expected 1.8.0")
    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                shapiq=shapiq.__version__, tasks_sha256=L.tasks_sha256() if os.path.exists(L.TASKS_CSV) else "")


def game_rows(bench: str, dataset: str, model: str, instance: int, tasks, meta: dict, smoke: bool = False,
              timing: dict | None = None) -> list[dict]:
    t0 = time.perf_counter()
    ctx = L.build_context(bench, dataset, model, instance, smoke=smoke)
    t_ctx = time.perf_counter() - t0
    rows = []
    for _, t in tasks.iterrows():
        rows += L.run_task(ctx, t, meta, check_stored=not smoke)
    if timing is not None:
        timing.setdefault((bench, ctx["n"]), []).append(dict(context_s=t_ctx, total_s=time.perf_counter() - t0,
                                                             tasks=len(tasks)))
    return rows


def unit_rows(u: dict, log=log) -> list[dict]:
    meta = dict(part=L.PART, bench=u["bench"], unit=u["unit"], tier=u["tier"], threads=L.threads_used(),
                code_hash=L.code_hash())
    T = L.unit_tasks(u)
    rows: list[dict] = []
    for (ds, model, inst), g in T.groupby(["dataset", "model", "instance"], sort=True):
        if int(inst) not in L.INSTANCES:
            raise RuntimeError(f"task outside the 30 test instances: {ds} {model} {inst}")
        t0 = time.perf_counter()
        rows += game_rows(u["bench"], ds, model, int(inst), g, meta)
        log(f"{u['unit']}: {ds} {model} i{int(inst):02d}: {len(g)} tasks in {time.perf_counter() - t0:.1f} s")
    if len(rows) != 2 * len(T):
        raise RuntimeError(f"{len(rows)} rows for {len(T)} tasks")
    return rows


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
        versions = check_environment()
        rows = unit_rows(u)
    except Exception as e:  # noqa: BLE001
        log(f"{uid}: FAILED {type(e).__name__}: {e}\n{traceback.format_exc()[-2000:]}")
        return 1
    L.write_rows(rows, path)
    import common as C

    st = {}
    for r in rows:
        st[f"{r['method']}:{r['status']}"] = st.get(f"{r['method']}:{r['status']}", 0) + 1
    meta = dict(unit=uid, rows=len(rows), wall_seconds=time.time() - t0, peak_rss_mb=C.maxrss_mb(),
                threads=L.threads_used(), code_hash=L.code_hash(), versions=versions, statuses=st,
                finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    if out_dir is None:
        L.write_atomic(os.path.join(L.LOGS_DIR, f"{uid}.json"), json.dumps(meta, indent=1, default=str))
    log(f"{uid}: {len(rows)} rows in {meta['wall_seconds']:.0f} s, peak {meta['peak_rss_mb']:.0f} MB")
    return 0


# =========================================================================== smoke
SMOKE_PLAN = [("E2", "bike_sharing", "xgb3", None), ("E2", "breast_cancer", "xgb6", 1),
              ("E2", "nhanesi", "xgb2", None), ("E3", "bike_sharing", "knn", None),
              ("E3", "breast_cancer", "svm", 1)]


def smoke_tasks(bench: str, dataset: str, model: str, instance: int, max_seeds: int | None):
    """Instance 0's stored tasks with the instance shifted to ``instance`` (seed = seed - 0 + instance)."""
    T = L.tasks()
    g = T[(T.bench == bench) & (T.dataset == dataset) & (T.model == model) & (T.instance == 0)].copy()
    if max_seeds is not None:
        keep = sorted(g.seed.unique())[:max_seeds]
        g = g[g.seed.isin(keep)]
    g["instance"] = instance
    g["seed"] = g.seed + instance
    return g


def smoke() -> int:
    """< 2 min on the laptop; instance 30 only; writes results/smoke/; never errors."""
    import pandas as pd

    import common as C

    t0 = time.time()
    os.makedirs(L.SMOKE_DIR, exist_ok=True)
    versions = check_environment()
    log(f"environment ok: {versions}; threads {L.threads_used()}")
    inst = L.SMOKE_INSTANCES[0]
    meta = dict(part=L.PART, unit="smoke", tier=L.TIER, threads=L.threads_used(), code_hash=L.code_hash())
    rows, timing = [], {}
    for bench, ds, model, ms in SMOKE_PLAN:
        g = smoke_tasks(bench, ds, model, inst, ms)
        t1 = time.perf_counter()
        rows += game_rows(bench, ds, model, inst, g, dict(meta, bench=bench), smoke=True, timing=timing)
        log(f"{bench} {ds} {model} i{inst}: {len(g)} tasks in {time.perf_counter() - t1:.1f} s")
    path = os.path.join(L.SMOKE_DIR, "smoke.csv")
    L.write_rows(rows, path)
    df = pd.read_csv(path, low_memory=False)
    ok = list(df.columns) == L.row_columns()
    if not ok:
        log("row schema differs from the E3 schema + extras")
    bad = df[~df.status.astype(str).str.startswith("ok")]
    st = df[df.method == "KernelSHAP-stable"]
    pl = df[df.method == "KernelSHAP"]
    alt = st.solver.str.extract(r"alt=([0-9.e+-]+)")[0].astype(float)
    hash_eq = (st.sample_sha1.values == pl.sample_sha1.values).all()
    ok &= bad.empty and bool(hash_eq) and bool((alt <= 1e-10).all())
    lr = np.log10(np.maximum(pl.nmse.values, 1e-16) / np.maximum(st.nmse.values, 1e-16))
    log(f"{len(df)} rows, not ok {len(bad)}, sample hashes equal {hash_eq}, max gelsy/gelsd {alt.max():.1e}, "
        f"max rel_to_plain {st.rel_to_plain.max():.1e}, |log10 plain/stable| max {np.nanmax(np.abs(lr)):.2e}, "
        f"kadd2_same {int(st.kadd2_same.sum())}/{len(st)}, peak {C.maxrss_mb():.0f} MB")
    tim = {f"{b}_{n}": dict(games=len(v), context_s=max(x["context_s"] for x in v), total_s=sum(x["total_s"] for x in v),
                            tasks=sum(x["tasks"] for x in v)) for (b, n), v in timing.items()}
    L.write_atomic(os.path.join(L.SMOKE_DIR, "timing.json"),
                   json.dumps(dict(timing=tim, wall_s=time.time() - t0, peak_rss_mb=C.maxrss_mb(), ok=bool(ok),
                                   versions=versions), indent=1) + "\n")
    log(f"smoke {'passed' if ok else 'FAILED'} in {time.time() - t0:.0f} s -> {os.path.relpath(path, L.ROOT)}")
    return 0 if ok else 1


# =========================================================================== main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--list", action="store_true", help="units with tasks, memory and time")
    g.add_argument("--manifest", action="store_true", help="one JSON line per unit")
    g.add_argument("--unit", help="run one unit (skipped if its result exists)")
    g.add_argument("--smoke", action="store_true", help="smoke run (< 2 min, instance 30)")
    a = ap.parse_args(argv)
    if a.manifest:
        for u in L.all_units():
            print(L.manifest_line(u))
        return 0
    if a.list:
        units = L.all_units()
        print(f"{'unit':48} {'n':>9} {'games':>5} {'tasks':>6} {'mem_gb':>6} {'thr':>3} {'est_s':>6} {'done':>4}")
        for u in units:
            done = os.path.exists(L.result_path(u["unit"]))
            print(f"{u['unit']:48} {','.join(map(str, u['n'])):>9} {u['n_games']:>5} {u['n_tasks']:>6} "
                  f"{u['mem_gb']:>6.1f} {u['threads']:>3} {u['est_seconds']:>6} {int(done):>4}")
        tot = sum(u["est_seconds"] for u in units)
        print(f"total: {len(units)} units, {sum(u['n_tasks'] for u in units)} tasks, {tot / 3600:.2f} core-hours "
              f"(laptop-speed estimates), tier {L.TIER}, where cluster")
        return 0
    if a.smoke:
        return smoke()
    return run_unit(a.unit)


if __name__ == "__main__":
    sys.exit(main())
