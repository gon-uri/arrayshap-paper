#!/usr/bin/env python
"""Units of item C (benchmark E4), interface.

    run_units.py --list                 # unit ids
    run_units.py --manifest             # one JSON line per unit: unit, mem_gb, threads, est_seconds, where, tier, result
    run_units.py --unit ID              # run one unit (skips if its result exists; atomic CSV in results/units/)
    run_units.py --smoke                # < 2 min, explained row 99 only (not a test instance); numbers are not results

Unit id: ``<model>__<dataset>__i<instance>__s<seed index>__<part>``, part in light / kadd / heavy
Run from the project root with the project's interpreter; threads are
set by the caller (the pool runner sets OMP/OPENBLAS/MKL/VECLIB_MAXIMUM_THREADS to the declared
number).  Exit codes: 0 done or skipped, 1 failed, 3 blocked (inputs or validation missing).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import c_lib as L  # noqa: E402

BLOCKED = 3


def log(msg):
    print(f"[C {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def manifest_lines() -> list[dict]:
    budgets = L.load_budgets()
    cache = {}
    out = []
    for uid in L.all_units():
        model, dataset, i, j, part = L.parse_unit(uid)
        key = (model, dataset, part, json.dumps(budgets[str(L.DATASETS[dataset])][str(i)], sort_keys=True))
        if key not in cache:
            cache[key] = L.declared_gb(model, dataset, i, j, part, budgets)
        out.append(dict(unit=uid, mem_gb=cache[key], threads=L.THREADS[part],
                        est_seconds=L.est_seconds(model, dataset, part), where="cluster", tier=L.tier_of(part, j),
                        result=os.path.relpath(L.unit_result_path(uid), L.common().ROOT)))
    return out


def inputs_missing(model, dataset, instance) -> list[str]:
    need = [L.rows_path(dataset), L.BUDGETS_PATH, L.gameinfo_path(model, dataset, instance),
            L.svm_path(dataset) if model == "svm" else L.bmlp_path(dataset)]
    if model == "block_mlp":
        need.append(L.table_path(dataset, instance))
    return [os.path.relpath(p, HERE) for p in need if not os.path.exists(p)]


def run_unit(uid: str, out_path: str | None = None, only=None, timeout=None, gate: bool = True) -> int:
    model, dataset, i, j, part = L.parse_unit(uid)
    if dataset not in L.DATASETS or model not in L.MODELS or part not in L.parts_for(L.DATASETS[dataset]):
        log(f"unknown unit {uid}")
        return 1
    out_path = out_path or L.unit_result_path(uid)
    if os.path.exists(out_path):
        log(f"{uid}: result exists, skipped")
        return 0
    miss = inputs_missing(model, dataset, i)
    if miss:
        log(f"{uid}: blocked, inputs missing: {miss}")
        return BLOCKED
    if gate and i in L.INSTANCES and not L.validation_passed():
        log(f"{uid}: blocked, inputs/validation.json does not say passed (validate.py --part record)")
        return BLOCKED
    if not L.vendor_ok():
        log(f"{uid}: frozen shapcub hash differs from {L.VENDOR_SHA256}")
        return 1
    import shapcub

    if not os.path.abspath(shapcub.__file__).startswith(os.path.join(L.common().HERE, "vendor") + os.sep):
        log(f"{uid}: shapcub not imported from the frozen copy ({shapcub.__file__})")
        return 1
    t0 = time.time()
    log(f"{uid}: start (threads {L.threads_now()})")
    rows, meta = L.run_unit_rows(model, dataset, i, j, part, timeout=timeout, only=only, log=log)
    df = L.rows_frame(rows)
    if df.status.astype(str).str.contains("SurrogateError").any():      # LightGBM surrogate asserted
        log(f"{uid}: OddSHAP surrogate is not LGBMRegressor; no result written (fix the environment, rerun)")
        return 1
    L.write_atomic(out_path, df.to_csv(index=False))
    failed = int(df.status.astype(str).map(L.common().is_failed).sum())
    log(f"{uid}: {len(df)} rows, {failed} failed calls, {time.time() - t0:.0f}s, maxrss {L.common().maxrss_mb():.0f} MB"
        + (f", REFUSED: {meta['refused']}" if "refused" in meta else ""))
    return 0


# =========================================================================== smoke
def smoke() -> int:
    """Explained row 99 (outside the 30 test instances); its numbers are not results."""
    import e3_blackbox as E3
    import productgame as PG

    t0 = time.time()
    os.makedirs(L.SMOKE_DIR, exist_ok=True)
    for f in os.listdir(L.SMOKE_DIR):
        os.remove(os.path.join(L.SMOKE_DIR, f))
    i = L.SMOKE_INSTANCE
    ok = True
    # (1) a V4-style 16-player sub-game check on the smoke game (n = 30)
    game, (LU, LW, coef), x, bg = L.build_svm_game("breast_cancer", i)
    rng = np.random.default_rng([99, 16])
    free, present = np.sort(rng.choice(30, 16, replace=False)), rng.random(30) < 0.5
    S = np.tile(present, (1 << 16, 1))
    S[:, free] = E3.coalition_bits(np.arange(1 << 16), 16)
    t = game(S)
    phi_f, _ = PG.product_shapley(*PG.fold(LU, LW, coef, free, present))
    e = float(np.linalg.norm(phi_f - E3.shapley_direct(t, 16)) / np.linalg.norm(phi_f))
    log(f"smoke sub-game (16 players, n = 30, i{i}): formula vs brute force {e:.1e}")
    ok &= e <= 1e-10
    # (2) n = 30, both families: hybrid, H(2,2) and three baselines at two budgets
    rules = {"hybrid", "hermite(2,2)"}
    bases = {"KernelSHAP", "kADDSHAP-3", "OddSHAP-eta5"}
    sel30 = (lambda kind, name, tag: name in rules if kind == "rule"
             else (name in bases and any(t in ("hermite(2,2)", "grid:5n") for t in tag.split("|"))))
    # (3) n = 79 svm: kADD-3 through the kernel solver at H(1,1) = 160 (kadd part) and the OddSHAP
    #     de-duplication and SVARM at 5n = 395 (light part)
    sel79k = lambda kind, name, tag: kind == "baseline" and "hermite(1,1)" in tag.split("|")  # noqa: E731
    sel79l = (lambda kind, name, tag: kind == "baseline" and tag == "grid:5n"
              and name in ("OddSHAP-eta", "OddSHAP-eta5", "SVARM"))
    jobs = [(L.unit_id(m, "breast_cancer", i, 0, "light"), sel30) for m in L.MODELS]
    jobs += [(L.unit_id("svm", "nhanesi", i, 0, "kadd"), sel79k), (L.unit_id("svm", "nhanesi", i, 0, "light"), sel79l)]
    import pandas as pd

    for uid, sel in jobs:
        path = os.path.join(L.SMOKE_DIR, uid + ".csv")
        rc = run_unit(uid, out_path=path, only=sel, timeout=120.0, gate=False)
        if rc != 0:
            ok = False
            continue
        d = pd.read_csv(path)
        st = d.status.astype(str)
        good = st.str.startswith("ok") & np.isfinite(d.nmse)
        log(f"smoke {uid}: {len(d)} rows, ok {int(good.sum())}, statuses {sorted(set(st))}")
        ok &= bool(len(d) and good.all())
        if "nhanesi" in uid and "kadd" in uid:
            ok &= bool(d.solver.astype(str).str.contains("path=").all())
            log(f"smoke kADD-3 solver tag: {d.solver.iloc[0]}")
        if "nhanesi" in uid and "light" in uid:
            ok &= bool(st.str.startswith("ok:same_run_as_").any()) and bool((d.surrogate.astype(str) == "LGBMRegressor").any())
    dt = time.time() - t0
    log(f"smoke {'PASSED' if ok else 'FAILED'} in {dt:.0f}s (limit 120 s)")
    return 0 if ok and dt < 120 else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--list", action="store_true")
    g.add_argument("--manifest", action="store_true")
    g.add_argument("--unit")
    g.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    if a.list:
        print("\n".join(L.all_units()))
        return 0
    if a.manifest:
        for rec in manifest_lines():
            print(json.dumps(rec))
        return 0
    if a.smoke:
        return smoke()
    return run_unit(a.unit)


if __name__ == "__main__":
    sys.exit(main())
