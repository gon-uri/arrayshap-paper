#!/usr/bin/env python
"""Item J units.

    run_units.py --list                 unit ids
    run_units.py --manifest             one JSON line per unit (unit, mem_gb, threads, est_seconds,
                                        where, tier, result)
    run_units.py --unit ID              run one unit; skipped if its result exists; atomic write
    run_units.py --smoke                smoke run on draws outside the experiment (reps >= 900),
                                        results/smoke/ only (< 2 min); exits 1 if a gate fails
    run_units.py --probe small|n65      single-call timings on smoke draws for the manifest
                                        (results/probe/); not results

Run from the project root with the project's interpreter, one thread
(OMP/OPENBLAS/MKL/VECLIB/NUMEXPR_NUM_THREADS=1 are set here if unset).  On macOS OddSHAP's
LightGBM surrogate needs DYLD_LIBRARY_PATH=.venv/lib/python3.12/site-packages/sklearn/.dylibs; a
unit that runs OddSHAP exits with code 3 ("blocked") if LightGBM cannot be imported.

Unit kinds: core-n<n>-<sweep> (closed-form side, flips, predictions per game, warning worker,
enumeration at n <= 17), k3e-n<n> (KernelSHAP@E and kADDSHAP-3@E), base-n<n>-<sweep>-<method>[-p<j>]
(baselines at the hybrid's count).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(REV))
for _p in (REV, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

import games as G  # noqa: E402

ITEM = os.path.basename(HERE)
RESULTS = os.path.join(HERE, "results")
UNITS_DIR = os.path.join(RESULTS, "units")
TIER = 3
SWEEPS = list(G.SWEEP_NO)
BASE_SWEEPS = ("J_order", "J_threshold", "J_amplitude")
AMP_BASE_RHO = ("k8_s8_pm_rho0", "k8_s8_pm_rho0.03", "k8_s8_pm_rho3", "k8_s8_pm_pure")
PART_SECONDS = 3000.0           # target upper bound of a unit's estimate (cluster seconds)

# Laptop single-thread seconds per game / per call and peak RSS, from `--probe small`, `--probe n65`
# and `--smoke` on draws rep >= 900, laptop shared, load average about 200, so
# these are pessimistic); OddSHAP eta 10 at n = 65 from the design probe (37 s).
# Measured peaks: k3e at n = 65 (one column seed, orders 1 and 3) 8.7 GB; kADDSHAP-3 at n = 65
# 4.5 GB; n = 64 1.6 GB.  The manifest multiplies times by SAFETY; memory is the peak plus margin.
SAFETY = 2.0
CORE_SEC = {16: 0.3, 17: 0.3, 32: 1.5, 33: 2.5, 64: 1.5, 65: 6.0}            # per game
CORE_MEM = {16: 1.0, 17: 1.0, 32: 1.0, 33: 1.5, 64: 2.0, 65: 3.0}            # GB
K3E_SEC = {16: 30, 17: 30, 32: 60, 33: 90, 64: 90, 65: 1000}                 # per unit
K3E_MEM = {16: 1.5, 17: 1.5, 32: 1.5, 33: 2.0, 64: 3.0, 65: 12.0}            # GB
BASE_SEC = {   # per call at the hybrid's count
    "kADDSHAP-3": {16: 0.1, 17: 0.1, 32: 2.0, 33: 1.5, 64: 4.0, 65: 100.0},
    "OddSHAP": {16: 0.1, 17: 0.1, 32: 0.5, 33: 1.0, 64: 2.0, 65: 40.0},
    "OddSHAP-eta5": {16: 0.1, 17: 0.1, 32: 1.0, 33: 2.0, 64: 8.0, 65: 0.0},
    "PermutationAntithetic": {16: 0.05, 17: 0.05, 32: 0.1, 33: 0.1, 64: 0.2, 65: 0.5},
}
BASE_MEM = {"kADDSHAP-3": {16: 1.0, 17: 1.0, 32: 1.5, 33: 1.5, 64: 2.5, 65: 7.0},
            "OddSHAP": {16: 1.0, 17: 1.0, 32: 1.5, 33: 1.5, 64: 2.5, 65: 6.0},
            "OddSHAP-eta5": {16: 1.0, 17: 1.0, 32: 1.5, 33: 1.5, 64: 3.0, 65: 1.0},
            "PermutationAntithetic": {16: 1.0, 17: 1.0, 32: 1.0, 33: 1.0, 64: 1.5, 65: 2.0}}


def rel(path: str) -> str:
    return os.path.relpath(path, ROOT)


def base_games(n: int, sweep: str) -> list:
    out = []
    for c in G.cells(n):
        if c.sweep != sweep:
            continue
        if sweep == "J_threshold" and c.rho != 0.3:
            continue
        if sweep == "J_amplitude" and c.label not in AMP_BASE_RHO:
            continue
        reps = range(5) if sweep == "J_amplitude" else range(G.REPS[sweep])
        out += [(c.sweep, c.label, r) for r in reps]
    return out


def units() -> dict:
    """unit id -> spec dict (deterministic)."""
    U = {}
    for n in G.NS:
        for sw in SWEEPS:
            gl = G.all_games(n, sweeps=[sw])
            U[f"core-n{n}-{sw}"] = dict(kind="core", n=n, games=gl, mem_gb=CORE_MEM[n],
                                        est_seconds=SAFETY * CORE_SEC[n] * len(gl))
        gl = G.all_games(n)
        U[f"k3e-n{n}"] = dict(kind="k3e", n=n, games=gl, mem_gb=K3E_MEM[n], est_seconds=SAFETY * K3E_SEC[n])
        for sw in BASE_SWEEPS:
            gl = base_games(n, sw)
            for m in ("kADDSHAP-3", "OddSHAP", "OddSHAP-eta5", "PermutationAntithetic"):
                calls = len(gl) * (3 if (m == "PermutationAntithetic" and sw == "J_order" and n <= 33) else 1)
                est = SAFETY * BASE_SEC[m][n] * calls
                parts = max(1, math.ceil(est / PART_SECONDS))
                size = math.ceil(len(gl) / parts)
                for j in range(parts):
                    sub = gl[j * size:(j + 1) * size]
                    if not sub:
                        continue
                    uid = f"base-n{n}-{sw}-{m}" + (f"-p{j}" if parts > 1 else "")
                    U[uid] = dict(kind="base", n=n, method=m, games=sub, mem_gb=BASE_MEM[m][n],
                                  est_seconds=max(5.0, est * len(sub) / len(gl)))
    return U


def result_path(uid: str) -> str:
    return os.path.join(UNITS_DIR, f"{uid}.json")


def manifest() -> None:
    for uid, u in units().items():
        print(json.dumps(dict(unit=uid, mem_gb=float(u["mem_gb"]), threads=1, est_seconds=int(round(u["est_seconds"])),
                              where="cluster", tier=TIER, result=rel(result_path(uid)), n_games=len(u["games"]))))


# ------------------------------------------------------------------------------ running
def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items() if not str(k).startswith("_")}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    return x


def write_atomic(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(_jsonable(obj), f, separators=(",", ":"))
    os.replace(tmp, path)


def versions() -> dict:
    import importlib.metadata as md

    out = dict(python=platform.python_version(), machine=platform.machine(), system=platform.system())
    for p in ("numpy", "scipy", "shapiq", "lightgbm", "pandas"):
        try:
            out[p] = md.version(p)
        except Exception:  # noqa: BLE001
            out[p] = ""
    return out


def run_core(game_list, n: int, warn=True) -> dict:
    import methods as M

    rows, checks, descs = [], [], []
    client = M.WarnClient() if warn else None
    amp: dict = {}
    try:
        for sweep, label, rep in game_list:
            g = G.make_game(sweep, n, label, rep)
            ex = M.exact_quantities(g)
            r, c, errs = M.core_game(g, client, ex)
            rows += r
            checks += c
            descs.append(G.descriptors(g))
            if sweep == "J_amplitude":
                amp.setdefault(rep, ({}, {}))
                amp[rep][0][label] = g
                amp[rep][1][label] = errs
    finally:
        hello = client.hello if client is not None else {}
        if client is not None:
            client.close()
    for rep, (gl, el) in amp.items():
        M.linearity_checks(gl, el, checks)
    return dict(rows=rows, checks=checks, games=descs, live_library=hello)


def run_k3e(game_list, n: int, reference_checks: bool = True) -> dict:
    import methods as M

    by_seed: dict = {}
    for sweep, label, rep in game_list:
        by_seed.setdefault(G.column_seed(rep), []).append((sweep, label, rep))
    rows, checks = [], []
    amp: dict = {}
    for seed in sorted(by_seed):
        gs = [G.make_game(sw, n, lab, r) for sw, lab, r in by_seed[seed]]
        exs = [M.exact_quantities(g, enumerate_small=False) for g in gs]
        r, c, errs = M.regression_on_E(n, seed, gs, exs)
        rows += r
        checks += c
        for g in gs:
            if g.cell.sweep == "J_amplitude":
                amp.setdefault(g.rep, ({}, {}))
                amp[g.rep][0][g.cell.label] = g
                amp[g.rep][1][g.cell.label] = errs[g.gid]
        if reference_checks and n <= 33 and seed == 0:
            M.regression_reference_checks(n, seed, gs, exs, checks)
    for rep, (gl, el) in amp.items():
        M.linearity_checks(gl, el, checks, methods=["KernelSHAP@E", "kADDSHAP-3@E"])
    return dict(rows=rows, checks=checks)


def run_base(game_list, n: int, method: str) -> dict:
    import methods as M

    rows = []
    from shapcub import theory

    for sweep, label, rep in game_list:
        g = G.make_game(sweep, n, label, rep)
        ex = M.exact_quantities(g, enumerate_small=False)
        s = G.column_seed(rep)
        budgets = [("hybrid", theory.n_evaluations("hybrid", n, seed=s))]
        if method == "PermutationAntithetic" and sweep == "J_order" and n <= 33:
            fc = M.flip_counts(n, M.array_of(n, s), G.flip_masks(g.cell, n, rep), Ls=(4, 16))
            budgets += [(f"hybrid_flipL{L}", fc[("hybrid", L)]) for L in (4, 16)]
        for tag, b in budgets:
            rows.append(M.baseline_call(g, ex, method, int(b), tag))
    return dict(rows=rows, checks=[])


def run_unit(uid: str) -> int:
    U = units()
    if uid not in U:
        print(f"unknown unit {uid}", file=sys.stderr)
        return 2
    path = result_path(uid)
    if os.path.exists(path):
        print(f"{uid}: result exists, skipped")
        return 0
    u = U[uid]
    import methods as M

    if u["kind"] == "base" and u["method"].startswith("OddSHAP") and not (u["method"] == "OddSHAP-eta5" and u["n"] == 65):
        why = M.lightgbm_ok()
        if why:
            print(f"blocked: LightGBM cannot be imported ({why}); on macOS set DYLD_LIBRARY_PATH", file=sys.stderr)
            return 3
    t0 = time.time()
    if u["kind"] == "core":
        out = run_core(u["games"], u["n"])
    elif u["kind"] == "k3e":
        out = run_k3e(u["games"], u["n"])
    else:
        out = run_base(u["games"], u["n"], u["method"])
    import common as C

    out["meta"] = dict(unit=uid, item=ITEM, kind=u["kind"], n=u["n"], n_games=len(u["games"]), started=t0,
                       finished=time.time(), seconds=time.time() - t0, maxrss_mb=C.maxrss_mb(),
                       threads=os.environ.get("OMP_NUM_THREADS"), versions=versions(),
                       slurm_job=os.environ.get("SLURM_JOB_ID", ""))
    write_atomic(path, out)
    nf = sum(1 for c in out["checks"] if not c["passed"])
    print(f"{uid}: {len(out['rows'])} rows, {len(out['checks'])} checks ({nf} failed), {out['meta']['seconds']:.0f} s")
    return 0


# ------------------------------------------------------------------------------ smoke and probes
SMOKE_REP = G.SMOKE_REP0


def smoke_games(n: int) -> list:
    r = SMOKE_REP
    out = [("J_order", f"k{k}_s8_pm_rho0.3", r) for k in (4, 6, 12)]
    out += [("J_threshold", "thr_g8_qhalf_pure", r), ("J_threshold", "thr_g8_q2_rho0.3", r)]
    out += [("J_amplitude", lab, r) for lab in ("k8_s8_pm_rho0", "k8_s8_pm_rho0.3", "k8_s8_pm_pure")]
    return out


def smoke() -> int:
    import methods as M

    t0 = time.time()
    why = M.lightgbm_ok()
    if why:
        print(f"blocked: LightGBM cannot be imported ({why})", file=sys.stderr)
        return 3
    rows, checks, descs, timing = [], [], [], {}
    for n in (16, 17):
        gl = smoke_games(n)
        t = time.time()
        out = run_core(gl, n)
        timing[f"core-n{n}"] = (time.time() - t) / len(gl)
        rows += out["rows"]; checks += out["checks"]; descs += out["games"]
        t = time.time()
        out = run_k3e(gl, n)
        timing[f"k3e-n{n}"] = time.time() - t
        rows += out["rows"]; checks += out["checks"]
        for m in M.BASELINES:
            sub = [x for x in gl if x[0] in ("J_order", "J_threshold") and x[1] != "thr_g8_qhalf_pure"][:2] \
                + [("J_amplitude", "k8_s8_pm_rho0", SMOKE_REP)]
            t = time.time()
            out = run_base(sub, n, m)
            timing[f"base-n{n}-{m}"] = (time.time() - t) / max(1, len(out["rows"]))
            rows += out["rows"]
    gl = [("J_order", "k12_s8_pm_rho0.3", SMOKE_REP)]
    t = time.time()
    out = run_core(gl, 65)
    timing["core-n65"] = time.time() - t
    rows += out["rows"]; checks += out["checks"]; descs += out["games"]
    import common as C

    res = dict(rows=rows, checks=checks, games=descs, live_library=out.get("live_library", {}),
               meta=dict(unit="smoke", seconds=time.time() - t0, timing=timing, maxrss_mb=C.maxrss_mb(),
                         versions=versions(), note="smoke draws (reps >= 900); numbers are not results"))
    write_atomic(os.path.join(RESULTS, "smoke", "smoke.json"), res)
    failed = [c for c in checks if not c["passed"]]
    st = [r.get("status", "") for r in rows]
    nonok = [(r["method"], r["n"], r["status"]) for r in rows if not str(r.get("status", "")).startswith(("ok", "skipped"))]
    print(f"smoke: {len(rows)} rows, {len(checks)} checks, {len(failed)} failed, {len(nonok)} rows not ok, "
          f"{time.time() - t0:.0f} s")
    for c in failed[:40]:
        print("  FAILED", c["check"], c["method"], c["n"], c["model"], f"{c['value']:.3g} > {c['tol']:.3g}")
    for x in nonok[:20]:
        print("  STATUS", x)
    print("  timing", json.dumps({k: round(v, 2) for k, v in timing.items()}))
    _ = st
    return 0 if not failed and not nonok else 1


def probe(which: str) -> int:
    """Single-call timings and peak memory on smoke draws (rep >= 900); for the manifest only."""
    import methods as M
    import common as C

    out = {}
    ns = (32, 33, 64) if which == "small" else (65,)
    for n in ns:
        g = G.make_game("J_order", n, "k12_s8_pm_rho0.3", SMOKE_REP + 1)
        ex = M.exact_quantities(g, enumerate_small=False)
        t = time.time()
        M.core_game(g, None, ex)
        out[f"core-n{n}"] = time.time() - t
        from shapcub import theory

        b = theory.n_evaluations("hybrid", n, seed=G.column_seed(g.rep))
        for m in M.BASELINES:
            if m == "OddSHAP-eta5" and n == 65:
                continue
            if which == "n65" and m == "OddSHAP" and os.environ.get("J_PROBE_SKIP_ODD"):
                continue
            t = time.time()
            r = M.baseline_call(g, ex, m, int(b), "hybrid")
            out[f"{m}-n{n}"] = dict(seconds=time.time() - t, status=r["status"], maxrss_mb=C.maxrss_mb())
            print(m, n, round(time.time() - t, 1), r["status"], flush=True)
        if which == "n65" or n == 64:
            gs = [g]
            t = time.time()
            M.regression_on_E(n, G.column_seed(g.rep), gs, [ex])
            out[f"k3e-onefactor-n{n}"] = dict(seconds=time.time() - t, maxrss_mb=C.maxrss_mb())
            print("k3e", n, round(time.time() - t, 1), C.maxrss_mb(), flush=True)
    out["maxrss_mb"] = C.maxrss_mb()
    write_atomic(os.path.join(RESULTS, "probe", f"probe_{which}.json"), out)
    print(json.dumps(_jsonable(out), indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Item J units")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--manifest", action="store_true")
    ap.add_argument("--unit")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--probe", choices=["small", "n65"])
    a = ap.parse_args()
    if a.list:
        print("\n".join(units()))
        return 0
    if a.manifest:
        manifest()
        return 0
    if a.smoke:
        return smoke()
    if a.probe:
        return probe(a.probe)
    if a.unit:
        return run_unit(a.unit)
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
