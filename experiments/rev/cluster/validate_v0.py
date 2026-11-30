#!/usr/bin/env python
"""V0: recompute a fixed sample of stored E2 / E3 rows on the cluster, and calibrate its speed.

Run from the project root, one BLAS thread:

    python experiments/rev/cluster/validate_v0.py --reproduce        # the 12 calls of SAMPLE
    python experiments/rev/cluster/validate_v0.py --calibrate 32     # 1 copy alone, then 32 at once
    python experiments/rev/cluster/validate_v0.py --time-call        # one copy (used by --calibrate)
    python experiments/rev/cluster/validate_v0.py --smoke            # plumbing only, instance 30

The sample (fixed): 6 E2 calls and 6 E3 calls
on instances 0 to 2, covering the rules (hybrid at n = 79, FFD-RD at n = 30; hybrid and H(2,2) on
E3), KernelSHAP, kADD-SHAP-3, OddSHAP (LightGBM surrogate asserted) and the two permutation
methods.  Each call is rebuilt with the harness's own functions (``e2_regime_map.build_context``,
``call_rule``, ``call_baseline``; ``e3_blackbox.build_context`` on the cached coalition tables) at the
stored budget and seed, and the recomputed nmse is compared with the stored one:

* rules:      relative difference <= 1e-9;
* baselines:  the same seed must draw the same coalitions (n_distinct identical) and give the same
              estimate up to floating point: relative difference <= 1e-6;
* both:       when stored and recomputed nmse are both below 1e-20 the difference is round-off and
              the row passes (reported as such); the exact norm ||phi||^2 must agree to 1e-9.

Outputs (atomically written) in experiments/rev/cluster/results/v0/: ``v0_rows.csv``,
``v0_summary.json``, ``calibration.json``.  Laptop reference timings: ``--time-call --out FILE``.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
EXP = os.path.join(ROOT, "experiments")
OUT = os.path.join(HERE, "results", "v0")
for p in (os.path.join(EXP, "vendor"), EXP):
    if p not in sys.path:
        sys.path.insert(0, p)

RULE_TOL = 1e-9
BASELINE_TOL = 1e-6
NORM_TOL = 1e-9
ROUNDOFF = 1e-20

# (benchmark, dataset, model, instance, method, budget tag, seed)
SAMPLE = [
    ("e2", "nhanesi", "xgb4", 1, "hybrid", "hybrid", 1),                    # rule, n = 79
    ("e2", "nhanesi", "xgb4", 1, "KernelSHAP", "hermite(2,2)", 1),          # n = 79
    ("e2", "nhanesi", "xgb4", 1, "OddSHAP", "hermite(2,2)", 1),             # n = 79, LightGBM surrogate
    ("e2", "breast_cancer", "xgb3", 0, "kADDSHAP-3", "hermite(2,1)", 1000),  # n = 30
    ("e2", "bike_sharing", "rf", 2, "Permutation", "hybrid", 1002),         # n = 12
    ("e2", "breast_cancer", "rf", 2, "ffd_rd", "ffd_rd", 2),                # rule (published), n = 30
    ("e3", "breast_cancer", "mlp", 0, "hybrid", "hybrid", 0),               # rule, n = 16
    ("e3", "adult_census", "svm", 1, "hermite(2,2)", "hermite(2,2)", 1),    # rule, n = 14
    ("e3", "real_estate", "knn", 2, "KernelSHAP", "hybrid", 1002),          # n = 15
    ("e3", "breast_cancer", "svm", 1, "OddSHAP", "hybrid", 1001),           # n = 16, LightGBM surrogate
    ("e3", "bike_sharing", "poly3", 0, "kADDSHAP-3", "hybrid", 2000),       # n = 12
    ("e3", "adult_census", "mlp", 2, "PermutationAntithetic", "hybrid", 2),  # n = 14
]
# the calibration call: a regression of mid size (BLAS bound) and a rule on a large tree game
# (model-evaluation bound); timed as one copy alone and as 32 concurrent single-thread copies
CALIBRATION = [
    ("e2", "breast_cancer", "xgb3", 0, "kADDSHAP-3", "hybrid", 0),
    ("e2", "communities_and_crime", "xgb6", 0, "hybrid", "hybrid", 0),
]
SMOKE = [("e3", "bike_sharing", "poly3", 30, "hybrid", "hybrid", 30),
         ("e3", "bike_sharing", "poly3", 30, "OddSHAP", "hybrid", 30),
         ("e2", "bike_sharing", "rf", 30, "KernelSHAP", "hybrid", 30)]
ROW_COLS = ["dataset", "n", "model", "instance", "method", "kind", "budget_tag", "budget", "seed", "status",
            "n_distinct", "nmse", "exact_norm_sq", "seconds"]


def node_name() -> str:
    """The Slurm node name, or a hash of the host name (no machine or user name in any file)."""
    import hashlib

    return os.environ.get("SLURMD_NODENAME") or "local-" + hashlib.sha1(socket.gethostname().encode()).hexdigest()[:8]


def write_atomic(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def check_environment() -> dict:
    import shapcub
    from shapiq import approximator as A

    import e3_blackbox as E3

    sur = type(A.OddSHAP(10, random_state=0)._surrogate_template).__name__
    if sur != "LGBMRegressor":
        raise RuntimeError(f"OddSHAP surrogate is {sur}, not LGBMRegressor")
    if not os.path.abspath(shapcub.__file__).startswith(os.path.abspath(E3.VENDOR) + os.sep):
        raise RuntimeError(f"shapcub imported from {shapcub.__file__}, not the frozen copy")
    if E3.vendor_sha256() != E3.VENDOR_SHA256:
        raise RuntimeError("frozen shapcub content hash differs")
    if E3.spec_hash() != "678b605124":
        raise RuntimeError(f"E3 cache key {E3.spec_hash()} != 678b605124 (other sklearn or code)")
    import numpy, scipy, sklearn, xgboost, lightgbm, shapiq  # noqa: E401
    return dict(python=platform.python_version(), host=node_name(), surrogate=sur,
                numpy=numpy.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                xgboost=xgboost.__version__, lightgbm=lightgbm.__version__, shapiq=shapiq.__version__,
                omp_threads=os.environ.get("OMP_NUM_THREADS"))


def stored_rows(specs) -> dict:
    """Stored row of every spec (exactly one row with status ok must match)."""
    import pandas as pd

    out = {}
    for bench in sorted({s[0] for s in specs}):
        df = pd.read_csv(os.path.join(EXP, "results", bench, "all_rows.csv"), usecols=ROW_COLS)
        for s in (s for s in specs if s[0] == bench):
            _, ds, model, inst, method, tag, seed = s
            r = df[(df.dataset == ds) & (df.model == model) & (df.instance == inst) & (df.method == method)
                   & (df.seed == seed) & (df.status == "ok")]
            r = r[r.budget_tag.astype(str).str.split("|").apply(lambda t: tag in t)]
            if len(r) != 1:
                raise LookupError(f"{s}: {len(r)} stored rows")
            out[s] = r.iloc[0].to_dict()
    return out


_CTX: dict = {}


def context(bench: str, ds: str, model: str, inst: int):
    import e2_regime_map as E2
    import e3_blackbox as E3

    key = (bench, ds, model, inst)
    if key not in _CTX:
        _CTX.clear()
        _CTX[key] = (E2.build_context(ds, model, inst, "paths") if bench == "e2"
                     else E3.build_context(ds, model, inst)[0])
    return _CTX[key]


def recompute(spec, budget: int) -> dict:
    """One call rebuilt with the harness's own functions (no timeout, no heavy-slot gate)."""
    import common as C
    import e2_regime_map as E2

    bench, ds, model, inst, method, tag, seed = spec
    ctx = context(bench, ds, model, inst)
    if method in C.RULES:
        res = E2.call_rule(ctx, method, inst, 0)
    else:
        res, _ = E2.call_baseline(ctx, method, int(budget), int(seed), 0, None, 2)
    res["n"] = ctx["n"]
    return res


def rel(a: float, b: float) -> float:
    return abs(a - b) / max(abs(a), abs(b), 1e-300)


def compare(spec, stored: dict, res: dict) -> dict:
    import common as C

    method = spec[4]
    is_rule = method in C.RULES
    tol = RULE_TOL if is_rule else BASELINE_TOL
    a, b = float(stored["nmse"]), float(res["nmse"])
    d = rel(a, b)
    roundoff = max(a, b) <= ROUNDOFF
    norm_d = rel(float(stored["exact_norm_sq"]), float(res["exact_norm_sq"]))
    same_n = int(stored["n_distinct"]) == int(res["n_distinct"])
    ok = str(res["status"]).startswith("ok") and same_n and norm_d <= NORM_TOL and (d <= tol or roundoff)
    return dict(benchmark=spec[0], dataset=spec[1], model=spec[2], instance=spec[3], method=method,
                kind="rule" if is_rule else "baseline", budget_tag=spec[5], budget=int(stored["budget"]),
                seed=spec[6], n=int(res["n"]), status_now=res["status"], n_distinct_stored=int(stored["n_distinct"]),
                n_distinct_now=int(res["n_distinct"]), nmse_stored=a, nmse_now=b, nmse_rel_diff=d,
                nmse_abs_diff=abs(a - b), tolerance=tol, roundoff_level=int(roundoff), exact_norm_rel_diff=norm_d,
                seconds_stored=float(stored["seconds"]), seconds_now=float(res["seconds"]), passed=int(ok))


def reproduce() -> int:
    import pandas as pd

    env = check_environment()
    stored = stored_rows(SAMPLE + CALIBRATION)
    rows = []
    for spec in SAMPLE:
        t0 = time.time()
        res = recompute(spec, stored[spec]["budget"])
        r = compare(spec, stored[spec], res)
        rows.append(r)
        print(f"{'PASS' if r['passed'] else 'FAIL'} {spec[0]} {spec[1]:22s} {spec[2]:5s} i{spec[3]} {spec[4]:22s} "
              f"n={r['n']:3d} budget={r['budget']:6d} rel.diff={r['nmse_rel_diff']:.2e} "
              f"abs.diff={r['nmse_abs_diff']:.2e} ({time.time() - t0:.1f}s)", flush=True)
    df = pd.DataFrame(rows)
    write_atomic(os.path.join(OUT, "v0_rows.csv"), df.to_csv(index=False))
    summ = dict(environment=env, n_calls=len(rows), n_passed=int(df.passed.sum()),
                max_rel_diff_rules=float(df[df.kind == "rule"].nmse_rel_diff.max()),
                max_rel_diff_baselines=float(df[df.kind == "baseline"].nmse_rel_diff.max()),
                all_passed=bool(df.passed.all()), tolerances=dict(rule=RULE_TOL, baseline=BASELINE_TOL,
                                                                  norm=NORM_TOL, roundoff=ROUNDOFF),
                finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    write_atomic(os.path.join(OUT, "v0_summary.json"), json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
    return 0 if summ["all_passed"] else 1


def time_call() -> dict:
    """One copy of the calibration calls (context built first, not timed)."""
    stored = stored_rows(CALIBRATION)
    out = []
    for spec in CALIBRATION:
        context(*spec[:4])
        res = recompute(spec, stored[spec]["budget"])
        out.append(dict(call=f"{spec[0]}:{spec[1]}:{spec[2]}:i{spec[3]}:{spec[4]}:{spec[5]}",
                        seconds=float(res["seconds"]), nmse_rel_diff=rel(float(stored[spec]["nmse"]), float(res["nmse"])),
                        seconds_stored=float(stored[spec]["seconds"])))
    return dict(host=node_name(), pid=os.getpid(), calls=out)


def calibrate(k: int) -> int:
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    cmd = [sys.executable, os.path.abspath(__file__), "--time-call"]

    def batch(m: int) -> tuple[list[dict], float]:
        t0 = time.time()
        procs = [subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True) for _ in range(m)]
        res = []
        for p in procs:
            o, _ = p.communicate()
            if p.returncode != 0:
                raise RuntimeError(f"a timing copy exited {p.returncode}")
            res.append(json.loads(o.strip().splitlines()[-1]))
        return res, time.time() - t0

    single, w1 = batch(1)
    many, wk = batch(k)
    summary = {}
    for j, spec in enumerate(CALIBRATION):
        name = single[0]["calls"][j]["call"]
        s1 = single[0]["calls"][j]["seconds"]
        sk = sorted(c["calls"][j]["seconds"] for c in many)
        summary[name] = dict(single_seconds=s1, concurrent_median_seconds=sk[len(sk) // 2],
                             concurrent_min_seconds=sk[0], concurrent_max_seconds=sk[-1],
                             seconds_stored_laptop_run=single[0]["calls"][j]["seconds_stored"],
                             max_nmse_rel_diff=max(c["calls"][j]["nmse_rel_diff"] for c in single + many))
    rec = dict(copies=k, host=node_name(), wall_single=w1, wall_concurrent=wk, calls=summary,
               finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    write_atomic(os.path.join(OUT, "calibration.json"), json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))
    return 0


def smoke() -> int:
    """Plumbing only (instance 30: not a test instance; nothing is compared or reported)."""
    import tempfile

    import common as C
    import e3_blackbox as E3

    env = check_environment()
    tmp = tempfile.mkdtemp(prefix="v0_smoke_")
    # an instance >= 30 has no cached coalition table: enumerate it into a temporary folder, never
    # into the stored E3 cache
    E3.table_path = lambda d, m, i: os.path.join(tmp, E3.stem(d, m, i) + ".npy")
    for spec in SMOKE:

        budget = C.rule_count("hybrid", 16 if spec[1] == "breast_cancer" else 12, spec[3])
        res = recompute(spec, budget)
        assert str(res["status"]).startswith("ok"), res["status"]
        assert int(res["n_distinct"]) > 0
    import shutil

    shutil.rmtree(tmp, ignore_errors=True)
    print(f"smoke ok on {env['host']} ({len(SMOKE)} calls, instance 30)")
    return 0


# Diagnosis of differences: are the coalitions the same,
# and how far apart are the estimates?  Also re-solves each regression with a second LAPACK driver
# (gelsd, SVD-based) on the same machine, as a measure of how sensitive the solve itself is.
DIAG = [SAMPLE[1], SAMPLE[8], CALIBRATION[0], SAMPLE[3], SAMPLE[2]]


class Recorder:
    """Passes coalitions through to a game and remembers every row it was asked for."""

    def __init__(self, game) -> None:
        self.game, self.n, self.n_players, self.rows = game, game.n, game.n, []

    def __call__(self, c):
        import numpy as np

        c = np.atleast_2d(np.asarray(c, dtype=bool))
        self.rows.append(np.packbits(c, axis=1))
        return self.game(c)


def diagnose(label: str) -> int:
    import hashlib

    import numpy as np
    import scipy.linalg as sl

    import common as C

    check_environment()
    stored = stored_rows(DIAG)
    out = []
    for spec in DIAG:
        bench, ds, model, inst, method, tag, seed = spec
        ctx = context(bench, ds, model, inst)
        n, budget = ctx["n"], int(stored[spec]["budget"])
        est = {}
        for driver in ("gelsy", "gelsd"):
            orig = sl.lstsq

            def patched(a, b, *args, _d=driver, _o=orig, **kw):
                kw["lapack_driver"] = _d
                return _o(a, b, *args, **kw)

            sl.lstsq = patched
            try:
                rec = Recorder(ctx["game"])
                e = np.asarray(C.build_baseline(method, n, budget, seed)(C.CountedGame(rec)), dtype=np.float64)
            finally:
                sl.lstsq = orig
            est[driver] = e
            if driver == "gelsy":
                rows = np.unique(np.vstack(rec.rows), axis=0)
                coal_hash = hashlib.sha1(rows.tobytes()).hexdigest()[:16]
        ex = ctx["exact"]
        norm = float(np.sum(ex ** 2))
        out.append(dict(call=f"{bench}:{ds}:{model}:i{inst}:{method}:{tag}:seed{seed}", n=n, budget=budget,
                        coalitions_sha1=coal_hash, n_distinct=int(len(rows)),
                        nmse_gelsy=float(np.sum((est["gelsy"] - ex) ** 2) / norm),
                        nmse_gelsd=float(np.sum((est["gelsd"] - ex) ** 2) / norm),
                        nmse_stored=float(stored[spec]["nmse"]),
                        gelsy_vs_gelsd_rel=float(np.linalg.norm(est["gelsy"] - est["gelsd"]) / np.sqrt(norm)),
                        estimate_gelsy=est["gelsy"].tolist()))
        print(json.dumps({k: v for k, v in out[-1].items() if k != "estimate_gelsy"}), flush=True)
    write_atomic(os.path.join(OUT, f"diag_{label}.json"), json.dumps(dict(node=node_name(), rows=out), indent=1))
    return 0


def compare_diag(a_path: str, b_path: str) -> int:
    import numpy as np

    a, b = json.load(open(a_path)), json.load(open(b_path))
    for ra, rb in zip(a["rows"], b["rows"]):
        ea, eb = np.array(ra["estimate_gelsy"]), np.array(rb["estimate_gelsy"])
        print(f"{ra['call']}: same coalitions {ra['coalitions_sha1'] == rb['coalitions_sha1']}; "
              f"||est_a - est_b|| / ||est_a|| = {np.linalg.norm(ea - eb) / np.linalg.norm(ea):.2e}; "
              f"nmse a {ra['nmse_gelsy']:.6e} b {rb['nmse_gelsy']:.6e}; "
              f"gelsy-vs-gelsd (rel. to ||phi||) a {ra['gelsy_vs_gelsd_rel']:.1e} b {rb['gelsy_vs_gelsd_rel']:.1e}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--diagnose", metavar="LABEL")
    g.add_argument("--compare-diag", nargs=2, metavar=("A", "B"))
    g.add_argument("--reproduce", action="store_true")
    g.add_argument("--calibrate", type=int, metavar="K")
    g.add_argument("--time-call", action="store_true")
    g.add_argument("--smoke", action="store_true")
    p.add_argument("--out", help="with --time-call: also write the timing JSON to this file")
    p.add_argument("--out-dir", default=OUT, help="folder of v0_rows.csv, v0_summary.json, calibration.json")
    a = p.parse_args(argv)
    globals()["OUT"] = a.out_dir
    if a.diagnose:
        return diagnose(a.diagnose)
    if a.compare_diag:
        return compare_diag(*a.compare_diag)
    if a.reproduce:
        return reproduce()
    if a.calibrate:
        return calibrate(a.calibrate)
    if a.smoke:
        return smoke()
    rec = time_call()
    if a.out:
        write_atomic(a.out, json.dumps(rec, indent=1))
    print(json.dumps(rec))
    return 0


if __name__ == "__main__":
    sys.exit(main())
