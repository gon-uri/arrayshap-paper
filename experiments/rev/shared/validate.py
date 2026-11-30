"""Validation gates of the shared kADD-SHAP kernel solver.

Run from the project root (one part at a time; each is a few minutes on one thread):

    env OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\
        DYLD_LIBRARY_PATH=.venv/lib/python3.12/site-packages/sklearn/.dylibs \\
        .venv/bin/python experiments/rev/shared/validate.py --part agreement

Parts
  agreement  kernel solver vs the harness's gelsy kADD-SHAP on shapiq's own samples (synthetic
             games): n = 12, 16, 30; determined, rank-deficient and odd (unpaired) budgets;
             unpaired sampling; orders 2, 4, 5 at n = 12; all E2 budgets at n = 30.
  e2rows     stored E2 rows (kADDSHAP-3, n = 30, breast_cancer): games rebuilt with
             common.make_game, reference = common.path_exact (the E2 reference), nmse recomputed
             with the kernel solver on the same shapiq sample; |nmse/nmse_E2 - 1| <= 1e-6.
  large      n = 79 (budgets 160 and 1001, the latter odd: full path) and n = 101 (budget 204)
             against the harness's gelsy forced in-process (LEAN_BYTES raised for that call).
  timing     cost of the kernel solver on shapiq's sample at the large rule budgets
             (--n 79 or 101, --budgets ...); peak RSS of the process.
  cluster    gates too heavy for the laptop (not run here): n = 79 at H(2,1) 3241 (odd budget,
             full path), H(2,2) 6322 and FFD-RD 20 480 against forced gelsy (2.1, 4.2 and
             13.5 GB matrices; run on a node with several BLAS threads).
  record     write validation/kadd_validation.json from the part files present.
  smoke      every rev-pool baseline once through common.run_call on real tree games outside the
             test instances (instance 30; n = 12 budget 26, n = 79 budget 160); prints status,
             distinct coalitions, seconds and solver info only (no errors are shown).

Outputs: validation/<part>.csv (one row per comparison) and validation/kadd_validation.json.
Every comparison records the solver path, rank and gap.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np  # noqa: E402

from shared import _paths, kadd_kernel, reference, testgames  # noqa: E402,F401

OUT = os.path.join(HERE, "validation")
TOL = 1e-6


def write_atomic(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save(part: str, rows: list[dict], ok: bool, extra: dict | None = None) -> None:
    import pandas as pd

    write_atomic(os.path.join(OUT, f"{part}.csv"), pd.DataFrame(rows).to_csv(index=False))
    meta = dict(part=part, passed=bool(ok), n_rows=len(rows), finished=time.strftime("%Y-%m-%d %H:%M:%S"),
                versions=versions(), **(extra or {}))
    write_atomic(os.path.join(OUT, f"{part}.json"), json.dumps(meta, indent=1, default=float))
    print(json.dumps(meta, default=float), flush=True)


def versions() -> dict:
    import platform

    import scipy
    import shapiq

    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                shapiq=shapiq.__version__, machine=platform.machine(), system=platform.system())


def part_agreement() -> None:
    cases = []
    for n, budgets in [(12, [26, 101, 250, 251, 500, 501, 1200, 2000]),
                       (16, [34, 300, 600, 601, 1500, 3000]),
                       (30, [62, 497, 932, 1984, 2108, 2978, 4992])]:
        cases += [(n, b, 3, True) for b in budgets]
    cases += [(12, b, 3, False) for b in (200, 201, 600)] + [(16, 900, 3, False)]
    cases += [(12, b, o, True) for o in (2, 4, 5) for b in (400, 401)]
    rows, ok = [], True
    for n, b, o, pairing in cases:
        seeds = (0, 1000) if n == 30 and b >= 1984 else (0, 1, 2)
        for seed in seeds:
            r = reference.compare(testgames.rich_game(n, seed), n, b, seed, o, pairing)
            r["pass"] = bool(r["rel_diff"] <= TOL and r["harness_solver"] == "lstsq" and r["separated"])
            ok &= r["pass"]
            rows.append(r)
            print({k: r[k] for k in ("n", "budget", "seed", "order", "pairing", "path", "m_kernel",
                                     "rank", "gap", "rel_diff")}, flush=True)
    save("agreement", rows, ok, dict(max_rel_diff=max(r["rel_diff"] for r in rows)))


def part_e2rows(models=("xgb2", "xgb3", "xgb4", "xgb6", "rf"), instances=(0, 1, 2), seed_j=(0, 1)) -> None:
    import pandas as pd

    import common as C

    path = os.path.join(_paths.EXPERIMENTS, "results", "e2", "all_rows.csv")
    df = pd.read_csv(path, usecols=["dataset", "n", "model", "instance", "method", "budget", "seed",
                                    "nmse", "status", "n_distinct"])
    df = df[(df.method == "kADDSHAP-3") & (df.n == 30) & df.model.isin(models)
            & df.instance.isin(instances) & ((df.seed - df.instance) // 1000).isin(seed_j)]
    rows, ok = [], True
    for (ds, model, inst), grp in df.groupby(["dataset", "model", "instance"]):
        game, x, bg, b = C.make_game(ds, model, int(inst))
        exact = C.path_exact(b["ensembles"][model], x, bg)
        norm = float(np.sum(exact ** 2))
        for _, r in grp.iterrows():
            budget, seed = int(r.budget), int(r.seed)
            coal, w, _ = __import__("shared.pool", fromlist=["x"]).shapiq_kadd_sample(30, budget, seed)
            vals = game(coal)
            res = kadd_kernel.solve_kadd(coal, w, vals)
            nmse = float(np.sum((res.phi - exact) ** 2) / norm)
            stored = float(r.nmse)
            if stored >= 1e-20:
                rel = abs(nmse / stored - 1.0)
                good = rel <= TOL
            else:
                rel = float("nan")
                good = nmse < 1e-18 and stored < 1e-18
            good &= len(coal) == int(r.n_distinct) and res.separated
            ok &= good
            rows.append(dict(dataset=ds, model=model, instance=int(inst), budget=budget, seed=seed,
                             nmse_e2=stored, nmse_new=nmse, rel_diff=rel, path=res.path,
                             m_kernel=res.m_kernel, rank=res.rank, gap=res.gap,
                             min_pivot_rel=res.min_pivot_rel, separated=res.separated, n_distinct=len(coal), passed=bool(good)))
            print(rows[-1], flush=True)
    save("e2rows", rows, ok, dict(max_rel_diff=float(np.nanmax([r["rel_diff"] for r in rows]))))


def part_large() -> None:
    rows, ok = [], True
    for n, b, seed in [(79, 160, 30), (79, 1001, 31), (101, 204, 30)]:
        t0 = time.perf_counter()
        r = reference.compare(testgames.rich_game(n, seed), n, b, seed, 3, True, force_gelsy=True)
        r["wall"] = time.perf_counter() - t0
        r["pass"] = bool(r["rel_diff"] <= TOL and r["separated"])
        ok &= r["pass"]
        rows.append(r)
        print(r, flush=True)
    save("large", rows, ok)


def part_timing(n: int, budgets: list[int]) -> None:
    from shared import pool

    rows = []
    for b in budgets:
        t0 = time.perf_counter()
        coal, w, ap = pool.shapiq_kadd_sample(n, b, 30)
        del ap
        ts = time.perf_counter() - t0
        g = testgames.rich_game(n, 30)
        res = kadd_kernel.solve_kadd(coal, w, g(coal))
        rows.append(dict(n=n, budget=b, sample_seconds=ts, path=res.path, m_kernel=res.m_kernel,
                         rank=res.rank, gap=res.gap, min_pivot_rel=res.min_pivot_rel,
                         separated=res.separated, peak_rss_mb=res.peak_rss_mb,
                         est_peak_mb=kadd_kernel.estimate_peak_bytes(res.m_kernel, n, 1, res.m_kernel - res.rank) / 2 ** 20,
                         threads=os.environ.get("OPENBLAS_NUM_THREADS", "?"),
                         **{f"s_{k}": v for k, v in res.seconds.items()}))
        print(rows[-1], flush=True)
    save(f"timing_n{n}", rows, True)


def part_record() -> None:
    parts = {}
    for p in ("agreement", "e2rows", "large"):
        f = os.path.join(OUT, f"{p}.json")
        parts[p] = json.load(open(f)) if os.path.exists(f) else None
    passed = all(v is not None and v["passed"] for v in parts.values())
    rec = dict(passed=passed, parts={k: (v["passed"] if v else "missing") for k, v in parts.items()},
               pending=["cluster: n=79 budgets 3241 and 6322 against forced gelsy (python validate.py --part cluster)"],
               written=time.strftime("%Y-%m-%d %H:%M:%S"))
    write_atomic(os.path.join(OUT, "kadd_validation.json"), json.dumps(rec, indent=1))
    print(rec)


def part_cluster() -> None:
    rows, ok = [], True
    for n, b, seed in [(79, 3241, 30), (79, 6322, 30), (79, 20480, 30)]:
        r = reference.compare(testgames.rich_game(n, seed), n, b, seed, 3, True, force_gelsy=True)
        r["pass"] = bool(r["rel_diff"] <= TOL and r["separated"])
        ok &= r["pass"]
        rows.append(r)
        print(r, flush=True)
    save("cluster", rows, ok)


def part_smoke() -> None:
    import common as C
    from shared import pool

    t0 = time.perf_counter()
    rows, ok = [], True
    for ds, model, n, budget in [("bike_sharing", "xgb3", 12, 26), ("nhanesi", "xgb2", 79, 160)]:
        game, x, bg, b = C.make_game(ds, model, 30)
        exact = C.path_exact(b["ensembles"][model], x, bg)
        v = game(np.vstack([np.zeros(n, bool), np.ones(n, bool)]))
        for name, fam in pool.rev_baselines(n, require_validated=False):
            if pool.rev_skip_reason(name, n, budget):
                continue
            info = {}
            res = C.run_call(pool.rev_fn(name, n, budget, 30, info), game, exact, v[0], v[1], timeout=600)
            good = res["status"].startswith("ok") and res["n_distinct"] <= budget
            ok &= good
            rows.append(dict(dataset=ds, n=n, method=name, family=fam, status=res["status"],
                             n_distinct=res["n_distinct"], seconds=res["seconds"],
                             solver=info.get("solver", ""), surrogate=info.get("surrogate", "")))
            print({k: rows[-1][k] for k in ("n", "method", "status", "n_distinct", "seconds", "solver", "surrogate")},
                  flush=True)
    save("smoke", rows, ok, dict(wall_seconds=time.perf_counter() - t0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True,
                    choices=["agreement", "e2rows", "large", "timing", "cluster", "record", "smoke"])
    ap.add_argument("--n", type=int, default=79)
    ap.add_argument("--budgets", type=int, nargs="*", default=None)
    a = ap.parse_args()
    if a.part == "timing":
        default = {79: [20480, 39088], 101: [26112, 43070]}
        part_timing(a.n, a.budgets or default[a.n])
    else:
        globals()[f"part_{a.part}"]()


if __name__ == "__main__":
    main()
