"""PolySHAP-3 at n >= 79: does the minimum-norm kernel route reproduce shapiq's PolySHAP-3?


Run from the project root, one thread (a few minutes each):

    env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \\
        DYLD_LIBRARY_PATH=.venv/lib/python3.12/site-packages/sklearn/.dylibs \\
        .venv/bin/python experiments/rev/D_baselines_large/validate_polyshap.py --part agreement
    ... --part e2rows
    ... --part record

agreement  synthetic full-order game, shapiq's own PolySHAP samples: kernel route vs shipped
           PolySHAP-3 (common.build_baseline) on the Shapley values, relative 1e-6.
e2rows     stored E2 PolySHAP-3 rows, breast_cancer (n = 30), five models, instances 0-2, seeds
           instance + 0 and + 1000, all seven budgets (932, 1984, 2108, 2978, 4992 are rank
           deficient); games rebuilt with common.make_game, reference common.path_exact;
           |nmse/nmse_E2 - 1| <= 1e-6 (both < 1e-18 when nmse_E2 < 1e-20), same n_distinct,
           separated rank.
record     polyshap_validation/polyshap_validation.json (passed = both parts passed).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import polyshap_kernel as PK  # noqa: E402  (puts experiments/ and the frozen library on sys.path)

import numpy as np  # noqa: E402

OUT = os.path.join(HERE, "polyshap_validation")
TOL = 1e-6
RANK_DEFICIENT_N30 = (932, 1984, 2108, 2978, 4992)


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
    rec = dict(part=part, passed=bool(ok), n_rows=len(rows), written=time.strftime("%Y-%m-%d %H:%M:%S"),
               versions=versions(), **(extra or {}))
    write_atomic(os.path.join(OUT, f"{part}.json"), json.dumps(rec, indent=1, default=float))
    print(json.dumps(rec, default=float))


def versions() -> dict:
    import platform

    import numpy
    import scipy
    import shapiq

    return dict(python=platform.python_version(), numpy=numpy.__version__, scipy=scipy.__version__,
                shapiq=shapiq.__version__)


def part_agreement() -> None:
    import common as C
    from shared import testgames

    cases = [(12, b, s) for b in (26, 101, 250, 251, 500, 1200) for s in (0, 1)]
    cases += [(16, b, s) for b in (34, 300, 601, 1500) for s in (0, 1)]
    cases += [(30, b, 0) for b in (62, 497, 932, 1984, 2108, 2978, 4992)]
    rows, ok = [], True
    for n, b, seed in cases:
        g = testgames.rich_game(n, seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t0 = time.perf_counter()
            ref = C.build_baseline("PolySHAP-3", n, b, seed)(g)
            t_ref = time.perf_counter() - t0
            info = {}
            t0 = time.perf_counter()
            est = PK.polyshap_kernel_estimate(g, n, b, seed, info=info)
            t_new = time.perf_counter() - t0
        rel = float(np.linalg.norm(est - ref) / np.linalg.norm(ref))
        good = rel <= TOL and info["separated"]
        ok &= good
        rows.append(dict(n=n, budget=b, seed=seed, rel_diff=rel, m_kernel=info["m_kernel"], rank=info["rank"],
                         separated=info["separated"], solver=info["solver"], seconds_shipped=t_ref,
                         seconds_kernel=t_new, passed=bool(good)))
        print({k: rows[-1][k] for k in ("n", "budget", "seed", "rel_diff", "m_kernel", "rank", "separated")},
              flush=True)
    save("agreement", rows, ok, dict(max_rel_diff=max(r["rel_diff"] for r in rows)))


def part_e2rows(models=("xgb2", "xgb3", "xgb4", "xgb6", "rf"), instances=(0, 1, 2), seed_j=(0, 1)) -> None:
    import pandas as pd

    import common as C
    from shared import _paths

    path = os.path.join(_paths.EXPERIMENTS, "results", "e2", "all_rows.csv")
    df = pd.read_csv(path, usecols=["dataset", "n", "model", "instance", "method", "budget", "seed",
                                    "nmse", "status", "n_distinct"])
    df = df[(df.method == "PolySHAP-3") & (df.n == 30) & df.model.isin(models)
            & df.instance.isin(instances) & ((df.seed - df.instance) // 1000).isin(seed_j)]
    rows, ok = [], True
    for (ds, model, inst), grp in df.groupby(["dataset", "model", "instance"]):
        game, x, bg, b = C.make_game(ds, model, int(inst))
        exact = C.path_exact(b["ensembles"][model], x, bg)
        norm = float(np.sum(exact ** 2))
        for _, r in grp.iterrows():
            budget, seed = int(r.budget), int(r.seed)
            Cm, d, _ = PK.shapiq_polyshap_sample(30, budget, seed)
            v = game(Cm)
            res = PK.solve_polyshap(Cm[2:], d, v[2:] - v[0], np.asarray(v[1] - v[0]), 30)
            nmse = float(np.sum((res.phi - exact) ** 2) / norm)
            stored = float(r.nmse)
            if stored >= 1e-20:
                rel = abs(nmse / stored - 1.0)
                good = rel <= TOL
            else:
                rel = float("nan")
                good = nmse < 1e-18 and stored < 1e-18
            good = bool(good and len(Cm) == int(r.n_distinct) and res.separated)
            ok &= good
            rows.append(dict(dataset=ds, model=model, instance=int(inst), budget=budget, seed=seed,
                             rank_deficient=budget in RANK_DEFICIENT_N30, nmse_e2=stored, nmse_new=nmse,
                             rel_diff=rel, m_kernel=res.m_kernel, rank=res.rank, gap=res.gap,
                             min_pivot_rel=res.min_pivot_rel, separated=res.separated, n_distinct=len(Cm),
                             n_distinct_e2=int(r.n_distinct), passed=good))
            print({k: rows[-1][k] for k in ("model", "instance", "budget", "seed", "rel_diff", "rank",
                                            "separated", "passed")}, flush=True)
    rel = np.array([r["rel_diff"] for r in rows], dtype=float)
    deficient = np.array([r["rank_deficient"] for r in rows])
    save("e2rows", rows, ok, dict(max_rel_diff=float(np.nanmax(rel)),
                                  max_rel_diff_rank_deficient=float(np.nanmax(rel[deficient])),
                                  n_failed=int(sum(not r["passed"] for r in rows))))


def part_record() -> None:
    parts = {}
    for p in ("agreement", "e2rows"):
        f = os.path.join(OUT, f"{p}.json")
        parts[p] = json.load(open(f)) if os.path.exists(f) else None
    passed = all(v is not None and v["passed"] for v in parts.values())
    rec = dict(passed=passed, parts={k: (v["passed"] if v else "missing") for k, v in parts.items()},
               max_rel_diff={k: (v.get("max_rel_diff") if v else None) for k, v in parts.items()},
               written=time.strftime("%Y-%m-%d %H:%M:%S"))
    write_atomic(os.path.join(OUT, "polyshap_validation.json"), json.dumps(rec, indent=1, default=float))
    print(rec)


def validated() -> bool:
    try:
        with open(os.path.join(OUT, "polyshap_validation.json")) as f:
            return bool(json.load(f).get("passed", False))
    except (OSError, ValueError):
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, choices=["agreement", "e2rows", "record"])
    a = ap.parse_args()
    {"agreement": part_agreement, "e2rows": part_e2rows, "record": part_record}[a.part]()


if __name__ == "__main__":
    main()
