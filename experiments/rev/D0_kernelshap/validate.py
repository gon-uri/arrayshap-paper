"""Validation of KernelSHAP-stable on synthetic games at every benchmark (n, budget).

    .venv/bin/python experiments/rev/D0_kernelshap/validate.py

For each distinct (n, budget) of instance 0's tasks (E2 and E3) and seeds 0 and 1000 (no benchmark
game is used): shapiq's sample for (n, budget, seed) on two synthetic games (``rich_game``: full
interaction order; ``order_k_game(n, 2)``: order 2, where paired KernelSHAP is exact), and
  * hash of the sample = hash of the coalitions a plain KernelSHAP call hands to the game;
  * gelsy against gelsd (second LAPACK driver) and the condition number of the reduced problem;
  * the penalised (1e8) gelsy solve (the level of the penalty) and shapiq's own solve (recorded);
  * ``kadd2_same`` and, where it is 1 and the harness's kADD-SHAP-2 takes its gelsy path, the
    distance to it; the shared kernel solver at order 1 for budgets <= 6000;
  * exactness on the order-2 game when the sample is complement-paired and of full rank.
Writes validation/validation.csv and validation/validation.json (gates and maxima).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import d0_lib as L  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import ks_stable as K  # noqa: E402

OUT = os.path.join(HERE, "validation")
# pen: the effect of the 1e8 penalty grows with the conditioning of the reduced problem (2.0e-7 at
# n = 101, budget 204, condition number 500; <= 3e-8 elsewhere), hence 1e-6.  exact_order2: only where the reduced problem has full rank (a
# rank-deficient sample, budgets near 2n + 2, is a minimum-norm fit and not exact).
GATES = dict(alt=1e-10, pen=1e-6, kadd2=1e-7, kernel1=1e-10, exact_order2=1e-20)


def order2_exact(g, n):
    phi = np.zeros(n)
    for T, coef in g.terms:
        for i in T:
            phi[i] += coef / len(T)
    return phi


def main() -> int:
    import common as C
    from shared import kadd_kernel, testgames

    T = L.tasks()
    grid = T[T.instance == 0][["n", "budget"]].drop_duplicates().sort_values(["n", "budget"]).values.tolist()
    rows = []
    t0 = time.time()
    for n, budget in grid:
        n, budget = int(n), int(budget)
        games = {"rich": testgames.rich_game(n, 1), "order2": testgames.order_k_game(n, 2, seed=1)}
        for seed in (0, 1000):
            for gname, g in games.items():
                info, pinfo = {}, {}
                phi = K.stable_estimate(g, n, budget, seed, info)
                plain = K.plain_estimate(g, n, budget, seed, pinfo)
                res, coal, lw = info["result"], info["coalitions"], info["log_weights"]
                same = K.kadd2_same(n, budget, seed, coal, lw)
                r = dict(n=n, budget=budget, seed=seed, game=gname, m=len(coal), hash_equal=int(info["sample_sha1"] == pinfo["sample_sha1"]),
                         rank=res.rank, unknowns=res.n_unknowns, cond=res.cond, separated=int(res.separated),
                         alt=res.alt_rel, pen=res.pen_rel, shapiq=K._rel(phi, plain), kadd2_same=same,
                         paired=int(K.complement_paired(coal, lw)), kadd2=np.nan, kernel1=np.nan, exact_order2=np.nan)
                if same and len(coal) * C.n_model_terms(n, 2) * 8 <= C.LEAN_BYTES:
                    r["kadd2"] = K._rel(phi, C.build_baseline("kADDSHAP-2", n, budget, seed)(g))
                if len(coal) <= 6000:
                    r["kernel1"] = K._rel(phi, kadd_kernel.solve_kadd(coal, np.exp(lw), g(coal), order=1).phi)
                if gname == "order2" and r["paired"] and res.rank == res.n_unknowns:
                    ex = order2_exact(g, n)
                    r["exact_order2"] = float(np.sum((phi - ex) ** 2) / np.sum(ex ** 2))
                    r["exact_order2_shapiq"] = float(np.sum((plain - ex) ** 2) / np.sum(ex ** 2))
                rows.append(r)
        print(f"[validate] n={n} budget={budget} done ({time.time() - t0:.0f} s)", flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, "validation.csv"), index=False)
    mx = {k: float(np.nanmax(df[k])) if df[k].notna().any() else None for k in GATES}
    passed = (bool(df.hash_equal.all()) and bool(df.separated.all())
              and all(mx[k] is None or mx[k] <= v for k, v in GATES.items()))
    info = dict(passed=passed, gates=GATES, maxima=mx, cases=len(df), grid_points=len(grid),
                max_cond=float(df.cond.max()), rank_deficient=int((df["rank"] < df.unknowns).sum()),
                shapiq_rel=dict(max=float(df.shapiq.max()), median=float(df.shapiq.median())),
                exact_order2_shapiq_max=float(np.nanmax(df.get("exact_order2_shapiq", pd.Series([np.nan])))),
                kadd2_checked=int(df.kadd2.notna().sum()), kernel1_checked=int(df.kernel1.notna().sum()),
                seconds=time.time() - t0, versions=dict(numpy=np.__version__, scipy=__import__("scipy").__version__))
    L.write_atomic(os.path.join(OUT, "validation.json"), json.dumps(info, indent=1) + "\n")
    print(json.dumps(info, indent=1))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
