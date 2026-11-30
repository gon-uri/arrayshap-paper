"""Error-against-evaluations curves for the three settings of Figure fig:headline.

every estimator is scored after the shift (convention P:
the rules, FFD-RD and every baseline shifted by -gap/n). The curves are read from data/curves_shift.csv, a copy
of the curves of item R_shift, provided as data. They follow the conventions of the original curves: for the E2
settings the statistics of experiments/results/e2/d2/curves.csv (median and 25/75 % over 30 explanations of
the seed-averaged nmse), for the E3 setting the same statistics from experiments/results/e3/all_rows.csv
(valid rows, seed mean per explanation, nmse clipped at 1e-16); with the raw values they reproduce the original
curves exactly.
"""
import os

import numpy as np
import pandas as pd

from style import FLOOR, HERE

SRC = os.path.join(HERE, "data", "curves_shift.csv")
SETTINGS = [  # the three settings of Figure 6
    dict(src="e3", dataset="adult_census", model="mlp", n=14, title="Neural network, Adult census"),
    dict(src="e2", dataset="breast_cancer", model="rf", n=30, title="Random forest, Breast cancer"),
    dict(src="e2", dataset="communities_and_crime", model="xgb6", n=101,
         title="Boosted trees (depth 6), Communities"),
]
FAMILY = {"OddSHAP": "Odd", "OddSHAP-eta": "Odd", "OddSHAP-eta5": "Odd",
          "kADDSHAP-2": "k2", "kADDSHAP-2-unpaired": "k2",
          "Permutation": "perm", "PermutationAntithetic": "perm"}


def curves(setting):
    """The shifted curves of one setting: columns method, kind, budget_tag, budget, median_nmse, q25_nmse,
    q75_nmse (nmse clipped at FLOOR). Returns (curves, 0.0, 0) as the original did (no cross-check left)."""
    c = pd.read_csv(SRC)
    assert set(c.variant) == {"P"}, set(c.variant)
    c = c[(c.dataset == setting["dataset"]) & (c.model == setting["model"])].drop(columns=["setting", "variant"])
    assert len(c), setting
    for k in ("median_nmse", "q25_nmse", "q75_nmse"):
        c[k] = c[k].clip(lower=FLOOR)
    return c.reset_index(drop=True), 0.0, 0


def strongest(cur, hybrid_budget, k=4):
    """Four strongest baselines: lowest median nmse at the hybrid's budget, one per family
    (OddSHAP variants, kADD-SHAP-2 variants and permutation variants each count once)."""
    b = cur[(cur.kind == "baseline")]
    at = b[np.isclose(b.budget, hybrid_budget, rtol=0.02)].sort_values("median_nmse")
    chosen, fams = [], set()
    for m in at.method:
        f = FAMILY.get(m, m)
        if f in fams or m == "KernelSHAP":
            continue
        chosen.append(m); fams.add(f)
        if len(chosen) == k:
            break
    return chosen
