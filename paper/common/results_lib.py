"""Readers of the finished result files, shared by tables.py and online/tables/oa3_tables_b.py (read-only)."""
import os
from collections import Counter

import numpy as np
import pandas as pd

from style import D2, E2, E3

FAM = {"OddSHAP": "OddSHAP", "OddSHAP-eta": "OddSHAP", "OddSHAP-eta5": "OddSHAP (tuned)",
       "kADDSHAP-2": "kADD-SHAP-2", "kADDSHAP-2-unpaired": "kADD-SHAP-2", "kADDSHAP-3": "kADD-SHAP-3",
       "PolySHAP-3": "PolySHAP-3", "RegressionMSR": "RegressionMSR", "LeverageSHAP": "Leverage SHAP",
       "KernelSHAP": "KernelSHAP", "Permutation": "permutation", "PermutationAntithetic": "antithetic permutation",
       "SVARM": "SVARM", "hermite(1,1)": "H(1,1)", "hermite(2,1)": "H(2,1)", "hermite(2,2)": "H(2,2)",
       "hermite(3,2)": "H(3,2)", "simpson_oa": "Simpson", "hybrid": "hybrid", "ffd_rd": "FFD-RD",
       "exhaustive": "all $2^n$"}
RULES = ["hermite(1,1)", "hermite(2,1)", "hermite(2,2)", "hermite(3,2)", "simpson_oa", "hybrid"]


def paired(study):
    return pd.read_csv(os.path.join(E2 if study == "e2" else E3, "paired.csv"))


def best_rows(study, rule):
    p = paired(study)
    return p[(p.rule == rule) & (p.is_best)].copy()


def hybrid_vs_ffd(study):
    p = paired(study)
    return p[(p.rule == "hybrid") & (p.baseline == "ffd_rd (own budget)")].copy()


def fam_of_winner(w):
    """'OddSHAP/OddSHAP-eta' -> 'OddSHAP'; names joined by '/' are equal-budget co-winners."""
    names = [x.strip("…") for x in w.split("/")]
    fams = sorted({FAM.get(x, x) for x in names})
    return "/".join(fams)


def e2_winners(mode="measured"):
    """Winner per (cell, target) from d2/calls_to_target.csv, as simplified labels."""
    d = pd.read_csv(os.path.join(D2, "calls_to_target.csv"))
    d = d[d["mode"] == mode].copy()

    def lab(r):
        if r.winner_class == "tie rule=baseline":
            rule = r.winner.split(":")[1].split("=")[0].strip()
            return f"tie: {FAM[rule]} = baseline"
        if r.winner_class == "exhaustive":
            return FAM["exhaustive"]
        return fam_of_winner(r.winner)

    d["label"] = d.apply(lab, axis=1)
    d["cls"] = d.winner_class.map({"tie rule=baseline": "tie", "other rule": "rule", "hybrid": "rule",
                                   "baseline": "baseline", "exhaustive": "exhaustive"})
    return d


def e3_winners():
    """Winner per (cell, target) from e3/calls_to_target.csv: smallest reported number of calls
    (for a bracket '(a, b]' or '<= b' the measured upper end b, as in the E3 summary); a rule and a
    baseline reaching the target at the same number of calls tie.  FFD-RD counts as a baseline here
    (it is the published competitor, not one of our rules)."""
    d = pd.read_csv(os.path.join(E3, "calls_to_target.csv"))
    d = d[np.isfinite(d.calls)]
    rows = []
    for (ds, n, model, t), g in d.groupby(["dataset", "n", "model", "target"]):
        mn = g.calls.min()
        w = g[np.isclose(g.calls, mn)]
        ours = w[w.kind == "rule"]; base = w[w.kind != "rule"]
        if len(ours) and len(base):
            cls, lab = "tie", f"tie: {FAM[ours.method.iloc[0]]} = baseline"
        elif len(ours):
            cls, lab = "rule", "/".join(FAM[m] for m in ours.method)
        else:
            cls, lab = "baseline", "/".join(sorted({FAM[m] for m in base.method}))
        rows.append(dict(dataset=ds, n=n, model=model, target=t, cls=cls, label=lab, calls=mn,
                         hybrid_reached=bool((g.method == "hybrid").any())))
    out = pd.DataFrame(rows)
    allcells = pd.read_csv(os.path.join(E3, "calls_to_target.csv"))[["dataset", "n", "model", "target"]].drop_duplicates()
    out = allcells.merge(out, how="left", on=["dataset", "n", "model", "target"])
    out["cls"] = out.cls.fillna("none"); out["label"] = out.label.fillna("none reached")
    return out


def counts(labels):
    c = Counter(labels)
    return sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))
