"""Evaluations needed for a target accuracy, with ONE convention for both studies (read-only inputs).

Convention (used for Table 3 and every calls-to-target number of the article):
  * Measured budgets only.  A method reaches a target at the smallest budget at which it was run and
    its median normalised squared error over the 30 instances (seeds averaged within an instance,
    clipped at 1e-16) is at or below the target.  No interpolation between budgets and no
    extrapolation beyond them.
  * A rule has one budget (its design); it reaches the target or not.
  * Our rules: H(1,1), H(2,1), H(2,2), H(3,2), Simpson (shared array), hybrid.  FFD-RD (the published
    rule of Zhou et al.) is reported under its own name and is neither "our rule" nor a "baseline".
    Baselines: the sampling and regression estimators.
  * Winner: the method(s) with the fewest evaluations; a rule and a baseline at the same number of
    evaluations tie ("X = baseline").  If no method reached the target within its measured budgets,
    the cell is "none reached" (all measured budgets were at most a quarter of 2^n, so evaluating all
    2^n coalitions is then the only measured route to the target).

  * Every method is charged its DISTINCT coalitions: per instance the number of distinct coalitions
    evaluated (mean over seeds), median over the 30 instances.  E3 reads this from cells.csv
    (`median_distinct`); E2 computes it from all_rows.csv (`n_distinct`), because the `budget` column
    of e2/d2/curves.csv is the requested (nominal) budget, which permutation samplers do not use up.

Inputs:  E2: experiments/results/e2/d2/curves.csv (median errors) and e2/all_rows.csv (`n_distinct`).
         E3: experiments/results/e3/cells.csv (column `median_distinct`).
"""
import os

import numpy as np
import pandas as pd

from style import D2, E2, E3

FLOOR = 1e-16
OURS = ["hermite(1,1)", "hermite(2,1)", "hermite(2,2)", "hermite(3,2)", "simpson_oa", "hybrid"]
TARGETS = [1e-2, 1e-3, 1e-4, 1e-6]


def _e2_distinct():
    """E2: median over instances of the per-instance mean (over seeds) of the distinct coalitions."""
    a = pd.read_csv(os.path.join(E2, "all_rows.csv"),
                    usecols=["dataset", "model", "instance", "method", "budget_tag", "n_distinct", "nmse"])
    a = a[np.isfinite(a.nmse)]
    per = a.groupby(["dataset", "model", "method", "budget_tag", "instance"]).n_distinct.mean()
    return per.groupby(["dataset", "model", "method", "budget_tag"]).median().rename("budget").reset_index()


def _curves():
    c2 = pd.read_csv(os.path.join(D2, "curves.csv"))
    c2 = c2[["dataset", "n", "model", "order_bound", "method", "kind", "budget_tag", "budget", "median_nmse"]].copy()
    c2 = c2.rename(columns={"budget": "nominal_budget"}).merge(_e2_distinct(), on=["dataset", "model", "method",
                                                                                  "budget_tag"], how="left")
    assert c2.budget.notna().all()
    c2["study"] = "e2"
    c3 = pd.read_csv(os.path.join(E3, "cells.csv"))
    c3 = c3.rename(columns={"realised_order": "order_bound", "median_distinct": "budget"})
    c3 = c3[["dataset", "n", "model", "order_bound", "method", "kind", "budget_tag", "budget", "median_nmse"]].copy()
    c3["study"] = "e3"
    c = pd.concat([c2, c3], ignore_index=True)
    c = c[np.isfinite(c.median_nmse) & np.isfinite(c.budget)]
    # a rule appears only at its own budget
    c = c[(c.kind == "baseline") | (c.budget_tag == c.method)]
    c["median_nmse"] = c.median_nmse.clip(lower=FLOOR)
    return c


def group_of(m):
    if m in OURS:
        return "rule"
    if m == "ffd_rd":
        return "ffd"
    return "baseline"


def winners():
    """One row per (study, setting, target)."""
    c = _curves()
    rows = []
    for (study, ds, model), cur in c.groupby(["study", "dataset", "model"]):
        n = int(cur.n.iloc[0]); order = int(cur.order_bound.iloc[0])
        maxb = float(cur[cur.kind == "baseline"].budget.max())
        for t in TARGETS:
            cand = {}
            for m, g in cur.groupby("method"):
                ok = g[g.median_nmse <= t * (1 + 1e-12)]
                if len(ok):
                    cand[m] = float(ok.budget.min())
            row = dict(study=study, dataset=ds, n=n, model=model, order=order, target=t,
                       max_baseline_budget=maxb)
            rb = {m: v for m, v in cand.items() if group_of(m) == "rule"}
            bb = {m: v for m, v in cand.items() if group_of(m) == "baseline"}
            row["best_rule"] = min(rb, key=rb.get) if rb else None
            row["best_rule_calls"] = min(rb.values()) if rb else np.inf
            row["best_base"] = min(bb, key=bb.get) if bb else None
            row["best_base_calls"] = min(bb.values()) if bb else np.inf
            row["ffd_calls"] = cand.get("ffd_rd", np.inf)
            row["hybrid_calls"] = cand.get("hybrid", np.inf)
            if not cand:
                row.update(cls="none", label="none reached", calls=np.nan)
            else:
                best = min(cand.values())
                win = [m for m, v in cand.items() if v <= best * (1 + 1e-9)]
                gs = {group_of(m) for m in win}
                r = sorted(m for m in win if group_of(m) == "rule")
                if "rule" in gs and "baseline" in gs:
                    row.update(cls="tie", label=("tie", r[0]))
                elif "rule" in gs:
                    row.update(cls="rule", label=("rule", "/".join(r)))
                elif "ffd" in gs and "baseline" not in gs:
                    row.update(cls="ffd", label=("ffd", "ffd_rd"))
                else:
                    row.update(cls="baseline", label=("baseline", "/".join(sorted(m for m in win if group_of(m) == "baseline"))))
                row["calls"] = best
            rows.append(row)
    w = pd.DataFrame(rows)
    w["n_group"] = np.where(w.n <= 15, "n<=15", np.where(w.n == 30, "n=30", "n>=79"))
    w["order_group"] = np.where(w.order <= 4, "order<=4", "order>4")
    # a baseline at least as cheap as every rule / strictly cheaper than every rule
    w["base_le_rules"] = np.isfinite(w.best_base_calls) & (w.best_base_calls <= w.best_rule_calls)
    w["base_lt_rules"] = np.isfinite(w.best_base_calls) & (w.best_base_calls < w.best_rule_calls * (1 - 1e-9))
    # right-censored rule wins: a rule won outright, but the baselines were not run beyond twice its budget
    w["censored"] = (w.cls == "rule") & (w.max_baseline_budget < 2 * w.calls)
    return w
