"""Tables of item D0, re-runnable from results/all_rows.csv, results/analysis/
and the stored E2/E3 rows (read-only).

    .venv/bin/python experiments/rev/D0_kernelshap/report_tables.py

Writes results/report/:
  per_setting.csv        per setting: cell medians of log10(nmse stored KS / nmse KS-stable) over the
                         setting's budgets (median, min, max; floor 1e-16 and 1e-12), at the hybrid's
                         budget, verdict counts, budgets beyond a factor 2; the same for fresh plain (B)
                         and the platform effect (C)
  hybrid_vs_ks.csv       the hybrid at its budget against stored KS and against KS-stable (interval rule),
                         with the rank of KS-stable among the baselines there
  fig4_curves.csv        median nmse per plotted budget of stored KS and KS-stable in the three
                         settings of Figure 4 (fig_headline.py), seed means, floor 1e-16
  order2.csv             in-class games of order two (depth-2 trees, poly2): exact rows per budget
  targets.csv            evaluations to the targets 1e-2, 1e-3, 1e-4, 1e-6 (smallest run budget whose
                         median meets the target, no interpolation): KS stored, KS-stable, the cheapest
                         other baseline, the cheapest rule
Orientation everywhere: log10(nmse comparator / nmse KS-stable) or log10(nmse baseline / nmse rule);
positive = the second-named method is more accurate.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import d0_lib as L  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import e2_summarize as S  # noqa: E402

FLOOR = 1e-16
AN = os.path.join(L.RESULTS, "analysis")
OUT = os.path.join(L.RESULTS, "report")
RULES = ["hermite(1,1)", "hermite(2,1)", "hermite(2,2)", "hermite(3,2)", "simpson_oa", "hybrid", "ffd_rd"]
OFF_CLASS = {("E2", "xgb6"), ("E2", "rf"), ("E3", "mlp"), ("E3", "knn"), ("E3", "svm")}
SET = ["bench", "dataset", "n", "model"]
FIG4 = [("E3", "adult_census", "mlp"), ("E2", "breast_cancer", "rf"), ("E2", "communities_and_crime", "xgb6")]
L2 = np.log10(2.0)


def per_setting():
    A = pd.read_csv(os.path.join(AN, "cells_A_stored_vs_stable.csv"))
    B = pd.read_csv(os.path.join(AN, "cells_B_plain_vs_stable.csv"))
    C = pd.read_csv(os.path.join(AN, "cells_C_stored_vs_plain.csv"))
    rows = []
    for key, g in A.groupby(SET, sort=False):
        b = B.set_index(SET).loc[key]
        c = C.set_index(SET).loc[key]
        hy = g[g.budget_tag == "hybrid"]
        big = g[g.median_log10_ratio > L2]
        rows.append(dict(zip(SET, key), off_class=(key[0], key[3]) in OFF_CLASS, budgets=len(g),
                         A_median=g.median_log10_ratio.median(), A_min=g.median_log10_ratio.min(),
                         A_max=g.median_log10_ratio.max(), A_max_floor_1e12=g.median_log10_ratio_floor_1e12.max(),
                         A_at_hybrid=hy.median_log10_ratio.iloc[0] if len(hy) else np.nan,
                         A_better=int((g.verdict == "better").sum()), A_nd=int((g.verdict == "not distinguished").sum()),
                         A_worse=int((g.verdict == "worse").sum()),
                         budgets_beyond_factor2=";".join(f"{t}@{int(m)}" for t, m in zip(big.budget_tag, big.budget_median)),
                         B_median=b.median_log10_ratio.median(), B_min=b.median_log10_ratio.min(),
                         B_max=b.median_log10_ratio.max(), C_min=c.median_log10_ratio.min(),
                         C_max=c.median_log10_ratio.max()))
    return pd.DataFrame(rows)


def per_instance(df, method, tag=None):
    d = df[(df.method == method)].copy()
    d["budget_tag"] = d.budget_tag.astype(str).str.split("|")
    d = d.explode("budget_tag")
    if tag is not None:
        d = d[d.budget_tag == tag]
    return d.groupby(["bench", "dataset", "model", "budget_tag", "instance"]).nmse.mean()


def load_all():
    d0 = pd.read_csv(os.path.join(L.RESULTS, "all_rows.csv"), low_memory=False)
    d0 = d0[d0.status.astype(str).str.startswith("ok")]
    st = d0[d0.method == "KernelSHAP-stable"].copy()
    fr = []
    for b, p in (("E2", L.E2_ROWS), ("E3", L.E3_ROWS)):
        d = pd.read_csv(p, low_memory=False, usecols=["dataset", "n", "model", "instance", "method", "kind",
                                                      "budget_tag", "budget", "seed", "nmse", "status"])
        d = d[d.status.astype(str).str.startswith("ok") & np.isfinite(d.nmse)].copy()
        d["bench"] = b
        fr.append(d)
    return pd.concat(fr, ignore_index=True), st


def hybrid_vs_ks(stored, st):
    rng = np.random.default_rng(20261114)
    hyb = per_instance(stored, "hybrid", "hybrid")
    ks = per_instance(stored, "KernelSHAP", "hybrid")
    kss = per_instance(st, "KernelSHAP-stable", "hybrid")
    base = stored[stored.kind == "baseline"].copy()
    base["budget_tag"] = base.budget_tag.astype(str).str.split("|")
    base = base.explode("budget_tag")
    base = base[base.budget_tag == "hybrid"]
    pib = base.groupby(["bench", "dataset", "model", "method", "instance"]).nmse.mean()
    rows = []
    for key in sorted(set(k[:3] for k in hyb.index)):
        h = hyb.loc[key + ("hybrid",)]
        a = S.compare(h, ks.loc[key + ("hybrid",)], rng, FLOOR)
        s = S.compare(h, kss.loc[key + ("hybrid",)], rng, FLOOR)
        meds = pib.loc[key].groupby("method").median().drop("KernelSHAP")
        meds = meds.clip(lower=FLOOR)
        ks_med = max(float(kss.loc[key + ("hybrid",)].median()), FLOOR)
        rank = int((meds < ks_med).sum()) + 1
        rows.append(dict(bench=key[0], dataset=key[1], model=key[2], off_class=(key[0], key[2]) in OFF_CLASS,
                         hybrid_vs_ks_stored=a["median_log10_ratio"], lo_stored=a["ci_lo"], hi_stored=a["ci_hi"],
                         hybrid_vs_ks_stable=s["median_log10_ratio"], lo_stable=s["ci_lo"], hi_stable=s["ci_hi"],
                         ks_stable_rank_among_baselines=rank, n_baselines=len(meds) + 1,
                         best_other=meds.idxmin(), log10_ks_stable_over_best=np.log10(ks_med / meds.min())))
    return pd.DataFrame(rows)


def curves(stored, st):
    rows = []
    for bench, ds, model in FIG4:
        for name, src, meth in (("stored", stored, "KernelSHAP"), ("stable", st, "KernelSHAP-stable")):
            d = src[(src.bench == bench) & (src.dataset == ds) & (src.model == model) & (src.method == meth)].copy()
            d["budget_tag"] = d.budget_tag.astype(str).str.split("|")
            d = d.explode("budget_tag")
            pi = d.groupby(["budget_tag", "instance"]).agg(nmse=("nmse", "mean"), budget=("budget", "first"))
            pi["nmse"] = pi.nmse.clip(lower=FLOOR)
            g = pi.groupby("budget_tag").agg(budget=("budget", "median"), median_nmse=("nmse", "median"))
            g = g.reset_index().drop_duplicates(["budget", "median_nmse"])
            for _, r in g.iterrows():
                rows.append(dict(bench=bench, dataset=ds, model=model, version=name, budget=r.budget,
                                 budget_tag=r.budget_tag, median_nmse=r.median_nmse))
    c = pd.DataFrame(rows)
    w = c.pivot_table(index=["bench", "dataset", "model", "budget"], columns="version", values="median_nmse",
                      aggfunc="first").reset_index()
    w["log10_stored_over_stable"] = np.log10(w.stored / w.stable)
    return w


def order2(stored, st):
    s = st[st.model.isin(["xgb2", "poly2"])].copy()
    s["rank_def"] = s.solver.astype(str).str.extract(r"rank=(\d+)/(\d+)").astype(float).pipe(lambda x: x[0] < x[1])
    s["odd_budget"] = (s.budget % 2 == 1)
    k = stored[(stored.method == "KernelSHAP") & stored.model.isin(["xgb2", "poly2"])]
    k = k.set_index(["bench", "dataset", "model", "instance", "budget", "budget_tag", "seed"]).nmse.rename("nmse_stored")
    s = s.join(k, on=["bench", "dataset", "model", "instance", "budget", "budget_tag", "seed"])
    s["n_full"] = 2 ** s.n.clip(upper=60)
    rows = []
    for key, g in s.groupby(["bench", "n", "dataset", "model", "budget_tag", "budget"]):
        ex = g.nmse < FLOOR
        rows.append(dict(zip(["bench", "n", "dataset", "model", "budget_tag", "budget"], key), rows=len(g),
                         exact_stable=int(ex.sum()), exact_stored=int((g.nmse_stored < FLOOR).sum()),
                         rank_deficient=int(g.rank_def.sum()), odd_budget=bool(g.odd_budget.iloc[0]),
                         not_exact_full_rank_even=int((~ex & ~g.rank_def & ~g.odd_budget).sum()),
                         max_nmse_stable_full_rank_even=float(g[~g.rank_def & ~g.odd_budget].nmse.max())
                         if (~g.rank_def & ~g.odd_budget).any() else np.nan,
                         max_nmse_stable=float(g.nmse.max()), median_nmse_stored=float(g.nmse_stored.median())))
    return pd.DataFrame(rows)


def reach(cur, t):
    """smallest run budget whose median meets t (no interpolation)"""
    ok = cur[cur.median_nmse <= t]
    return float(ok.budget.min()) if len(ok) else np.inf


def targets(stored, st):
    s2 = st[["bench", "dataset", "n", "model", "instance", "method", "budget_tag", "budget", "seed", "nmse"]].copy()
    s2["kind"] = "baseline"
    allr = pd.concat([stored, s2], ignore_index=True)
    allr["budget_tag"] = allr.budget_tag.astype(str).str.split("|")
    allr = allr.explode("budget_tag")
    allr = allr[(allr.kind == "baseline") | (allr.budget_tag == allr.method)]
    pi = allr.groupby(["bench", "dataset", "model", "method", "kind", "budget_tag", "instance"]).agg(
        nmse=("nmse", "mean"), budget=("budget", "first"))
    pi["nmse"] = pi.nmse.clip(lower=FLOOR)
    cv = pi.groupby(["bench", "dataset", "model", "method", "kind", "budget_tag"]).agg(
        budget=("budget", "median"), median_nmse=("nmse", "median")).reset_index()
    rows = []
    for key, g in cv.groupby(["bench", "dataset", "model"]):
        for t in (1e-2, 1e-3, 1e-4, 1e-6):
            r = {m: reach(gm, t) for m, gm in g.groupby("method")}
            others = {m: v for m, v in r.items() if m not in RULES and m not in ("KernelSHAP", "KernelSHAP-stable")}
            rules = {m: v for m, v in r.items() if m in RULES}
            bo = min(others.values()) if others else np.inf
            br = min(rules.values()) if rules else np.inf
            ks, kss = r.get("KernelSHAP", np.inf), r.get("KernelSHAP-stable", np.inf)
            best_stored = min(bo, br, ks)
            best_stable = min(bo, br, kss)
            rows.append(dict(bench=key[0], dataset=key[1], model=key[2], target=t, ks_stored=ks, ks_stable=kss,
                             best_other_baseline=bo, best_rule=br,
                             cheapest_stored=best_stored, cheapest_stable=best_stable,
                             winner_changes=(best_stored != best_stable) or (
                                 (ks <= best_stored) != (kss <= best_stable)),
                             ks_stable_cheapest_or_tied=kss <= best_stable,
                             ks_stored_cheapest_or_tied=ks <= best_stored))
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    per_setting().to_csv(os.path.join(OUT, "per_setting.csv"), index=False)
    stored, st = load_all()
    hybrid_vs_ks(stored, st).to_csv(os.path.join(OUT, "hybrid_vs_ks.csv"), index=False)
    curves(stored, st).to_csv(os.path.join(OUT, "fig4_curves.csv"), index=False)
    order2(stored, st).to_csv(os.path.join(OUT, "order2.csv"), index=False)
    targets(stored, st).to_csv(os.path.join(OUT, "targets.csv"), index=False)
    print("written", os.path.relpath(OUT, L.ROOT))


if __name__ == "__main__":
    main()
