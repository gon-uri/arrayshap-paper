"""Item D: further analyses.

    .venv/bin/python experiments/rev/D_baselines_large/analyze_extra.py [--work DIR]

Run after collect.py, analyze.py and ks_stable_grid.py.  Reads results/merged_e2/all_rows.csv
(E2 rows + D rows), the D0 unit rows (KernelSHAP-stable at the stored E2 budgets) and
results/ks_stable_grid/ (KernelSHAP-stable at the d3s grid budgets).  Writes results/extra/:

  variants.csv          per (variant, setting, target): the calls_lib.winners row
  section63.csv         the counts printed in the article / Part 3 of the additional notes, per variant, next to E2
  oa3_which_counts.csv  the counts of the target table (groups of Part 3 of the additional notes), per variant
  p1_variants.csv       P1 / S1 (best baseline at each rule budget, n >= 79) per KernelSHAP variant
  multipliers.csv       S6: measured evaluations at which the cheapest baseline matched the hybrid's
                        median error (no interpolation), with the censoring bound
  ks_grid_check.csv     KernelSHAP-stable against the cluster's KernelSHAP rows on the d3s grid
  points_incomplete.csv baseline curve points with fewer than 30 explanations

Variants of the rows behind Table 3 (calls_lib.winners, unchanged code):
  e2            stored E2 rows only (reproduces the printed counts)
  pre           E2 + D rows, exactly as analyze.py (the main analysis)
  complete      as pre, but a baseline curve point enters only if all 30 explanations have it
  ks_stable     as complete, with every KernelSHAP row replaced by KernelSHAP-stable on the same
                coalitions (D0 rows at the E2 budgets, ks_stable_grid rows at the grid budgets), so no
                comparison mixes stored and new KernelSHAP rows
  no_ks         as complete, without KernelSHAP
The work files (one merged row set per variant) go to --work (default: a temporary folder).
"""
from __future__ import annotations

import argparse
import glob
import importlib
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import d_lib as L  # noqa: E402
import analyze as A  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = os.path.join(L.RESULTS, "extra")
D0_ROWS = os.path.join(os.path.dirname(HERE), "D0_kernelshap", "results", "all_rows.csv")
KSG = os.path.join(L.RESULTS, "ks_stable_grid")
TARGETS = [1e-2, 1e-3, 1e-4, 1e-6]
KEY = ["dataset", "model", "instance", "budget_tag", "seed"]


# ----------------------------------------------------------------------------- KernelSHAP-stable rows
def ks_stable_map() -> pd.DataFrame:
    d0 = pd.read_csv(D0_ROWS, usecols=["bench", "method"] + KEY + ["nmse", "n_distinct", "status"], low_memory=False)
    d0 = d0[(d0.bench == "E2") & (d0.method == "KernelSHAP-stable")].drop(columns=["bench", "method"])
    g = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(KSG, "*.csv")))], ignore_index=True)
    g = g[KEY + ["nmse", "n_distinct", "status"]]
    m = pd.concat([d0, g], ignore_index=True)
    assert not m.duplicated(KEY).any()
    return m


def replace_ks(df: pd.DataFrame, ks: pd.DataFrame) -> pd.DataFrame:
    is_ks = df.method == "KernelSHAP"
    k = df[is_ks].drop(columns=["nmse", "n_distinct", "status"]).merge(ks, on=KEY, how="left", validate="1:1")
    missing = int(k.nmse.isna().sum())
    if missing:
        raise RuntimeError(f"{missing} KernelSHAP rows without a stable counterpart")
    k = k[df.columns]
    return pd.concat([df[~is_ks], k], ignore_index=True)


# ----------------------------------------------------------------------------- winners per variant
def winners_for(rows: pd.DataFrame, work: str, name: str, complete_only: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = os.path.join(work, name)
    os.makedirs(os.path.join(d, "d2"), exist_ok=True)
    rows.to_csv(os.path.join(d, "all_rows.csv"), index=False)
    cur = A.curves_from(rows)
    inc = cur[(cur.kind == "baseline") & (cur.n_instances < 30)]
    if complete_only:
        cur = cur[(cur.kind != "baseline") | (cur.n_instances >= 30)]
    cur.to_csv(os.path.join(d, "d2", "curves.csv"), index=False)
    cl = A._calls_lib()
    e2o, d2o = cl.E2, cl.D2
    try:
        cl.E2, cl.D2 = d, os.path.join(d, "d2")
        w = cl.winners()
    finally:
        cl.E2, cl.D2 = e2o, d2o
    w = w[w.study == "e2"].copy()
    w["variant"] = name
    return w, inc


def section63(w: pd.DataFrame, cur_tags: pd.DataFrame) -> list[dict]:
    """The counts of Section 6.3 (tree benchmark) as printed, for one variant."""
    out = []

    def put(key, val):
        out.append(dict(variant=w.variant.iloc[0], key=key, value=val))

    for t in TARGETS:
        x = w[np.isclose(w.target, t)]
        put(f"{t:g}: baseline as cheap as every rule / strictly cheaper (of 40)",
            f"{int(x.base_le_rules.sum())} / {int(x.base_lt_rules.sum())}")
        lt = x[x.base_lt_rules]
        gap = lt.best_rule_calls - lt.best_base_calls
        put(f"{t:g}: strictly cheaper by two evaluations or fewer / of them depth 2",
            f"{int((gap <= 2).sum())} / {int(((gap <= 2) & (lt.model == 'xgb2')).sum())}")
        nd2 = x[x.model != "xgb2"]
        ltn = nd2[nd2.base_lt_rules]
        gapn = ltn.best_rule_calls - ltn.best_base_calls
        put(f"{t:g}: without depth 2: strictly cheaper (of 32) / by <= 2", f"{len(ltn)} / {int((gapn <= 2).sum())}")
        # baseline requested at the cheapest rule's own count (its curve point carries the rule's tag)
        req = 0
        for r in lt.itertuples():
            tags = cur_tags[(cur_tags.dataset == r.dataset) & (cur_tags.model == r.model)
                            & (cur_tags.method == r.best_base)]
            tags = tags[np.isclose(tags.budget, r.best_base_calls)]
            if len(tags) and any(str(r.best_rule) in str(tg).split("|") for tg in tags.budget_tag):
                req += 1
        put(f"{t:g}: strictly cheaper baseline requested at the cheapest rule's own count", req)
        put(f"{t:g}: classes", dict(x.cls.value_counts()))
        put(f"{t:g}: hybrid sole or tied winner", int(x.label.astype(str).str.contains("hybrid").sum()))
        put(f"{t:g}: censored rule wins", list(zip(x[x.censored].dataset, x[x.censored].model)))
    x = w[np.isclose(w.target, 1e-3) & (w.order > 4) & (w.n <= 15)]
    h21 = x[(x.cls == "rule") & x.label.astype(str).str.contains(r"hermite\(2,1\)")]
    put("deep n<=15, 3%: H(2,1) strictly cheapest (of 10) / censored", f"{len(h21)} / {int(h21.censored.sum())}")
    put("deep n<=15, 3% and 1%: a baseline strictly cheaper",
        int(w[(w.target.isin([1e-3, 1e-4])) & (w.order > 4) & (w.n <= 15)].base_lt_rules.sum()))
    x = w[np.isclose(w.target, 1e-6) & (w.order > 4) & (w.n >= 30)]
    hy = x[x.label.astype(str).str.contains("hybrid") & ~np.isfinite(x.best_base_calls)]
    put("deep n>=30, 0.1%: hybrid reached, no baseline did (of 6) / censored",
        f"{len(hy)} / {int(hy.censored.sum())}")
    put("deep n>=30, 0.1%: winners", list(zip(x.dataset, x.model, x.label.astype(str), x.calls, x.censored)))
    x = w[np.isclose(w.target, 1e-6) & (w.order <= 4)]
    ok = x.label.astype(str).str.contains("hermite")
    put("order<=4, 0.1%: an end-layer rule cheapest or tied (of 24)", int(ok.sum()))
    rest = x[~ok]
    put("order<=4, 0.1%: the others: depth 2, baseline cheaper by two",
        f"{int(((rest.model == 'xgb2') & (rest.best_rule_calls - rest.best_base_calls == 2)).sum())} of {len(rest)}; "
        + str(list(zip(rest.dataset, rest.model, rest.label.astype(str)))))
    for g, sub in w[np.isclose(w.target, 1e-4) & (w.order > 4)].groupby("n_group"):
        f = sub.hybrid_calls / sub.best_base_calls
        put(f"deep {g}, 1%: (setting, best rule, calls, best baseline, calls, hybrid calls)",
            list(zip(sub.dataset, sub.model, sub.best_rule, sub.best_rule_calls, sub.best_base,
                     sub.best_base_calls, sub.hybrid_calls)))
        put(f"deep {g}, 1%: hybrid calls / cheapest baseline calls", f"{f.min():.2f}-{f.max():.2f}")
    return out


def which_counts(w: pd.DataFrame) -> pd.DataFrame:
    def grp(r):
        if r.order <= 4:
            return "trees depth<=4, n=8-101"
        return {"n<=15": "deep, n=8-15", "n=30": "deep, n=30", "n>=79": "deep, n=79-101"}[r.n_group]

    x = w.copy()
    x["group"] = x.apply(grp, axis=1)
    rows = []
    for (g, t), s in x.groupby(["group", "target"]):
        rows.append(dict(variant=x.variant.iloc[0], group=g, target=t, settings=len(s),
                         rule=int((s.cls == "rule").sum()), rule_censored=int(s.censored.sum()),
                         tie=int((s.cls == "tie").sum()), base=int((s.cls == "baseline").sum()),
                         ffd=int((s.cls == "ffd").sum()), none=int((s.cls == "none").sum()),
                         most_often=s.label.astype(str).value_counts().head(3).to_dict()))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- S6 multipliers
def multipliers(w_rows: pd.DataFrame, cur: pd.DataFrame) -> pd.DataFrame:
    """Per deep-tree setting (order > 4, n >= 12): the smallest measured distinct-coalition count at which
    a baseline's median nmse met the hybrid's median nmse (no interpolation); censored if none did."""
    cl = A._calls_lib()
    rows = []
    for (ds, model), c in cur.groupby(["dataset", "model"]):
        n = int(c.n.iloc[0])
        if int(c.order_bound.iloc[0]) <= 4 or n < 12:
            continue
        h = c[(c.method == "hybrid") & (c.budget_tag == "hybrid")]
        if h.empty:
            continue
        e, hb = max(float(h.median_nmse.iloc[0]), 1e-16), float(h.budget.iloc[0])
        b = c[c.kind == "baseline"]
        best, bm = np.inf, None
        for m, g in b.groupby("method"):
            ok = g[np.maximum(g.median_nmse, 1e-16) <= e * (1 + 1e-12)]
            if len(ok) and ok.budget.min() < best:
                best, bm = float(ok.budget.min()), m
        maxb = float(b.budget.max())
        rows.append(dict(dataset=ds, n=n, model=model, hybrid_calls=hb, hybrid_median_nmse=e, baseline=bm,
                         baseline_calls=best, factor=best / hb if np.isfinite(best) else np.nan,
                         largest_baseline_calls=maxb, censored=not np.isfinite(best),
                         factor_lower_bound=maxb / hb if not np.isfinite(best) else np.nan))
    return pd.DataFrame(rows)


def distinct_curves(rows: pd.DataFrame, complete_only: bool) -> pd.DataFrame:
    """curves with the distinct-coalition budget of calls_lib (median over explanations of the seed mean)."""
    cur = A.curves_from(rows)
    if complete_only:
        cur = cur[(cur.kind != "baseline") | (cur.n_instances >= 30)]
    a = rows[np.isfinite(pd.to_numeric(rows.nmse, errors="coerce")) & rows.status.astype(str).str.startswith("ok")]
    per = a.groupby(["dataset", "model", "method", "budget_tag", "instance"]).n_distinct.mean()
    dist = per.groupby(["dataset", "model", "method", "budget_tag"]).median().rename("distinct").reset_index()
    cur = cur.merge(dist, on=["dataset", "model", "method", "budget_tag"], how="left")
    cur["nominal"] = cur.budget
    cur["budget"] = cur.distinct
    return cur


# ----------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=None)
    a = ap.parse_args(argv)
    work = a.work or tempfile.mkdtemp(prefix="d_extra_")
    os.makedirs(OUT, exist_ok=True)
    merged = A.prepare(pd.read_csv(os.path.join(L.RESULTS, "merged_e2", "all_rows.csv"), low_memory=False))
    e2 = A.prepare(pd.read_csv(L.E2_ROWS, low_memory=False))
    ks = ks_stable_map()
    merged_ks = replace_ks(merged, ks)

    # KernelSHAP-stable against the cluster rows of shapiq's solve on the grid
    g = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(KSG, "*.csv")))], ignore_index=True)
    assert (g.n_distinct == g.cluster_n_distinct).all(), "distinct coalitions differ"
    g["log10_cluster_over_stable"] = np.log10(np.maximum(g.cluster_nmse, 1e-16) / np.maximum(g.nmse, 1e-16))
    chk = g.groupby(["dataset", "model", "budget_tag"]).agg(
        rows=("nmse", "size"), median_log10=("log10_cluster_over_stable", "median"),
        min_log10=("log10_cluster_over_stable", "min"), max_log10=("log10_cluster_over_stable", "max"),
        median_nmse_stable=("nmse", "median"), median_nmse_cluster=("cluster_nmse", "median")).reset_index()
    chk.to_csv(os.path.join(OUT, "ks_grid_check.csv"), index=False)

    variants = [("e2", e2, False), ("pre", merged, False), ("complete", merged, True),
                ("ks_stable", merged_ks, True), ("no_ks", merged[merged.method != "KernelSHAP"], True)]
    allw, s63, wc, incs = [], [], [], []
    for name, rows, comp in variants:
        w, inc = winners_for(rows, work, name, comp)
        allw.append(w)
        cur_tags = distinct_curves(rows, comp)
        s63 += section63(w, cur_tags)
        wc.append(which_counts(w))
        if name == "pre":
            incs.append(inc)
        if name in ("e2", "pre", "complete", "ks_stable"):
            m = multipliers(w, cur_tags)
            m["variant"] = name
            incs.append(None)
            m.to_csv(os.path.join(OUT, f"multipliers_{name}.csv"), index=False)
    pd.concat(allw).to_csv(os.path.join(OUT, "variants.csv"), index=False)
    pd.DataFrame(s63).to_csv(os.path.join(OUT, "section63.csv"), index=False)
    pd.concat(wc).to_csv(os.path.join(OUT, "oa3_which_counts.csv"), index=False)
    inc = [x for x in incs if x is not None]
    if inc:
        inc[0].to_csv(os.path.join(OUT, "points_incomplete.csv"), index=False)

    # P1 / S1 with KernelSHAP-stable in the rev pool
    rng = np.random.default_rng(A.SEED)
    b_ks, _ = A.best_table(merged_ks, "against the rev pool, KernelSHAP-stable", rng)
    b_ks.to_csv(os.path.join(OUT, "p1_ks_stable.csv"), index=False)
    print(f"wrote {os.path.relpath(OUT, L.ROOT)} (work files in a temporary folder)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
