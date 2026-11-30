#!/usr/bin/env python
"""Item C re-scored with the shift.  No model call.

The shift: phi_sh = phi_raw - gap/n, gap = sum(phi_raw) - (v(N) - v(empty)).  It is the orthogonal
projection onto the hyperplane of the exact values, so for every stored row

    nmse_sh = max(sq_err - gap^2 / n, 0) / |phi|^2

with ``efficiency_gap`` = sum(estimate) - (v_grand - v_empty) as written per row (per seed) by
``common.run_call``.  Computed with ``R_shift/r_lib.nmse_sh_from_stored``.

Three conventions, each run through the item's own, unchanged ``analyze.analyze`` (its ``load`` is
replaced by one that returns the stored rows with the chosen nmse column):

  R/  raw against raw (gate: must reproduce results/*.csv)
  P/  primary, "all shifted": every rule, FFD-RD and every baseline shifted; best baseline re-selected
  S/  secondary, "ours shifted, others as published": kind == "rule" shifted; FFD-RD and baselines raw

Then side-by-side tables (this folder) and a generated summary_shift.md.

    PYTHONPATH=experiments/vendor:experiments .venv/bin/python experiments/rev/C_kernel_large/results_shift/analyze_shift.py
"""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ITEM = os.path.dirname(HERE)
REV = os.path.dirname(ITEM)
sys.path.insert(0, os.path.join(REV, "R_shift"))
import r_lib as R  # noqa: E402
import importlib.util  # noqa: E402

sys.path.insert(0, ITEM)
import c_lib as L  # noqa: E402

# item C's analysis, unchanged, loaded by path (other items also have a module named analyze)
_spec = importlib.util.spec_from_file_location("c_analyze", os.path.join(ITEM, "analyze.py"))
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)
import e2_summarize as S  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
ROOT = os.path.dirname(os.path.dirname(REV))
FLOOR = 1e-16
CONVS = ("R", "P", "S")
CONV_LABEL = {"R": "raw against raw (gate)", "P": "(P) all shifted", "S": "(S) ours shifted, others as published"}
TABLES = ("cells", "paired", "calls_to_target", "headline", "spearman", "seconds", "calls_measured", "calls_ratio")
OURS = ["hermite(1,1)", "hermite(2,1)", "hermite(2,2)", "hermite(3,2)", "simpson_oa", "hybrid"]
SHORT = {"hermite(1,1)": "H(1,1)", "hermite(2,1)": "H(2,1)", "hermite(2,2)": "H(2,2)", "hermite(3,2)": "H(3,2)",
         "simpson_oa": "Simpson", "hybrid": "hybrid", "ffd_rd": "FFD-RD"}
TLAB = {1e-2: "10%", 1e-3: "3%", 1e-4: "1%", 1e-6: "0.1%"}
DS_ORDER = {"breast_cancer": 0, "nhanesi": 1, "communities_and_crime": 2}
OUT: list[str] = []


def rel(p):
    return os.path.relpath(p, ROOT)


def say(s=""):
    OUT.append(s)


def write_csv(name, t):
    L.write_atomic(os.path.join(HERE, name), t.to_csv(index=False))


def settings_order(t):
    t = t.copy()
    t["_o"] = [(0 if m == "svm" else 1, DS_ORDER.get(d, 9)) for m, d in zip(t.model, t.dataset)]
    return t.sort_values("_o", kind="stable").drop(columns="_o")


def lab(ds, model):
    return f"{'svm' if model == 'svm' else 'block_mlp'}, {L.DATASETS[ds]}"


def g3(x):
    """Ratio with three significant digits, as the report prints them (1,612 -> 1,610).  The intervals span
    factors of 2 to 7, so more digits would claim precision the data do not have."""
    if not np.isfinite(x):
        return "n/a"
    if x >= 1000:
        return f"{float(f'{x:.3g}'):,.0f}"
    if x >= 100:
        return f"{x:,.0f}"
    return f"{x:.3g}"


def e2(x):
    return "n/a" if not np.isfinite(x) else f"{x:.2e}"


def pct(nmse):
    return "n/a" if not np.isfinite(nmse) else f"{100 * np.sqrt(nmse):.2g}%"


# =========================================================================== data
def load_rows():
    df, games = A.load(L.RESULTS)
    df["nmse_raw"] = df.nmse
    sh = R.nmse_sh_from_stored(df.sq_err, df.efficiency_gap, df.n, df.exact_norm_sq)
    df["nmse_sh"] = np.where(np.isfinite(df.nmse_raw), sh, np.nan)
    df["clipped"] = (df.sq_err - df.efficiency_gap ** 2 / df.n) < 0
    return df, games


def identity_bound(df, games):
    """The identity is exact when sum(phi) = v(N) - v(empty).  With e = sum(phi) - (v(N) - v(empty)) the
    true shifted squared error differs from the identity by -2 gap e / n; per row the bound
    2 |gap e| / (n |phi|^2) in nmse units."""
    g = games[games.instance.isin(L.INSTANCES)].copy()
    phis = [c for c in g.columns if c.startswith("phi_") and c[4:].isdigit()]
    P = g[phis].to_numpy(float)
    g["phi_sum"] = np.nansum(P, axis=1)
    g["e"] = g.phi_sum - (g.v_grand - g.v_empty)
    g["max_abs_phi"] = np.nanmax(np.abs(P), axis=1)
    d = df[df.valid].drop(columns=["n_active"], errors="ignore").merge(
        g[["dataset", "model", "instance", "e", "max_abs_phi", "n_active"]],
                           on=["dataset", "model", "instance"], how="left")
    d["identity_bound"] = 2 * np.abs(d.efficiency_gap * d.e) / (d.n * d.exact_norm_sq)
    # relative to the shifted nmse, unclipped (a row far below the 1e-16 floor gives a large relative value
    # that cannot reach any reported number, since the analysis clips at the floor)
    d["identity_bound_rel"] = d.identity_bound / d.nmse_sh.where(d.nmse_sh > 0)
    d["above_floor"] = d.nmse_sh >= FLOOR
    return d, g


def variant(df, conv):
    d = df.copy()
    if conv == "P":
        d["nmse"] = d.nmse_sh
    elif conv == "S":
        d["nmse"] = np.where(d.kind == "rule", d.nmse_sh, d.nmse_raw)
    else:
        d["nmse"] = d.nmse_raw
    d["valid"] = d.status.str.startswith("ok") & np.isfinite(d.nmse)
    return d


def run_conv(conv, df, games):
    """The item's own analyze() on the variant rows; writes into results_shift/<conv>/."""
    out = os.path.join(HERE, conv)
    os.makedirs(out, exist_ok=True)
    d = variant(df, conv)
    orig = A.load
    A.load = lambda results: (d.copy(), games)
    try:
        A.analyze(out)
    finally:
        A.load = orig
    for f in ("summary.md",):            # analyze()'s own summary is unlabelled; summary_shift.md replaces it
        p = os.path.join(out, f)
        if os.path.exists(p):
            os.remove(p)
    t = {name: pd.read_csv(os.path.join(out, f"{name}.csv")) for name in TABLES}
    t["pi"] = S.per_instance(d)
    return t


# =========================================================================== gate
def gate(tR):
    rows = []
    for name in TABLES:
        a = pd.read_csv(os.path.join(L.RESULTS, f"{name}.csv"))
        b = tR[name]
        same_shape = a.shape == b.shape and list(a.columns) == list(b.columns)
        maxabs, maxrel, str_diff = 0.0, 0.0, 0
        if same_shape:
            for c in a.columns:
                if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
                    x, y = a[c].to_numpy(float), b[c].to_numpy(float)
                    nan_mismatch = int((np.isnan(x) != np.isnan(y)).sum())
                    str_diff += nan_mismatch
                    m = np.isfinite(x) & np.isfinite(y)
                    if m.any():
                        dd = np.abs(x[m] - y[m])
                        maxabs = max(maxabs, float(dd.max()))
                        maxrel = max(maxrel, float((dd / np.maximum(np.abs(x[m]), 1e-300)).max()))
                else:
                    str_diff += int((a[c].astype(object).fillna("").astype(str) != b[c].astype(object).fillna("").astype(str)).sum())
        rows.append(dict(table=f"{name}.csv", rows=len(a), same_shape_and_columns=same_shape,
                         max_abs_diff=maxabs, max_rel_diff=maxrel, n_text_or_nan_mismatch=str_diff,
                         reproduced=bool(same_shape and str_diff == 0 and maxrel <= 1e-12)))
    return pd.DataFrame(rows)


# =========================================================================== comparisons
def headline_side(t):
    rows = []
    H = {c: settings_order(t[c]["headline"]) for c in CONVS}
    for _, r in H["R"].iterrows():
        rec = dict(dataset=r.dataset, n=r.n, model=r.model, hybrid_budget=r.hybrid_budget,
                   median_tail_gt4=r.median_tail_gt4)
        for c in CONVS:
            h = H[c][(H[c].dataset == r.dataset) & (H[c].model == r.model)].iloc[0]
            rec.update({
                f"{c}_hybrid_median_nmse": h.hybrid_lmedian_nmse, f"{c}_hybrid_rel_err": h.hybrid_rel_err,
                f"{c}_best": h.best, f"{c}_best_median_nmse": h.best_lmedian_nmse, f"{c}_best_rel_err": h.best_rel_err,
                f"{c}_median_log10_ratio": h.median_log10_ratio, f"{c}_ratio": 10 ** h.median_log10_ratio,
                f"{c}_ci_lo": 10 ** h.ci_lo, f"{c}_ci_hi": 10 ** h.ci_hi, f"{c}_verdict": h.verdict,
                f"{c}_won": int(round(h.frac_won * 30)), f"{c}_lost": int(round(h.frac_lost * 30)),
                f"{c}_tied": int(round(h.frac_tied * 30)), f"{c}_holm_p": h.sign_p_holm,
                f"{c}_ratio_floor_1e12": 10 ** h.ratio_floor_1e12, f"{c}_ratio_seed0": 10 ** h.seed0_median_log10_ratio,
                f"{c}_bound": h.bound if isinstance(h.bound, str) else "",
                f"{c}_in_factor2_band": bool(h.about_equal)})
        rec["P_verdict_changed"] = rec["P_verdict"] != rec["R_verdict"]
        rec["S_verdict_changed"] = rec["S_verdict"] != rec["R_verdict"]
        rec["P_best_changed"] = rec["P_best"] != rec["R_best"]
        rows.append(rec)
    return pd.DataFrame(rows)


def secondary_side(t):
    """Every rule at its own budget against the best baseline, and the hybrid against FFD-RD (paired.csv)."""
    rows = []
    for c in CONVS:
        p = t[c]["paired"]
        sel = p[p.is_best | (p.baseline == "ffd_rd (own budget)")]
        for _, r in sel.iterrows():
            rows.append(dict(conv=c, dataset=r.dataset, n=r.n, model=r.model, rule=r.rule, baseline=r.baseline,
                             budget=r.budget_min, median_log10_ratio=r.median_log10_ratio,
                             ratio=10 ** r.median_log10_ratio, ci_lo=10 ** r.ci_lo, ci_hi=10 ** r.ci_hi,
                             verdict=A.verdict(r.ci_lo, r.ci_hi), won=int(round(r.frac_won * r.n_pairs)),
                             n_pairs=r.n_pairs, rule_median_nmse=r.rule_median_nmse,
                             base_median_nmse=r.base_median_nmse))
    long = pd.DataFrame(rows)
    long["kind"] = np.where(long.baseline.str.startswith("best: "), "vs best baseline", "hybrid vs FFD-RD")
    long["baseline_name"] = long.baseline.str.replace("best: ", "", regex=False)
    wide = long.pivot_table(index=["dataset", "n", "model", "rule", "kind"], columns="conv",
                            values=["ratio", "ci_lo", "ci_hi", "won"], aggfunc="first")
    wide.columns = [f"{c}_{v}" for v, c in wide.columns]
    ver = long.pivot_table(index=["dataset", "n", "model", "rule", "kind"], columns="conv", values="verdict",
                           aggfunc="first")
    ver.columns = [f"{c}_verdict" for c in ver.columns]
    bn = long.pivot_table(index=["dataset", "n", "model", "rule", "kind"], columns="conv", values="baseline_name",
                          aggfunc="first")
    bn.columns = [f"{c}_baseline" for c in bn.columns]
    w = wide.join(ver).join(bn).reset_index()
    w["P_verdict_changed"] = w.P_verdict != w.R_verdict
    w["S_verdict_changed"] = w.S_verdict != w.R_verdict
    return long, w


def rules_vs_hybrid(t):
    """Item R's outcome (c): log10(nmse other rule / nmse hybrid), positive = the hybrid more accurate;
    each rule at its own budget.  Same bootstrap seed in every convention."""
    rows = []
    for c in CONVS:
        rng = np.random.default_rng(20261114)
        pi = t[c]["pi"]
        for (ds, model), g in pi.groupby(["dataset", "model"]):
            hy = g[(g.method == "hybrid") & (g.budget_tag == "hybrid")].set_index("instance").nmse
            for rule in ("hermite(2,2)", "simpson_oa", "ffd_rd", "hermite(1,1)", "hermite(2,1)", "hermite(3,2)"):
                ot = g[(g.method == rule) & (g.budget_tag == rule)].set_index("instance").nmse
                if ot.empty:
                    continue
                r = S.compare(hy, ot, rng)
                rows.append(dict(conv=c, dataset=ds, n=int(g.n.iloc[0]), model=model, rule=rule,
                                 ratio_other_over_hybrid=10 ** r["median_log10_ratio"], ci_lo=10 ** r["ci_lo"],
                                 ci_hi=10 ** r["ci_hi"], verdict_for_hybrid=A.verdict(r["ci_lo"], r["ci_hi"]),
                                 hybrid_won=int(round(r["frac_won"] * r["n_pairs"])),
                                 other_median_nmse=r["base_median_nmse"], hybrid_median_nmse=r["rule_median_nmse"]))
    return pd.DataFrame(rows)


def shift_factors(df):
    """Per setting and method: median raw and shifted nmse (seed means, clipped at 1e-16) at the hybrid's
    budget for baselines and at its own budget for rules; the factor; the median share of the raw squared
    error carried by the gap; the median relative gap |gap| / |v(N) - v(empty)|."""
    d = df[df.valid].copy()
    d = S.explode_tags(d)
    d = d[((d.kind == "baseline") & (d.budget_tag == "hybrid")) | ((d.kind != "baseline") & (d.budget_tag == d.method))]
    d["share"] = np.where(d.sq_err > FLOOR * d.exact_norm_sq, (d.efficiency_gap ** 2 / d.n) / d.sq_err, np.nan)
    gi = d.groupby(["dataset", "n", "model", "instance", "method", "kind"]).agg(
        raw=("nmse_raw", "mean"), sh=("nmse_sh", "mean"), share=("share", "median")).reset_index()
    rows = []
    for (ds, n, model, m, k), g in gi.groupby(["dataset", "n", "model", "method", "kind"]):
        a, b = float(np.median(np.maximum(g.raw, FLOOR))), float(np.median(np.maximum(g.sh, FLOOR)))
        rows.append(dict(dataset=ds, n=n, model=model, method=m, kind=k, median_nmse_raw=a, median_nmse_sh=b,
                         factor=a / b, median_gap_share=float(np.nanmedian(g.share)) if g.share.notna().any() else np.nan,
                         games=len(g)))
    return pd.DataFrame(rows)


def gap_by_method(d):
    x = d.copy()
    x["dv"] = (x.v_grand - x.v_empty).abs() if "v_grand" in x else np.nan
    return x


def twice_budget(t):
    """Exploratory: the hybrid against the best baseline at the first
    measured baseline budget of at least twice the hybrid's."""
    rows = []
    for c in CONVS:
        rng = np.random.default_rng(12345)
        pi = t[c]["pi"]
        for (ds, model), g in pi.groupby(["dataset", "model"]):
            h = g[(g.method == "hybrid") & (g.budget_tag == "hybrid")].set_index("instance")
            hb = float(h.budget.median())
            b = g[g.kind == "baseline"]
            tags = b.groupby("budget_tag").budget.median()
            cand = tags[tags >= 2 * hb]
            if cand.empty:
                continue
            bud = float(cand.min())
            tag = sorted(cand[cand == bud].index)[0]
            bb = b[b.budget_tag == tag]
            meds = {m: float(x.nmse.median()) for m, x in bb.groupby("method") if 2 * x.instance.nunique() >= len(h)}
            best = min(meds, key=meds.get)
            r = S.compare(h.nmse, bb[bb.method == best].set_index("instance").nmse, rng)
            rows.append(dict(conv=c, dataset=ds, n=int(g.n.iloc[0]), model=model, budget_tag=tag, budget=bud,
                             budget_over_hybrid=bud / hb, best=best, ratio=10 ** r["median_log10_ratio"],
                             ci_lo=10 ** r["ci_lo"], ci_hi=10 ** r["ci_hi"], verdict=A.verdict(r["ci_lo"], r["ci_hi"]),
                             won=int(round(r["frac_won"] * r["n_pairs"]))))
    return pd.DataFrame(rows)


def group(m):
    if m in OURS:
        return "ours"
    if m == "ffd_rd":
        return "FFD-RD"
    return "baseline"


def cheapest(t):
    """Cheapest method at each target (calls_measured.csv: median distinct coalitions, measured budgets)."""
    rows = []
    for c in CONVS:
        cm = t[c]["calls_measured"]
        for (ds, n, model, tau), g in cm.groupby(["dataset", "n", "model", "target"]):
            ok = g[np.isfinite(g.calls)]
            hy = g[g.method == "hybrid"].calls
            hy = float(hy.iloc[0]) if len(hy) else np.nan
            rec = dict(conv=c, dataset=ds, n=n, model=model, target=tau, hybrid_calls=hy)
            if ok.empty:
                rec.update(cheapest_calls=np.nan, cheapest="none reached it", winner_class="none")
            else:
                mn = ok.calls.min()
                win = sorted(ok[ok.calls == mn].method)
                cls = sorted({group(m) for m in win})
                rec.update(cheapest_calls=mn, cheapest=" = ".join(win), winner_class=" / ".join(cls))
            bo = ok[ok.kind == "baseline"]
            rec["best_baseline_calls"] = float(bo.calls.min()) if len(bo) else np.nan
            rec["best_baseline"] = " = ".join(sorted(bo[bo.calls == bo.calls.min()].method)) if len(bo) else ""
            ours = ok[ok.method.isin(OURS)]
            rec["best_ours_calls"] = float(ours.calls.min()) if len(ours) else np.nan
            rec["best_ours"] = " = ".join(sorted(ours[ours.calls == ours.calls.min()].method)) if len(ours) else ""
            rec["max_baseline_distinct"] = float(g.max_baseline_distinct.iloc[0])
            rows.append(rec)
    return pd.DataFrame(rows)


def kadd_factor(t):
    rows = []
    for c in CONVS:
        ce = t[c]["cells"]
        x = ce[(ce.budget_tag == "hybrid") & ce.method.isin(["kADDSHAP-3", "OddSHAP", "KernelSHAP"])]
        for (ds, model), g in x.groupby(["dataset", "model"]):
            m = g.set_index("method").lmedian_nmse
            if "kADDSHAP-3" not in m or int(g.n.iloc[0]) < 79:
                continue
            rows.append(dict(conv=c, dataset=ds, model=model, kadd3_over_oddshap=m["kADDSHAP-3"] / m["OddSHAP"]))
        rk = ce[(ce.budget_tag == "hybrid") & (ce.kind == "baseline")].copy()
        for (ds, model), g in rk.groupby(["dataset", "model"]):
            g = g.sort_values("lmedian_nmse").reset_index(drop=True)
            kpos = g.index[g.method == "KernelSHAP"]
            rows.append(dict(conv=c, dataset=ds, model=model,
                             kernelshap_rank=int(kpos[0]) + 1 if len(kpos) else np.nan,
                             kernelshap_over_best=float(g.lmedian_nmse[kpos[0]] / g.lmedian_nmse.iloc[0]) if len(kpos) else np.nan))
    return pd.DataFrame(rows)


def null_features(idd):
    """Games with a null feature (explained row equal to every background row in that feature: n_active < n).
    End-layer rules and FFD-RD give such a feature exactly 0 raw (item R, outcome (e)); shifted it moves to
    -gap/n.  The hybrid's raw null values are not stored here.  Reported: |gap|/n / max_j |phi_j|."""
    d = idd[(idd.kind != "baseline") & (idd.budget_tag == idd.method) & (idd.n_active < idd.n)].copy()
    d["moved_rel"] = np.abs(d.efficiency_gap) / d.n / d.max_abs_phi
    rows = []
    for (ds, model, m), g in d.groupby(["dataset", "model", "method"]):
        rows.append(dict(dataset=ds, model=model, method=m, games=g.instance.nunique(),
                         n_null_median=float(np.median(g.n - g.n_active)),
                         shift_over_max_phi_median=float(g.moved_rel.median()),
                         shift_over_max_phi_max=float(g.moved_rel.max())))
    return pd.DataFrame(rows)


def spearman_side(t):
    rows = []
    for c in CONVS:
        sp = t[c]["spearman"]
        for _, r in sp.iterrows():
            rows.append(dict(conv=c, dataset=r.dataset, model=r.model, best=r.best,
                             spearman=r.spearman_tail_gt4_vs_log10_ratio))
    long = pd.DataFrame(rows)
    w = long.pivot_table(index=["dataset", "model"], columns="conv", values="spearman", aggfunc="first")
    w.columns = [f"{c}_spearman" for c in w.columns]
    return w.reset_index()


def _argmax_row(v):
    r = v.loc[v.identity_bound_rel.idxmax()]
    return f"{r.method}, budget {r.budget_tag}, {lab(r.dataset, r.model)}, shifted nmse {r.nmse_sh:.1e}"


def null_moves_baselines(idd):
    """Baselines under (P): the size of the shift's move on a null feature, |gap|/n / max|phi|, over every
    stored row (all budgets), and the largest share of a row's squared error the shift removes.  Raw baseline
    values on a null feature are not stored, so this is the size of the move, not the final value."""
    d = idd[(idd.kind == "baseline") & (idd.n_active < idd.n)].copy()
    d["moved_rel"] = np.abs(d.efficiency_gap) / d.n / d.max_abs_phi
    rows = []
    for (ds, model, m), g in d.groupby(["dataset", "model", "method"]):
        small = g[g.budget == g.budget.min()]
        hyb = g[g.budget_tag.astype(str).str.contains("hybrid")]
        rows.append(dict(dataset=ds, model=model, method=m, games=g.instance.nunique(),
                         move_over_max_phi_median=float(g.moved_rel.median()),
                         move_over_max_phi_max=float(g.moved_rel.max()),
                         smallest_budget=int(small.budget.iloc[0]),
                         move_median_at_smallest_budget=float(small.moved_rel.median()),
                         move_max_at_hybrid_budget=float(hyb.moved_rel.max()) if len(hyb) else np.nan))
    out = pd.DataFrame(rows)
    a = idd[idd.kind == "baseline"].copy()
    a["share"] = np.where(a.sq_err > 0, (a.efficiency_gap ** 2 / a.n) / a.sq_err, np.nan)
    sh = a.groupby("method").share.max().rename("max_share_of_sq_err_removed_any_row").reset_index()
    return out.merge(sh, on="method", how="left")


def adverse(hs, sec_w, sf, nb):
    """Generated list of what is weaker for our rules, or stronger for a competitor, under the shift."""
    say("## 11. Adverse or weaker for us (generated)")
    say()
    # FFD-RD against the best baseline
    fr = settings_order(sec_w[(sec_w.rule == "ffd_rd") & (sec_w.kind != "hybrid vs FFD-RD")])
    say("FFD-RD at its own budget against the best baseline (ratio > 1: FFD-RD more accurate). Under (P) the "
        "published competitor also gains against the baselines, not only relative to the hybrid:")
    say()
    for r in fr.itertuples():
        say(f"- {lab(r.dataset, r.model)}: raw {g3(r.R_ratio)} {r.R_verdict} -> P {g3(r.P_ratio)} "
            f"[{g3(r.P_ci_lo)}, {g3(r.P_ci_hi)}] {r.P_verdict}.")
    say()
    hy = settings_order(sec_w[sec_w.kind == "hybrid vs FFD-RD"])
    say("Hybrid against FFD-RD, margin under (P) smaller than raw: " + "; ".join(
        f"{lab(r.dataset, r.model)} {g3(r.R_ratio)} -> {g3(r.P_ratio)}" for r in hy.itertuples()
        if r.P_ratio < r.R_ratio) + ".")
    say()
    lines = []
    sf = settings_order(sf)
    for (ds, model), g in sf.groupby(["dataset", "model"], sort=False):
        h = g[g.method == "hybrid"].factor
        if h.empty:
            continue
        better = g[(g.method != "hybrid") & (g.method.isin(["ffd_rd"]) | (g.kind == "baseline"))
                   & (g.factor > float(h.iloc[0]))]
        if len(better):
            lines.append(f"{lab(ds, model)} (hybrid {float(h.iloc[0]):.3g}): "
                         + ", ".join(f"{SHORT.get(m, m)} {f:.3g}" for m, f in zip(better.method, better.factor)))
    say("Competitors whose median nmse gains more from the shift than the hybrid's (factor = raw / shifted):")
    say()
    for s in lines:
        say(f"- {s}")
    say()
    say("Seed 0 alone against the seed-averaged ratio, primary (P): " + "; ".join(
        f"{lab(r.dataset, r.model)} {g3(r.P_ratio_seed0)} vs {g3(r.P_ratio)}" for r in settings_order(hs).itertuples())
        + ". The interval of the svm, 30-feature ratio spans a factor of "
        f"{float(hs[(hs.model == 'svm') & (hs.n == 30)].P_ci_hi.iloc[0] / hs[(hs.model == 'svm') & (hs.n == 30)].P_ci_lo.iloc[0]):.1f}.")
    say()
    sv = nb[nb.method == "SVARM"]
    if len(sv):
        say("Under (P) the sampling baseline SVARM is itself shifted. Its move on a null feature, as a share of "
            "max|phi|, over all stored rows: " + "; ".join(
                f"{lab(r.dataset, r.model)} up to {100 * r.move_over_max_phi_max:.2g}%" for r in sv.itertuples())
            + f". On single rows the shift removes up to {100 * float(sv.max_share_of_sq_err_removed_any_row.iloc[0]):.0f}% "
            "of SVARM's squared error; its median at the hybrid's budget changes by at most a factor of "
            f"{float(sf[sf.method == 'SVARM'].factor.max()):.4f}, so no ranking changes. The move shrinks with the budget: "
            "median at the smallest budget " + "; ".join(
                f"{lab(r.dataset, r.model)} {100 * r.move_median_at_smallest_budget:.2g}% ({r.smallest_budget} evaluations)"
                for r in sv.itertuples()) + "; largest at the hybrid's budget " + "; ".join(
                f"{lab(r.dataset, r.model)} {100 * r.move_max_at_hybrid_budget:.2g}%" for r in sv.itertuples()) + ".")
    say()


# =========================================================================== summary
def summary(t, gt, hs, sec_w, rvh, sf, tb, ch, kf, nf, sp, idd, df, nb):
    say("# Item C re-scored with the shift: generated summary")
    say()
    say("Generated by `analyze_shift.py` (this folder). Do not edit by hand.")
    say("Shift: phi_sh = phi_raw - gap/n with gap = sum(phi_raw) - (v(N) - v(empty)); per stored row "
        "nmse_sh = max(sq_err - gap^2/n, 0)/|phi|^2 (identity of the orthogonal projection; no model call). "
        "Conventions: R = raw against raw (gate), P = all shifted (primary; best baseline re-selected), "
        "S = ours shifted, FFD-RD and baselines as published (raw). Every number below comes from the item's own "
        "`analyze.analyze` run on the variant rows (folders R/, P/, S/), with the item's bootstrap seed and "
        "resample count. Ratio = 10^(median log10(nmse comparator / nmse rule)); verdict from the 95% percentile "
        "bootstrap interval of the median.")
    say()
    say("## 0. Gate and identity")
    say()
    say("| table | rows | reproduced | max relative difference | text/NaN mismatches |")
    say("|---|---|---|---|---|")
    for r in gt.itertuples():
        say(f"| {r.table} | {r.rows} | {'yes' if r.reproduced else 'NO'} | {r.max_rel_diff:.1e} | {r.n_text_or_nan_mismatch} |")
    v = idd
    say()
    say(f"- Rows scored: {int(df.valid.sum()):,}. Rows whose shifted squared error would be negative before "
        f"clipping: {int((df.clipped & df.valid).sum())}. Smallest sq_err_sh / sq_err: "
        f"{float(((df.sq_err - df.efficiency_gap ** 2 / df.n) / df.sq_err)[df.valid].min()):.3f}.")
    say(f"- Identity accuracy: the exact values add up to v(N) - v(empty) to within |e| <= "
        f"{float(np.nanmax(np.abs(v.e))):.1e} (absolute); the identity's error per row is at most "
        f"2|gap e|/(n|phi|^2) = {float(np.nanmax(v.identity_bound)):.1e} in nmse. Relative to the shifted nmse "
        f"it is at most {float(np.nanmax(v.identity_bound_rel[v.above_floor])):.1e} on the rows at or above the "
        f"1e-16 floor ({int(v.above_floor.sum()):,} rows) and {float(np.nanmax(v.identity_bound_rel)):.1e} over all "
        f"rows; the larger value comes from a row far below the floor ({_argmax_row(v)}), which the analysis "
        "clips to 1e-16, so it reaches no reported number. No directly shifted estimate "
        "of item C exists (estimates were not stored); the identity against direct shifted estimates is checked "
        "in item R.")
    say()
    say("## 1. Primary outcome: hybrid against the best baseline at the hybrid's budget")
    say()
    say("| setting | evals | conv | hybrid rel. err. (nmse) | best baseline (rel. err.) | ratio [95% CI] | verdict | won | Holm p |")
    say("|---|---|---|---|---|---|---|---|---|")
    for r in hs.itertuples():
        for c in CONVS:
            g = lambda k: getattr(r, f"{c}_{k}")  # noqa: E731
            say(f"| {lab(r.dataset, r.model)} | {int(r.hybrid_budget):,} | {c} | {pct(g('hybrid_median_nmse'))} "
                f"({e2(g('hybrid_median_nmse'))}) | {g('best')} ({pct(g('best_median_nmse'))}) | {g3(g('ratio'))} "
                f"[{g3(g('ci_lo'))}, {g3(g('ci_hi'))}] | {g('verdict')} | {g('won')}/30 | {g('holm_p'):.2g} |")
    for c in ("P", "S"):
        vv = hs[f"{c}_verdict"]
        say()
        say(f"- {CONV_LABEL[c]}: better in {int((vv == 'better').sum())} of 6, worse in {int((vv == 'worse').sum())}, "
            f"not distinguished in {int((vv == 'not distinguished').sum())}; ratios "
            f"{g3(hs[f'{c}_ratio'].min())} to {g3(hs[f'{c}_ratio'].max())}; verdicts changed against raw: "
            f"{int(hs[f'{c}_verdict_changed'].sum())}.")
    say(f"- Best baseline changed by the shift (P): {int(hs.P_best_changed.sum())} of 6 "
        + ("(" + "; ".join(f"{lab(r.dataset, r.model)}: {r.R_best} -> {r.P_best}" for r in hs.itertuples()
                     if r.P_best_changed) + ")" if hs.P_best_changed.any() else "(OddSHAP everywhere, tuned OddSHAP-eta5 on "
                     "block_mlp at 79 features, as raw)") + ".")
    say()
    say("Robustness:")
    say()
    say("| setting | floor 1e-12: R / P / S | seed 0: R / P / S | bound R / P / S | in factor-2 band R / P / S |")
    say("|---|---|---|---|---|")
    for r in hs.itertuples():
        say(f"| {lab(r.dataset, r.model)} | " + " / ".join(g3(getattr(r, f"{c}_ratio_floor_1e12")) for c in CONVS)
            + " | " + " / ".join(g3(getattr(r, f"{c}_ratio_seed0")) for c in CONVS)
            + " | " + " / ".join((getattr(r, f"{c}_bound") or "-") for c in CONVS)
            + " | " + " / ".join(str(bool(getattr(r, f"{c}_in_factor2_band"))) for c in CONVS) + " |")
    say()
    say("## 2. What the shift does to each method (median nmse at the hybrid's budget; rules at their own)")
    say()
    say("Factor = median raw nmse / median shifted nmse (seed means, clipped at 1e-16); share = median share of "
        "the raw squared error carried by the gap term. A baseline whose factor is 1 adds up already.")
    say()
    meths = ["hybrid", "hermite(2,2)", "simpson_oa", "hermite(1,1)", "hermite(2,1)", "hermite(3,2)", "ffd_rd",
             "OddSHAP", "OddSHAP-eta5", "SVARM", "KernelSHAP", "RegressionMSR", "Permutation", "kADDSHAP-3"]
    hdr = [lab(r.dataset, r.model) for r in hs.itertuples()]
    say("| method | " + " | ".join(hdr) + " |")
    say("|---|" + "---|" * len(hdr))
    for m in meths:
        cells = []
        for r in hs.itertuples():
            x = sf[(sf.dataset == r.dataset) & (sf.model == r.model) & (sf.method == m)]
            cells.append("-" if x.empty else f"{x.factor.iloc[0]:.4g} ({x.median_gap_share.iloc[0]:.2f})")
        say(f"| {SHORT.get(m, m)} | " + " | ".join(cells) + " |")
    say()
    say("## 3. Every rule at its own budget against the best baseline, and the hybrid against FFD-RD")
    say()
    say("| setting | comparison | R | P | S |")
    say("|---|---|---|---|---|")
    sw = settings_order(sec_w)
    order = {"hermite(1,1)": 0, "hermite(2,1)": 1, "hermite(2,2)": 2, "hermite(3,2)": 3, "simpson_oa": 4,
             "ffd_rd": 5, "hybrid": 6}
    sw["_k"] = [(order.get(ru, 9), k) for ru, k in zip(sw.rule, sw.kind)]
    for (ds, model), g in sw.groupby(["dataset", "model"], sort=False):
        for r in g.sort_values("_k").itertuples():
            name = ("hybrid vs FFD-RD" if r.kind == "hybrid vs FFD-RD" else f"{SHORT[r.rule]} vs best")
            cells = []
            for c in CONVS:
                cells.append(f"{g3(getattr(r, f'{c}_ratio'))} [{g3(getattr(r, f'{c}_ci_lo'))}, "
                             f"{g3(getattr(r, f'{c}_ci_hi'))}] {getattr(r, f'{c}_verdict')}"
                             + (f" ({getattr(r, f'{c}_baseline')})" if r.kind != "hybrid vs FFD-RD" else ""))
            say(f"| {lab(ds, model)} | {name} | " + " | ".join(cells) + " |")
    ch_rows = sw[sw.P_verdict_changed | sw.S_verdict_changed]
    say()
    say(f"Verdicts in this table that change: P {int(sw.P_verdict_changed.sum())}, S {int(sw.S_verdict_changed.sum())}:")
    for r in ch_rows.itertuples():
        name = "hybrid vs FFD-RD" if r.kind == "hybrid vs FFD-RD" else f"{SHORT[r.rule]} vs best baseline"
        say(f"- {lab(r.dataset, r.model)}, {name}: raw {r.R_verdict}; P {r.P_verdict}; S {r.S_verdict}.")
    say()
    say("## 4. Other rules against the hybrid (item R's outcome (c); ratio = nmse other / nmse hybrid, "
        "positive verdict = the hybrid more accurate)")
    say()
    say("| setting | rule | R | P | S |")
    say("|---|---|---|---|---|")
    rv = settings_order(rvh[rvh.conv == "R"])
    for r in rv.itertuples():
        cells = []
        for c in CONVS:
            x = rvh[(rvh.conv == c) & (rvh.dataset == r.dataset) & (rvh.model == r.model) & (rvh.rule == r.rule)].iloc[0]
            cells.append(f"{g3(x.ratio_other_over_hybrid)} [{g3(x.ci_lo)}, {g3(x.ci_hi)}] {x.verdict_for_hybrid}, "
                         f"hybrid won {x.hybrid_won}")
        say(f"| {lab(r.dataset, r.model)} | {SHORT[r.rule]} | " + " | ".join(cells) + " |")
    say()
    say("## 5. Evaluations to the targets: cheapest method (median distinct coalitions, measured budgets)")
    say()
    say("| setting | target | R | P | S |")
    say("|---|---|---|---|---|")
    cr = settings_order(ch[ch.conv == "R"].sort_values("target", ascending=False, kind="stable"))
    for r in cr.itertuples():
        cells = []
        for c in CONVS:
            x = ch[(ch.conv == c) & (ch.dataset == r.dataset) & (ch.model == r.model) & (ch.target == r.target)].iloc[0]
            hy = "-" if not np.isfinite(x.hybrid_calls) else f"{x.hybrid_calls:,.0f}"
            cc = "none" if not np.isfinite(x.cheapest_calls) else f"{x.cheapest} {x.cheapest_calls:,.0f}"
            cells.append(f"{cc}; hybrid {hy}")
        say(f"| {lab(r.dataset, r.model)} | {TLAB[r.target]} | " + " | ".join(cells) + " |")
    for c in CONVS:
        x = ch[ch.conv == c]
        say()
        say(f"- {CONV_LABEL[c]}: winner class per target (settings): " + "; ".join(
            f"{TLAB[tau]}: " + ", ".join(f"{k} {v}" for k, v in x[x.target == tau].winner_class.value_counts().items())
            for tau in sorted(x.target.unique(), reverse=True)))
    say()
    say("## 6. Exploratory: best baseline at the first measured budget of at least twice the hybrid's")
    say()
    say("| setting | budget | R | P | S |")
    say("|---|---|---|---|---|")
    tr = settings_order(tb[tb.conv == "R"])
    for r in tr.itertuples():
        cells = []
        for c in CONVS:
            x = tb[(tb.conv == c) & (tb.dataset == r.dataset) & (tb.model == r.model)].iloc[0]
            cells.append(f"{x.best} {g3(x.ratio)} [{g3(x.ci_lo)}, {g3(x.ci_hi)}] {x.verdict}, won {x.won}")
        say(f"| {lab(r.dataset, r.model)} | {r.budget:,.0f} ({r.budget_over_hybrid:.2f}x) | " + " | ".join(cells) + " |")
    say()
    say("## 7. kADD-SHAP-3 against OddSHAP, KernelSHAP's rank (median nmse at the hybrid's budget)")
    say()
    say("| setting | kADD-SHAP-3 / OddSHAP: R / P / S | KernelSHAP rank (x best): R / P / S |")
    say("|---|---|---|")
    for r in hs.itertuples():
        k = kf[(kf.dataset == r.dataset) & (kf.model == r.model)]
        a = " / ".join(g3(k[(k.conv == c) & k.kadd3_over_oddshap.notna()].kadd3_over_oddshap.iloc[0])
                       if len(k[(k.conv == c) & k.kadd3_over_oddshap.notna()]) else "-" for c in CONVS)
        b = " / ".join(f"{int(k[(k.conv == c) & k.kernelshap_rank.notna()].kernelshap_rank.iloc[0])} "
                       f"({g3(k[(k.conv == c) & k.kernelshap_rank.notna()].kernelshap_over_best.iloc[0])})" for c in CONVS)
        say(f"| {lab(r.dataset, r.model)} | {a} | {b} |")
    say()
    say("## 8. Spearman correlation of tail_gt4 with the per-explanation log ratio")
    say()
    say("| setting | R | P | S |")
    say("|---|---|---|---|")
    for r in sp.itertuples():
        name = f"{r.model}, all (family)" if str(r.dataset).startswith("all") else lab(r.dataset, r.model)
        say(f"| {name} | {r.R_spearman:.2f} | {r.P_spearman:.2f} | {r.S_spearman:.2f} |")
    say()
    say("## 9. Null features (NHANES I: features in which the explained row equals every background row)")
    say()
    say("Raw end-layer rules and FFD-RD give such a feature exactly 0 (item R); shifted it becomes -gap/n. "
        "Shown: |gap|/n as a share of the largest |exact value|, over the games with a null feature. The hybrid's "
        "raw null values are not stored in item C, so for the hybrid this is the size of the move, not the final value.")
    say()
    say("| setting | method | games | median null features | median | largest |")
    say("|---|---|---|---|---|---|")
    for r in nf.itertuples():
        say(f"| {lab(r.dataset, r.model)} | {SHORT.get(r.method, r.method)} | {r.games} | {r.n_null_median:.1f} | "
            f"{100 * r.shift_over_max_phi_median:.2g}% | {100 * r.shift_over_max_phi_max:.2g}% |")
    say()
    say("## 10. Unchanged by the shift")
    say()
    say("Completeness, gates, calls, ground truth, tail_gt4 and the near-additive label, model fit, budgets "
        "(including the hybrid at 1.50, 1.91 and 1.65 times FFD-RD's evaluations) and seconds do not depend on "
        "the scoring; R/seconds.csv reproduces results/seconds.csv.")
    say()
    adverse(hs, sec_w, sf, nb)
    say("## Files")
    say()
    for f in sorted(os.listdir(HERE)):
        if f.endswith(".csv"):
            say(f"- `{rel(os.path.join(HERE, f))}`")
    for c in CONVS:
        say(f"- `{rel(os.path.join(HERE, c))}/`: the item's own tables for {CONV_LABEL[c]}")
    L.write_atomic(os.path.join(HERE, "summary_shift.md"), "\n".join(OUT) + "\n")


def main():
    df, games = load_rows()
    idd, g = identity_bound(df, games)
    t = {c: run_conv(c, df, games) for c in CONVS}
    gt = gate(t["R"])
    write_csv("gate_raw_reproduction.csv", gt)
    if not gt.reproduced.all():
        print("[analyze_shift] GATE FAILED: raw against raw does not reproduce results/:")
        print(gt.to_string())
    hs = headline_side(t)
    write_csv("headline_shift.csv", hs)
    sec_long, sec_w = secondary_side(t)
    write_csv("secondary_shift.csv", sec_w)
    write_csv("secondary_shift_long.csv", sec_long)
    rvh = rules_vs_hybrid(t)
    write_csv("rules_vs_hybrid_shift.csv", rvh)
    sf = shift_factors(df)
    write_csv("shift_factor_by_method.csv", sf)
    tb = twice_budget(t)
    write_csv("twice_budget_shift.csv", tb)
    ch = cheapest(t)
    write_csv("cheapest_at_target_shift.csv", ch)
    kf = kadd_factor(t)
    write_csv("kadd_kernel_shift.csv", kf)
    nf = null_features(idd)
    write_csv("null_features_shift.csv", nf)
    sp = spearman_side(t)
    write_csv("spearman_shift.csv", sp)
    cols = ["dataset", "model", "instance", "method", "kind", "budget_tag", "budget", "seed", "n", "sq_err",
            "efficiency_gap", "exact_norm_sq", "nmse_raw", "nmse_sh", "e", "identity_bound", "identity_bound_rel"]
    write_csv("rows_shift.csv", idd[cols])
    nb = null_moves_baselines(idd)
    write_csv("null_moves_baselines_shift.csv", nb)
    summary(t, gt, hs, sec_w, rvh, sf, tb, ch, kf, nf, sp, idd, df, nb)
    print("[analyze_shift] gate reproduced:", bool(gt.reproduced.all()), "-> summary_shift.md")


if __name__ == "__main__":
    main()
