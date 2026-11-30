"""Analysis of item A.

    .venv/bin/python experiments/rev/A_design_weights/analyze.py [--results DIR]

Reads ``<results>/all_rows.csv`` (collect.py) and writes into ``<results>``:

    cells.csv          e2_summarize.cell_table (median nmse per setting x method, bootstrap interval)
    paired.csv         e2_summarize.paired_table: rule = hybrid against every regression on E (and
                       its "best:" row = best@E, chosen after the fact), rule = hermite(2,2) against
                       the template kADDSHAP-3@D22/kernel
    verdicts.csv       primary outcome per (setting, regression on E): median log10 ratio
                       log10(nmse regression on E / nmse hybrid) (positive: the hybrid is more
                       accurate), bootstrap 95 % interval, floor 1e-16 and 1e-12, the same without
                       rank-flagged rows, sqrt(nmse) medians, sign test with Holm adjustment
                       (family: outside settings where the estimator runs), verdict (bootstrap interval of the median)
    settings.csv       per outside setting: the summary class over the primary estimators
    references.csv     H22@E, Simpson@E, hybrid-effcorr@E, hybrid-exactmid@E against the raw hybrid
    template.csv       kADDSHAP-3@D22/kernel against H(2,2), next to the stored E2/E3 numbers
    decomposition.csv  coalition-set part and estimator part per (setting, estimator)
    inside.csv         inside-class settings: instances exact (nmse < 1e-16) per estimator
    descriptive.csv    rank, rank flags, under-determination, seconds per estimator
    summary.md, table_design_weights.tex, fig_design_weights.png / .pdf

Gates: the analysis stops if any row failed a validation check (status ``error:check_*``) or the
validation summary (``validation/summary.json``) is missing or not passed, unless
``--diagnostic`` is given, in which case every output is labelled DIAGNOSTIC.  Re-runnable from the
unit files (collect.py first).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import alib as L  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import e2_summarize as S  # noqa: E402  (read-only; experiments/ is on sys.path through alib)

SEED = 20261114
FLOORS = (1e-16, 1e-12)
REFERENCES = ["H22@E", "Simpson@E", "hybrid-effcorr@E", "hybrid-exactmid@E"]
TEMPLATE = "kADDSHAP-3@D22/kernel"
OWN_SAMPLE = ["KernelSHAP", "kADDSHAP-3", "OddSHAP", "OddSHAP-eta5", "PolySHAP-3"]
VERDICT_NOTHING = "the weights add nothing"
VERDICT_CLOSED = "the closed form is more accurate"
VERDICT_ND = "not distinguished"
HEADER = "log10(nmse regression on E / nmse hybrid); positive = the hybrid is more accurate"


def load(results: str) -> pd.DataFrame:
    df = pd.read_csv(os.path.join(results, "all_rows.csv"), low_memory=False)
    for c, v in S.NEW_COLUMNS.items():
        if c not in df.columns:
            df[c] = v
    df["status"] = df["status"].astype(str)
    df["warnings"] = df["warnings"].astype(object).where(df["warnings"].notna(), "").astype(str)
    df["valid"] = df.status.str.startswith("ok") & np.isfinite(df.nmse)
    df["outside"] = ~df.model.isin(L.INSIDE)
    return df


def gate(df: pd.DataFrame, diagnostic: bool) -> list[str]:
    problems = []
    nfail = int(df.status.str.startswith("error:check").sum())
    if nfail:
        problems.append(f"{nfail} rows failed a validation check")
    vs = os.path.join(L.VALIDATION_DIR, "summary.json")
    if not os.path.exists(vs):
        problems.append("validation/summary.json missing (validate.py --part record)")
    elif not json.load(open(vs)).get("passed"):
        problems.append("validation/summary.json does not say passed")
    if problems and not diagnostic:
        raise SystemExit("analysis stopped: " + "; ".join(problems) + " (--diagnostic to inspect)")
    return problems


def per_instance(d: pd.DataFrame) -> pd.Series:
    """nmse per instance (mean over seeds first, as E2/E3)."""
    return d[d.valid].groupby("instance").nmse.mean()


def verdict_of(c: dict) -> str:
    if c.get("bound") == "=":
        return VERDICT_NOTHING + " (tie in exactness)"
    lo, hi = c.get("ci_lo"), c.get("ci_hi")
    if lo is None or not (np.isfinite(lo) and np.isfinite(hi)):
        return VERDICT_ND
    if hi < 0:
        return VERDICT_NOTHING
    if lo > 0:
        return VERDICT_CLOSED
    return VERDICT_ND


def setting_key(r) -> tuple:
    return (r["study"], r["dataset"], int(r["n"]), r["model"])


def verdicts(df: pd.DataFrame, rng) -> pd.DataFrame:
    rows = []
    base = df[df.budget_tag == "hybrid"]
    for key, g in base.groupby(["study", "dataset", "n", "model"]):
        hyb = per_instance(g[g.method == "hybrid"])
        if hyb.empty:
            continue
        for method, gm in g[g.kind == "baseline"].groupby("method"):
            est, weighting = gm.estimator.iloc[0], gm.weighting.iloc[0]
            if gm.valid.sum() == 0:
                rows.append(dict(zip(["study", "dataset", "n", "model"], key), method=method, estimator=est,
                                 weighting=weighting, n_available=0, verdict="not run",
                                 status=";".join(sorted(set(gm.status)))[:120]))
                continue
            b = per_instance(gm)
            c = S.compare(hyb, b, rng, 1e-16)
            c12 = S.compare(hyb, b, rng, 1e-12)
            flagged = set(gm[gm.rank_flag == 1].instance)
            c_nf = S.compare(hyb[~hyb.index.isin(flagged)], b[~b.index.isin(flagged)], rng, 1e-16) if flagged else c
            rows.append(dict(zip(["study", "dataset", "n", "model"], key), method=method, estimator=est,
                             weighting=weighting, outside=key[3] not in L.INSIDE, n_available=int(c["n_pairs"]),
                             median_log10_ratio=c["median_log10_ratio"], ci_lo=c["ci_lo"], ci_hi=c["ci_hi"],
                             bound=c["bound"], verdict=verdict_of(c), frac_regression_wins=c["frac_lost"],
                             frac_tied=c["frac_tied"], frac_hybrid_wins=c["frac_won"], sign_p=c["sign_p"],
                             median_log10_ratio_floor_1e_12=c12["median_log10_ratio"], verdict_floor_1e_12=verdict_of(c12),
                             n_rank_flagged=len(flagged), median_log10_ratio_without_flagged=c_nf["median_log10_ratio"],
                             verdict_without_flagged=verdict_of(c_nf),
                             hybrid_median_nmse=c["rule_median_nmse"], regression_median_nmse=c["base_median_nmse"],
                             hybrid_median_sqrt_nmse=float(np.sqrt(c["rule_median_nmse"])),
                             regression_median_sqrt_nmse=float(np.sqrt(c["base_median_nmse"])),
                             reported=bool(c["n_pairs"] >= 15)))
    v = pd.DataFrame(rows)
    if len(v):
        v["sign_p_holm"] = np.nan
        out = v.outside.fillna(False).astype(bool) & v.reported.fillna(False).astype(bool)
        for m in v.method.unique():
            sel = out & (v.method == m)
            v.loc[sel, "sign_p_holm"] = S.holm(v.loc[sel, "sign_p"].values)
    return v


def setting_summary(v: pd.DataFrame) -> pd.DataFrame:
    rows = []
    prim = v[(v.weighting == "own") & v.estimator.isin(L.PRIMARY) & v.outside.fillna(False).astype(bool)]
    for key, g in prim.groupby(["study", "dataset", "n", "model"]):
        g = g[g.reported.fillna(False).astype(bool)]
        if g.empty:
            continue
        verds = g.verdict.tolist()
        if any(x.startswith(VERDICT_NOTHING) for x in verds):
            cls = VERDICT_NOTHING
        elif all(x == VERDICT_CLOSED for x in verds):
            cls = VERDICT_CLOSED
        else:
            cls = VERDICT_ND
        strat = v[(v.weighting == "strat") & v.estimator.isin(L.PRIMARY) & (v.study == key[0])
                  & (v.dataset == key[1]) & (v.model == key[3])]
        rows.append(dict(zip(["study", "dataset", "n", "model"], key), class_own=cls,
                         estimators=len(g), min_median_log10_ratio_own=float(g.median_log10_ratio.min()),
                         best_estimator_own=g.loc[g.median_log10_ratio.idxmin(), "method"],
                         min_median_log10_ratio_strat=float(strat.median_log10_ratio.min()) if len(strat) else np.nan))
    return pd.DataFrame(rows)


def references(df: pd.DataFrame, rng) -> pd.DataFrame:
    rows = []
    for key, g in df[df.budget_tag == "hybrid"].groupby(["study", "dataset", "n", "model"]):
        hyb = per_instance(g[g.method == "hybrid"])
        for ref in REFERENCES:
            r = per_instance(g[g.method == ref])
            if r.empty or hyb.empty:
                continue
            c = S.compare(hyb, r, rng, 1e-16)
            rows.append(dict(zip(["study", "dataset", "n", "model"], key), reference=ref,
                             outside=key[3] not in L.INSIDE, n_pairs=c["n_pairs"],
                             median_log10_ratio=c["median_log10_ratio"], ci_lo=c["ci_lo"], ci_hi=c["ci_hi"],
                             bound=c["bound"], frac_reference_wins=c["frac_lost"],
                             reference_median_nmse=c["base_median_nmse"]))
    return pd.DataFrame(rows)


def stored_template() -> pd.DataFrame:
    """Stored E2/E3 kADD-SHAP-3 vs H(2,2) medians (paired.csv), for 'next to, never pooled'."""
    out = []
    for study in ("e2", "e3"):
        p = os.path.join(L.EXP, "results", study, "paired.csv")
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p)
        d = d[(d.rule == "hermite(2,2)") & (d.baseline == "kADDSHAP-3")]
        for r in d.itertuples():
            out.append(dict(study=study, dataset=r.dataset, model=r.model,
                            stored_median_log10_ratio=r.median_log10_ratio))
    return pd.DataFrame(out)


def template(df: pd.DataFrame, rng) -> pd.DataFrame:
    rows = []
    for key, g in df[df.budget_tag == "hermite(2,2)"].groupby(["study", "dataset", "n", "model"]):
        h = per_instance(g[g.method == "hermite(2,2)"])
        k = per_instance(g[g.method == TEMPLATE])
        if h.empty or k.empty:
            continue
        c = S.compare(h, k, rng, 1e-16)
        rows.append(dict(zip(["study", "dataset", "n", "model"], key), outside=key[3] not in L.INSIDE,
                         n_pairs=c["n_pairs"], median_log10_ratio=c["median_log10_ratio"], ci_lo=c["ci_lo"],
                         ci_hi=c["ci_hi"], bound=c["bound"], ratio_err_kadd_over_rule=10 ** c["median_log10_ratio"]))
    t = pd.DataFrame(rows)
    st = stored_template()
    if len(t) and len(st):
        t = t.merge(st, on=["study", "dataset", "model"], how="left")
    return t


def at_hybrid_budget(tags: pd.Series) -> pd.Series:
    """True where one of the '|'-separated budget tags is exactly 'hybrid'.  (A substring test would also take item D's 'grid:1.5xhybrid' / 'grid:2xhybrid' rows.)"""
    return tags.astype(str).str.split("|").map(lambda t: "hybrid" in t).astype(bool)


def own_sample_rows(extra_dirs: list[str]) -> pd.DataFrame:
    """Own-sample rows at the hybrid budget: stored E2/E3 pool, plus item D's rows at n >= 79 if
    present (labelled)."""
    frames = []
    for study in ("e2", "e3"):
        p = os.path.join(L.EXP, "results", study, "all_rows.csv")
        d = pd.read_csv(p, usecols=["dataset", "n", "model", "instance", "method", "budget_tag", "nmse", "status"],
                        low_memory=False)
        d = d[d.method.isin(OWN_SAMPLE) & at_hybrid_budget(d.budget_tag)
              & d.status.astype(str).str.startswith("ok") & np.isfinite(d.nmse) & d.instance.isin(L.INSTANCES)]
        d = d.assign(study=study, source=f"stored {study.upper()} pool")
        frames.append(d)
    for dd in extra_dirs:
        p = os.path.join(dd, "all_rows.csv")
        if os.path.exists(p):
            d = pd.read_csv(p, low_memory=False)
            if {"method", "budget_tag", "nmse", "status", "n"} <= set(d.columns):
                d = d[d.method.isin(["kADDSHAP-3", "OddSHAP-eta5"]) & (d.n >= L.LARGE_N)
                      & at_hybrid_budget(d.budget_tag) & d.status.astype(str).str.startswith("ok")
                      & np.isfinite(d.nmse) & d.instance.isin(L.INSTANCES)]
                frames.append(d.assign(study="e2", source="from item D")[
                    ["dataset", "n", "model", "instance", "method", "budget_tag", "nmse", "status", "study", "source"]])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def decomposition(df: pd.DataFrame, own: pd.DataFrame) -> pd.DataFrame:
    rows = []
    fl = 1e-16
    base = df[(df.budget_tag == "hybrid")]
    for key, g in base.groupby(["study", "dataset", "n", "model"]):
        hyb = per_instance(g[g.method == "hybrid"])
        for est in OWN_SAMPLE:
            onE = per_instance(g[g.method == L.method_name(est, "own")])
            if onE.empty or own.empty:
                continue
            o = own[(own.study == key[0]) & (own.dataset == key[1]) & (own.model == key[3]) & (own.method == est)]
            if o.empty:
                continue
            for src, os_ in o.groupby("source"):
                own_i = os_.groupby("instance").nmse.mean()
                j = pd.concat([own_i.rename("own"), onE.rename("onE"), hyb.rename("hyb")], axis=1, join="inner").dropna()
                if j.empty:
                    continue
                cs = np.log10(np.maximum(j.own, fl) / np.maximum(j.onE, fl))
                ep = np.log10(np.maximum(j.onE, fl) / np.maximum(j.hyb, fl))
                tot = np.log10(np.maximum(j.own, fl) / np.maximum(j.hyb, fl))
                rows.append(dict(zip(["study", "dataset", "n", "model"], key), estimator=est, source=src,
                                 outside=key[3] not in L.INSIDE, n_pairs=len(j),
                                 coalition_set_part=float(np.median(cs)), estimator_part=float(np.median(ep)),
                                 total=float(np.median(tot))))
    return pd.DataFrame(rows)


def inside_table(df: pd.DataFrame) -> pd.DataFrame:
    d = df[~df.outside & df.valid & df.budget_tag.isin(["hybrid", "hermite(2,2)"])]
    g = d.groupby(["study", "dataset", "n", "model", "method"]).agg(
        instances=("instance", "nunique"),
        exact=("nmse", lambda s: int((s < L.FLOOR).sum())), rows=("nmse", "size"))
    return g.reset_index()


def descriptive(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df.kind == "baseline"]
    return d.groupby(["n", "method"]).agg(
        rows=("nmse", "size"), ok=("valid", "sum"), rank_flagged=("rank_flag", lambda s: int((s == 1).sum())),
        median_rank=("rank", "median"), median_kernel_rows=("m_kernel", "median"),
        frac_underdetermined=("underdetermined", "mean"), median_seconds=("seconds", "median"),
        median_eval_seconds=("eval_seconds", "median")).reset_index()


# ----------------------------------------------------------------------------- outputs
def fmt(x, nd=2) -> str:
    return "" if x is None or not np.isfinite(x) else f"{x:+.{nd}f}"


def write_markdown(results, v, ss, refs, tmpl, dec, ins, desc, problems):
    lines = ["# Item A: regressions on the hybrid's own coalitions (design against weights)", ""]
    if problems:
        lines += ["**DIAGNOSTIC — not a result: " + "; ".join(problems) + "**", ""]
    lines += [f"Ratios: {HEADER}. Floor 1e-16 (1e-12 sensitivity). Verdict per (setting, estimator): bootstrap 95 % "
              "interval of the median over the 30 instances.", ""]
    if len(ss):
        lines += ["## Outside settings: class over the primary estimators (own weighting)", ""]
        for (study, mc), g in ss.assign(mc=ss.model).groupby(["study", "mc"]):
            counts = g.class_own.value_counts().to_dict()
            lines.append(f"* {study} {mc}: " + ", ".join(f"{k}: {n}" for k, n in counts.items()))
        lines.append("")
    if len(v):
        prim = v[v.estimator.isin(L.PRIMARY) & v.weighting.isin(["own", "strat"]) & v.outside.fillna(False).astype(bool)]
        lines += ["## Headline: median log10 ratio [95 % CI] per outside setting (own | strat)", ""]
        cols = [f"{e}" for e in L.PRIMARY]
        lines.append("| setting | " + " | ".join(cols) + " |")
        lines.append("|---" * (len(cols) + 1) + "|")
        for key, g in prim.groupby(["study", "dataset", "n", "model"]):
            cells = []
            for e in L.PRIMARY:
                parts = []
                for w in ("own", "strat"):
                    r = g[(g.estimator == e) & (g.weighting == w)]
                    parts.append("–" if r.empty or not np.isfinite(r.median_log10_ratio.iloc[0]) else
                                 f"{fmt(r.median_log10_ratio.iloc[0])} [{fmt(r.ci_lo.iloc[0])}, {fmt(r.ci_hi.iloc[0])}]")
                cells.append(" \\| ".join(parts))
            lines.append(f"| {key[0]} {key[1]} (n={key[2]}) {key[3]} | " + " | ".join(cells) + " |")
        lines.append("")
        lines += ["## Counts per estimator and weighting (outside settings, reported ones)", ""]
        o = v[v.outside.fillna(False).astype(bool) & v.reported.fillna(False).astype(bool)]
        for (m, ), g in o.groupby(["method"]):
            c = g.verdict.value_counts().to_dict()
            lines.append(f"* {m}: " + ", ".join(f"{k}: {n}" for k, n in c.items())
                         + f"; median ratio range {fmt(g.median_log10_ratio.min())} to {fmt(g.median_log10_ratio.max())}")
        lines.append("")
    if len(tmpl):
        lines += ["## Template: kADD-SHAP-3 on D(2,2) (fixed kernel weights) vs H(2,2) — next to the stored numbers, "
                  "never pooled", ""]
        o = tmpl[tmpl.outside]
        lines.append(f"* recomputed, outside settings: error(kADD)/error(H(2,2)) median ratio "
                     f"{o.ratio_err_kadd_over_rule.min():.3g}–{o.ratio_err_kadd_over_rule.max():.3g} over {len(o)} settings")
        if "stored_median_log10_ratio" in o.columns and o.stored_median_log10_ratio.notna().any():
            s = 10 ** o.stored_median_log10_ratio.dropna()
            lines.append(f"* stored E2/E3 (random draw counts), same settings where stored: {s.min():.3g}–{s.max():.3g} "
                         f"over {len(s)} settings")
        lines.append("")
    if len(refs):
        lines += ["## Closed-form references from the same evaluations (median log10(nmse ref / nmse hybrid))", ""]
        for ref, g in refs[refs.outside].groupby("reference"):
            lines.append(f"* {ref}: {fmt(g.median_log10_ratio.min())} to {fmt(g.median_log10_ratio.max())} over {len(g)} "
                         "outside settings")
        lines.append("")
    if len(dec):
        lines += ["## Decomposition (medians over instances; coalition-set part + estimator part)", ""]
        for (est, src), g in dec[dec.outside].groupby(["estimator", "source"]):
            lines.append(f"* {est} ({src}): coalition-set part {fmt(g.coalition_set_part.median())}, estimator part "
                         f"{fmt(g.estimator_part.median())} (median over {len(g)} settings)")
        lines.append("")
    if len(ins):
        lines += ["## Inside the class: instances exact (nmse < 1e-16)", ""]
        agg = ins.groupby("method")[["exact", "instances"]].sum()
        for m, r in agg.iterrows():
            lines.append(f"* {m}: {int(r.exact)} of {int(r.instances)} game instances")
        lines.append("")
    lines += ["Files: verdicts.csv, settings.csv, paired.csv (best@E = the 'best:' rows, chosen after the fact), "
              "cells.csv, references.csv, template.csv, decomposition.csv, inside.csv, descriptive.csv.", ""]
    with open(os.path.join(results, "summary.md"), "w") as fh:
        fh.write("\n".join(lines))


def write_tex(results, v):
    prim = v[v.estimator.isin(L.PRIMARY) & (v.weighting == "own") & v.outside.fillna(False).astype(bool)]
    if prim.empty:
        return
    short = {"KernelSHAP": "KS", "kADDSHAP-3": "K3", "OddSHAP": "O10", "OddSHAP-eta5": "O5", "PolySHAP-3": "P3"}
    out = ["% item A: median log10(nmse regression on E / nmse hybrid), own weighting; positive = hybrid more accurate",
           "\\begin{tabular}{l" + "r" * len(L.PRIMARY) + "}", "\\toprule",
           "setting & " + " & ".join(short[e] for e in L.PRIMARY) + " \\\\", "\\midrule"]
    for key, g in prim.groupby(["study", "dataset", "n", "model"]):
        cells = []
        for e in L.PRIMARY:
            r = g[g.estimator == e]
            cells.append("--" if r.empty or not np.isfinite(r.median_log10_ratio.iloc[0])
                         else f"${r.median_log10_ratio.iloc[0]:+.2f}$")
        out.append(f"{key[0].upper()} {key[1].replace('_', ' ')} ({key[2]}) {key[3]} & " + " & ".join(cells) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}", ""]
    with open(os.path.join(results, "table_design_weights.tex"), "w") as fh:
        fh.write("\n".join(out))


def write_figure(results, v, tmpl, dec, problems):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    prim = v[v.estimator.isin(L.PRIMARY) & (v.weighting == "own") & v.outside.fillna(False).astype(bool)]
    if prim.empty:
        return
    ink, muted, grid, zero = "#15171C", "#676D78", "#E4E6EA", "#BEC3CB"
    colors = {"KernelSHAP": "#3A4150", "kADDSHAP-3": "#4F5FD6", "OddSHAP": "#248A75", "OddSHAP-eta5": "#72BFA8",
              "PolySHAP-3": "#EE5D3B"}
    settings = sorted(prim.groupby(["study", "model", "n", "dataset"]).groups.keys())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), gridspec_kw=dict(width_ratios=[3, 1.3]))
    ax = axes[0]
    for k, e in enumerate(L.PRIMARY):
        xs, ys, lo, hi = [], [], [], []
        for i, s in enumerate(settings):
            r = prim[(prim.study == s[0]) & (prim.model == s[1]) & (prim.dataset == s[3]) & (prim.estimator == e)]
            if r.empty or not np.isfinite(r.median_log10_ratio.iloc[0]):
                continue
            xs.append(i + (k - 2) * 0.12)
            ys.append(r.median_log10_ratio.iloc[0])
            lo.append(ys[-1] - r.ci_lo.iloc[0])
            hi.append(r.ci_hi.iloc[0] - ys[-1])
        ax.errorbar(xs, ys, yerr=[np.nan_to_num(lo), np.nan_to_num(hi)], fmt="o", ms=4, lw=0.8, color=colors[e], label=e)
    if len(tmpl):
        for i, s in enumerate(settings):
            r = tmpl[(tmpl.study == s[0]) & (tmpl.model == s[1]) & (tmpl.dataset == s[3])]
            if len(r):
                ax.plot([i], [r.median_log10_ratio.iloc[0]], marker="D", ms=4, color="#BEC3CB", ls="none",
                        label="template K3 on D(2,2) vs H(2,2)" if i == 0 else None)
    ax.axhline(0, color=zero, lw=1)
    ax.set_xticks(range(len(settings)))
    ax.set_xticklabels([f"{s[0]} {s[1]} {s[3][:10]} ({s[2]})" for s in settings], rotation=70, ha="right",
                       fontsize=7, color=muted)
    ax.set_ylabel("log10(nmse regression on E / nmse hybrid)", color=muted, fontsize=9)
    ax.grid(axis="y", color=grid, lw=0.6)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper left")
    title = "Regressions on the hybrid's coalitions against its closed-form weights"
    if problems:
        title = "DIAGNOSTIC — " + title
    fig.text(0.01, 0.98, title, fontsize=13, fontweight="bold", color=ink, va="top")
    fig.text(0.01, 0.93, "outside settings, own weighting; above 0: the hybrid is more accurate; bars: bootstrap 95 % CI",
             fontsize=9, color=muted, va="top")
    ax2 = axes[1]
    if len(dec):
        d = dec[dec.outside].groupby("estimator")[["coalition_set_part", "estimator_part"]].median()
        y = np.arange(len(d))
        ax2.barh(y + 0.18, d.coalition_set_part, height=0.34, color="#8C95A6", label="coalition-set part")
        ax2.barh(y - 0.18, d.estimator_part, height=0.34, color="#4F596C", label="estimator part")
        ax2.set_yticks(y)
        ax2.set_yticklabels(d.index, fontsize=8, color=ink)
        ax2.axvline(0, color=zero, lw=1)
        ax2.legend(fontsize=7, frameon=False)
    for sp in ax2.spines.values():
        sp.set_visible(False)
    ax2.grid(axis="x", color=grid, lw=0.6)
    ax2.set_xlabel("median log10 part", fontsize=8, color=muted)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(results, f"fig_design_weights.{ext}"), dpi=200, facecolor="white")
    plt.close(fig)


def analyze(results: str, diagnostic: bool = False, extra_own_dirs=None, figure: bool = True) -> dict:
    rng = np.random.default_rng(SEED)
    df = load(results)
    problems = gate(df, diagnostic)
    pi = S.per_instance(df)
    att = S.attempted(df)
    cells = S.cell_table(pi, att, rng)
    paired, _ = S.paired_table(pi, att, rng)
    v = verdicts(df, rng)
    ss = setting_summary(v) if len(v) else pd.DataFrame()
    refs = references(df, rng)
    tmpl = template(df, rng)
    if extra_own_dirs is None:
        extra_own_dirs = [os.path.join(L.REV, "D_baselines_large", "results")]
    own = own_sample_rows(extra_own_dirs)
    dec = decomposition(df, own)
    ins = inside_table(df)
    desc = descriptive(df)
    tag = "DIAGNOSTIC_" if problems else ""
    for name, t in (("cells", cells), ("paired", paired), ("verdicts", v), ("settings", ss), ("references", refs),
                    ("template", tmpl), ("decomposition", dec), ("inside", ins), ("descriptive", desc)):
        t.to_csv(os.path.join(results, f"{tag}{name}.csv"), index=False)
    write_markdown(results, v, ss, refs, tmpl, dec, ins, desc, problems)
    write_tex(results, v)
    if figure:
        write_figure(results, v, tmpl, dec, problems)
    return dict(problems=problems, verdict_rows=len(v), settings=len(ss))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=L.RESULTS)
    ap.add_argument("--diagnostic", action="store_true", help="run despite failed checks; outputs labelled")
    a = ap.parse_args(argv)
    out = analyze(a.results, a.diagnostic)
    print(f"analysis written to {os.path.relpath(a.results, L.ROOT)}: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
