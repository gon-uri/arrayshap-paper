#!/usr/bin/env python
"""Analysis of item C (benchmark E4) from results/all_rows.csv and results/games.csv (run collect.py
first).  Re-runnable from the unit files at any time.

Statistics are E2/E3's (``e2_summarize.per_instance / cell_table / paired_table``,
``e3_summarize.curves / calls_table``): seeds averaged within an instance, nmse clipped at 1e-16.
Added here:
the verdict per setting from the bootstrap interval of the median log10(nmse comparator / nmse rule)
("better" / "worse" / "not distinguished"), relative errors sqrt(nmse) with the usual medians, the
median tail_gt4 and the "near-additive" label, the kADD-SHAP-3 headline label, censoring of the
calls-to-target table, per-setting Spearman correlations, seconds by threads, and counts and
ranges across settings (no pooled interval: three data sets).

    analyze.py [results_dir]
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import c_lib as L  # noqa: E402

LOG2 = float(np.log10(2.0))
KADD_LABEL = "without kADD-SHAP-3 (best E3 SVM baseline)"
ORIENT = "log10(nmse comparator / nmse rule); positive = the rule is more accurate"


def lower_median(x) -> float:
    x = np.sort(np.asarray(x, dtype=float)[np.isfinite(x)])
    return float(x[(len(x) - 1) // 2]) if len(x) else np.nan


def usual_median(x) -> float:
    """The usual median (the
    lower median is not used)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else np.nan


def verdict(lo, hi) -> str:
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "n/a"
    if lo > 0:
        return "better"
    if hi < 0:
        return "worse"
    return "not distinguished"


def load(results: str):
    import pandas as pd

    import e2_summarize as S

    df = pd.read_csv(os.path.join(results, "all_rows.csv"), keep_default_na=True)
    for c, v in S.NEW_COLUMNS.items():
        if c not in df.columns:
            df[c] = v
    df["status"] = df["status"].astype(str)
    df["warnings"] = df["warnings"].astype(object).where(df["warnings"].notna(), "").astype(str)
    df = df[df.instance.isin(L.INSTANCES)].copy()
    df["valid"] = df.status.str.startswith("ok") & np.isfinite(df.nmse)
    gpath = os.path.join(results, "games.csv")
    games = pd.read_csv(gpath) if os.path.exists(gpath) else pd.DataFrame()
    return df, games


def e3_svm_tail_range() -> tuple[float, float]:
    """(min, max) over the four E3 svm settings of the per-setting median of tail_gt4."""
    import pandas as pd

    files = glob.glob(os.path.join(L.common().HERE, "results", "e3", "gameinfo", "*__svm__*.csv"))
    if not files:
        return np.nan, np.nan
    g = pd.concat([pd.read_csv(f, usecols=["dataset", "tail_gt4"]) for f in files])
    med = g.groupby("dataset").tail_gt4.apply(usual_median)
    return float(med.min()), float(med.max())


def headline(pi, paired, games, df):
    """One row per setting: the hybrid against the best baseline at the hybrid's budget."""
    import pandas as pd

    lo_e3, hi_e3 = e3_svm_tail_range()
    rows = []
    for (ds, model), g in pi.groupby(["dataset", "model"]):
        n = int(g.n.iloc[0])
        h = g[(g.method == "hybrid") & (g.budget_tag == "hybrid")].set_index("instance")
        pr = paired[(paired.dataset == ds) & (paired.model == model) & (paired.rule == "hybrid") & paired.is_best]
        rec = dict(dataset=ds, n=n, model=model, n_hybrid=len(h),
                   hybrid_budget=int(h.budget.median()) if len(h) else np.nan,
                   hybrid_lmedian_nmse=usual_median(h.nmse) if len(h) else np.nan)
        rec["hybrid_rel_err"] = float(np.sqrt(rec["hybrid_lmedian_nmse"])) if np.isfinite(rec["hybrid_lmedian_nmse"]) else np.nan
        if len(pr):
            r = pr.iloc[0]
            best = str(r.baseline).replace("best: ", "")
            b = g[(g.method == best) & (g.budget_tag == "hybrid")]
            rec.update(best=best, best_lmedian_nmse=usual_median(b.nmse),
                       median_log10_ratio=r.median_log10_ratio, ci_lo=r.ci_lo, ci_hi=r.ci_hi,
                       verdict=verdict(r.ci_lo, r.ci_hi), about_equal=bool(abs(r.median_log10_ratio) <= LOG2),
                       ratio_floor_1e12=r.get("ratio_floor_1e-12", np.nan),
                       seed0_median_log10_ratio=r.get("seed0_median_log10_ratio", np.nan),
                       frac_won=r.frac_won, frac_tied=r.frac_tied, frac_lost=r.frac_lost, sign_p_holm=r.sign_p_holm,
                       bound=r.bound, incomplete=r.incomplete)
            rec["best_rel_err"] = float(np.sqrt(rec["best_lmedian_nmse"]))
        if len(games):
            gg = games[(games.dataset == ds) & (games.model == model) & games.instance.isin(L.INSTANCES)]
            rec["median_tail_gt4"] = usual_median(gg.tail_gt4) if len(gg) else np.nan
            rec["n_games"] = len(gg)
        rec["near_additive"] = bool(np.isfinite(rec.get("median_tail_gt4", np.nan)) and rec["median_tail_gt4"] < lo_e3)
        if n >= 79:
            k = df[(df.dataset == ds) & (df.model == model) & (df.method == "kADDSHAP-3")
                   & df.budget_tag.astype(str).str.split("|").map(lambda t: "hybrid" in t) & df.valid]
            rec["kadd3_instances"] = int(k.instance.nunique())
            rec["label"] = KADD_LABEL if 2 * rec["kadd3_instances"] < len(h) else ""
        else:
            rec["label"] = ""
        refused = df[(df.dataset == ds) & (df.model == model) & df.status.str.startswith("refused")]
        rec["refused_games"] = int(refused.instance.nunique())
        rec["evaluable"] = rec["refused_games"] <= 3
        rows.append(rec)
    out = pd.DataFrame(rows)
    out.attrs["e3_svm_tail_gt4_range"] = (lo_e3, hi_e3)
    return out


def spearman_table(pi, paired, games):
    import pandas as pd
    from scipy.stats import spearmanr

    rows = []
    for (ds, model), g in pi.groupby(["dataset", "model"]):
        pr = paired[(paired.dataset == ds) & (paired.model == model) & (paired.rule == "hybrid") & paired.is_best]
        if not len(pr) or not len(games):
            continue
        best = str(pr.iloc[0].baseline).replace("best: ", "")
        h = g[(g.method == "hybrid") & (g.budget_tag == "hybrid")].set_index("instance").nmse
        b = g[(g.method == best) & (g.budget_tag == "hybrid")].set_index("instance").nmse
        j = pd.concat([h.rename("h"), b.rename("b")], axis=1, join="inner").dropna()
        lr = np.log10(np.maximum(j.b, 1e-16) / np.maximum(j.h, 1e-16))
        gg = games[(games.dataset == ds) & (games.model == model)].set_index("instance").tail_gt4
        jj = pd.concat([lr.rename("lr"), gg.rename("t")], axis=1, join="inner").dropna()
        rho = float(spearmanr(jj.t, jj.lr).statistic) if len(jj) >= 3 else np.nan
        rows.append(dict(dataset=ds, model=model, best=best, n=len(jj), spearman_tail_gt4_vs_log10_ratio=rho))
    return pd.DataFrame(rows)


def spearman_by_family(pi, paired, games):
    """Per family, over the games of its three settings (each instance paired
    with its own setting's best baseline).  Descriptive only; the per-setting values are reported
    next to it."""
    import pandas as pd
    from scipy.stats import spearmanr

    rows = []
    for model in sorted(pi.model.unique()):
        parts = []
        for ds in sorted(pi[pi.model == model].dataset.unique()):
            g = pi[(pi.dataset == ds) & (pi.model == model)]
            pr = paired[(paired.dataset == ds) & (paired.model == model) & (paired.rule == "hybrid") & paired.is_best]
            if not len(pr) or not len(games):
                continue
            best = str(pr.iloc[0].baseline).replace("best: ", "")
            h = g[(g.method == "hybrid") & (g.budget_tag == "hybrid")].set_index("instance").nmse
            b = g[(g.method == best) & (g.budget_tag == "hybrid")].set_index("instance").nmse
            j = pd.concat([h.rename("h"), b.rename("b")], axis=1, join="inner").dropna()
            lr = np.log10(np.maximum(j.b, 1e-16) / np.maximum(j.h, 1e-16))
            gg = games[(games.dataset == ds) & (games.model == model)].set_index("instance").tail_gt4
            parts.append(pd.concat([lr.rename("lr"), gg.rename("t")], axis=1, join="inner").dropna())
        if parts:
            jj = pd.concat(parts)
            rho = float(spearmanr(jj.t, jj.lr).statistic) if len(jj) >= 3 else np.nan
            rows.append(dict(dataset="all (family)", model=model, best="own setting's best", n=len(jj),
                             spearman_tail_gt4_vs_log10_ratio=rho))
    return pd.DataFrame(rows)


def measured_calls(pi):
    """Calls to reach the median nmse targets on MEASURED budgets only (no
    interpolation), every method charged its distinct coalitions (median over instances of the
    seed-averaged n_distinct), nmse clipped at 1e-16; the ratio best-baseline calls / hybrid calls;
    an entry is censored when the largest baseline budget of the setting is below twice the calls.
    (``e3_summarize.calls_table`` interpolates on smooth segments; it is kept in
    calls_to_target.csv, labelled.)"""
    import pandas as pd

    import e3_summarize as S3

    d = pi.assign(c=np.maximum(pi.nmse, 1e-16))
    d = d[(d.kind == "baseline") | (d.budget_tag == d.method)]
    cv = d.groupby(["dataset", "n", "model", "method", "kind", "budget_tag"]).agg(
        distinct=("n_distinct", "median"), med=("c", "median")).reset_index()
    per, ratio = [], []
    for (ds, n, model), cur in cv.groupby(["dataset", "n", "model"]):
        maxb = float(cur[cur.kind == "baseline"].distinct.max()) if (cur.kind == "baseline").any() else np.nan
        for tau in S3.TARGETS:
            calls = {}
            for (method, kind), g in cur.groupby(["method", "kind"]):
                ok = g[g.med <= tau * (1 + 1e-12)]
                c = float(ok.distinct.min()) if len(ok) else np.nan
                calls[method] = (kind, c)
                per.append(dict(dataset=ds, n=n, model=model, method=method, kind=kind, target=tau, calls=c,
                                max_distinct=float(g.distinct.max()), max_baseline_distinct=maxb,
                                censored=bool(np.isfinite(c) and maxb < 2 * c)))
            bases = {m: c for m, (k, c) in calls.items() if k == "baseline" and np.isfinite(c)}
            best = min(bases, key=bases.get) if bases else ""
            hyb = calls.get("hybrid", ("rule", np.nan))[1]
            bc = bases.get(best, np.nan)
            ratio.append(dict(dataset=ds, n=n, model=model, target=tau, hybrid_calls=hyb, best_baseline=best,
                              best_baseline_calls=bc, ratio_best_baseline_over_hybrid=bc / hyb if np.isfinite(hyb) else np.nan,
                              max_baseline_distinct=maxb,
                              censored=bool(np.isfinite(hyb) and maxb < 2 * hyb)))
    return pd.DataFrame(per), pd.DataFrame(ratio)


def seconds_table(df):
    d = df[df.valid & ~df.status.str.startswith("ok:same_run_as_")]
    agg = d.groupby(["dataset", "model", "method", "budget", "threads"]).agg(
        n=("instance", "size"), seconds=("seconds", "median"), seconds_model=("seconds_model", "median"),
        seconds_estimator=("seconds_estimator", "median"), seconds_min=("seconds", "min"), seconds_max=("seconds", "max"))
    return agg.reset_index()


def cell_extras(pi, cells):
    """Median nmse (usual median; column name kept) and relative error next to E2's cell table."""
    lm = pi.groupby(["dataset", "model", "budget_tag", "method"]).nmse.apply(usual_median).rename("lmedian_nmse")
    out = cells.merge(lm.reset_index(), on=["dataset", "model", "budget_tag", "method"], how="left")
    out["lmedian_rel_err"] = np.sqrt(out.lmedian_nmse)
    return out


def fmt(x, nd=2):
    return "" if not np.isfinite(x) else f"{x:.{nd}e}"


def write_summary(results, head, paired, ct, sp, df, attrs, cr=None) -> str:
    lines = ["# Item C (benchmark E4): black-box models at n = 30, 79, 101", "",
             f"Ratio orientation: {ORIENT}. Floor 1e-16 (sensitivity 1e-12). Verdict: bootstrap 95% interval "
             "of the median log10 ratio over the 30 instances above 0 'better', below 0 'worse', otherwise "
             "'not distinguished'. Relative error = sqrt(nmse); medians are "
             "the usual medians. Seeds averaged within an instance.", "",
             "## Primary outcome: hybrid against the best baseline at the hybrid's budget", "",
             "| data set | n | model | hybrid budget | hybrid nmse (rel. err.) | best baseline | its nmse (rel. err.) "
             "| median log10 ratio [95% CI] | verdict | won/tied/lost | Holm p | median tail_gt4 | label |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in head.itertuples():
        lab = "; ".join(x for x in [getattr(r, "label", ""), "near-additive" if r.near_additive else "",
                                    "" if r.evaluable else "not evaluable"] if x)
        lines.append(f"| {r.dataset} | {r.n} | {r.model} | {r.hybrid_budget} | {fmt(r.hybrid_lmedian_nmse)} "
                     f"({fmt(r.hybrid_rel_err, 1)}) | {getattr(r, 'best', '')} | {fmt(getattr(r, 'best_lmedian_nmse', np.nan))} "
                     f"({fmt(getattr(r, 'best_rel_err', np.nan), 1)}) | {getattr(r, 'median_log10_ratio', np.nan):.2f} "
                     f"[{getattr(r, 'ci_lo', np.nan):.2f}, {getattr(r, 'ci_hi', np.nan):.2f}] | {getattr(r, 'verdict', 'n/a')} "
                     f"| {getattr(r, 'frac_won', np.nan):.2f}/{getattr(r, 'frac_tied', np.nan):.2f}/{getattr(r, 'frac_lost', np.nan):.2f} "
                     f"| {getattr(r, 'sign_p_holm', np.nan):.2g} | {fmt(getattr(r, 'median_tail_gt4', np.nan))} | {lab} |")
    v = head.get("verdict", [])
    nb, nw, nd = (int((v == k).sum()) if len(head) else 0 for k in ("better", "worse", "not distinguished"))
    rng = (head.median_log10_ratio.min(), head.median_log10_ratio.max()) if "median_log10_ratio" in head else (np.nan, np.nan)
    lines += ["", f"Across the {len(head)} settings: the hybrid was more accurate than the best baseline in {nb}, "
              f"less accurate in {nw}, not distinguished in {nd}; per-setting median log10 ratios from {rng[0]:.2f} "
              f"to {rng[1]:.2f}. Three data sets: too few data sets for an interval.",
              f"E3 svm range of the per-setting median tail_gt4: {attrs[0]:.2e} to {attrs[1]:.2e}; a setting below "
              "its lower end is labelled near-additive.", "",
              "The block-additive network has no interactions across blocks; it is not a statement about neural "
              "networks in general. Seconds of heavy units were measured with 8 threads and are not comparable "
              "with single-thread seconds.", "",
              "## Secondary: every rule at its own budget against the best baseline", "",
              "| data set | model | rule | baseline | median log10 ratio [95% CI] | verdict |", "|---|---|---|---|---|---|"]
    sec = paired[(paired.is_best | (paired.baseline == "ffd_rd (own budget)"))]
    for r in sec.itertuples():
        lines.append(f"| {r.dataset} | {r.model} | {r.rule} | {r.baseline} | {r.median_log10_ratio:.2f} "
                     f"[{r.ci_lo:.2f}, {r.ci_hi:.2f}] | {verdict(r.ci_lo, r.ci_hi)} |")
    st = df.status
    lines += ["", "## Failed, skipped or refused calls", "",
              f"failed (timeout/error): {int(st.map(L.common().is_failed).sum())}; refused: "
              f"{int(st.str.startswith('refused').sum())}; skipped: "
              + ", ".join(f"{k} {v}" for k, v in st[st.str.startswith('skipped')].value_counts().items()), "",
              "## Calls to target (measured budgets only, distinct coalitions; censored where the largest "
              "baseline budget is below twice the calls)", "",
              f"{int(ct.censored.sum()) if 'censored' in ct else 0} censored entries; see calls_measured.csv and "
              "calls_ratio.csv (best-baseline calls / hybrid calls). calls_to_target.csv (interpolated, e3_summarize "
              "convention) is additional.", "",
              "## Spearman (descriptive): tail_gt4 against the per-instance log10 ratio of the primary comparison", ""]
    for r in sp.itertuples():
        lines.append(f"- {r.dataset} {r.model} (best {r.best}, {r.n} games): {r.spearman_tail_gt4_vs_log10_ratio:.2f}")
    lines += ["", "## Notes", "", "(none)", ""]
    text = "\n".join(lines) + "\n"
    L.write_atomic(os.path.join(results, "summary.md"), text)
    return text


def write_tex(results, head) -> None:
    rows = [r"\begin{tabular}{llrrllrl}", r"\toprule",
            r"data set & model & $n$ & budget & hybrid nmse & best baseline & $\log_{10}$ ratio [95\% CI] & verdict \\",
            r"\midrule"]
    for r in head.itertuples():
        rows.append(f"{r.dataset.replace('_', ' ')} & {r.model.replace('_', ' ')} & {r.n} & {r.hybrid_budget} & "
                    f"{fmt(r.hybrid_lmedian_nmse, 1)} & {getattr(r, 'best', '')} & "
                    f"{getattr(r, 'median_log10_ratio', np.nan):.2f} [{getattr(r, 'ci_lo', np.nan):.2f}, "
                    f"{getattr(r, 'ci_hi', np.nan):.2f}] & {getattr(r, 'verdict', '')} \\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    L.write_atomic(os.path.join(results, "table_c.tex"), "\n".join(rows) + "\n")


def figure(results, cv) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    settings = list(cv.groupby(["dataset", "model"]).groups)
    if not settings:
        return ""
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), squeeze=False)
    for ax, (ds, model) in zip(axes.T.ravel(), sorted(settings, key=lambda s: (s[1], L.DATASETS[s[0]]))):
        g = cv[(cv.dataset == ds) & (cv.model == model)]
        for m, gm in g[g.kind == "baseline"].groupby("method"):
            gm = gm.drop_duplicates("budget").sort_values("budget")
            ax.plot(gm.budget, gm.med, lw=1, label=m)
        r = g[g.kind != "baseline"]
        r = r[r.method == r.budget_tag]
        ax.scatter(r.budget, r.med, c="k", s=18, zorder=3)
        for t in r.itertuples():
            ax.annotate(t.method, (t.budget, t.med), fontsize=6, xytext=(2, 2), textcoords="offset points")
        ax.set(xscale="log", yscale="log", title=f"{ds} (n={L.DATASETS[ds]}), {model}", xlabel="distinct coalitions")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("median nmse")
    axes[0, 0].legend(fontsize=5, frameon=False)
    fig.tight_layout()
    path = os.path.join(results, "fig_c_curves.pdf")
    fig.savefig(path)
    plt.close(fig)
    return path


def analyze(results: str = L.RESULTS) -> dict:
    import e2_summarize as S
    import e3_summarize as S3

    rng = np.random.default_rng(12345)
    df, games = load(results)
    pi = S.per_instance(df)
    att = S.attempted(df)
    cells = cell_extras(pi, S.cell_table(pi, att, rng))
    paired, fixed = S.paired_table(pi, att, rng)
    paired["verdict"] = [verdict(a, b) for a, b in zip(paired.ci_lo, paired.ci_hi)]
    paired["about_equal_descriptive"] = paired.median_log10_ratio.abs() <= LOG2
    cv = S3.curves(pi)
    ct = S3.calls_table(cv)
    if len(ct):
        ct["censored"] = (ct.kind == "baseline") & np.isfinite(ct.calls) & (ct.max_budget < 2 * ct.calls)
        ct["note"] = "additional: e3_summarize convention (nominal budgets, log-log interpolation)"
    cm, cr = measured_calls(pi)
    head = headline(pi, paired, games, df)
    sp = spearman_table(pi, paired, games)
    if len(sp):
        import pandas as pd

        sp = pd.concat([sp, spearman_by_family(pi, paired, games)], ignore_index=True)
    secs = seconds_table(df)
    for name, t in (("cells", cells), ("paired", paired), ("calls_to_target", ct), ("headline", head),
                    ("spearman", sp), ("seconds", secs), ("calls_measured", cm), ("calls_ratio", cr)):
        L.write_atomic(os.path.join(results, f"{name}.csv"), t.to_csv(index=False))
    write_summary(results, head, paired, cm, sp, df, head.attrs.get("e3_svm_tail_gt4_range", (np.nan, np.nan)), cr)
    write_tex(results, head)
    fig = figure(results, cv)
    print(f"[analyze] {len(df)} rows, {len(head)} settings -> summary.md, headline.csv, paired.csv, cells.csv, "
          f"calls_to_target.csv, spearman.csv, seconds.csv, table_c.tex" + (", fig_c_curves.pdf" if fig else ""))
    return dict(headline=head, paired=paired, cells=cells, calls=ct, fixed=fixed)


if __name__ == "__main__":
    analyze(sys.argv[1] if len(sys.argv) > 1 else L.RESULTS)
