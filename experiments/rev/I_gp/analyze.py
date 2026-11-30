#!/usr/bin/env python
"""Analysis of item I; re-runnable from the
unit files (run collect.py first).

    python experiments/rev/I_gp/analyze.py

Ratio orientation: log10(nmse of the comparator / nmse of the rule under
test), as ``e2_summarize.compare``:
  d_H = log10(nmse_ShaplEIG / nmse_hybrid)            positive: the hybrid is more accurate
  d_B = log10(nmse_ShaplEIG / nmse_best other baseline) positive: the best other baseline is more accurate
Verdict per setting from the bootstrap 95 % interval of the median over instances: entirely above 0,
entirely below 0, otherwise "not distinguished".  Floor 1e-16 (1e-12 as sensitivity).  Hybrid and
baseline errors are the stored rows ("against the stored E3 pool"); the best other baseline is the one
of the stored ``paired.csv`` (rule hybrid, is_best).  Headline: the 12 settings with mlp, knn, svm.

Outputs under ``results/``: ``report.md``, ``table_gp.csv``, ``table_gp.tex``, ``table_gp_e2.csv`` (tier
C), ``fig_gp_curves.pdf`` (tier B, if present), ``becomes_best.csv``.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gp_common as G  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import e2_summarize as S  # noqa: E402  (experiments/ is on sys.path through gp_common)

FLOOR = S.FLOOR
SENS_FLOOR = 1e-12
MAX_FAILED = 3
SEED = 20261114


def verdict(lo: float, hi: float, above: str, below: str) -> str:
    if np.isfinite(lo) and lo > 0:
        return above
    if np.isfinite(hi) and hi < 0:
        return below
    return "not distinguished"


def load_merged(path: str) -> pd.DataFrame:
    d = pd.read_csv(path, low_memory=False)
    for c, v in S.NEW_COLUMNS.items():
        if c not in d.columns:
            d[c] = v
    d["status"] = d["status"].astype(str)
    d["warnings"] = d["warnings"].astype(object).where(d["warnings"].notna(), "").astype(str)
    d["valid"] = d.status.str.startswith("ok") & np.isfinite(pd.to_numeric(d.nmse, errors="coerce"))
    return d


def setting_rows(df: pd.DataFrame, paired: pd.DataFrame, datasets: dict, models: list[str], rng) -> pd.DataFrame:
    """One row per (dataset, model) at the hybrid budget."""
    pi = S.per_instance(df)
    raw = df[(df.method == G.METHOD)]
    out = []
    for ds, n in datasets.items():
        for model in models:
            g = pi[(pi.dataset == ds) & (pi.model == model) & (pi.budget_tag == "hybrid")]
            hyb = g[g.method == "hybrid"].set_index("instance").nmse
            sei = g[g.method == G.METHOD].set_index("instance")
            pb = paired[(paired.dataset == ds) & (paired.model == model) & (paired.rule == "hybrid") & paired.is_best]
            best = pb.baseline.iloc[0].replace("best: ", "") if len(pb) else ""
            bst = g[g.method == best].set_index("instance").nmse if best else pd.Series(dtype=float)
            r = raw[(raw.dataset == ds) & (raw.model == model) & raw.budget_tag.astype(str).str.split("|").map(
                lambda t: "hybrid" in t)]
            # .loc with a plain boolean array: on a setting without ShaplEIG rows (real_estate, not run)
            # indexing with an empty Series would select columns and drop `instance`
            failed_inst = sorted(set(r.loc[r.status.astype(str).str.startswith(("timeout", "error")).values.astype(bool)
                                           ].instance) - set(sei.index))
            dh = S.compare(hyb, sei.nmse, rng)
            db = S.compare(bst, sei.nmse, rng) if best else {}
            # finite: boot_median drops inf; 1e100, not 1e300, so that 1e300 / 1e-16 cannot overflow to inf
            # (an inf would drop the failed calls instead of counting them as losses)
            fail = pd.Series(1e100, index=failed_inst, dtype=float)
            dh_fail = S.compare(hyb, pd.concat([sei.nmse, fail]), rng)
            row = dict(dataset=ds, n=n, model=model, headline=model in G.HEADLINE_MODELS, best_baseline=best,
                       n_instances_shapleig=len(sei), n_failed=len(failed_inst),
                       incomplete=len(failed_inst) > MAX_FAILED, n_seeds_median=float(sei.n_seeds.median()) if len(sei) else np.nan,
                       med_nmse_hybrid=float(hyb.median()) if len(hyb) else np.nan,
                       med_nmse_shapleig=float(sei.nmse.median()) if len(sei) else np.nan,
                       med_nmse_best=float(bst.median()) if len(bst) else np.nan)
            for k in ("hybrid", "shapleig", "best"):
                row[f"med_sqrt_nmse_{k}"] = float(np.sqrt(row[f"med_nmse_{k}"])) if np.isfinite(row[f"med_nmse_{k}"]) else np.nan
            row.update({f"dH_{k}": dh[k] for k in ("n_pairs", "median_log10_ratio", "ci_lo", "ci_hi", "frac_won",
                                                    "frac_tied", "frac_lost", "sign_p", "bound")})
            row["dH_verdict"] = verdict(dh["ci_lo"], dh["ci_hi"], "hybrid better", "hybrid worse")
            row["dH_floor_1e-12"] = S.compare(hyb, sei.nmse, rng, SENS_FLOOR)["median_log10_ratio"]
            row["dH_seed0"] = S.compare(hyb, sei.nmse_seed0, rng)["median_log10_ratio"] if len(sei) else np.nan
            row["dH_failed_as_losses"] = dh_fail["median_log10_ratio"]
            if db:
                row.update({f"dB_{k}": db[k] for k in ("n_pairs", "median_log10_ratio", "ci_lo", "ci_hi", "frac_won",
                                                        "frac_tied", "frac_lost", "sign_p")})
                row["dB_verdict"] = verdict(db["ci_lo"], db["ci_hi"], "best baseline better", "ShaplEIG better")
                row["dB_floor_1e-12"] = S.compare(bst, sei.nmse, rng, SENS_FLOOR)["median_log10_ratio"]
            ok = r.loc[r.status.astype(str).str.startswith("ok").values.astype(bool)]
            row.update(sec_median=float(ok.seconds.median()) if len(ok) else np.nan,
                       sec_p90=float(ok.seconds.quantile(0.9)) if len(ok) else np.nan,
                       sec_max=float(ok.seconds.max()) if len(ok) else np.nan,
                       hybrid_sec_median=float(g[g.method == "hybrid"].seconds.median()) if len(hyb) else np.nan,
                       best_sec_median=float(g[g.method == best].seconds.median()) if best else np.nan,
                       gp_fit_failed_calls=int((pd.to_numeric(r.gp_fit_failed, errors="coerce") > 0).sum())
                       if "gp_fit_failed" in r else 0,
                       budget_flags=int((pd.to_numeric(r.n_distinct, errors="coerce") != pd.to_numeric(r.budget, errors="coerce")).sum()))
            out.append(row)
    t = pd.DataFrame(out)
    if len(t):
        t["dH_sign_p_holm"] = S.holm(t.dH_sign_p.values)
        if "dB_sign_p" in t:
            t["dB_sign_p_holm"] = S.holm(t.dB_sign_p.values)
    return t


def headline(t: pd.DataFrame) -> dict:
    h = t[t.headline & ~t.incomplete & (t.n_instances_shapleig > 0)]
    out = dict(n_settings=len(h), excluded_incomplete=int((t.headline & t.incomplete).sum()))
    for col in ("dH_verdict", "dB_verdict"):
        if col in h:
            out[col] = h[col].value_counts().to_dict()
    out["dH_point_median_below_0"] = int((h.dH_median_log10_ratio < 0).sum())
    out["hybrid_worse_settings"] = [f"{a} {b}" for a, b in zip(t[t.dH_verdict == "hybrid worse"].dataset,
                                                                t[t.dH_verdict == "hybrid worse"].model)]
    out["negative_median_not_distinguished"] = [
        f"{a} {b}" for a, b, v, m in zip(t.dataset, t.model, t.dH_verdict, t.dH_median_log10_ratio)
        if v == "not distinguished" and m < 0]
    return out


def fmt(x, nd=2) -> str:
    return "" if not np.isfinite(x) else f"{x:.{nd}f}"


def sci(x) -> str:
    return "" if not np.isfinite(x) else f"{x:.1e}"


def write_tex(t: pd.DataFrame, path: str) -> None:
    lines = [r"% median log10(nmse ShaplEIG / nmse hybrid) and log10(nmse ShaplEIG / nmse best other baseline);",
             r"% positive: the hybrid (resp. the best other baseline) is more accurate; 95% bootstrap interval",
             r"\begin{tabular}{rlllrr}", r"\toprule",
             r"$n$ & model & $d_H$ [CI] & $d_B$ [CI] & s/call (med) & s/call (max)\\", r"\midrule"]
    for _, r in t.iterrows():
        lines.append(f"{r.n} & {r.model} & {fmt(r.dH_median_log10_ratio)} [{fmt(r.dH_ci_lo)}, {fmt(r.dH_ci_hi)}] & "
                     f"{fmt(r.get('dB_median_log10_ratio', np.nan))} [{fmt(r.get('dB_ci_lo', np.nan))}, "
                     f"{fmt(r.get('dB_ci_hi', np.nan))}] & {fmt(r.sec_median, 0)} & {fmt(r.sec_max, 0)}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    G.write_atomic(path, ("\n".join(lines) + "\n").encode())


def report(t: pd.DataFrame, h: dict, t2: pd.DataFrame | None, extra: list[str]) -> str:
    L = ["# Item I: ShaplEIG against the hybrid rule (E3, hybrid budget)", "",
         "Orientation: d_H = log10(nmse ShaplEIG / nmse hybrid) (positive: hybrid more accurate); "
         "d_B = log10(nmse ShaplEIG / nmse best other baseline) (positive: best other baseline more accurate). "
         "Verdict by the bootstrap 95 % interval of the median over instances. Baselines against the stored E3 pool.",
         "", "## Headline (12 settings: mlp, knn, svm)", "", f"`{h}`", ""]
    if h.get("hybrid_worse_settings"):
        L += [f"**The hybrid is less accurate than ShaplEIG in: {', '.join(h['hybrid_worse_settings'])}.** "
              "The article's comparison with ShaplEIG does not hold in these settings.", ""]
    if h.get("negative_median_not_distinguished"):
        L += [f"Not distinguished with a negative point median: {', '.join(h['negative_median_not_distinguished'])}.", ""]
    cols = ["n", "model", "med_nmse_hybrid", "med_sqrt_nmse_hybrid", "med_nmse_shapleig", "med_sqrt_nmse_shapleig",
            "best_baseline", "med_nmse_best", "dH_median_log10_ratio", "dH_ci_lo", "dH_ci_hi", "dH_verdict",
            "dB_median_log10_ratio", "dB_ci_lo", "dB_ci_hi", "dB_verdict", "dH_sign_p_holm", "n_instances_shapleig",
            "n_failed", "sec_median", "sec_max"]
    L += ["## All 20 settings", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in t.iterrows():
        L.append("| " + " | ".join(sci(r[c]) if isinstance(r.get(c), float) and "nmse" in c else
                                   (fmt(r[c]) if isinstance(r.get(c), float) else str(r.get(c, ""))) for c in cols) + " |")
    if t2 is not None and len(t2):
        L += ["", "## Tier C (E2 trees n = 12..15, 1 seed; against the stored E2 pool)", "", "```",
              t2[["dataset", "model", "dH_median_log10_ratio", "dH_ci_lo", "dH_ci_hi", "dH_verdict"]].to_string(index=False),
              "```"]
    L += ["", *extra]
    return "\n".join(L) + "\n"


def becomes_best(df: pd.DataFrame, rng) -> pd.DataFrame:
    pi = S.per_instance(df)
    att = S.attempted(df)
    paired, _ = S.paired_table(pi, att, rng)
    return paired[paired.is_best & (paired.baseline == f"best: {G.METHOD}")]


def curves_figure(df: pd.DataFrame, path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [(ds, m) for ds in ("bike_sharing", "breast_cancer") for m in ("mlp", "knn", "svm")]
    fig, axes = plt.subplots(2, 3, figsize=(10, 6), sharex=False)
    for ax, (ds, m) in zip(axes.flat, panels):
        g = df[(df.dataset == ds) & (df.model == m) & df.valid]
        for meth, style in ((G.METHOD, "-o"), ("hybrid", "s"), ("KernelSHAP", "--")):
            s = g[g.method == meth].groupby("budget").nmse.median()
            if len(s):
                ax.loglog(s.index, s.values, style, label=meth, ms=3, lw=1)
        ax.set_title(f"{ds} {m}", fontsize=9)
        ax.set_xlabel("distinct coalitions", fontsize=8)
    axes.flat[0].set_ylabel("median nmse")
    axes.flat[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> int:
    rng = np.random.default_rng(SEED)
    path = os.path.join(G.RESULTS, "merged_e3_rows.csv")
    if not os.path.exists(path):
        raise SystemExit("no merged rows: run collect.py after tier A units have finished")
    df = load_merged(path)
    paired = pd.read_csv(os.path.join(G.E3_RESULTS, "paired.csv"))
    t = setting_rows(df, paired, G.E3_DATASETS, G.E3_MODELS, rng)
    G.write_atomic(os.path.join(G.RESULTS, "table_gp.csv"), t.to_csv(index=False).encode())
    write_tex(t, os.path.join(G.RESULTS, "table_gp.tex"))
    h = headline(t)
    extra = []
    bb = becomes_best(df, rng)
    G.write_atomic(os.path.join(G.RESULTS, "becomes_best.csv"), bb.to_csv(index=False).encode())
    extra.append(f"ShaplEIG becomes the best baseline at {len(bb)} (setting, budget) cells (becomes_best.csv).")
    if "tier" in df and (df.tier == "B").any():
        curves_figure(df, os.path.join(G.RESULTS, "fig_gp_curves.pdf"))
        extra.append("Tier B curves: fig_gp_curves.pdf.")
    t2 = None
    p2 = os.path.join(G.RESULTS, "merged_e2_rows.csv")
    if os.path.exists(p2):
        d2 = load_merged(p2)
        t2 = setting_rows(d2, pd.read_csv(os.path.join(G.E2_RESULTS, "paired.csv")), G.E2_DATASETS, G.E2_MODELS, rng)
        G.write_atomic(os.path.join(G.RESULTS, "table_gp_e2.csv"), t2.to_csv(index=False).encode())
    G.write_atomic(os.path.join(G.RESULTS, "report.md"), report(t, h, t2, extra).encode())
    print(h)
    return 0


if __name__ == "__main__":
    sys.exit(main())
