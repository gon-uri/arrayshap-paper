#!/usr/bin/env python
"""Analysis of item F. Re-runnable from the files
of ``collect.py``; nothing is read from the units except the methods/live JSON for estimates.

    python experiments/rev/F_media/analyze.py [--results DIR] [--units DIR] [--families f1_text ...]

Ratio orientation everywhere: log10(nmse of the comparator / nmse of the rule under test) (positive: the
rule is more accurate), as ``e2_summarize.paired_table``. Floor 1e-16 (primary), 1e-12 (sensitivity).
Outputs (in ``--results``): cells.csv, paired.csv, primary.csv, recovery.csv, pairs.csv,
check_calibration.csv, spectrum.csv, curves.csv, calls_to_target.csv, noise_floor.csv, seed_spread.csv,
summary.md, table_f.tex, fig_f_curves.pdf (when matplotlib is available).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from math import comb, factorial

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fcommon as F  # noqa: E402

sys.path.insert(0, F.EXP)
RNG_SEED = 12345
TARGETS = (1e-2, 1e-3)
FAMILY_OF = {(f["dataset"]): k for k, f in F.FAMILIES.items()}


def family_of_row(ds: str) -> str:
    return FAMILY_OF.get(ds, ds)


def verdict(lo: float, hi: float, fam: str) -> str:
    if fam.startswith("f2"):
        return "no test (F2: named examples only)"
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "n/a"
    if lo > 0:
        return "better"
    if hi < 0:
        return "worse"
    return "not distinguished"


def shapley_weight_sq_sum(n: int) -> float:
    """sum_i sum_S c_i(S)^2 for the exact Shapley weights c (each player: +w(s) on v(S+i), -w(s) on v(S))."""
    w = [factorial(s) * factorial(n - s - 1) / factorial(n) for s in range(n)]
    return n * 2.0 * sum(comb(n - 1, s) * w[s] ** 2 for s in range(n))


def value_metrics(est, exact, top: int = 3) -> dict:
    from scipy.stats import spearmanr
    est, exact = np.asarray(est, float), np.asarray(exact, float)
    ox, oe = np.argsort(-np.abs(exact), kind="stable"), np.argsort(-np.abs(est), kind="stable")
    big = np.abs(exact) >= 0.1 * np.abs(exact).max()
    nrm = float(np.sum(exact ** 2))
    return dict(top3_overlap=int(len(set(ox[:top]) & set(oe[:top]))), top_player_same=bool(ox[0] == oe[0]),
                spearman=float(spearmanr(est, exact).statistic),
                sign_agreement=float(np.mean(np.sign(est[big]) == np.sign(exact[big]))),
                nmse=float(np.sum((est - exact) ** 2) / nrm) if nrm > 0 else float("nan"))


def load_json(p):
    with open(p) as fh:
        return json.load(fh)


def analyze(results: str = F.RESULTS, units: str = F.UNITS, families=None, figure: bool = True) -> dict:
    import pandas as pd

    import e2_summarize as S
    rows_p = os.path.join(results, "all_rows.csv")
    df = pd.read_csv(rows_p)
    for c, v in S.NEW_COLUMNS.items():
        if c not in df.columns:
            df[c] = v
    df["status"] = df["status"].astype(str)
    df["warnings"] = df["warnings"].astype(object).where(df["warnings"].notna(), "").astype(str)
    df["valid"] = df.status.str.startswith("ok") & np.isfinite(df.nmse)
    if families:
        df = df[df.family.isin(families)]
    rng = np.random.default_rng(RNG_SEED)
    pi = S.per_instance(df)
    att = S.attempted(df)
    cells = S.cell_table(pi, att, rng)
    paired, _ = S.paired_table(pi, att, rng)
    cells["family"] = cells.dataset.map(family_of_row)
    cells["median_sqrt_nmse"] = np.sqrt(cells.median_nmse)
    paired["family"] = paired.dataset.map(family_of_row)
    F.write_csv_atomic(os.path.join(results, "cells.csv"), cells)
    F.write_csv_atomic(os.path.join(results, "paired.csv"), paired)
    games = pd.read_csv(os.path.join(results, "games.csv")) if os.path.exists(os.path.join(results, "games.csv")) \
        else pd.DataFrame()
    checks = pd.read_csv(os.path.join(results, "checks.csv")) if os.path.exists(os.path.join(results, "checks.csv")) \
        else pd.DataFrame()
    val = load_json(os.path.join(results, "validation.json")) if os.path.exists(os.path.join(results, "validation.json")) else {}

    # ---------------------------------------------------------------- P1 primary
    prim = []
    hyb = pi[(pi.method == "hybrid") & (pi.budget_tag == "hybrid")]
    for _, r in paired[(paired.rule == "hybrid") & paired.is_best].iterrows():
        fam = family_of_row(r.dataset)
        best = str(r.baseline).replace("best: ", "")
        h = hyb[hyb.dataset == r.dataset]
        prim.append(dict(family=fam, label=F.FAMILY_LABEL.get(fam, fam), n=int(r.n), games=int(r.n_pairs),
                         hybrid_budget=int(r.budget_min), best_baseline=best,
                         median_log10_best_over_hybrid=r.median_log10_ratio, ci_lo=r.ci_lo, ci_hi=r.ci_hi,
                         bound=r.bound, sensitivity_floor_1e12=r.get("ratio_floor_1e-12", np.nan),
                         hybrid_median_nmse=r.rule_median_nmse, hybrid_median_sqrt_nmse=np.sqrt(r.rule_median_nmse),
                         best_median_nmse=r.base_median_nmse, best_median_sqrt_nmse=np.sqrt(r.base_median_nmse),
                         frac_won=r.frac_won, frac_tied=r.frac_tied, frac_lost=r.frac_lost, sign_p=r.sign_p,
                         sign_p_holm=r.sign_p_holm, verdict=verdict(r.ci_lo, r.ci_hi, fam),
                         n_hybrid_games=int(len(h))))
    primary = pd.DataFrame(prim)
    F.write_csv_atomic(os.path.join(results, "primary.csv"), primary)

    # ---------------------------------------------------------------- S2 rule against rule
    s2 = []
    for ds, g in pi.groupby("dataset"):
        r = g[(g.method == "hybrid") & (g.budget_tag == "hybrid")].set_index("instance")
        for other in ("hermite(2,2)", "simpson_oa", "ffd_rd"):
            o = g[(g.method == other) & (g.budget_tag == other)].set_index("instance")
            if len(o) and len(r):
                c = S.compare(r.nmse, o.nmse, np.random.default_rng(RNG_SEED))
                s2.append(dict(family=family_of_row(ds), comparator=other, comparator_budget=int(o.budget.median()),
                               **c))
    s2 = pd.DataFrame(s2)

    # ---------------------------------------------------------------- S3 curves and calls to target
    v = df[df.valid]
    curves = v.groupby(["family", "method", "kind", "budget"], as_index=False).agg(
        median_nmse=("nmse", "median"), median_distinct=("n_distinct", "median"), rows=("nmse", "size"))
    curves["median_sqrt_nmse"] = np.sqrt(curves.median_nmse)
    F.write_csv_atomic(os.path.join(results, "curves.csv"), curves)
    ctt = []
    for (fam, method), g in curves.groupby(["family", "method"]):
        g = g.sort_values("median_distinct")
        for tgt in TARGETS:
            hit = g[g.median_nmse <= tgt]
            ctt.append(dict(family=fam, method=method, target=tgt,
                            calls=float(hit.median_distinct.iloc[0]) if len(hit) else np.nan,
                            censored=not len(hit), largest_measured=float(g.median_distinct.max())))
    F.write_csv_atomic(os.path.join(results, "calls_to_target.csv"), pd.DataFrame(ctt))

    # ---------------------------------------------------------------- S4 spectrum
    spec = pd.DataFrame()
    if len(games):
        cols = [c for c in games.columns if c.startswith(("div_share_", "tail_gt", "walsh_odd_share_"))]
        spec = games.groupby("family")[cols].median().reset_index()
        F.write_csv_atomic(os.path.join(results, "spectrum.csv"), spec)

    # ---------------------------------------------------------------- P2 recovery, pairs, S1, S5, S6, S7
    rec_rows, pair_rows, s1_rows, spread_rows, nf_rows, s7_rows = [], [], [], [], [], []
    best_of = {r.family: r.best_baseline for r in primary.itertuples()}
    hyb_nmse = {(family_of_row(r.dataset), int(r.instance)): r.nmse for r in hyb.itertuples()}
    for _, gi in games.iterrows() if len(games) else []:
        fam, g = gi.family, int(gi.instance)
        n = int(gi.n)
        stem = F.game_stem(fam, g)
        exact = np.array([gi[f"phi_{i}"] for i in range(n)], dtype=float)
        mp, lp = os.path.join(units, "methods", f"{stem}.json"), os.path.join(units, "live", f"{stem}.json")
        m = load_json(mp) if os.path.exists(mp) else None
        lv = load_json(lp) if os.path.exists(lp) else None
        if m is not None:
            rec_rows.append(dict(family=fam, instance=g, estimator="hybrid (raw)", seed=g,
                                 **value_metrics(m["hybrid_raw"], exact)))
            b = best_of.get(fam)
            for key, est in m["baseline_estimates_at_hybrid_budget"].items():
                name, s = key.split("|")
                if name == b and isinstance(est, list):
                    rec_rows.append(dict(family=fam, instance=g, estimator=f"best baseline: {name}", seed=int(s),
                                         **value_metrics(est, exact)))
            if m.get("seed_spread"):
                nm = [value_metrics(e, exact)["nmse"] for e in m["seed_spread"].values()]
                spread_rows.append(dict(family=fam, instance=g, median_nmse=float(np.median(nm)),
                                        min_nmse=float(np.min(nm)), max_nmse=float(np.max(nm)), seeds=len(nm)))
        if lv is not None:
            lib = lv["library"]
            rec_rows.append(dict(family=fam, instance=g, estimator="library adjusted values", seed=g,
                                 **value_metrics(lib["values"], exact)))
            s7_rows.append(dict(family=fam, instance=g, nmse_raw=value_metrics(lib["raw_values"], exact)["nmse"],
                                nmse_adjusted=value_metrics(lib["values"], exact)["nmse"]))
            if "hybrid_pairs" in lv:
                pair_rows.append(dict(family=fam, instance=g, estimator="hybrid pair_index", seed=g, **lv["hybrid_pairs"]))
            for key, r in lv["shapiq"].items():
                name, s = key.split("|")
                if "error" in r:
                    pair_rows.append(dict(family=fam, instance=g, estimator=name, seed=int(s), error=r["error"]))
                else:
                    pair_rows.append(dict(family=fam, instance=g, estimator=name, seed=int(s),
                                          top5_overlap=r["top5_overlap"], rank_exact_top_pair=r["rank_exact_top_pair"],
                                          pair_nmse=r["pair_nmse"]))
            hn = hyb_nmse.get((fam, g), np.nan)
            s1_rows.append(dict(family=fam, instance=g, verdict_class=lib["verdict_class"], hybrid_nmse=hn,
                                inaccurate=bool(hn > 1e-2), tail_gt4=gi.get("tail_gt4", np.nan),
                                fired=" ".join(lib["fired"])))
        if fam.startswith("f2"):
            vg = (val.get("games") or {}).get(stem, {})
            sig6 = vg.get("v6", {}).get("rms", np.nan) / np.sqrt(2.0)
            sig7 = vg.get("xcheck", {}).get("rms", np.nan)
            sigma = np.nanmax([sig6, sig7]) if fam == "f2_text" else sig6
            floor = sigma ** 2 * shapley_weight_sq_sum(n) / float(np.sum(exact ** 2)) if np.isfinite(sigma) else np.nan
            hn = hyb_nmse.get((fam, g), np.nan)
            nf_rows.append(dict(family=fam, instance=g, sigma_v6=sig6, rms_v7=sig7, sigma_used=sigma,
                                noise_floor_nmse=floor, hybrid_nmse=hn,
                                at_noise_floor=bool(np.isfinite(floor) and hn <= 10 * floor)))
    recovery = pd.DataFrame(rec_rows)
    pairs = pd.DataFrame(pair_rows)
    s1 = pd.DataFrame(s1_rows)
    for name, d in (("recovery", recovery), ("pairs", pairs), ("check_calibration", s1),
                    ("seed_spread", pd.DataFrame(spread_rows)), ("noise_floor", pd.DataFrame(nf_rows)),
                    ("adjusted_vs_raw", pd.DataFrame(s7_rows)), ("rule_vs_rule", s2)):
        F.write_csv_atomic(os.path.join(results, f"{name}.csv"), d)

    md = summary_md(primary, s2, s1, recovery, pairs, spec, pd.DataFrame(nf_rows), pd.DataFrame(spread_rows),
                    pd.DataFrame(s7_rows), val, cells)
    F.write_text_atomic(os.path.join(results, "summary.md"), md)
    F.write_text_atomic(os.path.join(results, "table_f.tex"), table_tex(primary))
    if figure:
        try:
            fig_curves(curves, os.path.join(results, "fig_f_curves.pdf"))
        except Exception as e:  # noqa: BLE001
            print(f"figure not drawn: {type(e).__name__}: {e}")
    print(f"analyze: {len(primary)} families -> {results}")
    return dict(primary=primary)


def fmt(x, d=2) -> str:
    try:
        return f"{float(x):.{d}e}" if abs(float(x)) < 1e-2 or abs(float(x)) >= 1e3 else f"{float(x):.{d + 1}g}"
    except (TypeError, ValueError):
        return str(x)


def primary_sentence(r) -> str:
    """The wording of the summary."""
    lab = r.label
    if r.verdict == "n/a":
        return f"{lab}: no interval (fewer than 3 games)."
    if r.family.startswith("f2"):
        return (f"{lab}: no test (F2, {r.games} games); median log10(nmse_best / nmse_hybrid) "
                f"{r.median_log10_best_over_hybrid:+.2f} against {r.best_baseline}; per-game ratios in paired data.")
    if r.verdict == "worse" or r.median_log10_best_over_hybrid < 0:
        s = (f"On {lab} the hybrid was less accurate than {r.best_baseline} at its own budget (median "
             f"log10(nmse_best / nmse_hybrid) {r.median_log10_best_over_hybrid:+.2f}, hybrid {fmt(r.hybrid_median_nmse)}, "
             f"{r.best_baseline} {fmt(r.best_median_nmse)})")
        return s + ("." if r.verdict == "worse" else "; the interval includes 0: not distinguished.")
    if r.verdict == "better":
        return (f"On {lab} the hybrid was more accurate than the best baseline {r.best_baseline} at its own budget "
                f"(median log10(nmse_best / nmse_hybrid) {r.median_log10_best_over_hybrid:+.2f}, 95 % CI "
                f"[{r.ci_lo:+.2f}, {r.ci_hi:+.2f}]; hybrid {fmt(r.hybrid_median_nmse)}, {r.best_baseline} "
                f"{fmt(r.best_median_nmse)}): better.")
    return (f"On {lab} the hybrid and {r.best_baseline} were not distinguished (median log10(nmse_best / "
            f"nmse_hybrid) {r.median_log10_best_over_hybrid:+.2f}, 95 % CI [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}]).")


def summary_md(primary, s2, s1, recovery, pairs, spec, nf, spread, s7, val, cells) -> str:
    L = ["# Item F: results summary", "",
         "Ratio orientation: log10(nmse of the comparator / nmse of the rule under test); positive = the rule "
         "(hybrid) is more accurate. Floor 1e-16 (primary), 1e-12 (sensitivity). Verdict per F1 family by the "
         "bootstrap 95 % CI of the median; F2 carries no test.", "",
         "## P1 (primary): hybrid against the best baseline at the hybrid's budget", ""]
    if len(primary):
        L.append("| family | n | games | budget | best baseline | median log10(nmse_best/nmse_hybrid) | 95 % CI | "
                 "floor 1e-12 | hybrid nmse (sqrt) | best nmse (sqrt) | won/tied/lost | sign p (Holm) | verdict |")
        L.append("|" + "---|" * 13)
        for r in primary.itertuples():
            L.append(f"| {r.label} | {r.n} | {r.games} | {r.hybrid_budget} | {r.best_baseline} | "
                     f"{r.median_log10_best_over_hybrid:+.3f}{r.bound} | [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] | "
                     f"{r.sensitivity_floor_1e12:+.3f} | {fmt(r.hybrid_median_nmse)} ({fmt(r.hybrid_median_sqrt_nmse)}) | "
                     f"{fmt(r.best_median_nmse)} ({fmt(r.best_median_sqrt_nmse)}) | "
                     f"{r.frac_won:.2f}/{r.frac_tied:.2f}/{r.frac_lost:.2f} | {fmt(r.sign_p_holm)} | {r.verdict} |")
        L += [""] + [f"* {primary_sentence(r)}" for r in primary.itertuples()]
    L += ["", "## S2: hybrid against other rules at their own budgets", ""]
    if len(s2):
        for r in s2.itertuples():
            L.append(f"* {F.FAMILY_LABEL.get(r.family, r.family)} vs {r.comparator} ({r.comparator_budget}): median "
                     f"log10(nmse_{r.comparator}/nmse_hybrid) {r.median_log10_ratio:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]")
    L += ["", "## S1: library check against the truth", ""]
    if len(s1):
        tab = s1.groupby(["family", "verdict_class", "inaccurate"]).size().unstack(fill_value=0)
        L.append("```")
        L.append(tab.to_string())
        L.append("```")
        miss = s1[(s1.verdict_class == "no_warning") & s1.inaccurate]
        L.append("Missed cases (no warning, hybrid nmse > 1e-2): " +
                 (", ".join(f"{a} game {b}" for a, b in zip(miss.family, miss.instance)) or "none"))
    L += ["", "## P2: recovery (per game; values and pairs)", ""]
    if len(recovery):
        L.append("```")
        L.append(recovery.groupby(["family", "estimator"])[["top3_overlap", "spearman", "nmse"]].median().to_string())
        L.append("```")
    if len(pairs) and "pair_nmse" in pairs:
        L.append("```")
        L.append(pairs.groupby(["family", "estimator"])[["top5_overlap", "rank_exact_top_pair", "pair_nmse"]]
                 .median().to_string())
        L.append("```")
    L += ["", "## S4: interaction spectrum (medians per family)", ""]
    if len(spec):
        L += ["```", spec.to_string(index=False), "```"]
    L += ["", "## S5/S6/S7 (F2 seed spread, noise floor; adjusted vs raw)", ""]
    for name, d in (("seed spread", spread), ("noise floor", nf), ("adjusted vs raw", s7)):
        if len(d):
            L += [f"{name}:", "```", d.to_string(index=False), "```"]
    L += ["", "## Validation", "", "```", json.dumps(val_summary(val), indent=1), "```", ""]
    return "\n".join(L) + "\n"


def val_summary(val: dict) -> dict:
    g = val.get("games") or {}
    return dict(
        games=len(g),
        tables_ok=sum(1 for r in g.values() if (r.get("table") or {}).get("status") == "ok"),
        v2_ok=sum(1 for r in g.values() if (r.get("v2") or {}).get("gt_ok") and (r.get("v2") or {}).get("eff_ok")),
        v5_ok=sum(1 for r in g.values() if (r.get("v5") or {}).get("ok")),
        v3_max_abs=max([(r.get("table") or {}).get("v3_max_abs", 0) or 0 for r in g.values()] or [0]),
        v1=val.get("v1"), v8_ok=(val.get("v8") or {}).get("ok"), v5img=val.get("v5img"))


def table_tex(primary) -> str:
    L = [r"% item F, appendix table (generated by analyze.py); ratio = log10(nmse_best / nmse_hybrid), positive: hybrid more accurate",
         r"\begin{tabular}{lrrrlrrrl}", r"\toprule",
         r"family & $n$ & games & budget & best baseline & median ratio & 95\,\% CI & hybrid nmse & verdict \\",
         r"\midrule"]
    for r in primary.itertuples():
        L.append(f"{r.label} & {r.n} & {r.games} & {r.hybrid_budget} & {r.best_baseline} & "
                 f"{r.median_log10_best_over_hybrid:+.2f} & [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}] & "
                 f"{fmt(r.hybrid_median_nmse)} & {r.verdict.split(' (')[0]} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(L)


def fig_curves(curves, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fams = [f for f in F.FAMILIES if f in set(curves.family)]
    if not fams:
        return
    fig, axes = plt.subplots(1, len(fams), figsize=(3.2 * len(fams), 2.8), squeeze=False)
    for ax, fam in zip(axes[0], fams):
        c = curves[curves.family == fam]
        for method, g in c[c.kind == "baseline"].groupby("method"):
            g = g.sort_values("median_distinct")
            ax.plot(g.median_distinct, g.median_nmse, color="#94a3b8", lw=0.9, alpha=0.8)
        r = c[c.kind == "rule"]
        ax.scatter(r.median_distinct, r.median_nmse, color="#4338ca", s=14, zorder=3)
        h = r[r.method == "hybrid"]
        ax.scatter(h.median_distinct, h.median_nmse, color="#f97362", s=30, zorder=4)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(F.FAMILY_LABEL[fam], fontsize=9)
        ax.set_xlabel("coalitions", fontsize=8)
        ax.tick_params(labelsize=7)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0][0].set_ylabel("median nmse", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=F.RESULTS)
    ap.add_argument("--units", default=F.UNITS)
    ap.add_argument("--families", nargs="*", default=None)
    ap.add_argument("--no-figure", action="store_true")
    a = ap.parse_args(argv)
    analyze(a.results, a.units, a.families, figure=not a.no_figure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
