"""Item D analysis.

    .venv/bin/python experiments/rev/D_baselines_large/collect.py
    .venv/bin/python experiments/rev/D_baselines_large/analyze.py [--results DIR]

Reads only results/all_rows.csv and results/merged_e2/all_rows.csv (written by collect.py from the
unit files) and the stored E2 / E3 outputs, so it can be re-run at any time (item K's reporting
protocol is applied to the same files).  Writes into results/:

  table_d1_best.csv       P1 + S1: every rule budget at n >= 79, the best baseline of the stored E2
                          pool and of the rev pool; log10(nmse comparator / nmse rule) (positive:
                          the rule is more accurate), bootstrap 95 % interval, verdict,
                          floor 1e-16 and the 1e-12 sensitivity, sqrt(nmse)
  table_d1_new.csv        the same comparison for each new baseline separately
  table_d2_cost.csv       S3: cost of the new baselines at n >= 79 (seconds, evaluation / estimator
                          seconds, peak RSS, solver path / rank separation)
  not_run.csv             which new baseline ran at which budget in each n >= 79 setting, and why not
  table_d3_winners.csv    P2: Table 3 (calls_lib.winners) on E2 + D rows next to E2 alone, per cell
  table_d3_counts.csv     P2: counts per n group, target and class, before and after; censored wins
  s5_kadd_exact.csv       S5
  curves_rev.csv          curves for Figure D (d2_analysis.curves_table logic on E2 + D rows)
  bookkeeping.csv         n_distinct <= budget; n_distinct / budget per method
  report.md               all of the above, labelled ("against the stored E2 pool" / "against the
                          rev pool"), with the orientation in every header
"""
from __future__ import annotations

import argparse
import importlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import d_lib as L  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

NEW_LARGE = ["OddSHAP-eta5", "SVARM", "kADDSHAP-3", "PolySHAP-3"]
FLOOR, SENS_FLOOR = 1e-16, 1e-12
ORIENT = "log10(nmse of comparator / nmse of rule); positive: the rule is more accurate"
SEED = 20261114


def verdict(lo, hi) -> str:
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "no interval"
    if lo > 0:
        return "better"
    if hi < 0:
        return "worse"
    return "not distinguished"


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["status"] = df.status.astype(str)
    df["warnings"] = df["warnings"].astype(object).where(df["warnings"].notna(), "").astype(str)
    for c in ("nmse", "budget", "n_distinct", "seconds", "seed"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["valid"] = df.status.str.startswith("ok") & np.isfinite(df.nmse)
    return df


def summarizer():
    import e2_summarize as ES

    return ES


# =========================================================================== P1 / S1
def best_table(df: pd.DataFrame, pool_label: str, rng) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(best rows with verdicts, all paired rows) at n >= 79 for the rows in df."""
    ES = summarizer()
    d = df[df.n >= 79]
    if d.empty:
        return pd.DataFrame(), pd.DataFrame()
    pi = ES.per_instance(d)
    att = ES.attempted(d)
    paired, _ = ES.paired_table(pi, att, rng)
    paired = paired[~paired.is_fixed & ~paired.baseline.astype(str).str.startswith("ffd_rd")].copy()
    paired["pool"] = pool_label
    paired["verdict"] = [verdict(lo, hi) for lo, hi in zip(paired.ci_lo, paired.ci_hi)]
    paired["rule_median_sqrt_nmse"] = np.sqrt(paired.rule_median_nmse)
    paired["base_median_sqrt_nmse"] = np.sqrt(paired.base_median_nmse)
    best = paired[paired.is_best].copy()
    # 1e-12 floor: the interval and the verdict (sensitivity analysis)
    sens = []
    for _, r in best.iterrows():
        name = str(r.baseline).replace("best: ", "")
        g = pi[(pi.dataset == r.dataset) & (pi.model == r.model)]
        rr = g[(g.method == r.rule) & (g.budget_tag == r.rule)].set_index("instance").nmse
        bb = g[(g.method == name) & (g.budget_tag == r.rule)].set_index("instance").nmse
        c = ES.compare(rr, bb, rng, SENS_FLOOR)
        sens.append(dict(median_log10_ratio_1e12=c["median_log10_ratio"], ci_lo_1e12=c["ci_lo"],
                         ci_hi_1e12=c["ci_hi"], verdict_1e12=verdict(c["ci_lo"], c["ci_hi"])))
    best = pd.concat([best.reset_index(drop=True), pd.DataFrame(sens)], axis=1)
    return best, paired


def p1_summary(best: pd.DataFrame) -> pd.DataFrame:
    if best.empty:
        return pd.DataFrame()
    return (best.groupby(["pool", "rule", "verdict"]).size().unstack("verdict", fill_value=0).reset_index())


# =========================================================================== S3 / not run
def cost_table(d: pd.DataFrame) -> pd.DataFrame:
    x = d[(d.n >= 79) & d.method.isin(NEW_LARGE) & d.status.str.startswith("ok")
          & ~d.status.str.startswith("ok:same_run")].copy()
    if x.empty:
        return pd.DataFrame()
    x["separated"] = x.solver.astype(str).str.extract(r"separated=(\d)")[0].astype(float)
    x["path"] = x.solver.astype(str).str.extract(r"path=(\w+)")[0]
    g = x.groupby(["method", "n", "budget_tag"])
    return g.agg(budget=("budget", "median"), calls=("seconds", "size"), seconds_median=("seconds", "median"),
                 seconds_max=("seconds", "max"), eval_seconds_median=("eval_seconds", "median"),
                 estimator_seconds_median=("estimator_seconds", "median"), peak_rss_mb_max=("maxrss_mb", "max"),
                 threads=("threads", "max"), rows_not_separated=("separated", lambda s: int((s == 0).sum())),
                 paths=("path", lambda s: ",".join(sorted(set(s.dropna()))))).reset_index().sort_values(
        ["method", "n", "budget"])


def not_run_table(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for n in L.LARGE:
        ds = L.DATASETS_BY_N[n]
        for m in L.MODELS:
            for meth in NEW_LARGE:
                x = d[(d.dataset == ds) & (d.model == m) & (d.method == meth)]
                if x.empty:
                    rows.append(dict(dataset=ds, n=n, model=m, method=meth, budget_tag="(all)", ok=0,
                                     reason="no unit result (not run: gate, tier or compute cap)"))
                    continue
                for tag, g in x.groupby("budget_tag"):
                    ok = int(g.status.str.startswith("ok").sum())
                    other = g[~g.status.str.startswith("ok")].status.str.split(":").str[:2].str.join(":")
                    rows.append(dict(dataset=ds, n=n, model=m, method=meth, budget_tag=tag,
                                     budget=int(g.budget.median()), ok=ok,
                                     reason="; ".join(f"{k} x{v}" for k, v in other.value_counts().items())))
    return pd.DataFrame(rows)


# =========================================================================== P2 (Table 3)
def curves_from(df: pd.DataFrame) -> pd.DataFrame:
    """d2_analysis.load + curves_table on the given rows (E2 schema)."""
    d2a = _d2_analysis()
    d = df[df.status.astype(str).str.startswith("ok") & np.isfinite(df.nmse)].copy()
    d["budget_tag"] = d.budget_tag.astype(str).str.split("|")
    d = d.explode("budget_tag")
    d = d[(d.kind == "baseline") | (d.budget_tag == d.method)]
    pi = d.groupby(d2a.GAME_KEYS, as_index=False).agg(nmse=("nmse", "mean"), budget=("budget", "first"),
                                                      seeds=("seed", "nunique"))
    return d2a.curves_table(pi)


def _d2_analysis():
    sys.path.insert(0, os.path.join(L.EXP, "results", "e2", "d2"))
    return importlib.import_module("d2_analysis")


def _calls_lib():
    figs = os.path.join(L.ROOT, "paper", "common")
    if figs not in sys.path:
        sys.path.insert(0, figs)
    return importlib.import_module("calls_lib")


def winners_both(merged_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(E2 alone, E2 + D) rows of calls_lib.winners restricted to the E2 study."""
    cl = _calls_lib()
    old = cl.winners()
    e2_orig, d2_orig = cl.E2, cl.D2
    try:
        cl.E2, cl.D2 = merged_dir, os.path.join(merged_dir, "d2")
        new = cl.winners()
    finally:
        cl.E2, cl.D2 = e2_orig, d2_orig
    return old[old.study == "e2"].copy(), new[new.study == "e2"].copy()


def winners_compare(old: pd.DataFrame, new: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    key = ["dataset", "n", "model", "target"]
    cols = ["cls", "label", "calls", "best_rule", "best_rule_calls", "best_base", "best_base_calls", "hybrid_calls",
            "max_baseline_budget", "censored"]
    w = old[key + ["n_group"] + cols].merge(new[key + cols], on=key, suffixes=("_e2", "_d"))
    w["class_changed"] = w.cls_e2 != w.cls_d
    w["hybrid_over_best_base_d"] = w.hybrid_calls_d / w.best_base_calls_d
    counts = []
    for tag, x in (("E2", old), ("E2 + D", new)):
        c = x.groupby(["n_group", "target", "cls"]).size().rename("cells").reset_index()
        c["rows"] = tag
        counts.append(c)
        counts.append(pd.DataFrame([dict(rows=tag, n_group="all", target=np.nan, cls="censored rule wins",
                                         cells=int(x.censored.sum()))]))
    return w, pd.concat(counts, ignore_index=True)


# =========================================================================== S5, bookkeeping
def s5_table(merged: pd.DataFrame) -> pd.DataFrame:
    ES = summarizer()
    x = merged[(merged.n >= 79) & (merged.method == "kADDSHAP-3") & merged.model.isin(["xgb3", "xgb4"])]
    if x.empty:
        return pd.DataFrame()
    pi = ES.per_instance(x)
    pi = pi[pi.budget_tag == "hermite(2,2)"]
    return (pi.groupby(["dataset", "model"]).nmse.agg(median_nmse="median", n_exact=lambda s: int((s < FLOOR).sum()),
                                                       n="size").reset_index()
            .assign(exact_in_median=lambda t: t.median_nmse < FLOOR))


def bookkeeping(d: pd.DataFrame) -> pd.DataFrame:
    x = d[d.status.str.startswith("ok")]
    if x.empty:
        return pd.DataFrame()
    x = x.assign(ratio=x.n_distinct / x.budget, over=x.n_distinct > x.budget)
    return x.groupby(["method"]).agg(rows=("ratio", "size"), median_distinct_over_budget=("ratio", "median"),
                                     min_distinct_over_budget=("ratio", "min"), rows_over_budget=("over", "sum")).reset_index()


# =========================================================================== report
def md(df: pd.DataFrame, cols: list[str] | None = None, fmt: dict | None = None) -> str:
    if df is None or df.empty:
        return "_(no rows)_\n"
    cols = cols or list(df.columns)
    fmt = fmt or {}
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df[cols].iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if c in fmt and isinstance(v, (int, float, np.floating)) and np.isfinite(v):
                cells.append(fmt[c].format(v))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=L.RESULTS)
    a = ap.parse_args(argv)
    out = a.results
    rng = np.random.default_rng(SEED)
    dpath = os.path.join(out, "all_rows.csv")
    mdir = os.path.join(out, "merged_e2")
    if not os.path.exists(dpath) or not os.path.exists(os.path.join(mdir, "all_rows.csv")):
        print("run collect.py first")
        return 1
    d = prepare(pd.read_csv(dpath, low_memory=False))
    merged = prepare(pd.read_csv(os.path.join(mdir, "all_rows.csv"), low_memory=False))
    e2 = prepare(pd.read_csv(L.E2_ROWS, low_memory=False))
    sec = [f"# Item D report\n\nRows: {len(d)} from {d.unit.nunique() if len(d) else 0} units. "
           f"Ratio orientation everywhere: {ORIENT}. Floor 1e-16 (primary), 1e-12 (sensitivity). Verdict per "
           "setting: bootstrap 95 % interval of the median over the 30 instances entirely above 0 'better', entirely "
           "below 0 'worse', otherwise 'not distinguished'. sqrt(nmse) is the relative "
           "error.\n"]

    # ---- P1 / S1
    best_e2, _ = best_table(e2, "against the stored E2 pool", rng)
    best_rev, paired_rev = best_table(merged, "against the rev pool", rng)
    best = pd.concat([best_e2, best_rev], ignore_index=True)
    if not best.empty:
        best.to_csv(os.path.join(out, "table_d1_best.csv"), index=False)
    new = paired_rev[paired_rev.baseline.isin(NEW_LARGE)] if len(paired_rev) else pd.DataFrame()
    if len(new):
        new.to_csv(os.path.join(out, "table_d1_new.csv"), index=False)
    sec.append(f"## P1 / S1: hybrid (and every rule) against the best baseline at n >= 79\n\nHeader: {ORIENT}.\n\n")
    sec.append("Counts of settings per verdict:\n\n" + md(p1_summary(best)))
    cols = ["pool", "dataset", "model", "rule", "budget_min", "baseline", "median_log10_ratio", "ci_lo", "ci_hi",
            "verdict", "verdict_1e12", "rule_median_nmse", "rule_median_sqrt_nmse", "base_median_nmse",
            "base_median_sqrt_nmse", "frac_won", "sign_p_holm", "incomplete"]
    f3 = {c: "{:.3g}" for c in cols}
    if not best.empty:
        sec.append("\n" + md(best[best.rule == "hybrid"], cols, f3))
    flagged = d[(d.method == "kADDSHAP-3") & d.solver.astype(str).str.contains("separated=0")] if len(d) else d
    sec.append(f"\nkADD-SHAP-3 rows with a non-separated rank: {len(flagged)}.\n")
    if len(flagged):
        b2, _ = best_table(merged[merged.method != "kADDSHAP-3"], "against the rev pool without kADDSHAP-3", rng)
        if not b2.empty:
            b2.to_csv(os.path.join(out, "table_d1_best_without_kadd3.csv"), index=False)
            sec.append(md(p1_summary(b2)))

    # ---- S3, not run
    cost = cost_table(d) if len(d) else pd.DataFrame()
    if len(cost):
        cost.to_csv(os.path.join(out, "table_d2_cost.csv"), index=False)
    nr = not_run_table(d) if len(d) else not_run_table(pd.DataFrame(columns=["dataset", "model", "method"]))
    nr.to_csv(os.path.join(out, "not_run.csv"), index=False)
    sec.append("\n## S3: cost of the new baselines at n >= 79 (single calls; seconds are wall time of the call)\n\n"
               "peak_rss_mb_max is the process high-water mark up to and including the call (common.maxrss_mb), "
               "so it also contains earlier calls of the same unit; it is not a per-method memory figure. "
               "Memory claims in the paper come from item K2.\n\n"
               + md(cost))
    sec.append("\n## Which new baseline ran where\n\n" + md(nr[nr.ok < 30] if len(nr) else nr))

    # ---- P2
    try:
        cur = curves_from(merged)
        os.makedirs(os.path.join(mdir, "d2"), exist_ok=True)
        L.write_atomic(os.path.join(mdir, "d2", "curves.csv"), cur.to_csv(index=False))
        cur.to_csv(os.path.join(out, "curves_rev.csv"), index=False)
        old, neww = winners_both(mdir)
        w, counts = winners_compare(old, neww)
        w.to_csv(os.path.join(out, "table_d3_winners.csv"), index=False)
        counts.to_csv(os.path.join(out, "table_d3_counts.csv"), index=False)
        sec.append("\n## P2: Table 3 recomputed (calls_lib.winners; E2 + D rows against E2 alone)\n\n"
                   "KernelSHAP: the rule-budget points come from the stored E2 rows and the grid points from new "
                   "runs (V0: cross-platform differences up to 7e-3 relative in nmse for KernelSHAP).\n\n"
                   + md(counts) + "\nCells whose class changed:\n\n"
                   + md(w[w.class_changed], ["dataset", "n", "model", "target", "cls_e2", "label_e2", "cls_d",
                                             "label_d", "calls_d", "censored_e2", "censored_d",
                                             "hybrid_over_best_base_d"]))
    except Exception as e:  # noqa: BLE001
        sec.append(f"\n## P2\n\nnot computed: {type(e).__name__}: {e}\n")

    # ---- S5, bookkeeping
    s5 = s5_table(merged)
    if len(s5):
        s5.to_csv(os.path.join(out, "s5_kadd_exact.csv"), index=False)
    sec.append("\n## S5: kADD-SHAP-3 exact at H(2,2) on depth 3/4 at n >= 79\n\n" + md(s5))
    bk = bookkeeping(d) if len(d) else pd.DataFrame()
    if len(bk):
        bk.to_csv(os.path.join(out, "bookkeeping.csv"), index=False)
    sec.append("\n## Bookkeeping: distinct coalitions against the budget\n\n" + md(bk))
    L.write_atomic(os.path.join(out, "report.md"), "".join(sec))
    print(f"wrote {os.path.relpath(os.path.join(out, 'report.md'), L.ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
