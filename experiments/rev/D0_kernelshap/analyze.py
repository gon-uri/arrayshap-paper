"""Analysis of item D0; re-runnable from the unit files.

    .venv/bin/python experiments/rev/D0_kernelshap/analyze.py [--rows results/all_rows.csv] [--skip-best]

Writes results/analysis/:
  cells_A_stored_vs_stable.csv    per (bench, setting, budget tag): median log10(nmse stored KernelSHAP /
                                  nmse KernelSHAP-stable), bootstrap 95 % interval, verdict
  cells_B_plain_vs_stable.csv     the same with the fresh plain rows (one platform)
  cells_C_stored_vs_plain.csv     log10(nmse stored / nmse fresh plain): the platform effect (descriptive)
  factor_1.1.csv                  cells where |median| > log10(1.1) in A or B
  best_baseline.csv               per (bench, setting, rule): best baseline and verdict, stored rows vs
                                  KernelSHAP replaced by KernelSHAP-stable
  kadd2_check.csv                 stored paired kADD-SHAP-2 against KernelSHAP-stable where they must agree
  summary.md, analysis.json
Orientation (every table): log10(nmse comparator / nmse KernelSHAP-stable); positive = the stable
solve is more accurate.  Seeds are averaged within an instance first (over the seeds where both
rows are valid); floor 1e-16 on both sides (1e-12 as sensitivity); the usual median.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import d0_lib as L  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import e2_summarize as S  # noqa: E402  (read-only: statistics of E2/E3)

OUT = os.path.join(L.RESULTS, "analysis")
FLOOR, FLOOR_SENS = 1e-16, 1e-12
FACTOR = np.log10(1.1)
SEED = 20261114
CELL = ["bench", "dataset", "n", "model", "budget_tag"]
ROWKEY = ["bench", "dataset", "model", "instance", "budget", "budget_tag", "seed"]
STORED = {"E2": L.E2_ROWS, "E3": L.E3_ROWS}
PAIRED = {b: os.path.join(os.path.dirname(p), "paired.csv") for b, p in STORED.items()}


def verdict(lo: float, hi: float) -> str:
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "no interval"
    if lo > 0:
        return "better"
    if hi < 0:
        return "worse"
    return "not distinguished"


def load_d0(path: str | None) -> pd.DataFrame:
    if path and os.path.exists(path):
        d = pd.read_csv(path, low_memory=False)
    else:
        import collect

        d, bad, _, _ = collect.load_units(L.UNITS_DIR)
        if bad:
            print(f"unreadable unit files: {bad}", file=sys.stderr)
    d["status"] = d.status.astype(str)
    d["valid"] = d.status.str.startswith("ok") & np.isfinite(d.nmse)
    return d


def load_stored_ks() -> pd.DataFrame:
    fr = []
    for b, p in STORED.items():
        d = pd.read_csv(p, low_memory=False, usecols=["dataset", "n", "model", "instance", "method", "budget",
                                                      "budget_tag", "seed", "nmse", "status", "n_distinct"])
        d = d[d.method == "KernelSHAP"].copy()
        d["bench"] = b
        fr.append(d)
    d = pd.concat(fr, ignore_index=True)
    d["valid"] = d.status.astype(str).str.startswith("ok") & np.isfinite(d.nmse)
    return d


def paired_rows(a: pd.DataFrame, b: pd.DataFrame, name_a: str, name_b: str) -> pd.DataFrame:
    """Row-level join (same task), both valid; columns nmse_<name>."""
    x = a[a.valid][ROWKEY + ["n", "nmse"]].rename(columns={"nmse": f"nmse_{name_a}"})
    y = b[b.valid][ROWKEY + ["nmse"]].rename(columns={"nmse": f"nmse_{name_b}"})
    return x.merge(y, on=ROWKEY, how="inner")


def cell_table(j: pd.DataFrame, comp: str, test: str, rng) -> pd.DataFrame:
    """Per cell: seed means per instance, then S.compare(rule=test, base=comp)."""
    d = j.copy()
    d["budget_tag"] = d.budget_tag.astype(str).str.split("|")
    d = d.explode("budget_tag")
    pi = d.groupby(CELL + ["instance"], as_index=False).agg(
        c=(f"nmse_{comp}", "mean"), t=(f"nmse_{test}", "mean"), budget=("budget", "median"), seeds=("seed", "nunique"))
    rows = []
    for key, g in pi.groupby(CELL, sort=True):
        g = g.set_index("instance")
        r = S.compare(g.t, g.c, rng, FLOOR)
        sens = S.compare(g.t, g.c, rng, FLOOR_SENS)["median_log10_ratio"]
        rows.append(dict(zip(CELL, key), budget_median=float(g.budget.median()), seeds=int(g.seeds.max()),
                         n_instances=len(g), median_log10_ratio=r["median_log10_ratio"], ci_lo=r["ci_lo"],
                         ci_hi=r["ci_hi"], verdict=verdict(r["ci_lo"], r["ci_hi"]), bound=r["bound"],
                         median_log10_ratio_floor_1e12=sens, frac_stable_better=r["frac_won"],
                         frac_tied=r["frac_tied"], frac_stable_worse=r["frac_lost"],
                         median_nmse_comparator=r["base_median_nmse"],
                         median_sqrt_nmse_comparator=float(np.sqrt(r["base_median_nmse"])),
                         median_nmse_stable=r["rule_median_nmse"],
                         median_sqrt_nmse_stable=float(np.sqrt(r["rule_median_nmse"])),
                         n_exact_comparator=r["n_base_exact"], n_exact_stable=r["n_rule_exact"]))
    return pd.DataFrame(rows)


def row_counts(j: pd.DataFrame, comp: str, test: str) -> dict:
    lr = np.log10(np.maximum(j[f"nmse_{comp}"], FLOOR) / np.maximum(j[f"nmse_{test}"], FLOOR))
    return dict(rows=int(len(j)), beyond_factor_1_1=int((np.abs(lr) > FACTOR).sum()),
                **{f"{test}_more_accurate_by_1_1": int((lr > FACTOR).sum()),
                   f"{test}_less_accurate_by_1_1": int((lr < -FACTOR).sum())},
                max_abs_log10=float(np.abs(lr).max()) if len(lr) else None,
                median_abs_log10=float(np.median(np.abs(lr))) if len(lr) else None)


# ------------------------------------------------------------------------------ best baseline
def load_stored_full(bench: str) -> pd.DataFrame:
    df = pd.read_csv(STORED[bench], low_memory=False)
    for c, v in S.NEW_COLUMNS.items():
        if c not in df.columns:
            df[c] = v
    df["status"] = df.status.astype(str)
    df["warnings"] = df["warnings"].astype(object).where(df["warnings"].notna(), "").astype(str)
    df["valid"] = df.status.str.startswith("ok") & np.isfinite(df.nmse)
    return df


def summarize_like_stored(df: pd.DataFrame) -> pd.DataFrame:
    """The stored pipeline (e2_summarize / e3_summarize): same generator and order of draws."""
    rng = np.random.default_rng(12345)
    pi = S.per_instance(df)
    att = S.attempted(df)
    S.cell_table(pi, att, rng)          # consumes the generator as the stored run did
    paired, _ = S.paired_table(pi, att, rng)
    return paired


def best_rows(paired: pd.DataFrame) -> pd.DataFrame:
    b = paired[paired.is_best].copy()
    b["best"] = b.baseline.str.replace("best: ", "", regex=False)
    b["verdict"] = [verdict(lo, hi) for lo, hi in zip(b.ci_lo, b.ci_hi)]
    return b[["dataset", "n", "model", "rule", "best", "median_log10_ratio", "ci_lo", "ci_hi", "bound", "verdict",
              "base_median_nmse", "rule_median_nmse"]]


def best_baseline(d0: pd.DataFrame, log) -> tuple[pd.DataFrame, dict]:
    st = d0[(d0.method == "KernelSHAP-stable")]
    out, info = [], {}
    for bench in ("E2", "E3"):
        df = load_stored_full(bench)
        t0 = time.time()
        stored = best_rows(summarize_like_stored(df))
        ref = pd.read_csv(PAIRED[bench])
        ref = ref[ref.is_best.astype(bool)].copy()
        ref["best"] = ref.baseline.str.replace("best: ", "", regex=False)
        chk = stored.merge(ref[["dataset", "model", "rule", "best", "median_log10_ratio", "ci_lo", "ci_hi"]],
                           on=["dataset", "model", "rule"], suffixes=("", "_ref"))
        repro = dict(cells=len(chk), cells_ref=len(ref), best_equal=int((chk.best == chk.best_ref).sum()),
                     max_abs_diff_median=float(np.nanmax(np.abs(chk.median_log10_ratio - chk.median_log10_ratio_ref))),
                     max_abs_diff_ci=float(np.nanmax(np.abs(np.r_[chk.ci_lo - chk.ci_lo_ref, chk.ci_hi - chk.ci_hi_ref]))))
        # replace KernelSHAP nmse by KernelSHAP-stable of the same (game, budget, seed)
        s = st[st.bench == bench][["dataset", "model", "instance", "budget", "budget_tag", "seed", "nmse", "status"]]
        s = s.rename(columns={"nmse": "nmse_stable", "status": "status_stable"})
        rep = df.merge(s, on=["dataset", "model", "instance", "budget", "budget_tag", "seed"], how="left")
        if len(rep) != len(df):
            raise RuntimeError("duplicate keys in D0 rows")
        is_ks = rep.method == "KernelSHAP"
        have = is_ks & rep.nmse_stable.notna() & rep.status_stable.astype(str).str.startswith("ok")
        miss = is_ks & ~have
        rep.loc[have, "nmse"] = rep.loc[have, "nmse_stable"]
        rep.loc[have, "status"] = rep.loc[have, "status_stable"]
        rep.loc[miss, "status"] = "missing:d0_stable"
        rep.loc[miss, "nmse"] = np.nan
        rep["valid"] = rep.status.str.startswith("ok") & np.isfinite(rep.nmse)
        rep = rep[df.columns]
        replaced = best_rows(summarize_like_stored(rep))
        cov = rep[is_ks.values].groupby(["dataset", "model"]).apply(
            lambda g: int((g.status != "missing:d0_stable").all()), include_groups=False).rename("complete")
        m = stored.merge(replaced, on=["dataset", "n", "model", "rule"], suffixes=("_stored", "_stable"), how="outer")
        m = m.merge(cov.reset_index(), on=["dataset", "model"], how="left")
        m.insert(0, "bench", bench)
        m["best_changed"] = m.best_stored != m.best_stable
        # a switch between two baselines whose medians agree to 1e-6 (e.g. KernelSHAP and paired
        # kADD-SHAP-2 where they are the same estimator) is not a material change
        m["best_change_material"] = m.best_changed & (
            np.abs(np.log10(m.base_median_nmse_stable / m.base_median_nmse_stored)) > 1e-6)
        m["verdict_changed"] = m.verdict_stored != m.verdict_stable
        out.append(m)
        info[bench] = dict(reproduction_of_stored_paired=repro, ks_rows=int(is_ks.sum()), ks_replaced=int(have.sum()),
                           ks_missing=int(miss.sum()), seconds=time.time() - t0)
        log(f"best baseline {bench}: {repro}; replaced {int(have.sum())} of {int(is_ks.sum())} KernelSHAP rows")
    return pd.concat(out, ignore_index=True), info


# ------------------------------------------------------------------------------ kADD-2 check
def kadd2_check(d0: pd.DataFrame) -> pd.DataFrame:
    st = d0[(d0.method == "KernelSHAP-stable") & d0.valid & (d0.kadd2_same == 1)]
    fr = []
    for b, p in STORED.items():
        d = pd.read_csv(p, low_memory=False, usecols=["dataset", "model", "instance", "method", "budget", "budget_tag",
                                                      "seed", "nmse", "status"])
        d = d[(d.method == "kADDSHAP-2") & d.status.astype(str).str.startswith("ok")].copy()
        d["bench"] = b
        fr.append(d)
    k2 = pd.concat(fr, ignore_index=True).rename(columns={"nmse": "nmse_kadd2"})
    j = st[ROWKEY + ["n", "nmse"]].merge(k2[ROWKEY + ["nmse_kadd2"]], on=ROWKEY, how="inner")
    both_tiny = (j.nmse < 1e-20) & (j.nmse_kadd2 < 1e-20)
    j["rel_diff_nmse"] = np.where(both_tiny, 0.0, np.abs(j.nmse_kadd2 / j.nmse - 1.0))
    j["both_below_1e-20"] = both_tiny.astype(int)
    return j


# ------------------------------------------------------------------------------ report
def md_table(df: pd.DataFrame, cols: list[str], fmt: dict | None = None, max_rows: int = 80) -> str:
    fmt = fmt or {}
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.head(max_rows).iterrows():
        cells = []
        for c in cols:
            v = r[c]
            f = fmt.get(c)
            cells.append(f(v) if f else (f"{v:.3g}" if isinstance(v, (float, np.floating)) else str(v)))
        lines.append("| " + " | ".join(cells) + " |")
    if len(df) > max_rows:
        lines.append(f"\n({len(df) - max_rows} more rows in the CSV)")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", default=os.path.join(L.RESULTS, "all_rows.csv"))
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--skip-best", action="store_true", help="skip the best-baseline re-evaluation (slow)")
    a = ap.parse_args(argv)

    def log(m):
        print(f"[D0 analyze {time.strftime('%H:%M:%S')}] {m}", flush=True)

    os.makedirs(a.out, exist_ok=True)
    d0 = load_d0(a.rows)
    stable, plain = d0[d0.method == "KernelSHAP-stable"], d0[d0.method == "KernelSHAP"]
    stored = load_stored_ks()
    rng = np.random.default_rng(SEED)
    jA = paired_rows(stored, stable, "stored", "stable")
    jB = paired_rows(plain, stable, "plain", "stable")
    jC = paired_rows(stored, plain, "stored", "plain")
    A = cell_table(jA, "stored", "stable", rng)
    B = cell_table(jB, "plain", "stable", rng)
    Cc = cell_table(jC.rename(columns={"nmse_plain": "nmse_stable"}), "stored", "stable", rng)
    Cc = Cc.rename(columns=lambda c: c.replace("stable", "plain"))
    A.to_csv(os.path.join(a.out, "cells_A_stored_vs_stable.csv"), index=False)
    B.to_csv(os.path.join(a.out, "cells_B_plain_vs_stable.csv"), index=False)
    Cc.to_csv(os.path.join(a.out, "cells_C_stored_vs_plain.csv"), index=False)
    f = A.merge(B, on=CELL, suffixes=("_A", "_B"), how="outer")
    f = f[(f.median_log10_ratio_A.abs() > FACTOR) | (f.median_log10_ratio_B.abs() > FACTOR)]
    f = f[CELL + ["budget_median_A", "median_log10_ratio_A", "ci_lo_A", "ci_hi_A", "verdict_A", "median_log10_ratio_B",
                  "ci_lo_B", "ci_hi_B", "verdict_B", "median_nmse_comparator_A", "median_nmse_stable_A",
                  "median_sqrt_nmse_comparator_A", "median_sqrt_nmse_stable_A"]]
    f.to_csv(os.path.join(a.out, "factor_1.1.csv"), index=False)
    k2 = kadd2_check(d0)
    k2.to_csv(os.path.join(a.out, "kadd2_check.csv"), index=False)
    best, best_info = (pd.DataFrame(), {}) if a.skip_best else best_baseline(d0, log)
    if len(best):
        best.to_csv(os.path.join(a.out, "best_baseline.csv"), index=False)

    st_ok = stable[stable.valid]
    alt = stable.solver.astype(str).str.extract(r"alt=([0-9.e+-]+)")[0].astype(float)
    res = dict(
        rows=dict(d0=int(len(d0)), stable_valid=int(len(st_ok)), plain_valid=int(plain.valid.sum()),
                  stored=int(len(stored)), joined_A=int(len(jA)), joined_B=int(len(jB))),
        gates=dict(sample_mismatch=int((d0.status == "error:sample_mismatch").sum()),
                   solver_disagree=int((alt > 1e-10).sum()), max_gelsy_gelsd=float(alt.max()) if len(alt) else None,
                   exact_norm_differs=int((d0.exact_norm_check > L.NORM_TOL).sum()),
                   n_distinct_differs=int(plain.warnings.astype(str).str.contains("!= stored").sum())),
        A=dict(cells=int(len(A)), verdicts=A.verdict.value_counts().to_dict(),
               median_range=[float(A.median_log10_ratio.min()), float(A.median_log10_ratio.max())] if len(A) else None,
               cells_beyond_1_1=int((A.median_log10_ratio.abs() > FACTOR).sum()), rows=row_counts(jA, "stored", "stable")),
        B=dict(cells=int(len(B)), verdicts=B.verdict.value_counts().to_dict(),
               median_range=[float(B.median_log10_ratio.min()), float(B.median_log10_ratio.max())] if len(B) else None,
               cells_beyond_1_1=int((B.median_log10_ratio.abs() > FACTOR).sum()), rows=row_counts(jB, "plain", "stable")),
        C_platform=dict(cells=int(len(Cc)), rows=row_counts(jC, "stored", "plain"),
                    median_range=[float(Cc.median_log10_ratio.min()), float(Cc.median_log10_ratio.max())]
                    if len(Cc) else None),
        kadd2=dict(rows=int(len(k2)), max_rel_diff_nmse=float(k2.rel_diff_nmse.max()) if len(k2) else None,
                   above_1e_6=int((k2.rel_diff_nmse > 1e-6).sum()) if len(k2) else 0),
        best=best_info,
    )
    if len(best):
        res["best"]["changes"] = {
            "hybrid_best_changed": int(best[(best.rule == "hybrid")].best_changed.sum()),
            "hybrid_verdict_changed": int(best[(best.rule == "hybrid")].verdict_changed.sum()),
            "hybrid_best_changed_material": int(best[(best.rule == "hybrid")].best_change_material.sum()),
            "any_rule_best_changed": int(best.best_changed.sum()),
            "any_rule_best_changed_material": int(best.best_change_material.sum()),
            "any_rule_verdict_changed": int(best.verdict_changed.sum()),
            "settings_incomplete": int((best.complete != 1).sum())}
    with open(os.path.join(a.out, "analysis.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=str)

    sci = lambda v: f"{v:.2e}"  # noqa: E731
    r3 = lambda v: f"{v:+.3f}"  # noqa: E731
    md = ["# D0: KernelSHAP with a stable solve, results", "",
          "Orientation: log10(nmse comparator / nmse KernelSHAP-stable); positive = the stable solve is more "
          "accurate. Seed means per instance, median over instances, bootstrap 95 % interval (2000 resamples), "
          "floor 1e-16 (column `floor 1e-12`: sensitivity). Verdict by the bootstrap interval of the median.", "",
          "## Gates", "", "```", json.dumps(res["gates"], indent=1), json.dumps(res["rows"], indent=1), "```", "",
          "## A: stored KernelSHAP against KernelSHAP-stable", "", "```", json.dumps(res["A"], indent=1), "```", "",
          "## B: fresh plain KernelSHAP (same run, same platform) against KernelSHAP-stable", "", "```",
          json.dumps(res["B"], indent=1), "```", "",
          "## Cells beyond a factor 1.1 in nmse (A or B)", "",
          md_table(f.sort_values("median_log10_ratio_A", key=np.abs, ascending=False),
                   ["bench", "dataset", "model", "budget_tag", "budget_median_A", "median_log10_ratio_A", "ci_lo_A",
                    "ci_hi_A", "verdict_A", "median_log10_ratio_B", "verdict_B", "median_sqrt_nmse_comparator_A",
                    "median_sqrt_nmse_stable_A"],
                   {"median_log10_ratio_A": r3, "ci_lo_A": r3, "ci_hi_A": r3, "median_log10_ratio_B": r3,
                    "median_sqrt_nmse_comparator_A": sci, "median_sqrt_nmse_stable_A": sci}), "",
          "## C: platform effect (stored against fresh plain; zero on the platform of the stored run)", "", "```",
          json.dumps(res["C_platform"], indent=1), "```", "",
          "## Paired kADD-SHAP-2 (stored) against KernelSHAP-stable where theory says equal", "", "```",
          json.dumps(res["kadd2"], indent=1), "```", ""]
    if len(best):
        ch = best[best.best_changed | best.verdict_changed]
        md += ["## Best baseline with KernelSHAP replaced by KernelSHAP-stable", "", "```",
               json.dumps(res["best"], indent=1, default=str), "```", "",
               "Changed cells (best baseline or verdict of the rule against it; verdict = the rule against the "
               "best baseline, 'better' = the rule more accurate; `material` = the two best medians differ by more "
               "than 1e-6 in log10):", "",
               md_table(ch, ["bench", "dataset", "model", "rule", "best_stored", "verdict_stored", "best_stable",
                             "verdict_stable", "median_log10_ratio_stored", "median_log10_ratio_stable",
                             "best_change_material", "complete"],
                        {"median_log10_ratio_stored": r3, "median_log10_ratio_stable": r3}) if len(ch) else "none", ""]
    L.write_atomic(os.path.join(a.out, "summary.md"), "\n".join(md) + "\n")
    log(f"A: {res['A']['verdicts']} beyond 1.1: {res['A']['cells_beyond_1_1']}; B: {res['B']['verdicts']} "
        f"beyond 1.1: {res['B']['cells_beyond_1_1']} -> {os.path.relpath(a.out, L.ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
