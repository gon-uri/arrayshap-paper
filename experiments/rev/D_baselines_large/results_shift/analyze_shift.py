"""Item D re-scored with the shift.

    PYTHONPATH=experiments/vendor:experiments .venv/bin/python \
        experiments/rev/D_baselines_large/results_shift/analyze_shift.py [--work DIR]

The shift: phi_sh = phi_raw - gap / n, gap = sum(phi_raw) - (v(N) - v(empty)).  It is an orthogonal
projection, so per stored row (one estimate = one game, method, budget, seed)
    nmse_sh = max(sq_err - gap^2 / n, 0) / |phi|^2
with the row's own `efficiency_gap` (common.run_call: sum of the estimate minus v(N) - v(empty), per
row, i.e. per seed).  This is `R_shift/r_lib.nmse_sh_from_stored`, imported.  No model call.

Three conventions, each run through the item's OWN analysis code (analyze.py, analyze_extra.py,
calls_lib.winners via analyze_extra.winners_for), same generator seeds and draw order:
  raw  (R, gate)      every row raw; must reproduce results/ and results/extra/
  P    (primary)      every row shifted: rules, FFD-RD and every baseline; best baseline re-selected
                      by the item's own rule (e2_summarize.paired_table) among the shifted baselines
  S    (secondary)    our rules (kind == "rule": H(k,l), Simpson, hybrid) shifted; FFD-RD and the
                      baselines as stored (raw)
KernelSHAP-stable rows: the D0 rows at the E2 budgets carry their gap (identity applied); the
ks_stable_grid rows carry no gap.  The stable solve imposes v(N) - v(empty) exactly; on all 40,425
D0 stable rows the shift moves nmse by at most 7e-30 (checked and written below), so the grid rows
are used unchanged in P (labelled).

Writes into results_shift/ (this folder) only:
  gate_raw.csv            raw recomputation against every stored output it reproduces (max deviations)
  identity_check.csv      identity (stored columns) against R_shift's DIRECT shifted nmse
  shift_effect.csv        per method and n group: median and largest share of the raw squared
                          error carried by the gap term over the NON-EXACT rows (raw nmse > 1e-16,
                          R_shift's rule), the median over all rows, median factor raw / shifted,
                          and how many rows the clip at 0 hits
  svarm_effect.csv        each rule against SVARM at n >= 79: margin raw / P / S and S - P (SVARM's own
                          shift)
  p1_best.csv             P1 / S1 (analyze.best_table) per convention, stored and rev pool
  p1_new.csv              each new baseline against every rule at n >= 79, per convention
  p1_ks_stable.csv        P1 with KernelSHAP-stable in the rev pool, per convention
  s1_counts.csv           verdict counts per rule and pool, per convention
  s5_kadd.csv             S5 per convention
  winners.csv             calls_lib.winners per convention and variant (e2, pre, complete, ks_stable, no_ks)
  d3_winners.csv          analyze.winners_compare (E2 -> E2 + D, variant `pre`) per convention
  d3_counts.csv           its counts
  section63.csv           the article / Part 3 of the additional notes counts per convention and variant
  which_counts.csv        the target table by group per convention and variant
  multipliers.csv         S6 per convention and variant
  summary_shift.md        GENERATED: every number, raw | P | S side by side
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
ITEM = os.path.dirname(HERE)
REV = os.path.dirname(ITEM)
sys.path.insert(0, ITEM)
import d_lib as L  # noqa: E402
import analyze as A  # noqa: E402  (D's analyze; imported before R_shift is on the path)
import analyze_extra as X  # noqa: E402

sys.path.insert(1, os.path.join(REV, "R_shift"))
import r_lib as RL  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
OUT = HERE
CONVS = ["raw", "P", "S"]
CONV_LABEL = {"raw": "raw (R)", "P": "all shifted (P)", "S": "ours shifted, others as published (S)"}
RULES_OURS = ["hermite(1,1)", "hermite(2,1)", "hermite(2,2)", "hermite(3,2)", "simpson_oa", "hybrid"]
SHORT = {"hermite(1,1)": "H(1,1)", "hermite(2,1)": "H(2,1)", "hermite(2,2)": "H(2,2)", "hermite(3,2)": "H(3,2)",
         "simpson_oa": "Simpson", "hybrid": "hybrid", "ffd_rd": "FFD-RD"}
D0_ROWS = os.path.join(REV, "D0_kernelshap", "results", "all_rows.csv")
R_GAMES = os.path.join(REV, "R_shift", "results", "games.csv")
R_UNITS = os.path.join(REV, "R_shift", "results", "units")
LINES: list[str] = []


def rel(p):
    return os.path.relpath(p, L.ROOT)


def say(s=""):
    LINES.append(s)


# =========================================================================== shifting rows
def shifted_col(df: pd.DataFrame) -> np.ndarray:
    sh = RL.nmse_sh_from_stored(df.sq_err, df.efficiency_gap, df.n, df.exact_norm_sq)
    sh[~np.isfinite(pd.to_numeric(df.nmse, errors="coerce").values)] = np.nan
    return sh


def apply_conv(df: pd.DataFrame, conv: str) -> pd.DataFrame:
    """Copy of the prepared rows with nmse replaced according to the convention."""
    if conv == "raw":
        return df
    d = df.copy()
    sh = shifted_col(d)
    m = np.ones(len(d), bool) if conv == "P" else (d.kind == "rule").to_numpy(dtype=bool, copy=True)
    m = m & np.isfinite(d.nmse.to_numpy(dtype=float))
    if np.isnan(sh[m]).any():
        raise RuntimeError("shifted nmse missing on a valid row")
    d.loc[m, "nmse"] = sh[m]
    d["valid"] = d.status.str.startswith("ok") & np.isfinite(d.nmse)
    return d


def ks_map(conv: str) -> tuple[pd.DataFrame, dict]:
    """analyze_extra.ks_stable_map with the D0 rows shifted in P (grid rows: no gap stored; see header)."""
    m = X.ks_stable_map()
    info = {}
    d0 = pd.read_csv(D0_ROWS, usecols=["bench", "method", "n", "sq_err", "efficiency_gap", "exact_norm_sq"] + X.KEY
                     + ["nmse", "status"], low_memory=False)
    d0 = d0[(d0.method == "KernelSHAP-stable") & d0.status.astype(str).str.startswith("ok")]
    dn = (d0.efficiency_gap ** 2 / d0.n) / d0.exact_norm_sq
    info["d0_stable_rows_all_benches"] = int(len(d0))
    info["d0_stable_max_nmse_shift"] = float(dn.max())
    if conv == "P":
        e = d0[d0.bench == "E2"].copy()
        e["nmse_sh"] = shifted_col(e)
        m = m.merge(e[X.KEY + ["nmse_sh"]], on=X.KEY, how="left", validate="1:1")
        have = m.nmse_sh.notna()
        info["ks_rows_shifted_by_identity"] = int(have.sum())
        info["ks_rows_grid_unchanged"] = int((~have).sum())
        m.loc[have, "nmse"] = m.loc[have, "nmse_sh"]
        m = m.drop(columns="nmse_sh")
    return m, info


# =========================================================================== identity checks
def identity_checks(merged: pd.DataFrame) -> pd.DataFrame:
    rows = []
    g = pd.read_csv(R_GAMES)
    g = g[g.block.isin(["e2_small", "e2_large"]) & (g.gate_ok == 1)]
    x = merged[(merged.kind != "baseline") & (merged.budget_tag == merged.method) & merged.valid].copy()
    x["nmse_sh_id"] = shifted_col(x)
    g = g.rename(columns={"nmse_sh": "nmse_sh_R", "nmse": "nmse_R"})
    j = x.merge(g[["dataset", "model", "instance", "method", "nmse_sh_R", "nmse_R"]],
                on=["dataset", "model", "instance", "method"])
    for (blk, meth), s in j.assign(blk=np.where(j.n >= 30, "n=30-101", "n=12-15")).groupby(["blk", "method"]):
        d = np.abs(s.nmse_sh_id - s.nmse_sh_R)
        rows.append(dict(source=rel(R_GAMES), rows=len(s), group=blk, method=meth,
                         raw_max_abs_diff=float(np.abs(s.nmse - s.nmse_R).max()),
                         shifted_max_abs_diff=float(d.max()),
                         shifted_max_rel_diff=float((d / np.maximum(s.nmse_sh_R, 1e-16)).max())))
    # baselines: R recomputed every baseline at the hybrid's budget on the E2 table games (n = 12 to 15)
    import glob
    ub = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(R_UNITS, "e2_small__*__base.csv")))],
                   ignore_index=True)
    ub = ub[(ub.gate_ok == 1) & (ub.status == "ok")]
    b = merged[(merged.kind == "baseline") & merged.valid
               & merged.budget_tag.astype(str).str.split("|").apply(lambda t: "hybrid" in t)].copy()
    b["nmse_sh_id"] = shifted_col(b)
    k = ["dataset", "model", "instance", "method", "seed", "budget"]
    ub = ub.rename(columns={"nmse_sh": "nmse_sh_R", "nmse": "nmse_R"})
    jb = b.merge(ub.drop_duplicates(k)[k + ["nmse_sh_R", "nmse_R"]], on=k)
    for meth, s in jb.groupby("method"):
        d = np.abs(s.nmse_sh_id - s.nmse_sh_R)
        rows.append(dict(source=rel(R_UNITS) + " (e2_small base)", rows=len(s), group="n=12-15", method=meth,
                         raw_max_abs_diff=float(np.abs(s.nmse - s.nmse_R).max()),
                         shifted_max_abs_diff=float(d.max()),
                         shifted_max_rel_diff=float((d / np.maximum(s.nmse_sh_R, 1e-16)).max())))
    return pd.DataFrame(rows)


def shift_effect(merged: pd.DataFrame) -> pd.DataFrame:
    x = merged[merged.valid].copy()
    x["nmse_sh"] = shifted_col(x)
    # Two conventions for the share, both written:
    #   nonexact (R_shift's rule): only rows whose raw nmse is above 1e-16.  This is the meaningful one.
    #   allrows: every row with sq_err > 0.  On rows that are already exact (raw nmse < 1e-16) both
    #   sq_err and gap^2/n are round-off, so their ratio is round-off noise (it can exceed 1 and is
    #   then clipped); it pulls the median up for methods that are often exact.
    x["share"] = np.where(x.sq_err > 1e-16 * x.exact_norm_sq, (x.efficiency_gap ** 2 / x.n) / x.sq_err, np.nan)
    x["share_all"] = np.where(x.sq_err > 0, (x.efficiency_gap ** 2 / x.n) / x.sq_err, np.nan)
    x["ngroup"] = np.where(x.n >= 79, "n=79-101", np.where(x.n == 30, "n=30", "n=8-15"))
    x["fac"] = np.maximum(x.nmse, 1e-16) / np.maximum(x.nmse_sh, 1e-16)
    x["clipped"] = (x.efficiency_gap ** 2 / x.n) > x.sq_err
    x["clipped_nonexact"] = x.clipped & (x.nmse >= 1e-16)
    return (x.groupby(["ngroup", "method"]).agg(rows=("nmse", "size"), rows_nonexact=("share", "count"),
                                                median_gap_share=("share", "median"),
                                                max_gap_share=("share", "max"),
                                                median_gap_share_allrows=("share_all", "median"),
                                                median_factor=("fac", "median"),
                                                max_factor=("fac", "max"), rows_clipped=("clipped", "sum"),
                                                rows_clipped_nonexact=("clipped_nonexact", "sum"))
            .reset_index())


def svarm_effect(new: pd.DataFrame) -> pd.DataFrame:
    """Each rule against SVARM at n >= 79: margin raw / P / S and the part due to shifting SVARM (S - P)."""
    x = new[(new.baseline == "SVARM") & (new.pool == "against the rev pool")] if "pool" in new else new[new.baseline == "SVARM"]
    w = x.pivot_table(index=["dataset", "n", "model", "rule"], columns="convention", values="median_log10_ratio")
    v = x.pivot_table(index=["dataset", "n", "model", "rule"], columns="convention", values="verdict", aggfunc="first")
    w = w[CONVS].rename(columns={c: f"margin_{c}" for c in CONVS})
    w["svarm_shift_gain_S_minus_P"] = w.margin_S - w.margin_P
    w["P_minus_raw"] = w.margin_P - w.margin_raw
    for c in CONVS:
        w[f"verdict_{c}"] = v[c]
    return w.reset_index()


# =========================================================================== gate
def compare_frames(new: pd.DataFrame, old: pd.DataFrame, keys: list[str], name: str) -> dict:
    new, old = new.copy(), old.copy()
    for k in keys:
        new[k] = new[k].astype(str)
        old[k] = old[k].astype(str)
    j = new.merge(old, on=keys, suffixes=("_n", "_o"), how="outer", indicator=True)
    common = [c for c in old.columns if c in new.columns and c not in keys]
    mism, maxd = 0, 0.0
    bad_cols = set()
    for c in common:
        a, b = j[c + "_n"], j[c + "_o"]
        if a.dtype == bool or b.dtype == bool or a.dtype == object or b.dtype == object:
            a, b = a.astype(object).fillna('').astype(str), b.astype(object).fillna('').astype(str)
        an = pd.to_numeric(a, errors="coerce").astype(float)
        bn = pd.to_numeric(b, errors="coerce").astype(float)
        if an.notna().any() or bn.notna().any():
            both = an.notna() & bn.notna()
            d = np.abs(an[both] - bn[both])
            d = d[np.isfinite(d)]
            if len(d):
                maxd = max(maxd, float(d.max()))
            nm = int((an.isna() != bn.isna()).sum()) + int((d > 1e-12).sum())
            nm += int(((an == np.inf) != (bn == np.inf)).sum())
        else:
            nm = int((a.astype(object).fillna('').astype(str) != b.astype(object).fillna('').astype(str)).sum())
        if nm:
            bad_cols.add(c)
        mism += nm
    return dict(output=name, rows_new=len(new), rows_stored=len(old), unmatched=int((j._merge != "both").sum()),
                cells_differing=mism, max_abs_numeric_diff=maxd, columns_differing=";".join(sorted(bad_cols)))


# =========================================================================== one convention
def run_conv(conv: str, merged0, e2_0, work: str) -> dict:
    merged = apply_conv(merged0, conv)
    e2 = apply_conv(e2_0, conv)
    res = {}
    rng = np.random.default_rng(A.SEED)                     # analyze.main: one generator, stored pool first
    b_e2, _ = A.best_table(e2, "against the stored E2 pool", rng)
    b_rev, paired_rev = A.best_table(merged, "against the rev pool", rng)
    res["best"] = pd.concat([b_e2, b_rev], ignore_index=True)
    res["new"] = paired_rev[paired_rev.baseline.isin(A.NEW_LARGE)].copy()
    res["paired_rev"] = paired_rev
    res["s5"] = A.s5_table(merged)
    ksm, kinfo = ks_map(conv if conv == "P" else "raw")
    res["ks_info"] = kinfo
    merged_ks = X.replace_ks(merged, ksm)
    merged_ks["valid"] = merged_ks.status.astype(str).str.startswith("ok") & np.isfinite(merged_ks.nmse)
    rng = np.random.default_rng(A.SEED)
    res["p1_ks"], _ = A.best_table(merged_ks, "against the rev pool, KernelSHAP-stable", rng)
    variants = [("e2", e2, False), ("pre", merged, False), ("complete", merged, True),
                ("ks_stable", merged_ks, True), ("no_ks", merged[merged.method != "KernelSHAP"], True)]
    allw, s63, wc, mult = [], [], [], []
    for name, rows, comp in variants:
        wdir = os.path.join(work, conv)
        w, _ = X.winners_for(rows, wdir, name, comp)
        allw.append(w)
        cur_tags = X.distinct_curves(rows, comp)
        s63 += X.section63(w, cur_tags)
        wc.append(X.which_counts(w))
        if name in ("e2", "pre", "complete", "ks_stable"):
            m = X.multipliers(w, cur_tags)
            m["variant"] = name
            mult.append(m)
        shutil.rmtree(os.path.join(wdir, name), ignore_errors=True)
    res["winners"] = pd.concat(allw, ignore_index=True)
    res["s63"] = pd.DataFrame(s63)
    res["which"] = pd.concat(wc, ignore_index=True)
    res["mult"] = pd.concat(mult, ignore_index=True)
    W = res["winners"]
    d3w, d3c = A.winners_compare(W[W.variant == "e2"].drop(columns="variant"), W[W.variant == "pre"].drop(columns="variant"))
    res["d3w"], res["d3c"] = d3w, d3c
    for k in ("best", "new", "s5", "p1_ks", "winners", "s63", "which", "mult", "d3w", "d3c"):
        res[k] = res[k].assign(convention=conv)
    return res


def gate(res: dict) -> pd.DataFrame:
    R = L.RESULTS
    E = os.path.join(R, "extra")
    g = []
    best = res["best"].drop(columns="convention")
    g.append(compare_frames(best, pd.read_csv(os.path.join(R, "table_d1_best.csv")),
                            ["pool", "dataset", "model", "rule"], "results/table_d1_best.csv"))
    g.append(compare_frames(res["new"].drop(columns="convention"), pd.read_csv(os.path.join(R, "table_d1_new.csv")),
                            ["dataset", "model", "rule", "baseline"], "results/table_d1_new.csv"))
    g.append(compare_frames(res["s5"].drop(columns="convention"), pd.read_csv(os.path.join(R, "s5_kadd_exact.csv")),
                            ["dataset", "model"], "results/s5_kadd_exact.csv"))
    g.append(compare_frames(res["d3w"].drop(columns="convention"), pd.read_csv(os.path.join(R, "table_d3_winners.csv")),
                            ["dataset", "model", "target"], "results/table_d3_winners.csv"))
    c_old = pd.read_csv(os.path.join(R, "table_d3_counts.csv"))
    g.append(compare_frames(res["d3c"].drop(columns="convention").fillna({"target": -1}),
                            c_old.fillna({"target": -1}), ["rows", "n_group", "target", "cls"],
                            "results/table_d3_counts.csv"))
    g.append(compare_frames(res["winners"].drop(columns="convention"), pd.read_csv(os.path.join(E, "variants.csv")),
                            ["variant", "dataset", "model", "target"], "results/extra/variants.csv"))
    g.append(compare_frames(res["s63"].drop(columns="convention"), pd.read_csv(os.path.join(E, "section63.csv")),
                            ["variant", "key"], "results/extra/section63.csv"))
    g.append(compare_frames(res["which"].drop(columns="convention"), pd.read_csv(os.path.join(E, "oa3_which_counts.csv")),
                            ["variant", "group", "target"], "results/extra/oa3_which_counts.csv"))
    for v in ("e2", "pre", "complete", "ks_stable"):
        m = res["mult"][res["mult"].variant == v].drop(columns="convention")
        g.append(compare_frames(m, pd.read_csv(os.path.join(E, f"multipliers_{v}.csv")), ["dataset", "model"],
                                f"results/extra/multipliers_{v}.csv"))
    g.append(compare_frames(res["p1_ks"].drop(columns="convention"), pd.read_csv(os.path.join(E, "p1_ks_stable.csv")),
                            ["dataset", "model", "rule"], "results/extra/p1_ks_stable.csv"))
    return pd.DataFrame(g)


# =========================================================================== report helpers
def f2(x):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.2f}"


def pct(nmse):
    if nmse is None or not np.isfinite(nmse):
        return "n/a"
    if nmse < 1e-16:
        return "exact"
    return f"{100 * np.sqrt(nmse):.2g} %"


def vshort(v):
    return {"better": "better", "worse": "worse", "not distinguished": "n.d."}.get(v, str(v))


def best_cell(b, pool, ds, model, rule):
    x = b[(b.pool == pool) & (b.dataset == ds) & (b.model == model) & (b.rule == rule)]
    if x.empty:
        return "n/a"
    r = x.iloc[0]
    return (f"{str(r.baseline).replace('best: ', '')}, {f2(r.median_log10_ratio)} [{f2(r.ci_lo)}, {f2(r.ci_hi)}], "
            f"{vshort(r.verdict)}; rel. err. {pct(r.rule_median_nmse)} / {pct(r.base_median_nmse)}")


def counts_str(b, pool, rule):
    x = b[(b.pool == pool) & (b.rule == rule)]
    return f"{(x.verdict == 'better').sum()}/{(x.verdict == 'not distinguished').sum()}/{(x.verdict == 'worse').sum()}"


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


# =========================================================================== main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=None)
    a = ap.parse_args(argv)
    work = a.work or tempfile.mkdtemp(prefix="d_shift_")
    merged0 = A.prepare(pd.read_csv(os.path.join(L.RESULTS, "merged_e2", "all_rows.csv"), low_memory=False))
    e2_0 = A.prepare(pd.read_csv(L.E2_ROWS, low_memory=False))

    idc = identity_checks(merged0)
    idc.to_csv(os.path.join(OUT, "identity_check.csv"), index=False)
    eff = shift_effect(merged0)
    eff.to_csv(os.path.join(OUT, "shift_effect.csv"), index=False)

    import pickle
    cache = os.path.join(work, "res.pkl")
    if os.path.exists(cache):                       # results of an earlier run with the same --work folder
        with open(cache, "rb") as fh:
            res = pickle.load(fh)
    else:
        res = {}
        for conv in CONVS:
            print(f"convention {conv}", flush=True)
            res[conv] = run_conv(conv, merged0, e2_0, work)
        with open(cache, "wb") as fh:
            pickle.dump(res, fh)
    gt = gate(res["raw"])
    gt.to_csv(os.path.join(OUT, "gate_raw.csv"), index=False)
    cat = lambda k: pd.concat([res[c][k] for c in CONVS], ignore_index=True)  # noqa: E731
    cat("best").to_csv(os.path.join(OUT, "p1_best.csv"), index=False)
    cat("new").to_csv(os.path.join(OUT, "p1_new.csv"), index=False)
    sv = svarm_effect(cat("new"))
    sv.to_csv(os.path.join(OUT, "svarm_effect.csv"), index=False)
    cat("p1_ks").to_csv(os.path.join(OUT, "p1_ks_stable.csv"), index=False)
    cat("s5").to_csv(os.path.join(OUT, "s5_kadd.csv"), index=False)
    cat("winners").to_csv(os.path.join(OUT, "winners.csv"), index=False)
    cat("d3w").to_csv(os.path.join(OUT, "d3_winners.csv"), index=False)
    cat("d3c").to_csv(os.path.join(OUT, "d3_counts.csv"), index=False)
    cat("s63").to_csv(os.path.join(OUT, "section63.csv"), index=False)
    cat("which").to_csv(os.path.join(OUT, "which_counts.csv"), index=False)
    cat("mult").to_csv(os.path.join(OUT, "multipliers.csv"), index=False)
    s1 = []
    for c in CONVS:
        b = res[c]["best"]
        for (pool, rule), x in b.groupby(["pool", "rule"]):
            s1.append(dict(convention=c, pool=pool, rule=rule, better=int((x.verdict == "better").sum()),
                           not_distinguished=int((x.verdict == "not distinguished").sum()),
                           worse=int((x.verdict == "worse").sum())))
    s1 = pd.DataFrame(s1)
    s1.to_csv(os.path.join(OUT, "s1_counts.csv"), index=False)
    write_summary(res, gt, idc, eff, s1, sv)
    print(f"wrote {rel(OUT)}")
    return 0


def write_summary(res, gt, idc, eff, s1, sv):
    say("# Item D re-scored with the shift (generated by analyze_shift.py; do not edit)")
    say()
    say("Shift: phi_sh = phi_raw - gap/n per stored row (per seed), through the projection identity "
        "nmse_sh = max(sq_err - gap^2/n, 0)/|phi|^2 (`R_shift/r_lib.nmse_sh_from_stored`). Conventions: "
        "**raw** = stored values (gate); **P** = every method shifted (rules, FFD-RD, all baselines; best baseline "
        "re-selected); **S** = our rules shifted (H(k,l), Simpson, hybrid), FFD-RD and baselines as stored. "
        "Orientation everywhere: log10(nmse comparator / nmse rule), positive = the rule more accurate; floor 1e-16; "
        "verdict from the bootstrap 95 % interval of the median. All analysis code is "
        "the item's own (analyze.py, analyze_extra.py, calls_lib.winners) with the same generator seeds.")
    say()
    say("## Gate: raw against the stored outputs")
    say()
    say(md_table(list(gt.columns), gt.values.tolist()))
    say()
    say("## Identity against directly shifted values (R_shift)")
    say()
    say(md_table(["source", "group", "method", "rows", "raw max abs diff", "shifted max abs diff", "shifted max rel diff"],
                 [[r.source, r.group, r.method, r.rows, f"{r.raw_max_abs_diff:.1e}", f"{r.shifted_max_abs_diff:.1e}",
                   f"{r.shifted_max_rel_diff:.1e}"] for r in idc.itertuples()]))
    say()
    ki = res["P"]["ks_info"]
    say(f"KernelSHAP-stable: largest change of nmse by the shift over all {ki['d0_stable_rows_all_benches']:,} D0 "
        f"stable rows: {ki['d0_stable_max_nmse_shift']:.1e}; in P, {ki.get('ks_rows_shifted_by_identity', 0):,} rows "
        f"shifted by the identity, {ki.get('ks_rows_grid_unchanged', 0):,} grid rows (no stored gap) used unchanged.")
    say()
    say("## How much the shift moves each method (all valid rows of merged_e2: E2 + D)")
    say()
    say("Share = (gap^2/n) / raw squared error. **Median share and largest share are over the rows whose raw nmse "
        "is above 1e-16 only** (R_shift's rule; column `rows_nonexact`). Rows that are already exact are left out "
        "because there both terms are round-off and their ratio is noise; the median over all rows with sq_err > 0 "
        "is given too (`median share, all rows`) and is higher for methods that are often exact. Factor = raw nmse / "
        "shifted nmse (both clipped at 1e-16), over all rows. Clipped = rows where gap^2/n exceeds sq_err "
        "(shifted squared error set to 0).")
    say()
    e = eff[eff.ngroup == "n=79-101"]
    say(md_table(["n", "method", "rows", "rows non-exact", "median share", "largest share", "median share, all rows",
                  "median factor", "largest factor", "clipped (of them non-exact)"],
                 [[r.ngroup, r.method, r.rows, r.rows_nonexact, f"{r.median_gap_share:.3g}", f"{r.max_gap_share:.2g}",
                   f"{r.median_gap_share_allrows:.3g}", f"{r.median_factor:.3g}", f"{r.max_factor:.3g}",
                   f"{int(r.rows_clipped)} ({int(r.rows_clipped_nonexact)})"] for r in e.itertuples()]))
    say()
    say(f"Clipped rows over all n: {int(eff.rows_clipped.sum())}, of them with raw nmse >= 1e-16: "
        f"{int(eff.rows_clipped_nonexact.sum())}.")
    say()
    say("(n = 8-15 and n = 30 in `shift_effect.csv`.)")
    say()
    # ---------------------------------------------------------------- P1
    say("## P1: hybrid against the best baseline at its budget, n = 79 and 101")
    say()
    say("Cell: best baseline, median [95 % CI], verdict; relative error hybrid / best (sqrt of the median nmse).")
    say()
    b0 = res["raw"]["best"]
    settings = b0[b0.rule == "hybrid"][["dataset", "model"]].drop_duplicates().values.tolist()
    deep = {"rf", "xgb6"}
    for pool in ("against the rev pool", "against the stored E2 pool"):
        say(f"### {pool}")
        say()
        rows = []
        for ds, model in sorted(settings, key=lambda t: (t[1] not in deep, t[0], t[1])):
            rows.append([f"{ds} {model}{' *' if model in deep else ''}"]
                        + [best_cell(res[c]["best"], pool, ds, model, "hybrid") for c in CONVS])
        say(md_table(["setting", "raw", "P", "S"], rows))
        say()
        say("Hybrid verdict counts (better / n.d. / worse): " + "; ".join(
            f"{c}: {counts_str(res[c]['best'], pool, 'hybrid')}" for c in CONVS))
        say()
    # deep-tree factors
    say("Shift factor of the medians in the four deep-tree settings (rev pool, raw median / P median):")
    say()
    rows = []
    for ds, model in sorted(settings):
        if model not in deep:
            continue
        r0 = res["raw"]["best"]
        rp = res["P"]["best"]
        x0 = r0[(r0.pool == "against the rev pool") & (r0.dataset == ds) & (r0.model == model) & (r0.rule == "hybrid")].iloc[0]
        xp = rp[(rp.pool == "against the rev pool") & (rp.dataset == ds) & (rp.model == model) & (rp.rule == "hybrid")].iloc[0]
        rows.append([f"{ds} {model}", f"{x0.rule_median_nmse:.3g} -> {xp.rule_median_nmse:.3g}",
                     f"{max(x0.rule_median_nmse, 1e-16) / max(xp.rule_median_nmse, 1e-16):.3g}",
                     f"{x0.baseline} {x0.base_median_nmse:.3g} -> {xp.baseline} {xp.base_median_nmse:.3g}",
                     f"{max(x0.base_median_nmse, 1e-16) / max(xp.base_median_nmse, 1e-16):.3g}",
                     f"{xp.median_log10_ratio - x0.median_log10_ratio:+.2f}"])
    say(md_table(["setting", "hybrid median nmse raw -> P", "factor", "best baseline median raw -> P", "factor",
                  "margin change (dex)"], rows))
    say()
    # new baselines
    say("### Each new baseline against the hybrid, four deep-tree settings (median log10 ratio range; verdicts)")
    say()
    rows = []
    for meth in ("OddSHAP-eta5", "SVARM", "kADDSHAP-3"):
        cells = []
        for c in CONVS:
            x = res[c]["new"]
            x = x[(x.rule == "hybrid") & (x.baseline == meth) & x.model.isin(deep)]
            cells.append(f"{x.median_log10_ratio.min():.2f} to {x.median_log10_ratio.max():.2f}; "
                         f"{(x.verdict == 'better').sum()}/{(x.verdict == 'not distinguished').sum()}/"
                         f"{(x.verdict == 'worse').sum()}")
        rows.append([meth] + cells)
    say(md_table(["baseline", "raw", "P", "S"], rows))
    say()
    say("### What shifting SVARM itself does (svarm_effect.csv, all 10 settings at n >= 79)")
    say()
    say("S - P = margin with SVARM raw minus margin with SVARM shifted, both with the rule shifted: the part of the "
        "margin that SVARM's own shift takes away (positive = SVARM gains from its shift). P - raw = total change.")
    say()
    rows = []
    for rule, g in sv.groupby("rule"):
        dg = g[g.model.isin(deep)]
        rows.append([SHORT.get(rule, rule), f"{g.svarm_shift_gain_S_minus_P.min():+.4f} to {g.svarm_shift_gain_S_minus_P.max():+.4f}",
                     f"{dg.svarm_shift_gain_S_minus_P.min():+.4f} to {dg.svarm_shift_gain_S_minus_P.max():+.4f}",
                     f"{g.P_minus_raw.min():+.4f} to {g.P_minus_raw.max():+.4f}",
                     f"{g.margin_P.min():.2f} to {g.margin_P.max():.2f}",
                     " ".join(f"{c}:{(g[f'verdict_{c}'] == 'better').sum()}/{(g[f'verdict_{c}'] == 'not distinguished').sum()}/"
                              f"{(g[f'verdict_{c}'] == 'worse').sum()}" for c in CONVS)])
    say(md_table(["rule", "S - P, 10 settings (dex)", "S - P, 4 deep settings (dex)", "P - raw (dex)",
                  "margin under P (dex)", "verdicts b/nd/w"], rows))
    say()
    say("FFD-RD is a competitor, so under S it stays raw; its S - P is the effect of shifting FFD-RD and SVARM "
        "together and is not SVARM's part alone.")
    say()
    rows = []
    for c in CONVS:
        p = res[c]["paired_rev"]
        p = p[(p.rule == "hybrid") & p.model.isin(deep)]
        d = []
        for (ds, model), g in p.groupby(["dataset", "model"]):
            t = g[g.baseline == "OddSHAP-eta5"].median_log10_ratio
            o = g[g.baseline == "OddSHAP"].median_log10_ratio
            if len(t) and len(o):
                d.append(float(o.iloc[0] - t.iloc[0]))
        rows.append([c, f"{min(d):.2f} to {max(d):.2f}"])
    say("Tuned OddSHAP less accurate than OddSHAP (eta = 10): difference of the median log10 ratios against the "
        "hybrid, OddSHAP minus tuned; negative = tuned OddSHAP less accurate than OddSHAP:")
    say()
    say(md_table(["convention", "range over the 4 deep settings (dex)"], rows))
    say()
    # ---------------------------------------------------------------- S1
    say("## S1: verdict counts of every rule against the best baseline, 10 settings at n >= 79")
    say()
    rows = []
    for rule in ["hermite(1,1)", "hermite(2,1)", "hermite(2,2)", "ffd_rd", "hybrid"]:
        r = [SHORT[rule]]
        for c in CONVS:
            r.append(" -> ".join(counts_str(res[c]["best"], p, rule)
                                 for p in ("against the stored E2 pool", "against the rev pool")))
        rows.append(r)
    say(md_table(["rule", "raw: stored -> rev", "P: stored -> rev", "S: stored -> rev"], rows))
    say()
    say("Every (rule, setting) whose rev-pool verdict differs between conventions:")
    say()
    rows = []
    br = {c: res[c]["best"][res[c]["best"].pool == "against the rev pool"].set_index(["dataset", "model", "rule"])
          for c in CONVS}
    for k, r0 in br["raw"].iterrows():
        cells = []
        changed = False
        for c in CONVS:
            r = br[c].loc[k]
            cells.append(f"{str(r.baseline).replace('best: ', '')} {f2(r.median_log10_ratio)} "
                         f"[{f2(r.ci_lo)}, {f2(r.ci_hi)}] {vshort(r.verdict)}")
            changed |= r.verdict != r0.verdict
        if changed:
            rows.append([f"{k[0]} {k[1]}", SHORT.get(k[2], k[2])] + cells)
    say(md_table(["setting", "rule", "raw", "P", "S"], rows) if rows else "none")
    say()
    say("Same comparison against the stored E2 pool:")
    say()
    rows = []
    bs = {c: res[c]["best"][res[c]["best"].pool == "against the stored E2 pool"].set_index(["dataset", "model", "rule"])
          for c in CONVS}
    for k, r0 in bs["raw"].iterrows():
        cells, changed = [], False
        for c in CONVS:
            r = bs[c].loc[k]
            cells.append(f"{str(r.baseline).replace('best: ', '')} {f2(r.median_log10_ratio)} "
                         f"[{f2(r.ci_lo)}, {f2(r.ci_hi)}] {vshort(r.verdict)}")
            changed |= r.verdict != r0.verdict
        if changed:
            rows.append([f"{k[0]} {k[1]}", SHORT.get(k[2], k[2])] + cells)
    say(md_table(["setting", "rule", "raw", "P", "S"], rows) if rows else "none")
    say()
    say("P1 with KernelSHAP-stable in the rev pool: hybrid verdict counts " + "; ".join(
        f"{c}: {counts_str(res[c]['p1_ks'], 'against the rev pool, KernelSHAP-stable', 'hybrid')}" for c in CONVS)
        + ". Cells whose best baseline or verdict differs from the plain rev pool of the same convention: " + "; ".join(
        f"{c}: {ks_diff(res[c])}" for c in CONVS) + ".")
    say()
    # ---------------------------------------------------------------- S5
    say("## S5: kADD-SHAP-3 at H(2,2)'s budget, depth 3 and 4, n >= 79")
    say()
    rows = []
    for r in res["raw"]["s5"].itertuples():
        cells = [f"{r.dataset} {r.model}"]
        for c in CONVS:
            x = res[c]["s5"]
            x = x[(x.dataset == r.dataset) & (x.model == r.model)].iloc[0]
            cells.append(f"median {x.median_nmse:.2g}, exact {x.n_exact}/{x.n}")
        rows.append(cells)
    say(md_table(["setting", "raw", "P", "S"], rows))
    say()
    # ---------------------------------------------------------------- P2
    say("## P2: evaluations to a target (calls_lib.winners), variant `complete` (the report's)")
    say()
    say("Cell: rule (of which censored) / tie / baseline / none; FFD-RD wins in brackets if any. "
        "Left of the arrow E2 rows alone, right with D.")
    say()
    groups = ["trees depth<=4, n=8-101", "deep, n=8-15", "deep, n=30", "deep, n=79-101"]
    for c in CONVS:
        wc = res[c]["which"]
        say(f"### {CONV_LABEL[c]}")
        say()
        rows = []
        for t in X.TARGETS:
            r = [f"{100 * np.sqrt(t):g} %"]
            for g in groups:
                cell = []
                for v in ("e2", "complete"):
                    x = wc[(wc.variant == v) & (wc.group == g) & np.isclose(wc.target, t)].iloc[0]
                    rr = f"{x.rule - x.rule_censored}" + (f"+{x.rule_censored}c" if x.rule_censored else "")
                    cell.append(f"{rr}/{x.tie}/{x.base}/{x.none}" + (f" [{x.ffd} ffd]" if x.ffd else ""))
                r.append(" -> ".join(cell))
            rows.append(r)
        say(md_table(["target"] + [f"{g} ({wc[(wc.variant == 'e2') & (wc.group == g)].settings.iloc[0]})"
                                   for g in groups], rows))
        say()
        W = res[c]["winners"]
        for v in ("e2", "pre", "complete", "ks_stable"):
            x = W[W.variant == v]
            say(f"- {v}: right-censored rule wins {int(x.censored.sum())}: "
                + ", ".join(f"{r.dataset} {r.model} {100 * np.sqrt(r.target):g} %" for r in x[x.censored].itertuples()))
        say()
    # KS variants agreement
    rows = []
    for c in CONVS:
        W = res[c]["winners"]
        k = ["dataset", "model", "target"]
        base = W[W.variant == "complete"].set_index(k)
        for v in ("ks_stable", "no_ks"):
            o = W[W.variant == v].set_index(k).reindex(base.index)
            dif = ((o.cls != base.cls) | (o.label.astype(str) != base.label.astype(str))
                   | ~np.isclose(o.calls.fillna(-1), base.calls.fillna(-1)) | (o.censored != base.censored))
            rows.append([c, v, int(dif.sum())])
    say("KernelSHAP versions of the target table: cells whose class, winner, count or censor mark differ from "
        "`complete`:")
    say()
    say(md_table(["convention", "variant", "cells differing (of 160)"], rows))
    say()
    # the 9 rule wins censored in variant e2 + the two at 101
    say("### The rule wins censored in variant `e2` and the two at 101 features (variant `complete`)")
    say()
    e2raw = res["raw"]["winners"]
    cens = e2raw[(e2raw.variant == "e2") & e2raw.censored][["dataset", "model", "target"]].values.tolist()
    rows = []
    for ds, model, t in cens:
        r = [f"{ds} {model} {100 * np.sqrt(t):g} %"]
        for c in CONVS:
            W = res[c]["winners"]
            x = W[(W.variant == "complete") & (W.dataset == ds) & (W.model == model) & np.isclose(W.target, t)].iloc[0]
            bb = "none" if not np.isfinite(x.best_base_calls) else f"{x.best_base} at {x.best_base_calls:g}"
            r.append(f"{x.cls} {label_str(x.label)} at {x.calls:g}{' (censored)' if x.censored else ''}; base: {bb}")
        rows.append(r)
    say(md_table(["cell (raw E2: censored)", "raw", "P", "S"], rows))
    say()
    # class changes
    say("### Cells whose class changes")
    say()
    for c in CONVS:
        W = res[c]["winners"]
        k = ["dataset", "model", "target"]
        a = W[W.variant == "e2"].set_index(k)
        b = W[W.variant == "complete"].set_index(k)
        ch = b[a.reindex(b.index).cls != b.cls]
        say(f"- {c}, E2 -> E2 + D: {len(ch)} cells: " + "; ".join(
            f"{i[0]} {i[1]} {100 * np.sqrt(i[2]):g} % {a.loc[i].cls} -> {r.cls} ({label_str(r.label)} {r.calls:g})"
            for i, r in ch.iterrows()))
    say()
    for c in ("P", "S"):
        for v in ("e2", "complete"):
            W0, W1 = res["raw"]["winners"], res[c]["winners"]
            k = ["dataset", "model", "target"]
            a = W0[W0.variant == v].set_index(k)
            b = W1[W1.variant == v].set_index(k).reindex(a.index)
            dif = (a.cls != b.cls) | (a.label.astype(str) != b.label.astype(str)) | \
                ~np.isclose(a.calls.fillna(-1), b.calls.fillna(-1)) | (a.censored != b.censored)
            ch = a[dif]
            say(f"- raw -> {c}, variant {v}: {int(dif.sum())} cells differ (class, winner, count or censor mark); "
                f"class changes {int((a.cls != b.cls).sum())}:")
            for i, r in ch.iterrows():
                q = b.loc[i]
                say(f"  - {i[0]} {i[1]} {100 * np.sqrt(i[2]):g} %: {r.cls} {label_str(r.label)} {r.calls:g}"
                    f"{' c' if r.censored else ''} -> {q.cls} {label_str(q.label)} {q.calls:g}{' c' if q.censored else ''}")
    say()
    # ---------------------------------------------------------------- Section 6.3
    say("## Section 6.3 / Online Appendix 3 counts (variant e2 = stored rows, complete = with D)")
    say()
    rows = []
    s = {c: res[c]["s63"] for c in CONVS}
    for v in ("e2", "complete"):
        keys = s["raw"][s["raw"].variant == v].key.tolist()
        for key in keys:
            if "winners" in key or "(setting," in key:
                continue
            vals = [str(s[c][(s[c].variant == v) & (s[c].key == key)].value.iloc[0]) for c in CONVS]
            rows.append([v, key] + [x if len(x) < 140 else x[:137] + "..." for x in vals])
    say(md_table(["rows", "count", "raw", "P", "S"], rows))
    say()
    # ---------------------------------------------------------------- S6
    say("## S6: measured multipliers, deep trees n = 12 to 30 (variant complete)")
    say()
    rows = []
    m0 = res["raw"]["mult"]
    for r in m0[m0.variant == "complete"].itertuples():
        cells = [f"{r.dataset} ({r.n}) {r.model}"]
        for c in CONVS:
            m = res[c]["mult"]
            x = m[(m.variant == "complete") & (m.dataset == r.dataset) & (m.model == r.model)].iloc[0]
            cells.append(f"hybrid {pct(x.hybrid_median_nmse)}; " + (
                f"{x.baseline} at {x.baseline_calls:g} ({x.factor:.1f}x)" if not x.censored
                else f"none by {x.largest_baseline_calls:g} (> {x.factor_lower_bound:.2f}x)"))
        rows.append(cells)
    say(md_table(["setting", "raw", "P", "S"], rows))
    say()
    with open(os.path.join(OUT, "summary_shift.md"), "w") as fh:
        fh.write("\n".join(LINES) + "\n")


def label_str(lab):
    s = str(lab)
    return s.replace("('", "").replace("')", "").replace("', '", ": ")


def ks_diff(r):
    a = r["best"][r["best"].pool == "against the rev pool"].set_index(["dataset", "model", "rule"])
    b = r["p1_ks"].set_index(["dataset", "model", "rule"]).reindex(a.index)
    d = (a.baseline != b.baseline) | (a.verdict != b.verdict)
    return str(int(d.sum()))


if __name__ == "__main__":
    sys.exit(main())
