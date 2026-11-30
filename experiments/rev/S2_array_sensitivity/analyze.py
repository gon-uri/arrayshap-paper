"""Analysis of item S2.

Reads results/rows.csv and results/diag.csv (collect.py) and the stored E2/E3 rows; writes
results/draws.csv, results/settings.csv, results/summary.md and results/table_sensitivity.tex.

    .venv/bin/python experiments/rev/S2_array_sensitivity/analyze.py
    .venv/bin/python experiments/rev/S2_array_sensitivity/analyze.py --smoke   # plumbing test only
    .venv/bin/python experiments/rev/S2_array_sensitivity/analyze.py --shift   # shifted rule, results_shift/

--shift (shifted rule) reads results_shift/rows.csv (collect.py
--shift) and writes into results_shift/ (1) the unshifted analysis of these units, by the code above
(draws.csv, settings.csv, summary.md, table_sensitivity.tex; a check against results/), and (2) the same analysis
for the shifted values (draws_shift.csv, settings_shift.csv, summary_shift.md, table_sensitivity_shift.tex): the
hybrid's nmse is replaced by the nmse of its efficient values, and the best baseline is the best SHIFTED baseline at
the hybrid's budget as item R selected it (R_shift/results/paired_e2.csv and paired_e3.csv, variant "shifted"); its
per-instance shifted nmse is item R's direct recomputation where R ran the baselines on saved tables (n <= 16) and
the projection identity max(sq_err - gap^2/n, 0)/|phi|^2 on the stored rows elsewhere (n = 30, 79, 101), seeds
averaged.  Columns a, x, a-bar stay those of the unshifted values.  compare_shift.csv puts both side by side.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s2_lib as S  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CLASS_ORDER = ["E2 xgb6", "E2 rf", "E3 svm", "E3 mlp", "E3 knn"]
TOL_MARGIN = 1e-9


# =========================================================================== inputs
def load_baselines() -> tuple[pd.DataFrame, pd.DataFrame]:
    best = pd.concat([S.stored_best("e2"), S.stored_best("e3")], ignore_index=True)
    bpi = []
    for src in ("e2", "e3"):
        b = S.best_per_instance(src, best[best.src == src])
        b["src"] = src
        bpi.append(b)
    return best, pd.concat(bpi, ignore_index=True)


def load_baselines_shift() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(best, per-instance nmse_best, checks) for the shifted comparison; see the module docstring."""
    import glob

    rdir = os.path.join(S.REV, "R_shift", "results")
    best = []
    for src in ("e2", "e3"):
        p = pd.read_csv(os.path.join(rdir, f"paired_{src}.csv"))
        h = p[(p.rule == "hybrid") & p.is_best.astype(bool) & (p.variant == "shifted")].copy()
        h["best"] = h.baseline.str.replace("best: ", "", regex=False)
        h["src"] = src
        best.append(h)
    best = pd.concat(best, ignore_index=True)
    ub = pd.concat([pd.read_csv(f, usecols=["dataset", "model", "instance", "method", "seed", "budget", "gate_ok",
                                             "nmse", "nmse_sh"])
                    for f in sorted(glob.glob(os.path.join(rdir, "..", "results", "units", "*__base.csv")))],
                   ignore_index=True)
    ub = ub[ub.gate_ok == 1].drop_duplicates(["dataset", "model", "instance", "method", "seed", "budget"])
    cols = ["dataset", "n", "model", "instance", "method", "kind", "budget_tag", "budget", "seed", "nmse", "sq_err",
            "exact_norm_sq", "efficiency_gap", "status"]
    out, n_direct, n_identity, raw_diff = [], 0, 0, 0.0
    for src in ("e2", "e3"):
        d = pd.read_csv(os.path.join(S.EXP, "results", src, "all_rows.csv"), usecols=cols, low_memory=False)
        d = d[d.kind == "baseline"]
        d = d[d.status.astype(str).str.startswith("ok") & np.isfinite(d.nmse)]
        d = d.assign(budget_tag=d.budget_tag.astype(str).str.split("|")).explode("budget_tag")
        d = d[d.budget_tag == "hybrid"]
        key = best[best.src == src][["dataset", "model", "best"]].rename(columns={"best": "method"})
        d = d.merge(key, on=["dataset", "model", "method"])
        d["nmse_sh"] = np.maximum(d.sq_err - d.efficiency_gap ** 2 / d.n, 0.0) / d.exact_norm_sq
        m = d.merge(ub.rename(columns={"nmse": "nmse_r", "nmse_sh": "nmse_sh_r"}),
                    on=["dataset", "model", "instance", "method", "seed", "budget"], how="left")
        has = np.isfinite(m.nmse_sh_r)
        if has.any():
            raw_diff = max(raw_diff, float(np.max(np.abs(m.nmse_r[has] - m.nmse[has]) / np.maximum(m.nmse[has], 1e-300))))
        m["nmse_sh"] = np.where(has, m.nmse_sh_r, m.nmse_sh)
        n_direct += int(has.sum())
        n_identity += int((~has).sum())
        g = m.groupby(["dataset", "model", "instance"], as_index=False).agg(nmse_best=("nmse_sh", "mean"),
                                                                           nmse_best_raw=("nmse", "mean"))
        g["src"] = src
        out.append(g)
    checks = dict(baseline_rows_direct=n_direct, baseline_rows_identity=n_identity,
                  max_rel_diff_raw_R_vs_stored=raw_diff)
    return best, pd.concat(out, ignore_index=True), checks


def shifted_rows(rows: pd.DataFrame) -> pd.DataFrame:
    r = rows.copy()
    r["nmse_raw"], r["sqrt_nmse_raw"] = r.nmse, r.sqrt_nmse
    r["nmse"], r["sqrt_nmse"] = r.nmse_sh, r.sqrt_nmse_sh
    return r


def spearman(a, b) -> float:
    from scipy.stats import spearmanr

    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return np.nan
    return float(spearmanr(a[ok], b[ok]).statistic)


def pct(x, q):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, q)) if len(x) else np.nan


# =========================================================================== per setting and draw
def per_draw(rows: pd.DataFrame, bpi: pd.DataFrame) -> pd.DataFrame:
    rows = rows.copy()
    rows["src"] = np.where(rows.block == "e3", "e3", "e2")
    rows = rows.merge(bpi, on=["src", "dataset", "model", "instance"], how="left")
    out = []
    for (block, ds, model, arm, d), g in rows.groupby(["block", "dataset", "model", "arm", "draw"]):
        s = S.setting_by(block, ds, model)
        use = g[(g.small_norm == 0) & np.isfinite(g.nmse)]
        r = dict(key=s["key"], part=s["part"], cls=s["cls"], in_class=s["in_class"], block=block, dataset=ds,
                 n=s["n"], model=model, arm=arm, draw=int(d), n_instances=len(use),
                 n_small_norm=int((g.small_norm == 1).sum()),
                 median_nmse=float(np.median(use.nmse)) if len(use) else np.nan,
                 median_rel_err=float(np.median(use.sqrt_nmse)) if len(use) else np.nan,
                 max_nmse=float(use.nmse.max()) if len(use) else np.nan,
                 median_n_distinct=float(np.median(g.n_distinct)), min_n_distinct=int(g.n_distinct.min()),
                 max_n_distinct=int(g.n_distinct.max()),
                 median_a=float(np.median(use.a)) if len(use) else np.nan,
                 median_abar=float(np.median(use.abar)) if len(use) and use.abar.notna().any() else np.nan)
        pair = use[np.isfinite(use.nmse_best)]
        r["n_pairs"] = len(pair)
        for tag, floor in (("", S.FLOOR), ("_1e12", S.FLOOR_SENS)):
            if len(pair):
                lr = S.log_ratio(pair.nmse_best.values, pair.nmse.values, floor)
                rkey = s["key"] + tag + ("" if arm in ("flip", "bench") else f"|{arm}")
                med, lo, hi = S.boot_median(lr, S.boot_rng(rkey, int(d)))
                r.update({f"median_log_ratio{tag}": med, f"ci_lo{tag}": lo, f"ci_hi{tag}": hi,
                          f"verdict{tag}": S.verdict(lo, hi), f"frac_won{tag}": float(np.mean(lr > 0))})
            else:
                r.update({f"median_log_ratio{tag}": np.nan, f"ci_lo{tag}": np.nan, f"ci_hi{tag}": np.nan,
                          f"verdict{tag}": "no baseline", f"frac_won{tag}": np.nan})
        out.append(r)
    return pd.DataFrame(out)


def argmin_draw(draws, v) -> int:
    v = np.asarray(v, float)
    return int(draws[np.nanargmin(v)]) if np.isfinite(v).any() else -1


def classify(share_better: float, all_positive: bool) -> str:
    if not np.isfinite(share_better):
        return "n/a"
    if share_better == 1.0:
        return "robust"
    if share_better >= 0.95 and all_positive:
        return "robust with exceptions"
    return "array-dependent"


def arm_stats(rand: pd.DataFrame, d0, n_planned: int, p: str) -> dict:
    """Statistics and the class of section 5 over the random draws of one arm
    (prefix p: "" for the arm "flip", "cols_" for the columns-only arm)."""
    r = {f"{p}n_draws_done": len(rand)}
    r[f"{p}status"] = "not run" if len(rand) == 0 else ("complete" if len(rand) >= n_planned else "partial")
    if len(rand) == 0:
        return r
    x, y = rand.median_rel_err.values, rand.median_log_ratio.values
    for name, v in (("rel_err", x), ("log_ratio", y)):
        r.update({f"{p}{name}_min": pct(v, 0), f"{p}{name}_p5": pct(v, 5), f"{p}{name}_median": pct(v, 50),
                  f"{p}{name}_p95": pct(v, 95), f"{p}{name}_max": pct(v, 100)})
    r[f"{p}share_positive"] = float(np.mean(y > 0))
    r[f"{p}share_better"] = float(np.mean(rand.verdict == "better"))
    r[f"{p}share_better_1e12"] = float(np.mean(rand.verdict_1e12 == "better"))
    r[f"{p}worst_ci_lo"] = float(rand.ci_lo.min())
    r[f"{p}worst_ci_lo_draw"] = argmin_draw(rand.draw.values, rand.ci_lo.values)
    r[f"{p}worst_log_ratio_draw"] = argmin_draw(rand.draw.values, y)
    r[f"{p}class"] = (classify(r[f"{p}share_better"], bool(np.all(y > 0))) if r[f"{p}status"] == "complete"
                      else "n/a (incomplete)")
    r[f"{p}median_n_distinct_range"] = f"{int(rand.min_n_distinct.min())}-{int(rand.max_n_distinct.max())}"
    if d0 is not None:
        r[f"{p}draw0_percentile_rel_err"] = float(100.0 * (np.sum(x < d0.median_rel_err)
                                                           + 0.5 * np.sum(x == d0.median_rel_err)) / len(x))
    return r


def per_setting(dr: pd.DataFrame, rows: pd.DataFrame, best: pd.DataFrame,
                mc_check: bool = True) -> tuple[pd.DataFrame, list[str]]:
    gates, out = [], []
    for s in S.settings():
        g = dr[dr.key == s["key"]]
        r = dict(key=s["key"], part=s["part"], cls=s["cls"], in_class=s["in_class"], block=s["block"],
                 dataset=s["dataset"], n=s["n"], model=s["model"], n_draws_planned=s["n_draws"])
        rand = g[(g.draw >= 1) & (g.arm == "flip")].sort_values("draw")
        rand_c = g[(g.draw >= 1) & (g.arm == "cols")].sort_values("draw")
        d0 = g[g.draw == 0]
        r["n_draws_done"] = len(rand)
        r["status"] = "not run" if len(g) == 0 else ("complete" if len(rand) >= s["n_draws"] else "partial")
        if len(g) == 0:
            out.append(r)
            continue
        if s["in_class"]:
            r["max_nmse"] = float(g.max_nmse.max())
            r["max_nmse_random"] = float(rand.max_nmse.max()) if len(rand) else np.nan
            out.append(r)
            continue
        d0r = d0.iloc[0] if len(d0) else None
        r.update(arm_stats(rand, d0r, s["n_draws"], ""))
        r["status"] = "not run" if len(g) == 0 else r["status"]
        r.update(arm_stats(rand_c, d0r, s["n_draws"], "cols_"))
        # paired effect of the flips: per instance and draw log10(nmse cols / nmse flip), floored
        sub = rows[(rows.block == s["block"]) & (rows.dataset == s["dataset"]) & (rows.model == s["model"])
                   & (rows.draw >= 1) & (rows.small_norm == 0)]
        pv = sub.pivot_table(index=["instance", "draw"], columns="arm", values="nmse", aggfunc="first")
        if {"flip", "cols"} <= set(pv.columns):
            pv = pv.dropna(subset=["flip", "cols"])
            fe_ = S.log_ratio(pv["cols"].values, pv["flip"].values)
            r["flip_effect_median"] = float(np.median(fe_)) if len(fe_) else np.nan
            r["flip_effect_share_pos"] = float(np.mean(fe_ > 0)) if len(fe_) else np.nan
            r["flip_effect_pairs"] = int(len(fe_))
        # repeated arrays (same instance, same set of coalitions, in two draws of one arm
        if "array_key" in sub:
            dup = sub.groupby(["arm", "instance"]).array_key.agg(lambda k: len(k) - k.nunique())
            r["repeated_arrays"] = int(dup.sum())
            d0k = rows[(rows.block == s["block"]) & (rows.dataset == s["dataset"]) & (rows.model == s["model"])
                       & (rows.draw == 0)][["instance", "array_key"]].rename(columns={"array_key": "k0"})
            m = sub.merge(d0k, on="instance")
            r["random_equal_to_draw0"] = int((m.array_key == m.k0).sum())
        if len(d0):
            d0 = d0.iloc[0]
            r.update(rel_err_draw0=float(d0.median_rel_err), log_ratio_draw0=float(d0.median_log_ratio),
                     ci_lo_draw0=float(d0.ci_lo), ci_hi_draw0=float(d0.ci_hi), verdict_draw0=d0.verdict)
            sb = best[(best.src == ("e3" if s["block"] == "e3" else "e2")) & (best.dataset == s["dataset"])
                      & (best.model == s["model"])]
            if len(sb) == 1:
                sb = sb.iloc[0]
                r.update(best=sb.best, stored_margin=float(sb.median_log10_ratio), stored_ci_lo=float(sb.ci_lo),
                         stored_ci_hi=float(sb.ci_hi))
                if int(d0.n_pairs) == 30 and abs(r["log_ratio_draw0"] - r["stored_margin"]) > TOL_MARGIN:
                    gates.append(f"{s['key']}: draw-0 median log ratio {r['log_ratio_draw0']:.12g} != stored "
                                 f"{r['stored_margin']:.12g}")
        if s["part"] == "T" and len(rand) and mc_check:
            # q + a-bar is the expectation over flips: the check uses the flip arm only
            rr = rows[(rows.block == s["block"]) & (rows.dataset == s["dataset"]) & (rows.model == s["model"])
                      & (rows.draw >= 1) & (rows.arm == "flip") & (rows.small_norm == 0)]
            gi = rr.groupby("instance").agg(mc=("nmse", "mean"), expct=("q", "mean"), abar=("abar", "mean"))
            gi["expct"] = gi["expct"] + gi["abar"]
            r["mc_mean_nmse_med"] = float(gi.mc.median())
            r["expected_nmse_med"] = float(gi.expct.median())
            r["mc_over_expected_med"] = float((gi.mc / gi.expct).median())
            r["mc_over_expected_min"] = float((gi.mc / gi.expct).min())
            r["mc_over_expected_max"] = float((gi.mc / gi.expct).max())
            r["max_lib_minus_direct"] = float(rows[(rows.block == s["block"]) & (rows.dataset == s["dataset"])
                                                   & (rows.model == s["model"])].lib_minus_direct.max())
        out.append(r)
    return pd.DataFrame(out), gates


# =========================================================================== diagnostic
def diag_table(diag: pd.DataFrame) -> pd.DataFrame:
    if diag.empty:
        return pd.DataFrame()
    diag = diag[diag.small_norm == 0].copy()
    diag["cls"] = [S.model_class("e3" if b == "e3" else "e2", m) for b, m in zip(diag.block, diag.model)]
    diag["in_class"] = diag.model.isin(S.IN_CLASS)
    out = []
    for (cls, part), g in diag[~diag.in_class].groupby(["cls", "part"]):
        r = dict(status="DIAGNOSTIC (not a test)", cls=cls, part=part, n_games=len(g),
                 identity_max=float(g.identity_max.max()))
        for Lk in (2, 4):
            p, pp = g[f"pred_L{Lk}"].values, g[f"pred_practical_L{Lk}"].values
            r[f"rho_nmse_L{Lk}"] = spearman(p, g.nmse0.values)
            r[f"rho_nmse_practical_L{Lk}"] = spearman(pp, g.nmse0.values)
            ok = g.a0.values > 1e-20
            r[f"pred_over_a_L{Lk}"] = float(np.median(p[ok] / g.a0.values[ok])) if ok.any() else np.nan
            okb = np.isfinite(g.abar0.values) & (g.abar0.values > 1e-20)
            r[f"pred_over_abar_L{Lk}"] = float(np.median(p[okb] / g.abar0.values[okb])) if okb.any() else np.nan
            r[f"rho_a_L{Lk}"] = spearman(p, g.a0.values)
        out.append(r)
    return pd.DataFrame(out)


# =========================================================================== outputs
def fe(x, d=2) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{d}e}"


def ff(x, d=2) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{d}f}"


def fp(x) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{100 * x:.0f}%"


def write_tex(st: pd.DataFrame, path: str, shifted: bool = False) -> None:
    off = st[~st.in_class.astype(bool) & (st.status != "not run")].copy()
    off["co"] = off.cls.map({c: i for i, c in enumerate(CLASS_ORDER)})
    off = off.sort_values(["co", "n"])
    L = [r"% Generated by experiments/rev/S2_array_sensitivity/analyze.py; do not edit by hand."
         + (" Shifted rule (values minus gap/n), best shifted baseline." if shifted else ""),
         r"\begin{tabular}{llrrrrrrrrr}", r"\toprule",
         r"Class & Data set & $n$ & Draws & \multicolumn{3}{c}{Median $\log_{10}$ ratio} & "
         r"\multicolumn{2}{c}{Better (\% draws)} & \multicolumn{2}{c}{Relative error} \\",
         r"\cmidrule(lr){5-7} \cmidrule(lr){8-9} \cmidrule(lr){10-11}",
         r" & & & & Benchmark & Median [5\%, 95\%] & Worst & Flips & Columns & Benchmark & Pctl. \\",
         r"\midrule"]
    prev = None
    for _, r in off.iterrows():
        if prev is not None and r.cls != prev:
            L.append(r"\addlinespace")
        prev = r.cls
        ds = r.dataset.replace("_", r"\_")
        L.append(f"{r.cls} & {ds} & {r.n} & {int(r.n_draws_done)} & {ff(r.get('log_ratio_draw0'))} & "
                 f"{ff(r.get('log_ratio_median'))} [{ff(r.get('log_ratio_p5'))}, {ff(r.get('log_ratio_p95'))}] & "
                 f"{ff(r.get('log_ratio_min'))} & {ff(100 * r.get('share_better', np.nan), 0)} & "
                 f"{ff(100 * r.get('cols_share_better', np.nan), 0)} & "
                 f"{fe(r.get('rel_err_draw0'), 1)} & {ff(r.get('draw0_percentile_rel_err'), 0)} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    with open(path, "w") as fh:
        fh.write("\n".join(L).replace("e-0", "e-").replace("nan", "n/a") + "\n")


def md_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "(none)"
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def write_summary(st: pd.DataFrame, dr: pd.DataFrame, dg: pd.DataFrame, gates: list[str], info: dict, path: str,
                  smoke: bool, shifted: bool = False, extra: list[str] | None = None) -> None:
    W = []
    w = W.append
    w("# S2: sensitivity of the hybrid's verdicts to the orthogonal array"
      + (" -- SHIFTED RULE (values minus gap/n)" if shifted else ""))
    w("")
    if shifted:
        w("**Shifted rule**: the hybrid's error is that of its efficient "
          "values (each value minus gap/n); the best baseline is the best shifted baseline (item R) with its shifted "
          "per-instance errors. Draw-0 check below: against item R's shifted median log ratio. The main analysis "
          "scored the raw values. The diagnostic section is that of the raw values.")
        w("")
    for line in extra or []:
        w(line)
    if smoke:
        w("**SMOKE / PLUMBING TEST ONLY. Instance 30 is paired with the baseline errors of instance 0; "
          "no number here is a result.**")
        w("")
    w("Ratio: log10(nmse of the stored best "
      "baseline at the hybrid's budget / nmse of the hybrid), floor 1e-16, positive = the hybrid is more "
      "accurate; baseline errors held fixed (against the stored E2/E3 pool). Verdict per draw: percentile "
      "bootstrap 95 % interval of the median over instances (2000 resamples). Statistics over the random draws "
      "(d >= 1); draw 0 is the benchmark's own array.")
    w("")
    off = st[~st.in_class.astype(bool)]
    done = off[off.status == "complete"]
    w("## Gates")
    w("")
    w(f"* Units: {info.get('n_units_present', 0)} present, {len(info.get('missing', []))} missing, "
      f"{len(info.get('failed', []))} failed (`results/collect.json`). Every present unit passed its draw-0 gate "
      "(a unit that fails writes no result).")
    w(f"* Draw 0 reproduces the {'shifted median log ratio of item R' if shifted else 'stored median log ratio'} "
      f"of every off-class setting run: "
      f"{'yes' if not gates else 'NO: ' + '; '.join(gates)}.")
    if "max_lib_minus_direct" in st:
        v = st.max_lib_minus_direct.max()
        w(f"* Part T: largest |library - direct formula| over all draws: {fe(v)} |phi| (gate {S.TOL_DIRECT:g}).")
    w("")
    w("## Headline")
    w("")
    surv_arm = {}
    for p, label in (("", "columns and flips (main arm)"),
                     ("cols_", "columns only, the rule as published")):
        if f"{p}status" not in off:
            w(f"Arm {label}: not run yet.")
            w("")
            continue
        done_a = off[off[f"{p}status"] == "complete"]
        w(f"**Arm: {label}.**")
        w("")
        if not len(done_a):
            w("No off-class setting complete yet.")
            w("")
            continue
        cl = done_a[f"{p}class"]
        n_rob, n_exc = int((cl == "robust").sum()), int((cl == "robust with exceptions").sum())
        n_dep = int((cl == "array-dependent").sum())
        wl = done_a.loc[done_a[f"{p}worst_ci_lo"].idxmin()]
        wm = done_a.loc[done_a[f"{p}log_ratio_min"].idxmin()]
        w(f"* Off-class settings complete: {len(done_a)} of 26 (not run or partial: "
          f"{', '.join(off[off[f'{p}status'] != 'complete'].key) or 'none'}).")
        w(f"* The hybrid stays \"better\" in every draw in **{n_rob} of {len(done_a)}** settings; robust with "
          f"exceptions: {n_exc}; array-dependent: {n_dep}.")
        w(f"* Worst case: smallest lower interval bound {ff(wl[f'{p}worst_ci_lo'])} ({wl.key}, draw "
          f"{int(wl[f'{p}worst_ci_lo_draw'])}); smallest median log ratio {ff(wm[f'{p}log_ratio_min'])} ({wm.key}, "
          f"draw {int(wm[f'{p}worst_log_ratio_draw'])}).")
        surv_arm[p] = (n_dep == 0 and len(done_a) == 26, len(done_a) == 26,
                       list(done_a[cl == "array-dependent"].key))
        strong = done_a[done_a[f"{p}log_ratio_median"] <= 0]
        if len(strong):
            w(f"* Strong evidence against (median over draws of the median log ratio <= 0): {', '.join(strong.key)}.")
        w("")
    if surv_arm:
        complete = all(v[1] for v in surv_arm.values()) and len(surv_arm) == 2
        dep = sorted({k for v in surv_arm.values() for k in v[2]})
        w("* Decision rule (both arms must pass): "
          + ("**the paper's verdict survives**." if complete and not dep else
             ("**evidence against the paper**: " + ", ".join(dep) + "." if dep else
              "not all settings of both arms complete yet.")))
        w("* Monte Carlo resolution: all of 200 draws bounds the chance of a non-\"better\" draw at about 1.5 %, "
          "all of 20 at about 15 % (rule of three).")
    if "flip_effect_median" in off:
        fx = off[np.isfinite(off.flip_effect_median.astype(float))]
        if len(fx):
            w(f"* Paired effect of the flips (log10(nmse columns only / nmse columns and flips), median "
              f"over instances and draws per setting): range {ff(fx.flip_effect_median.min())} to "
              f"{ff(fx.flip_effect_median.max())} over {len(fx)} settings (positive: flipped arrays more accurate).")
    if "repeated_arrays" in off:
        ra = off.repeated_arrays.dropna()
        w(f"* Repeated arrays (same instance, same set of coalitions in two random draws of one arm): "
          f"{int(ra.sum())}; random arrays equal to the benchmark's: "
          f"{int(off.random_equal_to_draw0.dropna().sum())}.")
    w("")
    w("## Per setting (off-class)")
    w("")
    cols = []
    for _, r in off.sort_values(["part", "cls", "n"]).iterrows():
        if r.status == "not run":
            cols.append(dict(setting=r.key, status="not run"))
            continue
        cols.append({
            "setting": r.key, "status": r.status, "draws": int(r.n_draws_done), "best baseline": r.get("best", ""),
            "log ratio draw 0 (stored)": f"{ff(r.get('log_ratio_draw0'))} ({ff(r.get('stored_margin'))})",
            "log ratio min / p5 / med / p95 / max": " / ".join(ff(r.get(f"log_ratio_{k}")) for k in
                                                               ("min", "p5", "median", "p95", "max")),
            "positive": fp(r.get("share_positive")), "better": fp(r.get("share_better")),
            "better (1e-12)": fp(r.get("share_better_1e12")), "worst CI lo": ff(r.get("worst_ci_lo")),
            "rel err draw 0": fe(r.get("rel_err_draw0")),
            "rel err min / p5 / med / p95 / max": " / ".join(fe(r.get(f"rel_err_{k}"), 1) for k in
                                                             ("min", "p5", "median", "p95", "max")),
            "pctl draw 0": ff(r.get("draw0_percentile_rel_err"), 0), "class": r.get("class", ""),
            "distinct coalitions": r.get("median_n_distinct_range", "")})
    w(md_table(pd.DataFrame(cols)))
    w("")
    w("### Columns-only arm (same column choice per draw, no flip; the rule as published)")
    w("")
    cols = []
    for _, r in off.sort_values(["part", "cls", "n"]).iterrows():
        if r.get("cols_status", "not run") in ("not run", None) or (isinstance(r.get("cols_status"), float)):
            cols.append(dict(setting=r.key, status="not run"))
            continue
        cols.append({
            "setting": r.key, "status": r.cols_status, "draws": int(r.cols_n_draws_done),
            "log ratio min / p5 / med / p95 / max": " / ".join(ff(r.get(f"cols_log_ratio_{k}")) for k in
                                                               ("min", "p5", "median", "p95", "max")),
            "positive": fp(r.get("cols_share_positive")), "better": fp(r.get("cols_share_better")),
            "better (1e-12)": fp(r.get("cols_share_better_1e12")), "worst CI lo": ff(r.get("cols_worst_ci_lo")),
            "rel err min / p5 / med / p95 / max": " / ".join(fe(r.get(f"cols_rel_err_{k}"), 1) for k in
                                                             ("min", "p5", "median", "p95", "max")),
            "pctl draw 0": ff(r.get("cols_draw0_percentile_rel_err"), 0), "class": r.get("cols_class", ""),
            "flip effect (median, share > 0)": f"{ff(r.get('flip_effect_median'))}, "
                                               f"{fp(r.get('flip_effect_share_pos'))}"})
    w(md_table(pd.DataFrame(cols)))
    w("")
    tt = off[(off.part == "T") & (off.status != "not run")]
    if len(tt) and "mc_over_expected_med" in tt:
        w("## Check: Monte Carlo mean against the exact flip expectation (part T)")
        w("")
        w("Per instance, mean nmse over the random draws against the mean over draws of q + a-bar (the exact "
          "flip expectation for each draw's column choice). Medians over instances; ratio per instance, median "
          "[min, max].")
        w("")
        w(md_table(pd.DataFrame([dict(setting=r.key, mc=fe(r.mc_mean_nmse_med), expected=fe(r.expected_nmse_med),
                                      ratio=f"{ff(r.mc_over_expected_med, 3)} [{ff(r.mc_over_expected_min, 3)}, "
                                            f"{ff(r.mc_over_expected_max, 3)}]")
                                 for _, r in tt.iterrows()])))
        w("")
    inc = st[st.in_class.astype(bool) & (st.status != "not run")]
    w("## In-class settings")
    w("")
    if len(inc):
        w(f"{len(inc)} of 29 settings run (draw 0 and 5 random draws). Largest nmse over all draws, instances and "
          f"settings: {fe(inc.max_nmse.max())} (random draws only: {fe(inc.max_nmse_random.max())}).")
    else:
        w("Not run yet.")
    w("")
    w("## Diagnostic: the flip spread as a diagnostic of the array part")
    w("")
    w("**A diagnostic, not a test.** For each game, s^2 = sum over features of the sample "
      "variance of the hybrid's values over L flipped arrays with the benchmark's column choice; predicted array "
      "part s^2/|phi|^2 (and the practical s^2/|mean estimate|^2). rho: Spearman over games against the nmse of "
      "draw 0; pred/a: median ratio to draw 0's realised array part; pred/a-bar: to the exact flip expectation "
      "(part T). identity: max over games of |(hat_l - hat_0) - (A_l - A_0)| / |phi| (part T), the exact test of "
      "Section 5.2's \"values computed with a few such arrays differ only through that part\".")
    w("")
    if len(dg):
        show = dg.copy()
        for c in show.columns:
            if c not in ("status", "cls", "part", "n_games"):
                show[c] = [fe(v) if "identity" in c else ff(v) for v in show[c]]
        w(md_table(show))
    else:
        w("Not run yet.")
    w("")
    w(f"Compute: {info.get('seconds_total', 0) / 3600:.2f} h over all units (one thread each); "
      f"largest unit peak memory {info.get('max_rss_mb', 0):.0f} MB. Written {time.strftime('%Y-%m-%d %H:%M')}.")
    with open(path, "w") as fh:
        fh.write("\n".join(W) + "\n")


# =========================================================================== main
COMPARE_KEYS = ["log_ratio_draw0", "log_ratio_min", "log_ratio_p5", "log_ratio_median", "log_ratio_p95", "share_better",
                "worst_ci_lo", "rel_err_draw0", "rel_err_median", "draw0_percentile_rel_err", "class"]


def compare_shift(st: pd.DataFrame, st_sh: pd.DataFrame) -> pd.DataFrame:
    """Off-class settings, raw and shifted side by side, both arms (prefix cols_ = columns only)."""
    off = st[~st.in_class.astype(bool) & (st.status != "not run")]
    rs = st_sh.set_index("key")
    out = []
    for _, r in off.iterrows():
        q = rs.loc[r.key]
        o = dict(key=r.key, cls=r.cls, n=r.n, best=r.get("best"), best_shift=q.get("best"),
                 draws=r.n_draws_done, cols_draws=r.get("cols_n_draws_done"))
        for p in ("", "cols_"):
            for k in COMPARE_KEYS:
                if p and k in ("log_ratio_draw0", "rel_err_draw0"):      # draw 0 is shared by the two arms
                    continue
                o[f"{p}{k}|raw"], o[f"{p}{k}|shift"] = r.get(p + k), q.get(p + k)
        out.append(o)
    return pd.DataFrame(out)


def main_shift() -> int:
    base = S.RESULTS_SHIFT
    rows = pd.read_csv(os.path.join(base, "rows.csv"))
    try:
        diag = pd.read_csv(os.path.join(base, "diag.csv"))
    except pd.errors.EmptyDataError:
        diag = pd.DataFrame()
    info = json.load(open(os.path.join(base, "collect.json")))
    # (1) unshifted analysis of these units, same code as without --shift
    best, bpi = load_baselines()
    dr = per_draw(rows, bpi)
    st, gates = per_setting(dr, rows, best)
    dg = diag_table(diag)
    dr.to_csv(os.path.join(base, "draws.csv"), index=False)
    st.to_csv(os.path.join(base, "settings.csv"), index=False)
    if len(dg):
        dg.to_csv(os.path.join(base, "diag_by_class.csv"), index=False)
    write_summary(st, dr, dg, gates, info, os.path.join(base, "summary.md"), False)
    write_tex(st, os.path.join(base, "table_sensitivity.tex"))
    # check: the unshifted per-draw statistics of results_shift/ against results/draws.csv (same settings, draws, arms)
    old = pd.read_csv(os.path.join(S.RESULTS, "draws.csv"))
    k = ["key", "arm", "draw"]
    mm = dr.merge(old, on=k, suffixes=("", "_old"))
    num = [c for c in ("median_nmse", "median_log_ratio", "ci_lo", "ci_hi", "median_rel_err") if c in dr]
    diffs = {c: float(np.nanmax(np.abs(mm[c] - mm[c + "_old"]) / np.maximum(np.abs(mm[c + "_old"]), 1e-300)))
             for c in num}
    same_verdict = bool((mm.verdict == mm.verdict_old).all())
    # (2) shifted
    rs = rows[np.isfinite(rows.nmse_sh) | (rows.small_norm == 1)]
    best_sh, bpi_sh, bchk = load_baselines_shift()
    rows_sh = shifted_rows(rows)
    dr_sh = per_draw(rows_sh, bpi_sh)
    st_sh, gates_sh = per_setting(dr_sh, rows_sh, best_sh, mc_check=False)
    same_best = best.merge(best_sh, on=["src", "dataset", "model"], suffixes=("", "_sh"))
    changed_best = same_best[same_best.best != same_best.best_sh]
    use = rows[(rows.small_norm == 0)]
    extra = [
        "## Checks of the shifted rerun",
        "",
        f"* Rerun against results/ (unshifted, same code): {len(mm)} (setting, arm, draw) rows matched; largest relative "
        f"difference {', '.join(f'{c} {v:.1e}' for c, v in diffs.items())}; verdicts identical: {same_verdict}.",
        f"* Projection identity per draw and game: largest |nmse_sh - (nmse - gap^2/(n |phi|^2))| = "
        f"{np.nanmax(use.shift_identity):.1e}; the library's gap against sum(hat) - sum(phi): "
        f"{np.nanmax(use.gap_minus_direct):.1e} |phi|. Shifted nmse above the raw nmse: "
        f"{int((use.nmse_sh > use.nmse * (1 + 1e-12) + 1e-30).sum())} of {len(use)} rows; rows without a shifted value: "
        f"{len(rows) - len(rs)}.",
        f"* Best shifted baseline differs from the stored best in {len(changed_best)} settings"
        + (f" ({', '.join(changed_best.dataset + ' ' + changed_best.model)})" if len(changed_best) else "")
        + f". Shifted baseline rows: {bchk['baseline_rows_direct']} from item R's direct recomputation, "
          f"{bchk['baseline_rows_identity']} from the identity on stored rows; R's raw recomputation against the "
          f"stored nmse: largest relative difference {bchk['max_rel_diff_raw_R_vs_stored']:.1e}.",
        f"* Units: {info.get('n_units_present', 0)} present; missing: {', '.join(info.get('missing', [])) or 'none'}.",
        "",
    ]
    dr_sh.to_csv(os.path.join(base, "draws_shift.csv"), index=False)
    st_sh.to_csv(os.path.join(base, "settings_shift.csv"), index=False)
    write_summary(st_sh, dr_sh, pd.DataFrame(), gates_sh, info, os.path.join(base, "summary_shift.md"), False,
                  shifted=True, extra=extra)
    write_tex(st_sh, os.path.join(base, "table_sensitivity_shift.tex"), shifted=True)
    cmp_ = compare_shift(st, st_sh)
    cmp_.to_csv(os.path.join(base, "compare_shift.csv"), index=False)
    print("\n".join(extra))
    print(f"wrote {os.path.relpath(base, S.ROOT)}/: summary.md, summary_shift.md, settings(_shift).csv, "
          f"draws(_shift).csv, compare_shift.csv, table_sensitivity(_shift).tex"
          + (f"; GATES FAILED (raw): {gates}" if gates else "") + (f"; GATES FAILED (shift): {gates_sh}" if gates_sh else ""))
    return 1 if (gates or gates_sh) else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--shift", action="store_true")
    a = ap.parse_args()
    if a.shift:
        return main_shift()
    base = os.path.join(S.SMOKE_DIR, "collected") if a.smoke else S.RESULTS
    rows = pd.read_csv(os.path.join(base, "rows.csv"))
    try:
        diag = pd.read_csv(os.path.join(base, "diag.csv"))
    except pd.errors.EmptyDataError:
        diag = pd.DataFrame()
    info = json.load(open(os.path.join(base, "collect.json")))
    best, bpi = load_baselines()
    if a.smoke:                       # plumbing only: pair the smoke instance with instance 0's baseline
        b0 = bpi[bpi.instance == 0].copy()
        b0["instance"] = S.SMOKE_INSTANCE
        bpi = pd.concat([bpi, b0], ignore_index=True)
    dr = per_draw(rows, bpi)
    st, gates = per_setting(dr, rows, best)
    dg = diag_table(diag)
    dr.to_csv(os.path.join(base, "draws.csv"), index=False)
    st.to_csv(os.path.join(base, "settings.csv"), index=False)
    if len(dg):
        dg.to_csv(os.path.join(base, "diag_by_class.csv"), index=False)
    write_summary(st, dr, dg, [] if a.smoke else gates, info, os.path.join(base, "summary.md"), a.smoke)
    write_tex(st, os.path.join(base, "table_sensitivity.tex"))
    print(f"wrote {os.path.relpath(base, S.ROOT)}/summary.md, settings.csv, draws.csv, table_sensitivity.tex"
          + (f"; GATES FAILED: {gates}" if gates and not a.smoke else ""))
    return 1 if (gates and not a.smoke) else 0


if __name__ == "__main__":
    sys.exit(main())
