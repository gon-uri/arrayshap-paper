#!/usr/bin/env python
"""Item J analysis.

    analyze.py            results/all_rows.csv, games.csv, checks.csv -> results/*.csv, summary.md, figure
    analyze.py --smoke    the same on results/smoke/ (code check only: smoke numbers are not results)

Conventions: every ratio is
log10(max(nmse_comparator, floor) / max(nmse_rule, floor)) by ``e2_summarize.compare`` (positive:
the rule, the hybrid unless named, is more accurate); floor 1e-16 primary, 1e-12 sensitivity;
verdict per cell from the percentile bootstrap 95 % interval of the median (10 000 resamples,
seed 20261114): above 0 "better", below 0 "worse", else "not distinguished"; the exact
order-statistic interval of the median is reported next to it; sqrt(nmse) next to every nmse.
Statements across cells are counts and ranges.  The identity gates are checked first: if any failed, the analysis stops (``--ignore-gates`` only
for code development, and every output is then marked).
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
EXPERIMENTS = os.path.dirname(REV)
for _p in (EXPERIMENTS, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import e2_summarize as E2  # noqa: E402

N_BOOT = 10_000
BOOT_SEED = 20261114
FLOOR, FLOOR_SENS = 1e-16, 1e-12
NAMED = ["kADDSHAP-3", "OddSHAP", "OddSHAP-eta5", "PermutationAntithetic"]
NS = (16, 17, 32, 33, 64, 65)


# ------------------------------------------------------------------------------ statistics
def os_interval(x) -> tuple[float, float, float]:
    """Exact binomial order-statistic interval of the median: (lo, hi, coverage) with the
    largest j such that P(Bin(m, 1/2) < j) <= 0.025 (lo = x(j), hi = x(m+1-j), 1-based)."""
    from scipy.stats import binom

    x = np.sort(np.asarray(x, float)[np.isfinite(np.asarray(x, float))])
    m = len(x)
    if m < 3:
        return np.nan, np.nan, np.nan
    j = 0
    while binom.cdf(j, m, 0.5) <= 0.025:      # P(X <= j) = P(X < j + 1)
        j += 1
    if j == 0:
        return float(x[0]), float(x[-1]), float(1 - 2 * 0.5 ** m)
    cov = 1 - 2 * binom.cdf(j - 1, m, 0.5)
    return float(x[j - 1]), float(x[m - j]), float(cov)


def med(x) -> float:
    """Usual median of the finite values (mean of the two middle values for an even count), as in
    E2 and E3 (the lower median is not used).
    """
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else np.nan


def verdict(lo, hi) -> str:
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "no interval"
    return "better" if lo > 0 else ("worse" if hi < 0 else "not distinguished")


def paired(rule: pd.Series, base: pd.Series, seed_key: int) -> dict:
    """compare() of e2_summarize with 10 000 resamples, plus the order-statistic interval, the
    1e-12 floor and the verdict.  Series indexed by instance."""
    rng = np.random.default_rng([BOOT_SEED, seed_key])
    # e2_summarize.boot_median binds n_boot = N_BOOT (2000) as a default argument at definition
    # time, so setting E2.N_BOOT has no effect; patch the function itself
    old = E2.boot_median
    E2.boot_median = lambda x, rng, n_boot=N_BOOT: old(x, rng, n_boot)
    try:
        d = E2.compare(rule, base, rng, FLOOR)
        j = pd.concat([rule.rename("r"), base.rename("b")], axis=1, join="inner").dropna()
        lr = np.log10(np.maximum(j.b.values, FLOOR) / np.maximum(j.r.values, FLOOR))
        lo, hi, cov = os_interval(lr)
        sens = E2.compare(rule, base, np.random.default_rng([BOOT_SEED, seed_key, 12]), FLOOR_SENS)
    finally:
        E2.boot_median = old
    if len(j):    # usual medians of nmse over the paired games
        d.update(rule_median_nmse=med(j.r), base_median_nmse=med(j.b))
    d.update(os_lo=lo, os_hi=hi, os_coverage=cov, verdict=verdict(d["ci_lo"], d["ci_hi"]),
             ratio_floor_1e12=sens["median_log10_ratio"], ci_lo_1e12=sens["ci_lo"], ci_hi_1e12=sens["ci_hi"],
             verdict_1e12=verdict(sens["ci_lo"], sens["ci_hi"]),
             rule_sqrt_median_nmse=float(np.sqrt(d["rule_median_nmse"])) if np.isfinite(d["rule_median_nmse"]) else np.nan,
             base_sqrt_median_nmse=float(np.sqrt(d["base_median_nmse"])) if np.isfinite(d["base_median_nmse"]) else np.nan)
    return d


def k_of(model: str) -> int:
    return int(model.split("_")[0][1:]) if model.startswith("k") else -1


def crossover(cells: pd.DataFrame, rule_col: str, base_col: str):
    """Smallest tested k with rule median nmse > base median nmse at k and every larger k."""
    c = cells.dropna(subset=[rule_col, base_col]).sort_values("k")
    if c.empty:
        return np.nan
    lose = (np.maximum(c[rule_col], FLOOR) > np.maximum(c[base_col], FLOOR)).values   # ties below the floor
    ks = c.k.values
    for i in range(len(ks)):
        if lose[i:].all():
            return int(ks[i])
    return "none"


# ------------------------------------------------------------------------------ loading
def load(d: str):
    rows = pd.read_csv(os.path.join(d, "all_rows.csv"), low_memory=False)
    games = pd.read_csv(os.path.join(d, "games.csv"))
    checks = pd.read_csv(os.path.join(d, "checks.csv"))
    return rows, games, checks


def ok_rows(rows: pd.DataFrame) -> pd.DataFrame:
    return rows[rows.status.astype(str).str.startswith("ok") & rows.nmse.notna()]


def failed_calls(rows: pd.DataFrame) -> pd.DataFrame:
    s = rows.status.astype(str)
    return rows[s.str.startswith(("error", "timeout"))]


# ------------------------------------------------------------------------------ tables
def cell_table(rows: pd.DataFrame) -> pd.DataFrame:
    g = rows.groupby(["dataset", "n", "model", "method", "budget_tag"], dropna=False)
    out = g.agg(kind=("kind", "first"), n_rows=("nmse", "size"), n_ok=("nmse", "count"),
                median_nmse=("nmse", med), mean_nmse=("nmse", "mean"),
                n_exact=("nmse", lambda x: int((x <= 1e-20).sum())), median_budget=("budget", "median"),
                median_distinct=("n_distinct", "median"), median_seconds=("seconds", "median"),
                n_failed=("status", lambda s: int(s.astype(str).str.startswith(("error", "timeout")).sum())),
                n_skipped=("status", lambda s: int(s.astype(str).str.startswith("skipped").sum()))).reset_index()
    out["sqrt_median_nmse"] = np.sqrt(out.median_nmse)
    out["k"] = out.model.map(k_of)
    return out


def paired_table(rows: pd.DataFrame, rule: str = "hybrid") -> pd.DataFrame:
    """Hybrid (budget_tag = rule) against every baseline at budget_tag "hybrid" and against the
    best after the fact (lowest median nmse among baselines with <= 2 failed calls in the cell)."""
    ok = ok_rows(rows)
    fail = failed_calls(rows)
    out = []
    key = 0
    for (ds, n, model), g in rows.groupby(["dataset", "n", "model"]):
        r = ok[(ok.dataset == ds) & (ok.n == n) & (ok.model == model) & (ok.method == rule) & (ok.budget_tag == rule)]
        if r.empty:
            continue
        r = r.set_index("instance").nmse
        b_all = ok[(ok.dataset == ds) & (ok.n == n) & (ok.model == model) & (ok.kind == "baseline")
                   & (ok.budget_tag == "hybrid")]
        if b_all.empty:
            continue
        meds, excl = {}, []
        for name, b in b_all.groupby("method"):
            nf = int(((fail.dataset == ds) & (fail.n == n) & (fail.model == model) & (fail.method == name)).sum())
            key += 1
            d = paired(r, b.set_index("instance").nmse, key)
            out.append(dict(dataset=ds, n=n, model=model, k=k_of(model), rule=rule, baseline=name, is_best=False,
                            n_failed=nf, **d))
            if nf > 2:
                excl.append(name)
            else:
                meds[name] = med(b.nmse)
        if meds:
            best = min(meds, key=meds.get)
            key += 1
            d = paired(r, b_all[b_all.method == best].set_index("instance").nmse, key)
            out.append(dict(dataset=ds, n=n, model=model, k=k_of(model), rule=rule, baseline=f"best: {best}",
                            best_name=best, is_best=True, excluded=";".join(excl), n_failed=0, **d))
    df = pd.DataFrame(out)
    if len(df):
        m = df.is_best & (df.dataset == "J_order")
        df.loc[m, "sign_p_holm"] = E2.holm(df.loc[m, "sign_p"].values)
    return df


def paired_named(rows: pd.DataFrame, rule: str, comparator: str, tag_rule: str, tag_comp: str, kind_col=None):
    """rule (budget_tag tag_rule) against one comparator method (budget_tag tag_comp), per cell."""
    ok = ok_rows(rows)
    out, key = [], 10_000
    for (ds, n, model), g in ok.groupby(["dataset", "n", "model"]):
        r = g[(g.method == rule) & (g.budget_tag == tag_rule)].set_index("instance").nmse
        b = g[(g.method == comparator) & (g.budget_tag == tag_comp)].set_index("instance").nmse
        if r.empty or b.empty:
            continue
        key += 1
        out.append(dict(dataset=ds, n=n, model=model, k=k_of(model), rule=rule, baseline=comparator,
                        **paired(r, b, key)))
    return pd.DataFrame(out)


def hypotheses(rows, paired_df, cells, games, pred) -> tuple[pd.DataFrame, dict]:
    H = []
    ok = ok_rows(rows)
    po = paired_df[paired_df.dataset == "J_order"] if len(paired_df) else paired_df
    # H1
    h = ok[(ok.dataset == "J_order") & (ok.method == "hybrid") & (ok.model.map(k_of) == 4)]
    H.append(dict(hypothesis="H1", scope="J_order k=4, every game", n_units=len(h),
                  supported=int((h.nmse <= 1e-20).sum()), contradicted=int((h.nmse > 1e-20).sum()), inconclusive=0,
                  note="hybrid nmse <= 1e-20 per game (a check)"))

    def score(sub, direction, label, note):
        sup = int((sub.verdict == direction).sum())
        con = int((sub.verdict == ("worse" if direction == "better" else "better")).sum())
        H.append(dict(hypothesis=label, scope=note, n_units=len(sub), supported=sup, contradicted=con,
                      inconclusive=len(sub) - sup - con, note=""))

    if len(po):
        best = po[po.is_best]
        score(best[best.k <= 8], "better", "H2", "J_order cells k <= 8, hybrid vs best")
        h3 = lambda d: d[((d.n >= 32) & (d.k >= 15)) | ((d.n == 17) & (d.k == 15))]  # noqa: E731
        score(h3(best), "worse", "H3", "k >= 15 at n >= 32 and n=17 k=15, vs best")
        for nm in NAMED:
            score(h3(po[po.baseline == nm]), "worse", "H3", f"same cells, vs {nm}")
    # H4 crossover at rho = 0.3
    cx = crossovers(cells, po)
    for _, r in cx.iterrows():
        if r.n >= 32:
            k = r.k_star
            undefined = not isinstance(k, (int, np.integer, str)) or (isinstance(k, float) and not np.isfinite(k))
            sup = isinstance(k, (int, np.integer)) and 9 < k <= 15
            H.append(dict(hypothesis="H4", scope=f"n={r.n}, against {r.against} (k* at rho = 0.3)", n_units=1,
                          supported=int(sup), contradicted=int(not sup and not undefined), inconclusive=int(undefined),
                          note=f"k* = {k}"))
    # H5
    if len(po):
        for against in ["best"] + ["kADDSHAP-3", "OddSHAP", "PermutationAntithetic"]:
            sub = po[po.is_best] if against == "best" else po[po.baseline == against]
            for k in (10, 12, 15, 19, 24):
                a = sub[(sub.n == 64) & (sub.k == k)]
                b = sub[(sub.n == 65) & (sub.k == k)]
                if a.empty or b.empty:
                    continue
                diff, lo, hi = h5_diff(rows, k, against, a.iloc[0], b.iloc[0])
                v = "supported" if hi < 0 else ("contradicted" if lo > 0 else "inconclusive")
                H.append(dict(hypothesis="H5", scope=f"k={k}, against {against}", n_units=1,
                              supported=int(v == "supported"), contradicted=int(v == "contradicted"),
                              inconclusive=int(v == "inconclusive"),
                              note=f"median ratio n=65 minus n=64 = {diff:+.3f} (bootstrap 95% [{lo:+.3f}, {hi:+.3f}])"))
    return pd.DataFrame(H), dict(crossover=cx)


def h5_diff(rows, k, against, r64, r65):
    """Difference of median log ratios (n = 65 minus n = 64), percentile bootstrap over the two
    independent sets of games."""
    ok = ok_rows(rows)
    vals = []
    for n, rr in ((64, r64), (65, r65)):
        g = ok[(ok.dataset == "J_order") & (ok.n == n) & (ok.model.map(k_of) == k)]
        r = g[(g.method == "hybrid") & (g.budget_tag == "hybrid")].set_index("instance").nmse
        name = rr.best_name if against == "best" else against
        b = g[(g.method == name) & (g.budget_tag == "hybrid")].set_index("instance").nmse
        j = pd.concat([r.rename("r"), b.rename("b")], axis=1, join="inner").dropna()
        vals.append(np.log10(np.maximum(j.b.values, FLOOR) / np.maximum(j.r.values, FLOOR)))
    a, b = vals
    if len(a) < 3 or len(b) < 3:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng([BOOT_SEED, 5, k])
    da = np.median(a[rng.integers(0, len(a), (N_BOOT, len(a)))], axis=1)
    db = np.median(b[rng.integers(0, len(b), (N_BOOT, len(b)))], axis=1)
    lo, hi = np.percentile(db - da, [2.5, 97.5])
    return float(np.median(b) - np.median(a)), float(lo), float(hi)


def crossovers(cells: pd.DataFrame, po: pd.DataFrame) -> pd.DataFrame:
    out = []
    c = cells[(cells.dataset == "J_order")]
    for n in NS:
        cn = c[c.n == n]
        if cn.empty:
            continue
        hy = cn[(cn.method == "hybrid") & (cn.budget_tag == "hybrid")].set_index("k").median_nmse
        if len(po):
            bp = po[(po.n == n) & po.is_best].set_index("k")
            best_med = bp.base_median_nmse
            t = pd.DataFrame({"k": hy.index, "h": hy.values}).set_index("k").join(best_med.rename("b")).reset_index()
            out.append(dict(n=n, against="best", k_star=crossover(t, "h", "b")))
        for nm in NAMED:
            b = cn[(cn.method == nm) & (cn.budget_tag == "hybrid")].set_index("k").median_nmse
            if b.empty:
                continue
            t = pd.DataFrame({"h": hy}).join(b.rename("b")).reset_index()
            out.append(dict(n=n, against=nm, k_star=crossover(t, "h", "b")))
    return pd.DataFrame(out)


def secondary(rows, games, pred, checks) -> dict:
    """Secondary outcomes S1-S9 (descriptive tables)."""
    ok = ok_rows(rows)
    gm = games.set_index("game_id")
    out = {}
    # S1 decomposition (as B: q, a, x, qs, as, xs, QF)
    dec = ok[ok.method.isin(["hybrid", "simpson_oa", "hybrid_flipL1", "hybrid_flipL4", "hybrid_flipL16"])]
    out["decomposition"] = dec.groupby(["dataset", "n", "model", "method"]).agg(
        n_games=("nmse", "size"), nmse_med=("nmse", med), q_med=("q", "median"), a_med=("a", "median"),
        x_med=("x", "median"), qs_med=("qs", "median"), as_med=("as", "median"), xs_med=("xs", "median"),
        QF_med=("QF", "median"), n_share_undefined=("as", lambda s: int(s.isna().sum()))).reset_index()
    out["decomposition"]["sqrt_nmse_med"] = np.sqrt(out["decomposition"].nmse_med)
    # S2 array part relative to ||phi(lam r)||^2, flipL1 and unflipped
    rr = ok[ok.method.isin(["hybrid", "hybrid_flipL1"]) & ok.dataset.isin(["J_order"])].copy()
    rr = rr.join(gm[["phi_norm", "phi_lam_r_norm"]], on="game_id")
    rr["a_rel_r"] = rr.a * rr.phi_norm ** 2 / rr.phi_lam_r_norm ** 2
    s2 = rr.groupby(["n", "model", "method"]).agg(mean_a_rel_r=("a_rel_r", "mean"),
                                                   frac_exact=("nmse", lambda x: float((x <= 1e-20).mean())),
                                                   median_nmse=("nmse", med)).reset_index()
    s2["k"] = s2.model.map(k_of)
    if pred is not None:
        pa = pred[pred.kind == "array_ms_flip_one_group"].set_index(["n", "k"]).value
        pe = pred[pred.kind == "p_exact_s8"].set_index(["n", "k"]).value
        s2["pred_array_ms"] = [pa.get((float(n), float(k)), np.nan) for n, k in zip(s2.n, s2.k)]
        s2["pred_p_exact"] = [pe.get((float(n), float(k)), np.nan) for n, k in zip(s2.n, s2.k)]
        s2["ratio_to_pred"] = s2.mean_a_rel_r / s2.pred_array_ms
    out["jumps"] = s2
    # S4 nulls, S5 efficiency
    nul = ok[ok.method.isin(["hybrid", "hybrid+eff", "hermite(2,2)", "hybrid_exactmid", "simpson_exactmid",
                             "simpson_oa"])]
    out["nulls"] = nul.groupby(["dataset", "n", "model", "method"]).agg(
        median_null_rel=("null_rel", "median"), mean_null_rel=("null_rel", "mean"),
        median_null_max_abs=("null_max_abs", "median"),
        max_null_over_norm=("null_max_abs", "max")).reset_index()
    eff = ok[ok.kind.isin(["rule", "oracle"])][["game_id", "method", "nmse"]]
    effc = ok[ok.kind.isin(["rule_effcorr", "oracle_effcorr"])][["game_id", "method", "nmse"]].copy()
    effc["method"] = effc.method.str.replace("+eff", "", regex=False)
    e = eff.merge(effc, on=["game_id", "method"], suffixes=("", "_eff"))
    e["gain"] = 1 - e.nmse_eff / e.nmse.where(e.nmse > 0)
    e = e.join(gm[["sweep", "n", "cell"]], on="game_id")
    out["efficiency"] = e.groupby(["sweep", "n", "cell", "method"]).agg(median_gain=("gain", "median"),
                                                                        n_worse=("gain", lambda g: int((g < -1e-12).sum()))).reset_index()
    # S6 warnings (hybrid rows)
    h = ok[(ok.method == "hybrid") & ok.warn_status.notna()].copy()
    h["rel_err"] = np.sqrt(h.nmse)
    h["fired_values"] = h.fired_values.astype(float)
    big = h[h.rel_err > 0.01]
    exact = h[h.nmse <= 1e-20]
    w = dict(n_games=len(h), detection_rate=float(big.fired_values.mean()) if len(big) else np.nan,
             n_rel_err_gt_1pct=len(big), silent_failures=int((big.fired_values == 0).sum()),
             false_alarm_rate=float(exact.fired_values.mean()) if len(exact) else np.nan, n_exact=len(exact))
    per = h.groupby(["dataset", "n", "model"]).agg(n_games=("nmse", "size"), fired_values=("fired_values", "mean"),
                                                  D3=("fired_D3", "mean"), D4=("fired_D4", "mean"),
                                                  D1=("warn_fired", lambda f: float(((f.astype(int) & 2) > 0).mean())),
                                                  D2=("warn_fired", lambda f: float(((f.astype(int) & 4) > 0).mean())),
                                                  silent=("rel_err", lambda r: int(((r > 0.01) & (h.loc[r.index, "fired_values"] == 0)).sum())),
                                                  live_raw_maxdiff=("live_raw_maxdiff", "max")).reset_index()
    out["warnings"] = per
    out["warnings_summary"] = w
    # S7 threshold: exact-midpoint relative error against the frozen predictions (pure cells)
    th = ok[(ok.dataset == "J_threshold") & ok.method.isin(["hybrid_exactmid", "simpson_exactmid", "hermite(2,2)"])].copy()
    th = th.join(gm[["g", "q", "rho"]].rename(columns={"q": "thr_q"}), on="game_id")
    th["rel"] = np.sqrt(th.nmse)
    t7 = th[th.rho == "pure"].groupby(["n", "model", "method", "g", "thr_q"]).rel.agg(["min", "max"]).reset_index()
    if pred is not None:
        pt = pred[pred.kind == "threshold_relerr"]
        pt = pt.assign(rule=pt.rule.replace({"simpson_oa_exactmid": "simpson_exactmid"}))
        t7 = t7.merge(pt[["n", "g", "q", "rule", "value"]].rename(columns={"rule": "method", "value": "pred_relerr",
                                                                           "q": "thr_q"}),
                      on=["n", "g", "thr_q", "method"], how="left")
        t7["abs_diff"] = np.maximum(abs(t7["min"] - t7.pred_relerr.abs()), abs(t7["max"] - t7.pred_relerr.abs()))
    out["threshold"] = t7
    # S8 flips: observed / predicted (mean over games) and L16 / L1
    fl = ok[ok.method.str.startswith("hybrid_flipL") & ok.pred_flip_nmse.notna()]
    rows8 = []
    for (ds, n, model, m), g in fl.groupby(["dataset", "n", "model", "method"]):
        o, p = g.nmse.values, g.pred_flip_nmse.values
        if len(o) < 3 or p.mean() <= 0:
            continue
        rng = np.random.default_rng([BOOT_SEED, 8, int(n), len(rows8)])
        idx = rng.integers(0, len(o), (N_BOOT, len(o)))
        rat = o[idx].mean(1) / np.maximum(p[idx].mean(1), 1e-300)
        lo, hi = np.percentile(rat, [2.5, 97.5])
        rows8.append(dict(dataset=ds, n=n, model=model, method=m, k=k_of(model), ratio=o.mean() / p.mean(),
                          ci_lo=lo, ci_hi=hi, contains_1=bool(lo <= 1 <= hi)))
    out["flips"] = pd.DataFrame(rows8)
    return out


# ------------------------------------------------------------------------------ figure
def figure(cells: pd.DataFrame, path: str, mark: str = "") -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink2, grid = "#4A505C", "#E4E6EA"
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": grid, "axes.labelcolor": ink2, "xtick.color": ink2,
                         "ytick.color": ink2, "axes.spines.top": False, "axes.spines.right": False})
    series = [("hybrid", "hybrid", "#EE5D3B", "-"), ("simpson_oa", "simpson_oa", "#4A505C", ":"),
              ("hermite(2,2)", "hermite(2,2)", "#4F5FD6", "--"), ("hybrid_exactmid", "hybrid_exactmid", "#EE5D3B", ":"),
              ("kADDSHAP-3@E", "hybrid", "#2A9D8F", "-."), ("kADDSHAP-3", "hybrid", "#8E6C8A", "-"),
              ("OddSHAP", "hybrid", "#C9A227", "-"), ("PermutationAntithetic", "hybrid", "#7A7F87", "-")]
    c = cells[cells.dataset == "J_order"]
    fig, axes = plt.subplots(1, 6, figsize=(13, 2.6), sharey=True)
    for ax, n in zip(axes, NS):
        cn = c[c.n == n]
        for m, tag, col, ls in series:
            s = cn[(cn.method == m) & ((cn.budget_tag == tag) | (cn.kind == "oracle"))].sort_values("k")
            if len(s):
                ax.plot(s.k, np.maximum(s.median_nmse, 1e-20), ls=ls, color=col, lw=1.2, label=m)
        ax.set_yscale("log")
        ax.set_title(f"n = {n}", color=ink2)
        ax.set_xlabel("dividend size k of the residual")
        ax.grid(axis="y", color=grid, lw=0.5)
    axes[0].set_ylabel("median nmse (floor 1e-20)")
    axes[-1].legend(frameon=False, fontsize=6, loc="lower right")
    if mark:
        fig.suptitle(mark, color="#EE5D3B")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ------------------------------------------------------------------------------ main
def fmt(x, nd=2):
    return "" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:+.{nd}f}"


def summary(out_dir, mark, gates, cells, pdf, hyp, cx, sec, s9, flipeq) -> str:
    L = [f"# Item J: controlled games — summary{(' (' + mark + ')') if mark else ''}", ""]
    if mark:
        L += [f"**{mark}**", ""]
    L += ["Orientation: log10(nmse of the comparator / nmse of the hybrid) — positive: the hybrid is more "
          "accurate. Floor 1e-16 (sensitivity 1e-12). Verdict per cell: bootstrap 95 % "
          "interval of the median (10 000 resamples); the exact order-statistic interval is reported next to it. "
          "Relative error = sqrt(nmse); medians are usual medians.", "",
          f"Identity gates: {gates['n']} checks, {gates['failed']} failed "
          f"(C5_affine re-evaluated with the absolute rounding floor: "
          f"{gates.get('c5_failed_prereg', 0)} failed under the purely relative tolerance, "
          f"{gates.get('c5_failed', 0)} under the corrected one).", ""]
    po = pdf[(pdf.dataset == "J_order") & pdf.is_best] if len(pdf) else pdf
    if len(po):
        # sentence: "lower median error" = median nmse of the hybrid below the best's
        # (both clipped at the floor 1e-16, below which two values are a tie)
        rm, bm = np.maximum(po.rule_median_nmse, FLOOR), np.maximum(po.base_median_nmse, FLOOR)
        nb, nw = int((rm < bm).sum()), int((rm > bm).sum())
        L += [f"**Primary (J_order, hybrid vs best baseline after the fact, k*(n) at ρ = 0.3).** The hybrid had lower "
              f"median error than the best baseline at its own budget in {nb} of {len(po)} cells and higher in {nw} "
              f"(verdict \"better\" in {int((po.verdict == 'better').sum())} and \"worse\" in "
              f"{int((po.verdict == 'worse').sum())}).", ""]
        L += ["| n | k | best | median log ratio | bootstrap 95 % | order-stat. interval | verdict | at 1e-12 | won/tied/lost | hybrid nmse (rel. err.) | best nmse (rel. err.) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in po.sort_values(["n", "k"]).iterrows():
            L.append(f"| {r.n} | {r.k} | {r.best_name} | {fmt(r.median_log10_ratio)} | [{fmt(r.ci_lo)}, {fmt(r.ci_hi)}] | "
                     f"[{fmt(r.os_lo)}, {fmt(r.os_hi)}] ({r.os_coverage:.1%}) | {r.verdict} | {fmt(r.ratio_floor_1e12)} | "
                     f"{r.frac_won:.2f}/{r.frac_tied:.2f}/{r.frac_lost:.2f} | {r.rule_median_nmse:.2e} ({r.rule_sqrt_median_nmse:.1e}) | "
                     f"{r.base_median_nmse:.2e} ({r.base_sqrt_median_nmse:.1e}) |")
        L.append("")
    if len(cx):
        L += ["**Crossover k*(n) at ρ = 0.3** (smallest tested k from which on the hybrid's median nmse exceeds the comparator's):", ""]
        piv = cx.pivot_table(index="against", columns="n", values="k_star", aggfunc="first")
        L.append("| against | " + " | ".join(str(c) for c in piv.columns) + " |")
        L.append("|---|" + "---|" * len(piv.columns))
        for a, r in piv.iterrows():
            L.append(f"| {a} | " + " | ".join(str(x) for x in r.values) + " |")
        L.append("")
    if len(hyp):
        L += ["**Hypotheses** (supported / contradicted / inconclusive):", "", "| hypothesis | scope | supported | contradicted | inconclusive | note |",
              "|---|---|---|---|---|---|"]
        for _, r in hyp.iterrows():
            L.append(f"| {r.hypothesis} | {r.scope} | {r.supported} | {r.contradicted} | {r.inconclusive} | {r.note} |")
        L.append("")
    ws = sec.get("warnings_summary", {})
    if ws:
        L += [f"**S6 warning check** (current library, separate process): {ws['n_games']} games; detection rate "
              f"P(fired_values | rel. err. > 1 %) = {ws['detection_rate']:.3f} ({ws['n_rel_err_gt_1pct']} games), "
              f"silent failures {ws['silent_failures']}, false-alarm rate P(fired_values | nmse <= 1e-20) = "
              f"{ws['false_alarm_rate']:.3f} ({ws['n_exact']} games).", ""]
    if len(s9):
        L += [f"**S9 regression on E** (log10(nmse_K3@E / nmse_hybrid), two-sided): verdict counts "
              + ", ".join(f"{k}: {v}" for k, v in s9[s9.baseline == "kADDSHAP-3@E"].verdict.value_counts().items()) + ".", ""]
    if len(flipeq):
        L += ["**S8 equal distinct-coalition counts** (hybrid_flipL vs PermutationAntithetic at the same count; no prediction): "
              + ", ".join(f"{k}: {v}" for k, v in flipeq.verdict.value_counts().items()) + ".", ""]
    L += ["Tables: `cells.csv`, `paired.csv` (every named baseline and best), `primary.csv`, `hypotheses.csv`, "
          "`crossover.csv`, `decomposition.csv`, `jumps.csv`, `nulls.csv`, `efficiency.csv`, `warnings.csv`, "
          "`threshold.csv`, `flips.csv`, `regression_on_E.csv`, `flips_equal_count.csv`. Everything beyond "
          "the main analysis is additional.", ""]
    return "\n".join(L)


C5_FLOOR_FACTOR = 16     # safety factor of the absolute floor of C5_affine


def regate_c5_affine(checks: pd.DataFrame, rows: pd.DataFrame, games: pd.DataFrame):
    """Re-evaluate the stored C5_affine values with an absolute rounding floor (a bug gate, not an outcome).

    The units stored value = ||e(rho) - e(0) - t e(pure)|| / den with
    den = ||e(0)|| + t ||e(pure)|| + 1e-12 ||phi(rho)||, t = lam_rho / lam_pure, and the purely
    relative tolerance 1e-9.  At rho <= 1e-6 the residual's share of e(rho) is at or below the
    rounding of the error vectors themselves, so that tolerance cannot hold.  The corrected gate is

        ||e(rho) - e(0) - t e(pure)|| <= 1e-9 den + F,
        F = 16 n u (||phi(rho)|| + ||phi(0)|| + t ||phi(pure)||),   u = 2^-52,

    i.e. the rounding level u ||phi|| of each of the three error vectors, times n (the end-layer
    Moebius inversion weights the singleton and pair layers by binomials up to n - 1), times 16.
    The absolute discrepancy is recovered exactly from the stored value and den, which is rebuilt
    from the stored sq_err of the rho = 0 and pure rows of the same draw and method, lam and
    ||phi|| from games.csv.  Returns (checks with C5_affine re-evaluated, detail table)."""
    eps = np.finfo(float).eps
    c = checks.copy()
    c["passed"] = c.passed.astype(bool)
    m5 = (c.check == "C5_affine").values
    if not m5.any():
        return c, pd.DataFrame()
    gl = games.set_index(["sweep", "n", "rep", "cell"])
    se = rows[rows.dataset == "J_amplitude"].drop_duplicates(["n", "instance", "model", "method"]) \
        .set_index(["n", "instance", "model", "method"]).sq_err
    det = []
    for ix, r in c[m5].iterrows():
        try:
            g = gl.loc[("J_amplitude", r.n, r.instance, r.model)]
            g0 = gl.loc[("J_amplitude", r.n, r.instance, "k8_s8_pm_rho0")]
            gp = gl.loc[("J_amplitude", r.n, r.instance, "k8_s8_pm_pure")]
            e0 = float(np.sqrt(se[(r.n, r.instance, "k8_s8_pm_rho0", r.method)]))
            ep = float(np.sqrt(se[(r.n, r.instance, "k8_s8_pm_pure", r.method)]))
        except KeyError:
            continue                                        # cannot rebuild: keep the stored verdict
        t = float(g.lam) / float(gp.lam)
        den = e0 + t * ep + 1e-12 * float(g.phi_norm)
        disc = float(r.value) * den
        floor = C5_FLOOR_FACTOR * int(r.n) * eps * (float(g.phi_norm) + float(g0.phi_norm) + t * float(gp.phi_norm))
        ok = bool(np.isfinite(disc) and disc <= float(r.tol) * den + floor)
        det.append(dict(game_id=r.game_id, n=r.n, model=r.model, instance=r.instance, method=r.method,
                        value_relative=r.value, den=den, abs_discrepancy=disc, abs_floor=floor,
                        disc_over_u_phi=disc / (eps * float(g.phi_norm)), passed_prereg=bool(r.passed),
                        passed=ok))
        c.at[ix, "passed"] = ok
    return c, pd.DataFrame(det)


def analyze(d: str, mark: str = "", ignore_gates: bool = False) -> int:
    rows, games, checks = load(d)
    c5_prereg = int(((checks.check == "C5_affine") & ~checks.passed.astype(bool)).sum())
    checks, c5det = regate_c5_affine(checks, rows, games)
    if len(c5det):
        c5det.to_csv(os.path.join(d, "c5_affine_regate.csv"), index=False)
    bad = checks[~checks.passed.astype(bool)]
    gates = dict(n=len(checks), failed=len(bad), c5_failed_prereg=c5_prereg,
                 c5_failed=int(((checks.check == "C5_affine") & ~checks.passed).sum()))
    bad.to_csv(os.path.join(d, "gates_failed.csv"), index=False)      # empty when every gate passed
    if len(bad):
        if not ignore_gates:
            print(f"{len(bad)} identity gates failed: analysis stopped (gates_failed.csv)")
            return 1
        mark = (mark + "; " if mark else "") + "GATES FAILED — not a result"
    pred_path = os.path.join(HERE, "results", "predictions.csv")
    pred = pd.read_csv(pred_path) if os.path.exists(pred_path) else None
    cells = cell_table(rows)
    pdf = paired_table(rows)
    hyp, extra = hypotheses(rows, pdf, cells, games, pred)
    sec = secondary(rows, games, pred, checks)
    s9 = pd.concat([paired_named(rows, "hybrid", m, "hybrid", "hybrid") for m in ("kADDSHAP-3@E", "KernelSHAP@E")],
                   ignore_index=True)
    flipeq = pd.concat([paired_named(rows, f"hybrid_flipL{L}", "PermutationAntithetic", f"hybrid_flipL{L}",
                                     f"hybrid_flipL{L}") for L in (4, 16)], ignore_index=True)
    w = lambda df, name: df.to_csv(os.path.join(d, name), index=False)  # noqa: E731
    w(cells, "cells.csv")
    w(pdf, "paired.csv")
    if len(pdf):
        w(pdf[(pdf.dataset == "J_order") & pdf.is_best], "primary.csv")
    w(hyp, "hypotheses.csv")
    w(extra["crossover"], "crossover.csv")
    for k in ("decomposition", "jumps", "nulls", "efficiency", "warnings", "threshold", "flips"):
        w(sec[k], f"{k}.csv")
    w(s9, "regression_on_E.csv")
    w(flipeq, "flips_equal_count.csv")
    txt = summary(d, mark, gates, cells, pdf, hyp, extra["crossover"], sec, s9, flipeq)
    with open(os.path.join(d, "summary.md"), "w") as f:
        f.write(txt)
    try:
        figure(cells, os.path.join(d, "fig_order.png"), mark)
    except Exception as e:  # noqa: BLE001
        print(f"figure failed: {type(e).__name__}: {e}")
    print(f"analysis written to {os.path.relpath(d, HERE)} ({len(cells)} cells, {len(pdf)} paired rows)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--ignore-gates", action="store_true", help="code development only; outputs are marked")
    a = ap.parse_args()
    if a.smoke:
        return analyze(os.path.join(HERE, "results", "smoke"), "SMOKE — code check, not results", a.ignore_gates)
    return analyze(os.path.join(HERE, "results"), "", a.ignore_gates)


if __name__ == "__main__":
    sys.exit(main())
