#!/usr/bin/env python
"""Item G: analysis.

    .venv/bin/python experiments/rev/G_noise/analyze.py [--results DIR]

Reads ``all_rows.csv``, ``draws.npz`` and ``calibration.csv`` written by ``collect.py`` and writes
``summary.md``, ``tau_star.csv``, ``noise_factors.csv``, ``variance_check.csv``, ``cells.csv``,
``paired.csv`` and ``fig_noise.pdf``.  Re-runnable from the unit files at any time.

Orientation everywhere: log10(nmse of the comparator / nmse of the
hybrid), positive = the hybrid is more accurate.  Floor 1e-16 (primary), 1e-12 (sensitivity).
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import noise as NZ  # noqa: E402

sys.path.insert(0, NZ.EXPERIMENTS)
FIG_SETTINGS = [("adult_census", 14, "mlp"), ("breast_cancer", 30, "rf"), ("communities_and_crime", 101, "xgb6")]
ORIENT = "log10(nmse of the best baseline / nmse of the hybrid); > 0: hybrid more accurate"
INSIDE = {("poly2",), ("poly3",), ("xgb2",)}


# =========================================================================== small pure functions
def tau_star(taus, D, D0) -> dict:
    """First crossing of D <= 0 on the positive levels (log-linear interpolation), with bracket.
    ``taus`` ascending positive levels, ``D`` their medians, ``D0`` the median at tau = 0."""
    taus, D = np.asarray(taus, float), np.asarray(D, float)
    signs = [i for i in range(1, len(D)) if np.isfinite(D[i - 1]) and np.isfinite(D[i])
             and (D[i - 1] > 0) != (D[i] > 0)]
    out = dict(tau_star=np.nan, lo=np.nan, hi=np.nan, status="", n_sign_changes=len(signs),
               sign_changes=";".join(f"{taus[i - 1]:.3g}-{taus[i]:.3g}" for i in signs))
    if not np.isfinite(D0) or D0 <= 0:
        out["status"] = "no advantage without noise"
        return out
    for i, d in enumerate(D):
        if np.isfinite(d) and d <= 0:
            if i == 0:
                out.update(status="below the smallest level", hi=taus[0])
                return out
            j = i - 1
            x0, x1 = np.log10(taus[j]), np.log10(taus[i])
            x = x0 + (x1 - x0) * D[j] / (D[j] - d) if D[j] != d else x1
            out.update(tau_star=float(10 ** x), lo=float(taus[j]), hi=float(taus[i]), status="crossed")
            return out
    out.update(status="above the largest level", lo=float(taus[-1]))
    return out


def verdict(lo, hi) -> str:
    if np.isfinite(lo) and lo > 0:
        return "better"
    if np.isfinite(hi) and hi < 0:
        return "worse"
    return "not distinguished"


def ratio_of_sums_ci(num, den, groups, rng, n_boot=2000):
    """rho = sum num / sum den, with a bootstrap interval over groups (games)."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    g = np.asarray(groups)
    ug, inv = np.unique(g, return_inverse=True)
    sn = np.bincount(inv, weights=num, minlength=len(ug))
    sd = np.bincount(inv, weights=den, minlength=len(ug))
    rho = sn.sum() / sd.sum()
    idx = rng.integers(0, len(ug), size=(n_boot, len(ug)))
    bs = sn[idx].sum(1) / sd[idx].sum(1)
    return float(rho), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


# =========================================================================== loading
def load(res_dir: str, v1_explained=()):
    """Rows of a game with a V1 violation at tau = 0 are excluded,
    except violations of the methods in ``v1_explained`` (a cause found and stated, e.g. the
    KernelSHAP platform difference of the cluster V0)."""
    import pandas as pd

    df = pd.read_csv(os.path.join(res_dir, "all_rows.csv"), low_memory=False)
    df["status"] = df.status.astype(str)
    df["warnings"] = df["warnings"].astype(object).where(df["warnings"].notna(), "").astype(str)
    df["valid"] = df.status.str.startswith("ok") & np.isfinite(df.nmse)
    df["v1_excluded"] = False
    if "v1" in df:
        bad = df[df.v1.astype(str).str.startswith("fail") & ~df.method.isin(list(v1_explained))]
        keys = set(zip(bad.dataset, bad.n, bad.model, bad.instance))
        if keys:
            m = np.array([k in keys for k in zip(df.dataset, df.n, df.model, df.instance)])
            df.loc[m, "valid"] = False
            df.loc[m, "v1_excluded"] = True
    draws = None
    p = os.path.join(res_dir, "draws.npz")
    if os.path.exists(p):
        draws = dict(np.load(p, allow_pickle=False))
    cal = None
    p = os.path.join(res_dir, "calibration.csv")
    if os.path.exists(p):
        cal = pd.read_csv(p)
    return df, draws, cal


def level_frame(df, k, rep=False, drop_heavy=False):
    d = df[df.tau_index == k].copy()
    if drop_heavy:
        d = d[d.tier != "heavy"]
    if rep:
        d = d[(d.block == "R")].copy()
        d.loc[d.method == "hybrid_rep", "method"] = "hybrid"
        d.loc[d.budget_tag == "hybrid_rep", "budget_tag"] = "hybrid"
    else:
        d = d[d.block != "R"]
    return d


# =========================================================================== P1
def variance_check(df, draws, rng):
    import pandas as pd

    rows = []
    if draws is None:
        return pd.DataFrame()
    units = sorted({k.split("/")[0] for k in draws if k.endswith("/ruledev_key")})
    recs = []
    for u in units:
        keys = draws[f"{u}/ruledev_key"]
        if not len(keys):
            continue
        sums, sumsq = draws[f"{u}/ruledev_sum"], draws[f"{u}/ruledev_sumsq"]
        cnt, w2, sig = draws[f"{u}/ruledev_count"], draws[f"{u}/ruledev_w2"], draws[f"{u}/ruledev_sigma"]
        for j, key in enumerate(keys):
            inst, name, k = str(key).split("|")
            recs.append(dict(unit=u, instance=int(inst), method=name, k=int(k), num=sumsq[j], den=cnt[j] * sig[j] ** 2 * w2[j],
                             count=int(cnt[j])))
    if not recs:
        return pd.DataFrame()
    R = pd.DataFrame(recs)
    meta = df.drop_duplicates("unit")[["unit", "block", "n", "dataset", "model"]] if "unit" in df else None
    if meta is not None:
        R = R.merge(meta, on="unit", how="left")
    v3 = df[df.kind != "baseline"].groupby(["block", "n", "method"]).v3_ok.min()
    for (block, n, method), g in R.groupby(["block", "n", "method"]):
        num = np.array([x.sum() for x in g.num])
        den = np.array([x.sum() for x in g.den])
        game = (g.unit + "|" + g.instance.astype(str)).values
        rho, lo, hi = ratio_of_sums_ci(num, den, game, rng)
        per_player = np.sum(np.stack(g.num.values), 0) / np.sum(np.stack(g.den.values), 0)
        v3ok = v3.get((block, n, method), np.nan)
        confirmed = ((lo <= 1 <= hi) or abs(rho - 1) < 0.02) and v3ok == 1
        rows.append(dict(block=block, n=n, method=method, games=len(set(game)), draws=int(g["count"].sum()),
                         rho=rho, ci_lo=lo, ci_hi=hi, player_min=float(per_player.min()),
                         player_max=float(per_player.max()), v3_ok=v3ok, confirmed=bool(confirmed)))
    return pd.DataFrame(rows)


# =========================================================================== P2
def paired_by_level(df, rep=False, drop_heavy=False, seed=12345):
    """paired_table of e2_summarize at every level; returns (paired rows with tau columns)."""
    import pandas as pd

    import e2_summarize as S

    out = []
    for k in sorted(df.tau_index.unique()):
        d = level_frame(df, k, rep=rep, drop_heavy=drop_heavy)
        if d.empty:
            continue
        d = d.reindex(columns=list(dict.fromkeys(list(d.columns) + list(S.NEW_COLUMNS))))
        pi = S.per_instance(d)
        att = S.attempted(d)
        p, fixed = S.paired_table(pi, att, np.random.default_rng(seed))
        if p.empty:
            continue
        p["tau_index"] = k
        p["tau"] = 0.0 if k < 0 else NZ.TAU[k]
        p["verdict"] = [verdict(a, b) for a, b in zip(p.ci_lo, p.ci_hi)]
        p["fixed_baseline"] = fixed
        out.append(p)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def tau_star_table(paired, df, label):
    import pandas as pd

    rows = []
    best = paired[paired.is_best & (paired.rule == "hybrid")]
    for (ds, n, model), g in best.groupby(["dataset", "n", "model"]):
        g = g.sort_values("tau_index")
        g0 = g[g.tau_index < 0]
        D0 = float(g0.median_log10_ratio.iloc[0]) if len(g0) else np.nan
        gp = g[g.tau_index >= 0]
        ts = tau_star(gp.tau.values, gp.median_log10_ratio.values, D0)
        verd = [verdict(a, b) for a, b in zip(gp.ci_lo, gp.ci_hi)]
        worse = [t for t, v in zip(gp.tau, verd) if v == "worse"]
        better = [t for t, v in zip(gp.tau, verd) if v == "better"]
        last = gp.iloc[-1] if len(gp) else None
        rows.append(dict(variant=label, dataset=ds, n=n, model=model, D0=D0, status=ts["status"],
                         tau_star=ts["tau_star"], bracket_lo=ts["lo"], bracket_hi=ts["hi"],
                         n_sign_changes=ts["n_sign_changes"], sign_changes=ts["sign_changes"],
                         first_worse=min(worse) if worse else np.nan, last_better=max(better) if better else np.nan,
                         D_largest=float(last.median_log10_ratio) if last is not None else np.nan,
                         best_at_largest=str(last.baseline).replace("best: ", "") if last is not None else "",
                         best_at_crossing=_best_at(gp, ts), pool_label=NZ.POOL_LABEL_LARGE if n >= 79 else NZ.POOL_LABEL_SMALL))
    return pd.DataFrame(rows)


def _best_at(gp, ts):
    if ts["status"] != "crossed":
        return ""
    r = gp[gp.tau == ts["hi"]]
    return str(r.baseline.iloc[0]).replace("best: ", "") if len(r) else ""


# =========================================================================== S1, S5, S6, V6
def noise_factor_table(df):
    import pandas as pd

    rows = []
    d = df[(df.tau_index >= 0) & df.noise_factor.notna()]
    hyb = df[(df.method == "hybrid") & (df.tau_index < 0)].groupby(["dataset", "n", "model", "instance"]).budget.first()
    for (block, n, method), g in d.groupby(["block", "n", "method"]):
        by_level = g.groupby("tau_index").noise_factor.median()
        q = g.noise_factor.quantile([0.25, 0.5, 0.75])
        m = float(g.budget.median())
        per_game = g.groupby(["dataset", "model", "instance"]).apply(
            lambda x: x.sort_values("tau_index").noise_factor.iloc[-1] / x.sort_values("tau_index").noise_factor.iloc[0]
            if len(x) > 1 and x.noise_factor.iloc[0] > 0 else np.nan, include_groups=False)
        rows.append(dict(block=block, n=n, method=method, kind=g.kind.iloc[0], tier=g.tier.iloc[0],
                         median=float(q.loc[0.5]), q25=float(q.loc[0.25]), q75=float(q.loc[0.75]),
                         exact=float(g.noise_factor_exact.median()) if g.noise_factor_exact.notna().any() else np.nan,
                         budget_median=m, floor_4_over_m=4.0 / m, ratio_to_floor=float(q.loc[0.5]) * m / 4.0,
                         largest_over_smallest_level=float(per_game.median()),
                         levels=len(by_level)))
    _ = hyb
    return pd.DataFrame(rows)


def budget_check(df):
    d = df[(df.kind == "baseline") & df.valid & (df.tau_index < 0)]
    g = d.groupby(["dataset", "n", "model", "block", "method"]).apply(
        lambda x: float(np.median(x.n_distinct / x.budget)), include_groups=False)
    return g[(g - 1).abs() > 0.02]


# =========================================================================== figure
def figure(df, ts, cal, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
    for ax, (ds, n, model) in zip(axes, FIG_SETTINGS):
        d = df[(df.dataset == ds) & (df.n == n) & (df.model == model) & (df.tau_index >= 0)]
        if d.empty:
            ax.set_title(f"{ds} {model} (n = {n}): no data")
            continue
        main = d[d.block != "R"]

        def med(x):
            return x.groupby("tau").nmse.median()

        h = med(main[main.method == "hybrid"])
        ax.plot(h.index, h.values, color="C3", lw=2.2, label="hybrid")
        f = main[main.method == "hybrid"].groupby("tau").nmse_formula.median()
        ax.plot(f.index, f.values, color="C3", lw=0.8, ls="--", label="formula")
        for r, c in (("hermite(2,2)", "0.55"), ("simpson_oa", "0.7"), ("ffd_rd", "0.4")):
            x = med(main[main.method == r])
            if len(x):
                ax.plot(x.index, x.values, color=c, lw=1.0, label=r)
        base = main[main.kind == "baseline"]
        if len(base):
            env = base.groupby(["tau", "method"]).nmse.median().groupby("tau").min()
            ax.plot(env.index, env.values, color="k", lw=1.4, label="baseline envelope")
            t0 = df[(df.dataset == ds) & (df.n == n) & (df.model == model) & (df.tau_index < 0) & (df.kind == "baseline")
                    & (df.block != "R")]
            fam = t0.groupby("method").nmse.median().sort_values()
            from shared import pool  # noqa: PLC0415

            seen, pick = set(), []
            for name in fam.index:
                fm = pool.FAMILY.get(name, name)
                if fm not in seen:
                    seen.add(fm)
                    pick.append(name)
            for i, name in enumerate(pick[:4]):
                x = med(base[base.method == name])
                ax.plot(x.index, x.values, lw=1.0, color=f"C{i}", alpha=0.8, label=name)
        rep = d[d.block == "R"]
        if len(rep):
            x = med(rep[rep.method == "hybrid_rep"])
            ax.plot(x.index, x.values, color="C3", lw=1.4, ls=":", label="hybrid_rep")
            rb = rep[rep.kind == "baseline"]
            if len(rb):
                env = rb.groupby(["tau", "method"]).nmse.median().groupby("tau").min()
                ax.plot(env.index, env.values, color="k", lw=1.0, ls=":", label="envelope at rep budget")
        t = ts[(ts.variant == "primary") & (ts.dataset == ds) & (ts.n == n) & (ts.model == model)]
        if len(t) and np.isfinite(t.tau_star.iloc[0]):
            ax.axvline(t.tau_star.iloc[0], color="C3", lw=0.8)
        if cal is not None and len(cal):
            c = cal[(cal.dataset == ds) & (cal.n == n) & (cal.model == model)]
            for B, ls in ((20, "-."), (100, ":")):
                if len(c):
                    ax.axvline(float(c[f"tau_eq_{B}"].median()), color="0.3", lw=0.8, ls=ls)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("tau (noise sd / rms Shapley value)")
        ax.set_title(f"{ds}, {model} (n = {n})", fontsize=9)
    axes[0].set_ylabel("median over instances of mean nmse")
    if axes[-1].get_legend_handles_labels()[0]:
        axes[-1].legend(fontsize=6, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# =========================================================================== markdown
def sci(x):
    return "" if x is None or not np.isfinite(x) else f"{x:.2g}"


def md(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] +
                     ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def summarize(res_dir: str, v1_explained=()) -> dict:
    import pandas as pd

    df, draws, cal = load(res_dir, v1_explained)
    rng = np.random.default_rng(12345)
    out = {}
    vc = variance_check(df, draws, rng)
    vc.to_csv(os.path.join(res_dir, "variance_check.csv"), index=False)
    paired = paired_by_level(df)
    paired_nh = paired_by_level(df, drop_heavy=True)
    paired_rep = paired_by_level(df, rep=True) if (df.block == "R").any() else pd.DataFrame()
    allp = []
    for p, lab in ((paired, "primary"), (paired_nh, "heavy excluded"), (paired_rep, "hybrid_rep")):
        if len(p):
            allp.append(p.assign(variant=lab))
    if allp:
        pd.concat(allp, ignore_index=True).to_csv(os.path.join(res_dir, "paired.csv"), index=False)
    ts = pd.concat([tau_star_table(p, df, lab) for p, lab in
                    ((paired, "primary"), (paired_nh, "heavy excluded"), (paired_rep, "hybrid_rep")) if len(p)],
                   ignore_index=True) if len(paired) else pd.DataFrame()
    # tau_low (Pr2) from the tau = 0 medians and the exact factor
    if len(ts):
        tl = []
        for r in ts.itertuples():
            g = df[(df.dataset == r.dataset) & (df.n == r.n) & (df.model == r.model) & (df.tau_index < 0)
                   & (df.block != "R")]
            p0 = paired[(paired.dataset == r.dataset) & (paired.n == r.n) & (paired.model == r.model)
                        & paired.is_best & (paired.rule == "hybrid") & (paired.tau_index < 0)]
            kap = float(g[g.method == "hybrid"].noise_factor_exact.median()) if len(g) else np.nan
            h0 = float(p0.rule_median_nmse.iloc[0]) if len(p0) else np.nan
            b0 = float(p0.base_median_nmse.iloc[0]) if len(p0) else np.nan
            fl = 1e-16                      # in-class settings (both at the floor) have no tau_low
            gap = max(b0, fl) - max(h0, fl)
            tl.append(np.sqrt(gap / kap) if np.isfinite(gap) and gap > 0 and b0 > fl and kap > 0 else np.nan)
        ts["kappa_hybrid"] = [float(df[(df.dataset == r.dataset) & (df.n == r.n) & (df.model == r.model)
                                       & (df.method == "hybrid")].noise_factor_exact.median()) for r in ts.itertuples()]
        ts["tau_low"] = tl
        ts["pr2_held"] = [(s != "crossed" and s != "below the smallest level") or (not np.isfinite(lo)) or
                          (t >= lo / np.sqrt(10)) for s, t, lo in zip(ts.status, ts.tau_star, ts.tau_low)]
        ts.to_csv(os.path.join(res_dir, "tau_star.csv"), index=False)
    nf = noise_factor_table(df)
    nf.to_csv(os.path.join(res_dir, "noise_factors.csv"), index=False)
    # cells, per level
    import e2_summarize as S

    cells = []
    for k in sorted(df.tau_index.unique()):
        d = df[df.tau_index == k]
        d = d.reindex(columns=list(dict.fromkeys(list(d.columns) + list(S.NEW_COLUMNS))))
        c = S.cell_table(S.per_instance(d), S.attempted(d), np.random.default_rng(12345))
        c["tau_index"] = k
        c["tau"] = 0.0 if k < 0 else NZ.TAU[k]
        c["median_rel_err"] = np.sqrt(c.median_nmse)
        cells.append(c)
    if cells:
        pd.concat(cells, ignore_index=True).to_csv(os.path.join(res_dir, "cells.csv"), index=False)
    try:
        figure(df, ts if len(ts) else pd.DataFrame(columns=["variant", "dataset", "n", "model", "tau_star"]), cal,
               os.path.join(res_dir, "fig_noise.pdf"))
    except Exception as e:  # noqa: BLE001
        out["figure_error"] = f"{type(e).__name__}: {e}"
    # ---- markdown
    L = ["# Item G: noise. Summary", "", f"Ratio orientation: {ORIENT}. Floor 1e-16 (sensitivity 1e-12). "
         "Verdict per level from the bootstrap 95% interval of the median over instances.", ""]
    L += ["n >= 79: against the " + NZ.POOL_LABEL_LARGE + ".", ""]
    v1bad = df[df.v1.astype(str).str.startswith("fail")] if "v1" in df else df.iloc[:0]
    nex = df[df.v1_excluded].groupby(["dataset", "n", "model"]).instance.nunique()
    L += [f"V1: {len(v1bad)} tau = 0 rows failed reproduction (methods: {sorted(set(v1bad.method))}); "
          f"accepted as explained: {list(v1_explained)}; games excluded: "
          + (", ".join(f"{a} {c} (n = {b}): {v}" for (a, b, c), v in nex.items()) or "none"), ""]
    if len(vc):
        L += ["## P1: measured over predicted variance (rho)", "",
              md(["block", "n", "rule", "games", "rho", "95% CI", "players min..max", "V3", "confirmed"],
                 [[r.block, r.n, r.method, r.games, f"{r.rho:.4f}", f"[{r.ci_lo:.4f}, {r.ci_hi:.4f}]",
                   f"{r.player_min:.3f}..{r.player_max:.3f}", r.v3_ok, r.confirmed] for r in vc.itertuples()]), ""]
    if len(ts):
        for lab in ts.variant.unique():
            t = ts[ts.variant == lab]
            L += [f"## P2: loss of the advantage ({lab})", "", f"D = {ORIENT}. Per-level D, intervals, "
                  "sign-test p values (Holm over the settings of a level) and verdicts: paired.csv.", "",
                  md(["data set", "n", "model", "D at tau=0", "tau_low", "tau*", "bracket", "status", "first worse",
                      "last better", "D at largest", "best at largest", "sign changes"],
                     [[r.dataset, r.n, r.model, sci(r.D0), sci(r.tau_low), sci(r.tau_star),
                       f"{sci(r.bracket_lo)}..{sci(r.bracket_hi)}", r.status, sci(r.first_worse), sci(r.last_better),
                       sci(r.D_largest), r.best_at_largest, r.n_sign_changes] for r in t.itertuples()]), ""]
    if len(nf):
        L += ["## S1: noise factors (median over games and levels; floor 4/m)", "",
              md(["block", "n", "method", "tier", "median", "IQR", "exact", "x floor", "largest/smallest level"],
                 [[r.block, r.n, r.method, r.tier, sci(r.median), f"{sci(r.q25)}..{sci(r.q75)}", sci(r.exact),
                   sci(r.ratio_to_floor), sci(r.largest_over_smallest_level)] for r in nf.itertuples()]), ""]
    if cal is not None and len(cal):
        c = cal[cal.rule == "hybrid"].groupby(["source", "dataset", "n", "model"]).agg(
            tau_eq_1=("tau_eq_1", "median"), tau_eq_20=("tau_eq_20", "median"), tau_eq_100=("tau_eq_100", "median"),
            hetero_ratio=("hetero_ratio", "median"), s_over_v=("s_over_v_range", "median"),
            v7=("v7_ok", "min"), identity=("identity_ok", "min")).reset_index()
        L += ["## S3, S6: sampled imputation (block C; hybrid rule)", "",
              md(["source", "data set", "n", "model", "tau_eq(1)", "tau_eq(20)", "tau_eq(100)",
                  "hetero/homo ratio", "sigma(tau=1)/|v(N)-v(0)|", "V7", "identity"],
                 [[r.source, r.dataset, r.n, r.model, sci(r.tau_eq_1), sci(r.tau_eq_20), sci(r.tau_eq_100),
                   sci(r.hetero_ratio), sci(r.s_over_v), r.v7, r.identity] for r in c.itertuples()]), ""]
    bc = budget_check(df)
    L += ["## V6: cells whose median distinct coalitions differ from the budget by more than 2%", "",
          "\n".join(f"* {k}: {v:.3f}" for k, v in bc.items()) or "none", ""]
    eg = df[(df.method.isin(["hybrid", "hybrid_rep"])) & (df.tau_index >= 0) & (df.sigma > 0)]
    if len(eg):
        s5 = eg.assign(r=eg.efficiency_gap / eg.sigma).groupby(["block", "n", "method"]).agg(
            measured=("r", "median"), predicted=("efficiency_gap_factor", lambda x: float(np.sqrt(np.median(x)))))
        L += ["## S5: efficiency gap under noise / sigma (median), against the weights", "",
              md(["block", "n", "method", "measured", "from weights"],
                 [[*k, sci(r.measured), sci(r.predicted)] for k, r in s5.iterrows()]), ""]
    with open(os.path.join(res_dir, "summary.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    out.update(n_rows=len(df), p1=len(vc), tau_rows=len(ts))
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default=NZ.RESULTS)
    p.add_argument("--v1-explained", default="", help="comma-separated methods whose V1 violations have a stated "
                   "cause and do not exclude the game (e.g. KernelSHAP on the cluster)")
    a = p.parse_args(argv)
    sys.path.insert(0, os.path.dirname(HERE))
    from shared import _paths  # noqa: F401

    print(summarize(a.results, [x for x in a.v1_explained.split(",") if x]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
