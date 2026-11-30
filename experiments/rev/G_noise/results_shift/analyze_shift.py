#!/usr/bin/env python
"""Item G re-scored with the shift.

    PYTHONPATH=experiments/vendor:experiments .venv/bin/python \
        experiments/rev/G_noise/results_shift/analyze_shift.py [--direct]

Shifted output of any estimator: phi_sh = phi - gap~/n, gap~ = sum(phi) - (v~(N) - v~(empty)), with
v~ the NOISY values the estimator saw (the noise field depends only on the coalition, so these are the
values of the empty and the full coalition of that draw).  The per-draw arrays of the units
(``results/draws.npz``: sq_err, eff_gap = gap~, dev_sq) and the noise field (``noise.noise_key``,
recomputed for the two end coalitions only) give the shifted error of every draw exactly:

    gap  = gap~ + sigma * dz,       dz = z(N) - z(empty)       (gap against the noise-free values)
    |phi_sh - phi|^2 = sq_err - 2 gap~ gap / n + gap~^2 / n  (= sq_err - gap^2/n + sigma^2 dz^2/n)
    |dev_sh|^2       = dev_sq - dg^2/n - 2 dg sigma dz / n,  dg = gap~ - gap~(tau = 0, same seed)

No estimator is rerun and no model is called (``--direct`` reruns the estimators on two saved E3
tables, a few levels and draws, to check these formulas against directly shifted outputs).

Three conventions, each fed through the item's own ``analyze.summarize`` (imported; only its loader
is replaced by the in-memory rows):
  gate_raw/   (R) raw against raw: must reproduce ``results/``;
  P_all_shifted/   (P) every estimator shifted, best baseline re-selected by the item's rule;
  S_ours_shifted/  (S) our rules shifted (H(k,l), Simpson, hybrid), FFD-RD and baselines as stored.
Top-level outputs: draws_shift.csv.gz (per draw), variance_check_shift.csv, kappa_exact.csv,
identity_checks.csv, direct_check.csv (with --direct or --direct-only), realised_noise.csv, compare_*.csv,
summary_shift.md.
Paths are relative to the project root; nothing outside this folder is written.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
G = os.path.dirname(HERE)
sys.path.insert(0, G)
import noise as NZ  # noqa: E402

sys.path.insert(0, NZ.EXPERIMENTS)
sys.path.insert(0, NZ.REV)
import analyze as A  # noqa: E402

RES = NZ.RESULTS
V1_EXPLAINED = ["KernelSHAP"]          # as the item's report ran analyze.py --v1-explained KernelSHAP
OURS = {"hermite(1,1)", "hermite(2,1)", "hermite(2,2)", "hermite(3,2)", "simpson_oa", "hybrid"}
RULES_ALL = OURS | {"ffd_rd"}
TAU = NZ.TAU


def rel(p):
    return os.path.relpath(p, NZ.ROOT)


# =========================================================================== per-draw table
def per_draw(df, draws):
    """One row per stored draw of blocks A and B, with the shifted squared error and deviation."""
    import pandas as pd

    units = sorted(k.split("/")[0] for k in draws if k.endswith("/method") and k[0] in "AB")
    parts = []
    for u in units:
        d = pd.DataFrame({c: draws[f"{u}/{c}"] for c in ("method", "tau_index", "draw", "seed", "sq_err", "dev_sq",
                                                        "eff_gap", "ok", "instance")})
        d["unit"] = u
        parts.append(d)
    D = pd.concat(parts, ignore_index=True)
    meta = df.drop_duplicates(["unit", "instance"])[["unit", "instance", "dataset", "model", "n", "block", "scale_s",
                                                     "exact_norm_sq"]]
    D = D.merge(meta, on=["unit", "instance"], how="left", validate="many_to_one")
    kind = df.drop_duplicates(["n", "method"]).set_index(["n", "method"]).kind
    D["kind"] = [kind[(a, b)] for a, b in zip(D.n, D.method)]
    tau = np.where(D.tau_index.values >= 0, np.array(TAU)[np.clip(D.tau_index.values, 0, None)], 0.0)
    D["sigma"] = tau * D.scale_s.values
    # dz = z(N) - z(empty) of draw r (replicate 0), from the item's noise field
    ends = np.array([np.zeros(1, bool), np.ones(1, bool)])
    keys = D[["dataset", "model", "instance", "draw", "n"]].drop_duplicates()
    dz = {}
    for ds, model, inst, r, n in keys.itertuples(index=False):
        e = np.array([np.zeros(n, bool), np.ones(n, bool)])
        z = NZ.hash_normal(NZ.noise_key(ds, model, int(inst), int(r), 0), e)
        dz[(ds, model, int(inst), int(r))] = float(z[1] - z[0])
    _ = ends
    D["dz"] = [dz[(a, b, int(c), int(e))] for a, b, c, e in zip(D.dataset, D.model, D.instance, D.draw)]
    # gap at tau = 0 of the same method and seed
    g0 = D[D.tau_index < 0].drop_duplicates(["unit", "instance", "method", "seed"]).set_index(
        ["unit", "instance", "method", "seed"]).eff_gap
    D["gap0"] = g0.reindex(pd.MultiIndex.from_frame(D[["unit", "instance", "method", "seed"]])).values
    n = D.n.values.astype(float)
    gt = D.eff_gap.values                                   # gap~ (against the noisy end values)
    gtrue = gt + D.sigma.values * D.dz.values               # gap against the noise-free values
    D["gap_true"] = gtrue
    D["sq_sh_raw"] = D.sq_err.values - 2 * gt * gtrue / n + gt ** 2 / n
    D["sq_sh"] = np.maximum(D.sq_sh_raw.values, 0.0)
    D["sq_sh_naive"] = np.maximum(D.sq_err.values - gt ** 2 / n, 0.0)   # wrong under noise; reported only
    dg = gt - D.gap0.values
    D["dev_sh"] = np.maximum(D.dev_sq.values - dg ** 2 / n - 2 * dg * D.sigma.values * D.dz.values / n, 0.0)
    return D


def aggregate(D, sq_col, dev_col):
    """The engine's aggregation (engine.run_game), vectorised: per (unit, instance, method, level)
    the mean over valid draws of sq and sq/norm, the sd of sq/norm, and the measured noise factor."""
    key = ["unit", "instance", "method", "tau_index"]
    sq = D[sq_col].values.astype(float)
    valid = D.ok.values & np.isfinite(sq)
    cnt = D.groupby(key, sort=False).agg(Rk=("ok", "size"), n_ok=("ok", "sum"), n=("n", "first"),
                                         sigma=("sigma", "first"))
    V = D[valid].assign(_sq=sq[valid], _nm=sq[valid] / D.exact_norm_sq.values[valid])
    gv = V.groupby(key, sort=False).agg(sq_err=("_sq", "mean"), nmse=("_nm", "mean"), nmse_sd=("_nm", "std"))
    dv = D[(D.tau_index.values >= 0) & np.isfinite(D[dev_col].values)].groupby(key, sort=False)[dev_col].mean()
    out = cnt.join(gv, how="left").join(dv.rename("_dev"), how="left")
    bad = ~(out.n_ok * 2 >= out.Rk.clip(lower=1))
    out.loc[bad, ["sq_err", "nmse", "nmse_sd"]] = np.nan
    out["rel_err"] = np.sqrt(out.nmse)
    pos = (out.index.get_level_values("tau_index") >= 0) & (out.sigma > 0)
    out["noise_factor"] = np.where(pos, out._dev / (out.n * out.sigma ** 2), np.nan)
    return out.reset_index()[key + ["sq_err", "nmse", "nmse_sd", "rel_err", "noise_factor"]]


# =========================================================================== exact factors
def exact_kappas(df):
    """||W||^2/n and ||W'||^2/n of every rule, n and seed used (seed = instance), from the weights."""
    import pandas as pd

    import check_shift_noise as CS
    import check_weights as CW

    need = df[(df.kind != "baseline") & df.noise_factor_exact.notna()].drop_duplicates(["n", "method", "instance"])
    cache, rows = {}, []
    for r in need.itertuples():
        seeded = r.method in ("simpson_oa", "hybrid", "ffd_rd")
        key = (r.method, int(r.n), int(r.instance) if seeded else None)
        if key not in cache:
            E, W, Arr = CW.assemble(r.method, int(r.n), int(r.instance))
            Ws = CS.shift_matrix(E, W)
            NA = len(Arr) if Arr is not None else 0
            closed = np.nan
            if r.method not in ("ffd_rd", "hermite(3,2)"):
                closed = float(CS.kappa_shift_explicit(r.method, int(r.n), NA))
            cache[key] = (float(np.sum(W * W) / r.n), float(np.sum(Ws * Ws) / r.n), closed, NA, E.shape[0])
        k, ks, closed, NA, m = cache[key]
        rows.append(dict(n=int(r.n), method=r.method, instance=int(r.instance), kappa=k, kappa_shift=ks,
                         kappa_shift_closed=closed, N_A=NA, m=m, kappa_stored=float(r.noise_factor_exact)))
    return pd.DataFrame(rows)


# =========================================================================== variant rows
def variant_rows(df, agg, kap, shifted_methods):
    """Rows of the item with the shifted columns substituted for ``shifted_methods``."""
    d = df.copy()
    a = agg.set_index(["unit", "instance", "method", "tau_index"])
    idx = d.set_index(["unit", "instance", "method", "tau_index"]).index
    m = d.method.isin(shifted_methods).values & idx.isin(a.index)
    sub = a.reindex(idx[m])
    for c in ("sq_err", "nmse", "nmse_sd", "rel_err", "noise_factor"):
        d.loc[m, c] = sub[c].values
    # rules: exact shifted factor and formula
    ks = kap.set_index(["n", "method", "instance"]).kappa_shift
    rm = m & (d.kind != "baseline").values & d.noise_factor_exact.notna().values
    kk = ks.reindex(list(zip(d.n[rm], d.method[rm], d.instance[rm]))).values
    d.loc[rm, "noise_factor_exact"] = kk
    nm0 = d[d.tau_index < 0].set_index(["unit", "instance", "method"]).nmse
    base = nm0.reindex(list(zip(d.unit[rm], d.instance[rm], d.method[rm]))).values
    d.loc[rm, "nmse_formula"] = base + d.tau[rm].values ** 2 * kk
    # the shifted output adds up to the noisy v(N) - v(empty) exactly
    d.loc[m, "efficiency_gap"] = 0.0
    d.loc[m & d.efficiency_gap_factor.notna().values, "efficiency_gap_factor"] = 0.0
    d["valid"] = d.status.str.startswith("ok") & np.isfinite(d.nmse) & ~d.v1_excluded
    return d


def run_summarize(out, rows, draws, cal):
    """The item's own summarize() on in-memory rows (its loader replaced)."""
    os.makedirs(out, exist_ok=True)
    orig = A.load
    A.load = lambda *a, **k: (rows, draws, cal)
    try:
        info = A.summarize(out, V1_EXPLAINED)
    finally:
        A.load = orig
    if draws is None:                                # summarize writes an empty table without draws
        p = os.path.join(out, "variance_check.csv")
        if os.path.exists(p) and os.path.getsize(p) < 5:
            os.remove(p)
    return info


# =========================================================================== P1, shifted
def variance_check_from_draws(D, df, kap, col, shifted):
    """Pooled ratio of A.variance_check from the per-draw deviations (column ``col``), with the
    exact factor of the raw (shifted=False) or shifted rule per game; same groups, order and seed."""
    import pandas as pd

    rng = np.random.default_rng(12345)
    R = D[(D.kind != "baseline") & (D.tau_index >= 0) & np.isfinite(D[col])]
    kc = "kappa_shift" if shifted else "kappa"
    kk = kap.set_index(["n", "method", "instance"])[kc]
    R = R.assign(den=R.sigma ** 2 * R.n * kk.reindex(list(zip(R.n, R.method, R.instance))).values)
    v3 = df[df.kind != "baseline"].groupby(["block", "n", "method"]).v3_ok.min()
    rows = []
    for (block, n, method), g in R.groupby(["block", "n", "method"]):
        gg = g.groupby(["unit", "instance"]).agg(num=(col, "sum"), den=("den", "sum")).reset_index()
        game = (gg.unit + "|" + gg.instance.astype(str)).values
        # A.variance_check bootstraps over games in the order of its record list; it gives the same
        # games, and ratio_of_sums_ci groups by np.unique, so the order does not matter
        rho, lo, hi = A.ratio_of_sums_ci(gg.num.values, gg.den.values, game, rng)
        w = gg.den.values / gg.den.sum()
        v3ok = v3.get((block, n, method), np.nan)
        rows.append(dict(block=block, n=n, method=method, games=len(gg), draws=len(g), rho=rho, ci_lo=lo, ci_hi=hi,
                         per_game_mean_ratio=float(np.mean(gg.num / gg.den)), largest_game_share=float(w.max()),
                         kish_games=float(1 / np.sum(w ** 2)), v3_ok=v3ok,
                         confirmed=bool(((lo <= 1 <= hi) or abs(rho - 1) < 0.02) and v3ok == 1)))
    return pd.DataFrame(rows)


# =========================================================================== realised noise
def realised_noise(D, ns=(15, 30)):
    """The rules are linear, so dev = sigma^2 |W z|^2 exactly and P1 tests the realised noise field.
    Per draw: q = |W z|^2 / tr(W'W) (expected value 1, s.d. sqrt(2 tr((W W')^2)) / tr(W'W)), with z the
    item's noise field on the rule's coalitions (replicate 0; blocks A and B have no replicates).
    Raw W and shifted W' = CS.shift_matrix(E, W)."""
    import pandas as pd

    import check_shift_noise as CS
    import check_weights as CW

    out = []
    for n in ns:
        keys = D[(D.n == n) & (D.tau_index >= 0)][["dataset", "model", "instance", "draw"]].drop_duplicates()
        rules = sorted(set(D[(D.n == n) & (D.kind != "baseline")].method))
        for rule in rules:
            cache = {}
            for lab in ("raw", "shifted"):
                qs = []
                for ds, model, inst, r in keys.itertuples(index=False):
                    seeded = rule in ("simpson_oa", "hybrid", "ffd_rd")
                    ck = int(inst) if seeded else None
                    if ck not in cache:
                        E, W, _ = CW.assemble(rule, n, int(inst))
                        mats = {}
                        for lb, M in (("raw", W), ("shifted", CS.shift_matrix(E, W))):
                            G2 = M @ M.T
                            tr = float(np.trace(G2))
                            mats[lb] = (M, tr, float(np.sqrt(2 * np.sum(G2 * G2))) / tr)
                        cache[ck] = (E, mats)
                    E, mats = cache[ck]
                    M, tr, sd = mats[lab]
                    z = NZ.hash_normal(NZ.noise_key(ds, model, int(inst), int(r), 0), E)
                    y = M @ z
                    qs.append((float(y @ y) / tr, sd))
                q = np.array(qs)
                mq, se = float(q[:, 0].mean()), float(np.sqrt(np.mean(q[:, 1] ** 2) / len(q)))
                out.append(dict(n=n, method=rule, factor=lab, draws=len(q), mean_realised_over_expected=mq,
                                se=se, z=(mq - 1) / se))
    return pd.DataFrame(out)


# =========================================================================== direct check
DIRECT_GAMES = [("adult_census", "mlp", 0), ("breast_cancer", "knn", 0),
                ("bike_sharing", "knn", 3), ("breast_cancer", "svm", 21)]


def direct_check(D, games=DIRECT_GAMES):
    """Rerun every method on saved E3 tables at a few levels and draws; compare the directly
    shifted squared error with the formula from the stored per-draw values."""
    import pandas as pd

    import engine as EN

    levels, rs = [2, 7, 8, 12], [0, 7]
    out = []
    for ds, model, inst in games:
        ctx = EN.e3_context(ds, model, inst)
        n, exact = ctx["n"], ctx["exact"]
        s_g = float(np.sqrt(ctx["norm"] / n))
        est0 = {}
        for s in EN.method_specs("A", n, inst):
            if s["skip"]:
                continue
            for k in levels:
                for r in rs:
                    if r >= s["R"]:
                        continue
                    seed = EN.draw_seed(s, r)
                    sigma = TAU[k] * s_g
                    g = NZ.NoisyGame(ctx["game"], sigma, [NZ.NoiseField(NZ.noise_key(ds, model, inst, r, 0))])
                    v_e, v_g = (float(x) for x in g(np.array([np.zeros(n, bool), np.ones(n, bool)])))
                    g.seconds = 0.0
                    res, est = EN.call(EN.method_fn(s, n, seed), g, exact, v_e, v_g, 300.0)
                    if est is None:
                        continue
                    gap = est.sum() - (v_g - v_e)
                    sh = est - gap / n
                    if (s["name"], seed) not in est0:
                        g0 = NZ.NoisyGame(ctx["game"], 0.0, [])
                        _, e0 = EN.call(EN.method_fn(s, n, seed), g0, exact, ctx["v_empty"], ctx["v_grand"], 300.0)
                        est0[(s["name"], seed)] = e0 - (e0.sum() - (ctx["v_grand"] - ctx["v_empty"])) / n
                    dev_direct = float(np.sum((sh - est0[(s["name"], seed)]) ** 2))
                    sq_direct = float(np.sum((sh - exact) ** 2))
                    st = D[(D.dataset == ds) & (D.model == model) & (D.instance == inst) & (D.method == s["name"])
                           & (D.tau_index == k) & (D.draw == r) & (D.n == n)]
                    if len(st) != 1:
                        continue
                    st = st.iloc[0]
                    out.append(dict(dataset=ds, model=model, instance=inst, method=s["name"], tau_index=k, draw=r,
                                    sq_raw_rerun=float(res["sq_err"]), sq_raw_stored=float(st.sq_err),
                                    sq_sh_direct=sq_direct, sq_sh_formula=float(st.sq_sh),
                                    sq_sh_naive=float(st.sq_sh_naive), norm=float(ctx["norm"]),
                                    rel_dev_formula=abs(sq_direct - st.sq_sh) / max(sq_direct, 1e-300),
                                    rel_dev_naive=abs(sq_direct - st.sq_sh_naive) / max(sq_direct, 1e-300),
                                    rel_dev_naive_unclipped=abs(sq_direct - (st.sq_err - st.eff_gap ** 2 / n))
                                    / max(sq_direct, 1e-300),
                                    rel_dev_raw=abs(float(res["sq_err"]) - st.sq_err) / max(float(st.sq_err), 1e-300),
                                    dev_sh_direct=dev_direct, dev_sh_formula=float(st.dev_sh),
                                    rel_dev_dev=abs(dev_direct - st.dev_sh) / max(dev_direct, 1e-300)))
    return pd.DataFrame(out)


# =========================================================================== comparisons
def compare_files(out_dir):
    """Gate: every CSV of gate_raw/ against results/ (numbers to 1e-12 relative, text equal)."""
    import pandas as pd

    rows = []
    for f in ("paired.csv", "tau_star.csv", "cells.csv", "noise_factors.csv", "variance_check.csv"):
        a = pd.read_csv(os.path.join(RES, f), low_memory=False)
        b = pd.read_csv(os.path.join(out_dir, f), low_memory=False)
        same_shape = a.shape == b.shape and list(a.columns) == list(b.columns)
        worst, bad_text = 0.0, 0
        if same_shape:
            for c in a.columns:
                if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
                    x, y = a[c].values.astype(float), b[c].values.astype(float)
                    both = np.isfinite(x) & np.isfinite(y)
                    nanmis = int((np.isfinite(x) != np.isfinite(y)).sum())
                    bad_text += nanmis
                    if both.any():
                        worst = max(worst, float(np.max(np.abs(x[both] - y[both]) / np.maximum(np.abs(x[both]), 1e-300))))
                else:
                    xa, xb = a[c].astype(object).fillna("<NA>"), b[c].astype(object).fillna("<NA>")
                    bad_text += int((xa.astype(str).values != xb.astype(str).values).sum())
        import filecmp
        rows.append(dict(file=f, same_shape=same_shape, max_rel_dev=worst, text_or_nan_mismatches=bad_text,
                         byte_identical=filecmp.cmp(os.path.join(RES, f), os.path.join(out_dir, f), shallow=False)))
    if os.path.exists(os.path.join(RES, "summary.md")):    # the item's text summary, when present
        sa = open(os.path.join(RES, "summary.md")).read()
        sb = open(os.path.join(out_dir, "summary.md")).read()
        rows.append(dict(file="summary.md", same_shape=True, max_rel_dev=0.0, text_or_nan_mismatches=int(sa != sb),
                         byte_identical=sa == sb))
    return pd.DataFrame(rows)


def hybrid_best(p, variant="primary"):
    return p[(p.variant == variant) & (p.rule == "hybrid") & p.is_best]


# =========================================================================== markdown helpers
def f3(x):
    return "" if x is None or not np.isfinite(x) else f"{x:.3f}"


def g2(x):
    return "" if x is None or not np.isfinite(x) else f"{x:.2g}"


def g3(x):
    return "" if x is None or not np.isfinite(x) else f"{x:.3g}"


def md(header, rows):
    return A.md(header, rows)


def write_summary(path, ctx):
    import pandas as pd

    L = ["<!-- generated by analyze_shift.py; do not edit by hand -->", "",
         "# Item G re-scored with the shift", "",
         "Shift: phi_sh = phi - gap~/n, gap~ = sum(phi) - (v~(N) - v~(empty)) with the noisy end values the "
         "estimator saw (the library's default output). Per-draw shifted errors from `results/draws.npz` and the "
         "noise field (no estimator rerun, no model call).", "",
         "Conventions: (R) raw against raw (gate); (P) every estimator shifted, best baseline re-selected; "
         "(S) our rules shifted (H(k,l), Simpson, hybrid), FFD-RD and the baselines as stored. "
         f"D = {A.ORIENT}; floor 1e-16; bootstrap 95% interval of the median (item's seeds, 2,000 resamples).",
         ""]
    # ---- gate
    gate = ctx["gate"]
    L += ["## Gate (R): raw against raw through the item's analyze.summarize", "",
          md(["file", "same shape", "largest relative deviation", "text or NaN mismatches", "byte identical"],
             [[r.file, r.same_shape, f"{r.max_rel_dev:.1e}", r.text_or_nan_mismatches, r.byte_identical]
              for r in gate.itertuples()]), "",
          f"Per-draw reconstruction of the stored rows (raw): largest relative deviation of nmse "
          f"{ctx['recon_nmse']:.1e}, of the measured noise factor {ctx['recon_nf']:.1e}.", ""]
    # ---- identity
    ic = ctx["identity"]
    L += ["## Identity checks", "", md(["check", "cases", "largest deviation", "note"],
                                        [[r.check, r.cases, f"{r.max_dev:.2e}", r.note] for r in ic.itertuples()]), ""]
    # ---- P1
    vr, vs = ctx["vc_raw"], ctx["vc_sh"]
    m = vr.merge(vs, on=["block", "n", "method"], suffixes=("_raw", "_sh"))
    L += ["## Part 1. P1: measured over predicted variance, raw rule against raw factor, shifted rule against "
          "shifted factor", "",
          f"Raw: {int(vr.confirmed.sum())} of {len(vr)} confirmed. Shifted: {int(vs.confirmed.sum())} of {len(vs)} "
          "confirmed (same decision rule: interval contains 1 or |rho - 1| < 0.02, and V3).", "",
          md(["block", "n", "rule", "rho raw [95% CI]", "conf.", "rho shifted [95% CI]", "conf.",
              "per-game mean raw / shifted", "largest game share raw / shifted"],
             [[r.block, r.n, r.method, f"{r.rho_raw:.3f} [{r.ci_lo_raw:.3f}, {r.ci_hi_raw:.3f}]", r.confirmed_raw,
               f"{r.rho_sh:.3f} [{r.ci_lo_sh:.3f}, {r.ci_hi_sh:.3f}]", r.confirmed_sh,
               f"{r.per_game_mean_ratio_raw:.3f} / {r.per_game_mean_ratio_sh:.3f}",
               f"{r.largest_game_share_raw:.2f} / {r.largest_game_share_sh:.2f}"] for r in m.itertuples()]), ""]
    # ---- exact factors
    kt = ctx["kappa_table"]
    L += ["## Exact noise factors (median over the seeds used; closed forms of the shifted factors)", "",
          md(["n", "rule", "raw", "shifted", "shifted closed form", "max |exact - closed|", "shifted / raw"],
             [[r.n, r.method, g3(r.kappa), g3(r.kappa_shift), g3(r.kappa_shift_closed), g2(r.max_closed_dev),
               f3(r.kappa_shift / r.kappa)] for r in kt.itertuples()]), ""]
    # ---- block A
    L += ["## Part 2a. Block A (n = 12 to 16): hybrid against the best baseline, 20 settings x 11 levels", ""]
    for lab, s in ctx["blockA"].items():
        L += [f"* {lab}: {s}"]
    L += ["", md(["setting", "D(0) R", "D(0) P", "D(0) S", "D(10) R", "D(10) P", "D(10) S", "best at 10 R / P"],
                 ctx["blockA_rows"]), "",
          "Large-noise limit, as in the item's Pr3 (predicted log10(least noisy baseline factor / hybrid factor), "
          "measured factors) against the measured D at tau = 10:", "",
          md(["n", "predicted R / P", "measured D(10) R", "measured D(10) P"], ctx["limit_rows"]), ""]
    # ---- block B
    L += ["## Part 2b. Block B (n = 30, 79, 101): where the hybrid's advantage ends", ""]
    L += [md(["variant", "setting", "D(0) R / P / S", "tau* R", "tau* P", "tau* S", "tau_low R / P",
              "tau*/tau_low R / P", "first worse R / P / S", "D at 0.1 R / P / S", "best at 0.1 R / P"],
             ctx["blockB_rows"]), "",
          "tau*/tau_low is computed from the unrounded tau_star.csv values (the 'heavy excluded' rows reuse the "
          "primary tau_low, as the item's tau_star.csv does). " + ctx["ratio_note"], ""]
    L += ["Verdict counts per level, block B outside the class (rf, xgb6), primary pool "
          "(better / not distinguished / worse):", "",
          md(["tau", "R", "P", "S"], ctx["blockB_counts"]), ""]
    L += ["In-class (xgb2), D at each positive level: " + ctx["xgb2"], ""]
    # ---- noise factors
    L += ["## Part 3. Noise factors: hybrid (shifted) against H(2,2) (shifted) and each baseline (measured)", "",
          "Measured factor: median over games and levels of mean |est - est(tau=0)|^2 / (n sigma^2), as the item's "
          "noise_factors.csv. For the baselines 'raw' is the stored factor, 'shifted' the factor of the shifted "
          "output. Every cell is raw / shifted (P). 'exact' is the factor from the weights; 'measured' is the "
          "item's measured factor. The item's report quotes measured / measured ratios; both are given.", "",
          md(["n", "hybrid exact", "hybrid measured", "H(2,2) / hybrid, exact", "H(2,2) / hybrid, measured",
              "least noisy baseline (measured)", "hybrid / least noisy, measured / measured",
              "hybrid / least noisy, exact / measured", "hybrid least noisy of all methods"], ctx["nf_rows"]), "",
          "Baselines whose measured factor moves under the shift: " + "; ".join(ctx["nf_moves"]) + ". "
          "The shift can raise a measured factor: per draw dev_sh = dev - dg^2/n - 2 dg sigma dz/n, and the cross "
          "term with the end-value noise dz = z(N) - z(empty) has either sign.", ""]
    L += ["Per baseline, ratio hybrid shifted (exact) / baseline measured (raw | shifted), and the baseline's "
          "shifted/raw factor:", "", md(["n"] + ctx["nf_base_cols"], ctx["nf_base_rows"]), ""]
    L += ["## Verdict changes (hybrid against the best baseline, every setting and level)", ""]
    L += ctx["changes"] or ["none"]
    L += ["", "## Other rules against their best baseline: verdict changes (all settings and levels)", ""]
    L += ctx["changes_other"] or ["none"]
    L += ["", "## FFD-RD at its own budget against the hybrid (paired row 'ffd_rd (own budget)')", "",
          md(["setting", "first level FFD-RD better R", "P", "S"], ctx["ffd_rows"]), "",
          "Change of D(hybrid against FFD-RD at its own budget) caused by the shift, over all settings and levels "
          "(tau = 0 included); negative means the shift helps FFD-RD more than the hybrid:", "",
          md(["n", "P - R: min / median / max", "S - R: min / median / max", "D at tau = 10, R / P / S"],
             ctx["ffd_change"]), ""]
    rn = ctx["realised"]
    L += ["## Realised noise behind the P1 cells at n = 15 and 30", "",
          "The rules are linear, so the deviation of a draw is exactly sigma^2 |W z|^2 and P1 tests the realised "
          "noise field. Mean over draws of |W z|^2 / tr(W'W) (expected 1), with its standard error and "
          "z = (mean - 1) / s.e.; W is the raw or the shifted weight matrix, z the item's noise field. The draws "
          "are shared by all rules, so the rules' values are strongly correlated.", "",
          md(["n", "rule", "draws", "raw: mean (s.e., z)", "shifted: mean (s.e., z)"],
             [[n_, m_, int(g.draws.iloc[0])] +
              [f"{x.mean_realised_over_expected.iloc[0]:.4f} ({x.se.iloc[0]:.4f}, {x.z.iloc[0]:+.2f})"
               for x in (g[g.factor == "raw"], g[g.factor == "shifted"])]
              for (n_, m_), g in rn.groupby(["n", "method"])]), ""]
    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")


# =========================================================================== main
def main(argv=None):
    import pandas as pd

    ap = argparse.ArgumentParser()
    ap.add_argument("--direct", action="store_true", help="also rerun estimators on two saved E3 tables")
    ap.add_argument("--tables-only", action="store_true",
                    help="rebuild compare_*.csv and summary_shift.md from the files a full run wrote")
    ap.add_argument("--direct-only", action="store_true", help="only the direct rerun check (writes direct_check.csv)")
    a = ap.parse_args(argv)
    t0 = time.time()
    df, draws, cal = A.load(RES, V1_EXPLAINED)
    if a.direct_only:
        keep = {f"A__{ds}__{m}__b{inst // 10}" for ds, m, inst in DIRECT_GAMES}
        sub = {k: v for k, v in draws.items() if k.split("/")[0] in keep}
        d = direct_check(per_draw(df[df.unit.isin(keep)], sub))
        d.to_csv(os.path.join(HERE, "direct_check.csv"), index=False)
        print(d[["rel_dev_formula", "rel_dev_raw", "rel_dev_naive", "rel_dev_dev"]].describe().to_string())
        return 0
    if a.tables_only:
        rd = lambda f: pd.read_csv(os.path.join(HERE, f))  # noqa: E731
        vc = rd("variance_check_shift.csv")
        kb = ["block", "n", "method"]
        split = lambda suf: vc[kb + [c for c in vc.columns if c.endswith(suf)]].rename(  # noqa: E731
            columns=lambda c: c[: -len(suf)] if c.endswith(suf) else c)
        recon = rd("identity_checks.csv")
        dc = os.path.join(HERE, "direct_check.csv")
        write_tables(df, rd("kappa_exact.csv"), split("_raw"), split("_sh"), rd("gate_raw_vs_results.csv"), recon,
                     float(open(os.path.join(HERE, "reconstruction.txt")).read().split()[0]),
                     float(open(os.path.join(HERE, "reconstruction.txt")).read().split()[1]),
                     pd.read_csv(dc) if os.path.exists(dc) else None, rd("realised_noise.csv"))
        print(f"tables rebuilt ({time.time() - t0:.0f} s)")
        return 0
    print(f"loaded {len(df)} rows ({time.time() - t0:.0f} s)", flush=True)
    D = per_draw(df, draws)
    print(f"per-draw table {len(D)} ({time.time() - t0:.0f} s)", flush=True)
    D[["unit", "instance", "method", "tau_index", "draw", "seed", "sigma", "dz", "sq_err", "eff_gap", "gap_true",
       "sq_sh", "sq_sh_naive", "dev_sq", "dev_sh"]].to_csv(os.path.join(HERE, "draws_shift.csv.gz"), index=False)
    agg_raw = aggregate(D, "sq_err", "dev_sq")
    agg_sh = aggregate(D, "sq_sh", "dev_sh")
    print(f"aggregated ({time.time() - t0:.0f} s)", flush=True)
    # reconstruction gate
    key = ["unit", "instance", "method", "tau_index"]
    chk = df[df.block.isin(["A", "B"])][key + ["nmse", "noise_factor"]].merge(agg_raw, on=key, suffixes=("", "_r"))
    def reldev(x, y):
        b = np.isfinite(x) & np.isfinite(y)
        mism = int((np.isfinite(x) != np.isfinite(y)).sum())
        return (float(np.max(np.abs(x[b] - y[b]) / np.maximum(np.abs(x[b]), 1e-300))) if b.any() else 0.0), mism
    recon_nmse, mis1 = reldev(chk.nmse.values, chk.nmse_r.values)
    recon_nf, mis2 = reldev(chk.noise_factor.values, chk.noise_factor_r.values)
    print("reconstruction", recon_nmse, mis1, recon_nf, mis2, len(chk), flush=True)
    with open(os.path.join(HERE, "reconstruction.txt"), "w") as fh:
        fh.write(f"{recon_nmse!r} {recon_nf!r}\n")
    kap = exact_kappas(df)
    kap.to_csv(os.path.join(HERE, "kappa_exact.csv"), index=False)
    print(f"exact factors ({time.time() - t0:.0f} s)", flush=True)
    # ---- identity checks
    ident = []
    k0 = kap.assign(d=(kap.kappa - kap.kappa_stored).abs() / kap.kappa_stored)
    ident.append(dict(check="raw factor from weights vs stored noise_factor_exact", cases=len(k0), max_dev=k0.d.max(),
                      note="relative"))
    kc = kap[kap.kappa_shift_closed.notna()]
    ident.append(dict(check="shifted factor from weights vs closed form (all rules, n, seeds)", cases=len(kc),
                      max_dev=float((kc.kappa_shift - kc.kappa_shift_closed).abs().div(kc.kappa_shift).max()),
                      note="relative; n = 12 arrays are not generic"))
    kc2 = kc[kc.n != 12]
    ident.append(dict(check="same, n != 12", cases=len(kc2),
                      max_dev=float((kc2.kappa_shift - kc2.kappa_shift_closed).abs().div(kc2.kappa_shift).max()),
                      note="relative"))
    t0r = D[D.tau_index < 0]
    x = (t0r.sq_sh - t0r.sq_sh_naive).abs() / t0r.exact_norm_sq
    ident.append(dict(check="tau = 0: shifted error with and without the noise term", cases=len(t0r), max_dev=x.max(),
                      note="nmse units; identical by construction (sigma = 0)"))
    neg = D.sq_sh_raw.values < 0
    ident.append(dict(check="shifted squared error below 0 before clipping", cases=int(neg.sum()),
                      max_dev=float((-D.sq_sh_raw[neg] / D.exact_norm_sq[neg]).max()) if neg.any() else 0.0,
                      note="nmse units; clipped at 0"))
    pos = D.tau_index >= 0
    rel_naive = ((D.sq_sh_naive - D.sq_sh).abs() / np.maximum(D.sq_sh, 1e-300))[pos & (D.sq_sh > 1e-30)]
    ident.append(dict(check="naive per-draw identity sq - gap~^2/n vs correct (tau > 0)", cases=int(len(rel_naive)),
                      max_dev=float(rel_naive.max()),
                      note=f"relative; median {rel_naive.median():.2e}; the naive form ignores the noise on v(N), v(empty)"))
    agg_nv = aggregate(D, "sq_sh_naive", "dev_sq")
    rl = agg_sh[key + ["nmse"]].merge(agg_nv[key + ["nmse"]], on=key, suffixes=("_sh", "_nv"))
    rl = rl[(rl.tau_index >= 0) & np.isfinite(rl.nmse_sh) & (rl.nmse_sh > 1e-30)]
    rr = (rl.nmse_nv - rl.nmse_sh).abs() / rl.nmse_sh
    ident.append(dict(check="naive identity at row level (mean over draws) vs correct (tau > 0)", cases=len(rr),
                      max_dev=float(rr.max()), note=f"relative; median {rr.median():.2e}"))
    # R_shift games.csv at tau = 0 (rules, and baselines where R recomputed them)
    Rg = pd.read_csv(os.path.join(NZ.REV, "R_shift", "results", "games.csv"))
    sh0 = agg_sh[agg_sh.tau_index < 0].merge(df[(df.tau_index < 0)][key + ["dataset", "model", "n", "kind"]], on=key)
    raw0 = agg_raw[agg_raw.tau_index < 0][key + ["nmse"]].rename(columns={"nmse": "nmse_raw"})
    sh0 = sh0.merge(raw0, on=key)
    j = sh0.merge(Rg[["dataset", "n", "model", "instance", "method", "nmse", "nmse_sh"]],
                  on=["dataset", "n", "model", "instance", "method"], suffixes=("_G", "_R"))
    rules_j = j[j.kind != "baseline"]
    if len(rules_j):
        dv = (rules_j.nmse_G - rules_j.nmse_sh).abs() / np.maximum(rules_j.nmse_sh.abs(), 1e-16)
        dr = (rules_j.nmse_raw - rules_j.nmse_R).abs() / np.maximum(rules_j.nmse_R.abs(), 1e-16)
        ident.append(dict(check="tau = 0 rules: G shifted (identity) vs item R direct shifted nmse", cases=len(rules_j),
                          max_dev=float(dv.max()), note=f"relative, floor 1e-16; raw nmse G vs R: {dr.max():.1e}"))
    base_j = j[j.kind == "baseline"]
    if len(base_j):
        dv = (base_j.nmse_G - base_j.nmse_sh).abs() / np.maximum(base_j.nmse_sh.abs(), 1e-16)
        ident.append(dict(check="tau = 0 baselines: G shifted (seed-mixed 7/7/6) vs item R shifted", cases=len(base_j),
                          max_dev=float(dv.max()), note="different seed weighting; indicative only"))
    direct = None
    if a.direct:
        direct = direct_check(D)
        direct.to_csv(os.path.join(HERE, "direct_check.csv"), index=False)
        ident.append(dict(check="direct rerun: shifted sq error, directly shifted vs formula", cases=len(direct),
                          max_dev=float(direct.rel_dev_formula.max()), note="relative; 2 saved E3 tables, 3 levels, 2 draws"))
        ident.append(dict(check="direct rerun: raw sq error, rerun vs stored", cases=len(direct),
                          max_dev=float(direct.rel_dev_raw.max()), note="relative"))
        ident.append(dict(check="direct rerun: naive identity vs directly shifted", cases=len(direct),
                          max_dev=float(direct.rel_dev_naive.max()), note="relative; shows the naive form is wrong"))
    elif os.path.exists(os.path.join(HERE, "direct_check.csv")):
        direct = pd.read_csv(os.path.join(HERE, "direct_check.csv"))
        ident.append(dict(check="direct rerun (stored direct_check.csv): shifted, direct vs formula", cases=len(direct),
                          max_dev=float(direct.rel_dev_formula.max()), note="relative"))
        ident.append(dict(check="direct rerun (stored): raw, rerun vs stored", cases=len(direct),
                          max_dev=float(direct.rel_dev_raw.max()), note="relative"))
        per_game = direct.groupby(["dataset", "model", "instance"]).rel_dev_naive_unclipped.max()
        ident.append(dict(check="direct rerun (stored): naive identity sq - gap~^2/n (unclipped) vs direct",
                          cases=len(direct), max_dev=float(direct.rel_dev_naive_unclipped.max()),
                          note="relative; per table: " + ", ".join(f"{d} {m} {i} {v:.2f}" for (d, m, i), v
                                                                    in per_game.items())
                          + f"; clipped at 0: {direct.rel_dev_naive.max():.2f}; the size depends on the table"))
        ident.append(dict(check="direct rerun (stored): shifted deviation from tau = 0, direct vs formula",
                          cases=len(direct), max_dev=float(direct.rel_dev_dev.max()), note="relative"))
    ident = pd.DataFrame(ident)
    ident.to_csv(os.path.join(HERE, "identity_checks.csv"), index=False)
    print(ident.to_string(), flush=True)
    # ---- variance check (P1)
    vc_raw = variance_check_from_draws(D, df, kap, "dev_sq", False)
    vc_sh = variance_check_from_draws(D, df, kap, "dev_sh", True)
    vc = vc_raw.merge(vc_sh, on=["block", "n", "method"], suffixes=("_raw", "_sh"))
    vc.to_csv(os.path.join(HERE, "variance_check_shift.csv"), index=False)
    rn = realised_noise(D)
    rn.to_csv(os.path.join(HERE, "realised_noise.csv"), index=False)
    print(rn.to_string(), flush=True)
    # ---- three conventions through the item's summarize
    all_m = set(df.method)
    rows_P = variant_rows(df, agg_sh, kap, all_m)
    rows_S = variant_rows(df, agg_sh, kap, OURS)
    print("summarize R", flush=True)
    run_summarize(os.path.join(HERE, "gate_raw"), df, draws, cal)
    print("summarize P", flush=True)
    run_summarize(os.path.join(HERE, "P_all_shifted"), rows_P, None, None)
    print("summarize S", flush=True)
    run_summarize(os.path.join(HERE, "S_ours_shifted"), rows_S, None, None)
    gate = compare_files(os.path.join(HERE, "gate_raw"))
    gate.to_csv(os.path.join(HERE, "gate_raw_vs_results.csv"), index=False)
    print(gate.to_string(), flush=True)
    write_tables(df, kap, vc_raw, vc_sh, gate, ident, recon_nmse, recon_nf, direct, rn)
    print(f"done ({time.time() - t0:.0f} s)")
    return 0


def write_tables(df, kap, vc_raw, vc_sh, gate, ident, recon_nmse, recon_nf, direct, rn):
    import pandas as pd

    rd = lambda v, f: pd.read_csv(os.path.join(HERE, v, f), low_memory=False)  # noqa: E731
    pr, pp, ps = (rd(v, "paired.csv") for v in ("gate_raw", "P_all_shifted", "S_ours_shifted"))
    tr, tp, tsx = (rd(v, "tau_star.csv") for v in ("gate_raw", "P_all_shifted", "S_ours_shifted"))
    nr, npf, ns = (rd(v, "noise_factors.csv") for v in ("gate_raw", "P_all_shifted", "S_ours_shifted"))
    ctx = dict(gate=gate, identity=ident, recon_nmse=recon_nmse, recon_nf=recon_nf, vc_raw=vc_raw, vc_sh=vc_sh,
               realised=rn)
    # exact factor table
    kt = kap.assign(cd=(kap.kappa_shift - kap.kappa_shift_closed).abs()).groupby(["n", "method"]).agg(
        kappa=("kappa", "median"), kappa_shift=("kappa_shift", "median"),
        kappa_shift_closed=("kappa_shift_closed", "median"), max_closed_dev=("cd", "max")).reset_index()
    ctx["kappa_table"] = kt
    kt.to_csv(os.path.join(HERE, "kappa_by_n.csv"), index=False)
    # verdict table (hybrid vs best)
    keys = ["dataset", "n", "model", "tau_index", "tau"]
    cols = ["median_log10_ratio", "ci_lo", "ci_hi", "verdict", "baseline", "rule_median_nmse", "base_median_nmse"]
    vt = []
    for variant in ("primary", "heavy excluded"):
        m = None
        for lab, p in (("R", pr), ("P", pp), ("S", ps)):
            h = hybrid_best(p, variant)[keys + cols].rename(columns={c: f"{c}_{lab}" for c in cols})
            m = h if m is None else m.merge(h, on=keys, how="outer")
        vt.append(m.assign(variant=variant))
    vt = pd.concat(vt, ignore_index=True).sort_values(["variant", "n", "dataset", "model", "tau_index"])
    vt.to_csv(os.path.join(HERE, "compare_hybrid_vs_best.csv"), index=False)
    prim = vt[vt.variant == "primary"]
    # ---- block A
    a = prim[(prim.n <= 16) & (prim.tau_index >= 0)]
    s = {}
    for lab in "RPS":
        c = a[f"verdict_{lab}"].value_counts()
        s[lab] = (f"better {c.get('better', 0)}, not distinguished {c.get('not distinguished', 0)}, "
                  f"worse {c.get('worse', 0)} of {len(a)} cells; D at tau = 10 from "
                  f"{a[a.tau_index == 12][f'median_log10_ratio_{lab}'].min():.3f} to "
                  f"{a[a.tau_index == 12][f'median_log10_ratio_{lab}'].max():.3f}; smallest lower end of the "
                  f"interval {a[f'ci_lo_{lab}'].min():.4f}")
    ctx["blockA"] = {"(R) raw": s["R"], "(P) all shifted": s["P"], "(S) ours shifted": s["S"]}
    rowsA = []
    for (ds, n, model), g in prim[prim.n <= 16].groupby(["dataset", "n", "model"]):
        g0, g10 = g[g.tau_index < 0].iloc[0], g[g.tau_index == 12].iloc[0]
        rowsA.append([f"{ds} {model} {n}", f3(g0.median_log10_ratio_R), f3(g0.median_log10_ratio_P),
                      f3(g0.median_log10_ratio_S), f3(g10.median_log10_ratio_R), f3(g10.median_log10_ratio_P),
                      f3(g10.median_log10_ratio_S),
                      f"{str(g10.baseline_R).replace('best: ', '')} / {str(g10.baseline_P).replace('best: ', '')}"])
    ctx["blockA_rows"] = rowsA
    # ---- block B
    T = tr.merge(tp, on=["variant", "dataset", "n", "model"], suffixes=("_R", "_P")).merge(
        tsx.add_suffix("_S").rename(columns={f"{c}_S": c for c in ("variant", "dataset", "n", "model")}),
        on=["variant", "dataset", "n", "model"])
    T.to_csv(os.path.join(HERE, "compare_tau_star.csv"), index=False)
    rowsB = []
    for r in T[T.n >= 30].sort_values(["variant", "n", "dataset", "model"]).itertuples():
        best = vt[(vt.variant == r.variant) & (vt.dataset == r.dataset) & (vt.n == r.n) & (vt.model == r.model)
                  & (vt.tau_index == 8)]
        bb = (f"{str(best.baseline_R.iloc[0]).replace('best: ', '')} / {str(best.baseline_P.iloc[0]).replace('best: ', '')}"
              if len(best) else "")
        def ts(x, st):
            return g3(x) if np.isfinite(x) else st
        rowsB.append([r.variant, f"{r.dataset} {r.model} {r.n}", f"{g3(r.D0_R)} / {g3(r.D0_P)} / {g3(r.D0_S)}",
                      ts(r.tau_star_R, r.status_R), ts(r.tau_star_P, r.status_P), ts(r.tau_star_S, r.status_S),
                      f"{g3(r.tau_low_R)} / {g3(r.tau_low_P)}",
                      f"{f3(r.tau_star_R / r.tau_low_R)} / {f3(r.tau_star_P / r.tau_low_P)}",
                      f"{g2(r.first_worse_R)} / {g2(r.first_worse_P)} / {g2(r.first_worse_S)}",
                      f"{f3(r.D_largest_R)} / {f3(r.D_largest_P)} / {f3(r.D_largest_S)}", bb])
    ctx["blockB_rows"] = rowsB
    pr_ = T[(T.variant == "primary") & (T.n >= 30) & np.isfinite(T.tau_star_R)].sort_values(["n", "dataset", "model"])
    rr_, rp_ = pr_.tau_star_R / pr_.tau_low_R, pr_.tau_star_P / pr_.tau_low_P
    ctx["ratio_note"] = (
        "Primary crossings (" + ", ".join(f"{d} {m} {n}" for d, m, n in zip(pr_.dataset, pr_.model, pr_.n)) +
        "): raw " + ", ".join(f"{x:.3f}" for x in rr_) + f" (range {rr_.min():.2f} to {rr_.max():.2f}); "
        "shifted (P) " + ", ".join(f"{x:.3f}" for x in rp_) + f" (range {rp_.min():.2f} to {rp_.max():.2f}). "
        "The item's report gives the raw ratios as 1.09, 0.98, 0.91, 1.02, 0.93, 1.06 (in the order breast rf, "
        "breast xgb6, nhanesi rf, nhanesi xgb6, communities rf, communities xgb6), which divides by tau_low rounded to "
        "two digits; from the data they are the raw values above.")
    b = prim[(prim.n >= 30) & (prim.model != "xgb2") & (prim.tau_index >= 0)]
    cnt = []
    for k, g in b.groupby("tau_index"):
        def c(lab):
            v = g[f"verdict_{lab}"].value_counts()
            return f"{v.get('better', 0)}/{v.get('not distinguished', 0)}/{v.get('worse', 0)}"
        cnt.append([g2(TAU[k]), c("R"), c("P"), c("S")])
    ctx["blockB_counts"] = cnt
    x2 = prim[(prim.model == "xgb2") & (prim.tau_index >= 0)]
    ctx["xgb2"] = "; ".join(
        f"{ds} {n}: worse in R {int((g.verdict_R == 'worse').sum())}/{len(g)}, P {int((g.verdict_P == 'worse').sum())}/"
        f"{len(g)}, S {int((g.verdict_S == 'worse').sum())}/{len(g)}; D at 0.1 R {g.median_log10_ratio_R.iloc[-1]:.2f}, "
        f"P {g.median_log10_ratio_P.iloc[-1]:.2f}, S {g.median_log10_ratio_S.iloc[-1]:.2f}"
        for (ds, n), g in x2.groupby(["dataset", "n"]))
    # ---- changes
    ch = []
    for r in vt.itertuples():
        for lab in "PS":
            a_, b_ = r.verdict_R, getattr(r, f"verdict_{lab}")
            if a_ != b_:
                ch.append(f"* ({lab}, {r.variant}) {r.dataset} {r.model} n = {r.n}, tau = {g2(r.tau)}: {a_} -> {b_} "
                          f"(D {r.median_log10_ratio_R:.3f} -> {getattr(r, f'median_log10_ratio_{lab}'):.3f}; best "
                          f"{str(r.baseline_R).replace('best: ', '')} -> "
                          f"{str(getattr(r, f'baseline_{lab}')).replace('best: ', '')})")
    ctx["changes"] = ch
    cho = []
    for lab, p in (("P", pp), ("S", ps)):
        k2 = ["variant", "dataset", "n", "model", "rule", "tau_index"]
        x = pr[pr.is_best & (pr.rule != "hybrid")][k2 + ["verdict"]].merge(
            p[p.is_best & (p.rule != "hybrid")][k2 + ["verdict"]], on=k2, suffixes=("_R", "_X"))
        x = x[(x.variant == "primary") & (x.verdict_R != x.verdict_X)]
        tally = x.groupby(["rule", "verdict_R", "verdict_X"]).size()
        for (rule, v0, v1), c in tally.items():
            cho.append(f"* ({lab}) {rule}: {v0} -> {v1} in {c} (setting, level) cells")
    ctx["changes_other"] = cho
    # ---- FFD-RD own budget
    fr = []
    for lab, p in (("R", pr), ("P", pp), ("S", ps)):
        f = p[(p.variant == "primary") & (p.rule == "hybrid") & (p.baseline == "ffd_rd (own budget)")]
        fr.append(f.assign(lab=lab))
    F = pd.concat(fr)
    F["verdict"] = [A.verdict(lo, hi) for lo, hi in zip(F.ci_lo, F.ci_hi)]
    F.to_csv(os.path.join(HERE, "compare_ffd_rd.csv"), index=False)
    ffd = []
    for (ds, n, model), g in F[F.n >= 30].groupby(["dataset", "n", "model"]):
        cells = []
        for lab in "RPS":
            h = g[(g.lab == lab) & (g.tau_index >= 0) & (g.verdict == "worse")]
            cells.append(g2(h.tau.min()) if len(h) else "never")
        ffd.append([f"{ds} {model} {n}"] + cells)
    ctx["ffd_rows"] = ffd
    kk = ["dataset", "n", "model", "tau_index"]
    Fx = {lab: F[F.lab == lab].set_index(kk).median_log10_ratio for lab in "RPS"}
    fch = []
    for n_, _ in F.groupby("n"):
        row = [n_]
        for lab in "PS":
            d_ = (Fx[lab] - Fx["R"]).xs(n_, level="n")
            row.append(f"{d_.min():.3f} / {d_.median():.3f} / {d_.max():.3f}")
        t10 = {lab: Fx[lab].xs(n_, level="n") for lab in "RPS"}
        t10 = {lab: v[v.index.get_level_values("tau_index") == 12] for lab, v in t10.items()}
        row.append(" / ".join(f"{t10[lab].min():.2f} to {t10[lab].max():.2f}" if len(t10[lab]) else ""
                              for lab in "RPS"))
        fch.append(row)
    ctx["ffd_change"] = fch
    # ---- noise factors
    def nfv(t, block, n, method):
        x = t[(t.block == block) & (t.n == n) & (t.method == method)]
        return float(x["median"].iloc[0]) if len(x) else np.nan
    nf_rows, base_rows = [], []
    bases = sorted(set(nr[nr.kind == "baseline"].method))
    for (block, n), _ in nr.groupby(["block", "n"]):
        kh = kt[(kt.n == n) & (kt.method == "hybrid")]
        k2 = kt[(kt.n == n) & (kt.method == "hermite(2,2)")]
        hr, hs = float(kh.kappa.iloc[0]), float(kh.kappa_shift.iloc[0])
        h2r, h2s = float(k2.kappa.iloc[0]), float(k2.kappa_shift.iloc[0])
        bl = npf[(npf.block == block) & (npf.n == n) & (npf.kind == "baseline")].sort_values("median")
        blr = nr[(nr.block == block) & (nr.n == n) & (nr.kind == "baseline")].sort_values("median")
        hmr, hms = nfv(nr, block, n, "hybrid"), nfv(npf, block, n, "hybrid")
        h2mr, h2ms = nfv(nr, block, n, "hermite(2,2)"), nfv(npf, block, n, "hermite(2,2)")
        br0, bp0 = blr['median'].iloc[0], bl['median'].iloc[0]
        allp = npf[(npf.block == block) & (npf.n == n) & (npf.method != "hybrid")]["median"]
        allr = nr[(nr.block == block) & (nr.n == n) & (nr.method != "hybrid")]["median"]
        nf_rows.append([n, f"{g3(hr)} / {g3(hs)}", f"{g3(hmr)} / {g3(hms)}", f"{g3(h2r / hr)} / {g3(h2s / hs)}",
                        f"{g3(h2mr / hmr)} / {g3(h2ms / hms)}",
                        f"{blr.method.iloc[0]} {g2(br0)} / {bl.method.iloc[0]} {g2(bp0)}",
                        f"{g3(hmr / br0)} / {g3(hms / bp0)}", f"{g3(hr / br0)} / {g3(hs / bp0)}",
                        f"{bool(hmr < allr.min())} / {bool(hms < allp.min())}"])
        row = [n]
        for bname in bases:
            br, bs = nfv(nr, block, n, bname), nfv(npf, block, n, bname)
            row.append("" if not np.isfinite(br) else f"{g3(hs / br)} / {g3(hs / bs)} ({bs / br:.4f})")
        base_rows.append(row)
    ctx["nf_rows"], ctx["nf_base_cols"], ctx["nf_base_rows"] = nf_rows, bases, base_rows
    lim = []
    for (block, n), _ in nr.groupby(["block", "n"]):
        if n > 16:
            continue
        hmr, hms = nfv(nr, block, n, "hybrid"), nfv(npf, block, n, "hybrid")
        br0 = nr[(nr.block == block) & (nr.n == n) & (nr.kind == "baseline")]["median"].min()
        bp0 = npf[(npf.block == block) & (npf.n == n) & (npf.kind == "baseline")]["median"].min()
        g = prim[(prim.n == n) & (prim.tau_index == 12)]
        lim.append([n, f"{np.log10(br0 / hmr):.3f} / {np.log10(bp0 / hms):.3f}",
                    f"{g.median_log10_ratio_R.min():.3f} to {g.median_log10_ratio_R.max():.3f}",
                    f"{g.median_log10_ratio_P.min():.3f} to {g.median_log10_ratio_P.max():.3f}"])
    ctx["limit_rows"] = lim
    mv = []
    for bname in bases:
        rr = []
        for (block, n), _ in nr.groupby(["block", "n"]):
            br, bs = nfv(nr, block, n, bname), nfv(npf, block, n, bname)
            if np.isfinite(br) and br > 0:
                rr.append((n, bs / br))
        if rr and max(abs(x - 1) for _, x in rr) > 1e-6:
            up = [n for n, x in rr if x > 1]
            mv.append(f"{bname}: shifted/raw measured factor {min(x for _, x in rr):.6f} to "
                      f"{max(x for _, x in rr):.6f} (n = " + ", ".join(f"{n}: {x:.6f}" for n, x in rr) + "); "
                      + (f"it rises at n = {', '.join(str(n) for n in up)}" if up else "it never rises"))
    ctx["nf_moves"] = mv or ["none"]
    NF = nr.merge(npf, on=["block", "n", "method"], suffixes=("_raw", "_P")).merge(
        ns[["block", "n", "method", "median"]].rename(columns={"median": "median_S"}), on=["block", "n", "method"])
    NF.to_csv(os.path.join(HERE, "compare_noise_factors.csv"), index=False)
    write_summary(os.path.join(HERE, "summary_shift.md"), ctx)


if __name__ == "__main__":
    sys.exit(main())
