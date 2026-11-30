#!/usr/bin/env python
"""Item I re-scored with the efficiency shift.

    PYTHONPATH=experiments/vendor:experiments .venv/bin/python experiments/rev/I_gp/results_shift/analyze_shift.py

Run after collect.py (reads results/merged_e3_rows.csv).  Works on any number of ShaplEIG explanations per
setting: the explanations are taken from the ShaplEIG rows present, never from a fixed list.

The shift: phi_sh = phi_raw - gap/n, gap = sum(phi_raw) - (v(N) - v(empty)) (common.run_call writes this gap
per row, i.e. per seed, as ``efficiency_gap``).  It is an orthogonal projection, so for every stored row
sq_err_sh = sq_err - gap^2/n (clipped at 0).  Shifted nmse comes from that identity for every row, and is then
replaced by item R's directly shifted values where R recomputed the estimate (rules on every E3 game, the 13
stored baselines at the hybrid's budget), exactly as item R's analysis does (``R_shift/analyze.py``,
``prep`` and ``inject_direct``, imported).  ShaplEIG has no stored per-feature estimate: identity only.

Three conventions:
  (R) raw against raw: must reproduce results/table_gp.csv and results/supplement_settings.csv exactly;
  (P) primary, "all shifted": every method shifted; the best other baseline re-selected among the shifted
      stored baselines by the benchmark's own rule (item R's shifted ``paired_e3.csv``, which is
      ``e2_summarize.paired_table`` on the shifted stored E3 rows with the benchmark's bootstrap seed);
  (S) secondary, "ours shifted, others as published": our rules shifted, ShaplEIG, FFD-RD and the stored
      baselines raw; best other baseline as stored.
Statistics: item I's own functions (``analyze.setting_rows``, ``analyze.headline``, ``analyze_supplement.main``
redirected into this folder), same seeds, same resample counts.  The 26 outside-class settings combine these
with item R's per-setting verdicts (``R_shift/results/settings.csv``).

Outputs (this folder only): table_gp_{raw,P,S}.csv, supplement_{raw,P,S}/ (the supplement's own files),
gate.csv, identity_check.csv, shapleig_efficiency.csv, shapleig_best_paired.csv, headline_9.csv,
count_26.csv, robust_bootstrap.csv, baseline_shift_factors.csv, summary_shift.md.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import sys

OUT = os.path.dirname(os.path.abspath(__file__))
ITEM = os.path.dirname(OUT)
REV = os.path.dirname(ITEM)
sys.path.insert(0, ITEM)
import gp_common as G  # noqa: E402
import analyze as A  # noqa: E402  (item I's analysis; must be imported as "analyze" for analyze_supplement)
import analyze_supplement as AS  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

_spec = importlib.util.spec_from_file_location("r_analyze", os.path.join(REV, "R_shift", "analyze.py"))
RA = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(RA)                       # item R's analysis (functions only; main() not run)
R = RA.R                                           # item R's r_lib
S = A.S                                            # e2_summarize

OURS = ["hermite(1,1)", "hermite(2,1)", "hermite(2,2)", "hermite(3,2)", "simpson_oa", "hybrid"]
R_RESULTS = os.path.join(REV, "R_shift", "results")
CONV = ("raw", "P", "S")
ORDER = {"hybrid worse": 0, "worse": 0, "not distinguished": 1, "n.d.": 1, "hybrid better": 2, "better": 2}
WORD = {0: "worse", 1: "not distinguished", 2: "better"}
LABEL = {"mlp": "network", "knn": "kNN", "svm": "SVM", "poly2": "poly2", "poly3": "poly3"}
DSL = {"bike_sharing": "bike", "adult_census": "adult", "real_estate": "real estate", "breast_cancer": "breast"}


def rel(p: str) -> str:
    return os.path.relpath(p, G.ROOT)


def write(name: str, df: pd.DataFrame) -> None:
    df.to_csv(os.path.join(OUT, name), index=False)


# =========================================================================== data
def load_frames():
    """(df_raw, df_P, df_S, identity diffs).  nmse_sh per stored row: identity, then R's direct values."""
    df = A.load_merged(os.path.join(G.RESULTS, "merged_e3_rows.csv"))
    df = RA.prep(df)                               # nmse_raw, nmse_sh (identity, clipped at 0), sh_source
    ur, ub = RA.load_units()
    ur = ur[ur.block == "e3"]
    ub = ub[ub.block == "e3"]
    diffs = RA.inject_direct(df, ur, ub)           # replaces identity values by direct ones where R has them
    frames = {}
    for conv in CONV:
        d = df.copy()
        if conv == "raw":
            d["nmse"] = d.nmse_raw
        elif conv == "P":
            d["nmse"] = d.nmse_sh
        else:
            d["nmse"] = np.where(d.method.isin(OURS), d.nmse_sh, d.nmse_raw)
        d["valid"] = d.status.str.startswith("ok") & np.isfinite(pd.to_numeric(d.nmse, errors="coerce"))
        frames[conv] = d
    return df, frames, diffs, ur, ub


def best_tables():
    """Best other baseline per setting: stored (raw, S) and re-selected among shifted baselines (P)."""
    stored = pd.read_csv(os.path.join(G.E3_RESULTS, "paired.csv"))
    rp = pd.read_csv(os.path.join(R_RESULTS, "paired_e3.csv"))
    shifted = rp[rp.variant == "shifted"].drop(columns="variant")
    shifted["is_best"] = shifted.is_best.astype(bool)
    r_raw = rp[rp.variant == "raw"]
    a = stored[(stored.rule == "hybrid") & stored.is_best].set_index(["dataset", "model"]).baseline
    b = r_raw[(r_raw.rule == "hybrid") & r_raw.is_best.astype(bool)].set_index(["dataset", "model"]).baseline
    check = int((a.reindex(b.index) == b).sum()), len(b)
    return dict(raw=stored, P=shifted, S=stored), check


# =========================================================================== analyses
def run_tables(frames, bests):
    """item I's setting_rows (+ headline) per convention, same seed and order as analyze.main."""
    out = {}
    for conv in CONV:
        rng = np.random.default_rng(A.SEED)
        t = A.setting_rows(frames[conv], bests[conv], G.E3_DATASETS, G.E3_MODELS, rng)
        out[conv] = (t, A.headline(t))
        write(f"table_gp_{conv}.csv", t)
    return out


def run_supplements(frames, instances):
    """analyze_supplement.main on each frame, its outputs redirected into supplement_<conv>/."""
    res = {}
    orig_results, orig_load, orig_inst = G.RESULTS, AS.load_merged, AS.INSTANCES
    try:
        for conv in CONV:
            d = os.path.join(OUT, f"supplement_{conv}")
            os.makedirs(d, exist_ok=True)
            G.RESULTS = d
            AS.load_merged = (lambda frame: (lambda path: frame.copy()))(frames[conv])
            AS.INSTANCES = instances
            with contextlib.redirect_stdout(io.StringIO()):
                AS.main()
            res[conv] = pd.read_csv(os.path.join(d, "supplement_settings.csv"))
    finally:
        G.RESULTS, AS.load_merged, AS.INSTANCES = orig_results, orig_load, orig_inst
    return res


def shapleig_best_paired(frames, instances):
    """Is ShaplEIG the lowest median of all baselines on exactly the explanations where it has an estimate?"""
    rows = []
    for conv in CONV:
        pi = S.per_instance(frames[conv])
        pi = pi[(pi.budget_tag == "hybrid") & (pi.kind == "baseline") & pi.instance.isin(instances)]
        for (ds, model), g in pi.groupby(["dataset", "model"]):
            sei = g[g.method == G.METHOD]
            if sei.empty:
                continue
            same = g[g.instance.isin(sei.instance)]
            meds = same.groupby("method").nmse.median().sort_values()
            others = meds.drop(G.METHOD)
            rows.append(dict(convention=conv, dataset=ds, model=model, n_explanations=len(sei),
                             shapleig_median=meds[G.METHOD], best_other=others.index[0],
                             best_other_median=others.iloc[0],
                             shapleig_rank=int(meds.index.get_loc(G.METHOD)) + 1,
                             shapleig_is_best=bool(meds.index[0] == G.METHOD)))
    return pd.DataFrame(rows)


def efficiency_of_shapleig(df, ur):
    """Whether ShaplEIG's values add up: |gap| / |v(N) - v(empty)| per ok call; share of its squared error that
    the shift removes; the same for the hybrid on the same games."""
    vv = ur[ur.method == "hybrid"][["dataset", "model", "instance", "v_empty", "v_grand"]].drop_duplicates(
        ["dataset", "model", "instance"])
    rows = []
    for meth in (G.METHOD, "hybrid"):
        d = df[(df.method == meth) & df.valid & df.budget_tag.astype(str).str.split("|").map(lambda t: "hybrid" in t)]
        if meth == "hybrid":                       # the same games: only those where ShaplEIG has a valid call
            d = d.merge(df[(df.method == G.METHOD) & df.valid][["dataset", "model", "instance"]].drop_duplicates(),
                        on=["dataset", "model", "instance"])
        d = d.merge(vv, on=["dataset", "model", "instance"], how="left")
        dv = (d.v_grand - d.v_empty).abs()
        d = d.assign(gap_rel=d.efficiency_gap.abs() / dv.where(dv > 0),
                     gap_share=(d.efficiency_gap ** 2 / d.n) / d.sq_err.where(d.sq_err > 0))
        for (ds, model), g in d.groupby(["dataset", "model"]):
            rows.append(dict(method=meth, dataset=ds, model=model, headline=model in G.HEADLINE_MODELS, calls=len(g),
                             gap_abs_median=g.efficiency_gap.abs().median(), gap_abs_max=g.efficiency_gap.abs().max(),
                             gap_rel_median=g.gap_rel.median(), gap_rel_max=g.gap_rel.max(),
                             gap_share_median=g.gap_share.median(), gap_share_max=g.gap_share.max(),
                             med_nmse_raw=g.nmse_raw.median(), med_nmse_sh=g.nmse_sh.median(),
                             factor=np.maximum(g.nmse_raw.median(), R.FLOOR) / np.maximum(g.nmse_sh.median(), R.FLOOR)))
    return pd.DataFrame(rows)


ROBUST_B, ROBUST_SEED = 20_000, 1


def robust_bootstrap(frames):
    """Sensitivity of d_H's interval to the resampling: an independent percentile bootstrap of the median
    (ROBUST_B resamples, seed ROBUST_SEED) on the same pairs as item I's d_H, and the share of resampled
    medians at or below 0.  The verdicts stay those of item I's own bootstrap; this only says how stable
    the interval ends are."""
    rows = []
    for conv in CONV:
        rng = np.random.default_rng(ROBUST_SEED)
        pi = S.per_instance(frames[conv])
        pi = pi[pi.budget_tag == "hybrid"]
        for (ds, model), g in pi.groupby(["dataset", "model"]):
            hy = g[g.method == "hybrid"].set_index("instance").nmse
            se = g[g.method == G.METHOD].set_index("instance").nmse
            j = pd.concat([hy.rename("h"), se.rename("s")], axis=1, join="inner").dropna()
            if not len(j):
                continue
            d = np.log10(np.maximum(j.s, R.FLOOR) / np.maximum(j.h, R.FLOOR)).to_numpy()
            bs = np.median(d[rng.integers(0, len(d), (ROBUST_B, len(d)))], axis=1)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            rows.append(dict(convention=conv, dataset=ds, model=model, n_pairs=len(d), dH=float(np.median(d)),
                             lo_robust=lo, hi_robust=hi, share_boot_median_le0=float((bs <= 0).mean())))
    return pd.DataFrame(rows)


def baseline_factors(frames, instances):
    """Per method: median raw nmse / median shifted nmse at the hybrid budget, on ShaplEIG's explanations
    (seed-averaged per game first).  1 means the shift leaves the method's error unchanged."""
    out = []
    pr = S.per_instance(frames["raw"])
    ps = S.per_instance(frames["P"])
    for name, p in (("raw", pr), ("P", ps)):
        p = p[(p.budget_tag == "hybrid") & p.instance.isin(instances)]
        out.append(p.groupby(["dataset", "model", "method", "kind"]).nmse.median().rename(name))
    f = pd.concat(out, axis=1).reset_index()
    f["factor"] = np.maximum(f["raw"], R.FLOOR) / np.maximum(f["P"], R.FLOOR)
    return f.rename(columns={"raw": "median_nmse_raw", "P": "median_nmse_shifted"})


def identity_check(df, diffs, ur, ub):
    """Identity (stored sq_err, gap) against directly shifted estimates of item R, on this merged frame."""
    rows = [dict(check=f"merged E3 rows: identity vs R direct, {k}", largest_abs_nmse_difference=v)
            for k, v in diffs.items()]
    rows.append(dict(check="R e3 rules: |direct - (raw - gap^2/(n|phi|^2))| (r_lib.error_record)",
                     largest_abs_nmse_difference=float(ur.identity_abs.max())))
    okb = ub[ub.status == "ok"]
    rows.append(dict(check="R e3 baselines at the hybrid budget: same identity",
                     largest_abs_nmse_difference=float(okb.identity_abs.max())))
    g = pd.read_csv(os.path.join(R_RESULTS, "games.csv"))
    g = g[(g.block == "e3") & (g.method == "hybrid")].set_index(["dataset", "model", "instance"]).nmse_sh
    h = df[(df.method == "hybrid") & (df.budget_tag == "hybrid")].set_index(["dataset", "model", "instance"])
    j = pd.concat([h.nmse_sh.rename("mine"), g.rename("r")], axis=1, join="inner")
    rows.append(dict(check=f"hybrid shifted nmse here vs R games.csv ({len(j)} games, 10 significant digits stored)",
                     largest_abs_nmse_difference=float((j.mine - j.r).abs().max()),
                     largest_rel_difference=float(((j.mine - j.r).abs() / j.r.abs().clip(lower=1e-300)).max())))
    sei = df[df.method == G.METHOD]
    rows.append(dict(check="ShaplEIG: no direct shifted estimate exists; identity only (rows clipped at 0)",
                     largest_abs_nmse_difference=np.nan,
                     clipped_rows=int(((sei.sq_err - sei.efficiency_gap ** 2 / sei.n) < 0).sum())))
    return pd.DataFrame(rows)


def gate(tables, sups):
    """(R) raw against raw versus the stored files: largest absolute difference per numeric column."""
    rows = []
    for name, mine, path in (("table_gp", tables["raw"][0], os.path.join(G.RESULTS, "table_gp.csv")),
                             ("supplement_settings", sups["raw"], os.path.join(G.RESULTS, "supplement_settings.csv"))):
        st = pd.read_csv(path)
        key = ["dataset", "model"]
        a, b = st.set_index(key), mine.set_index(key).reindex(st.set_index(key).index)
        for c in st.columns:
            if c in key:
                continue
            x, y = a[c], b[c] if c in b else pd.Series(np.nan, index=a.index)
            if (pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y)
                    and not pd.api.types.is_bool_dtype(x) and not pd.api.types.is_bool_dtype(y)):
                x, y = x.astype(float), y.astype(float)
                both_nan = x.isna() & y.isna()
                dif = (x - y).abs()[~both_nan]
                rows.append(dict(file=name, column=c, max_abs_diff=float(dif.max()) if len(dif) else 0.0,
                                 nan_mismatch=int((x.isna() != y.isna()).sum()), equal_text=np.nan))
            else:
                tx = x.astype(object).where(x.notna(), "").astype(str)       # missing and "" count as equal
                ty = y.astype(object).where(y.notna(), "").astype(str)
                rows.append(dict(file=name, column=c, max_abs_diff=np.nan, nan_mismatch=np.nan,
                                 equal_text=int((tx == ty).all())))
    return pd.DataFrame(rows)


# =========================================================================== combination with item R
def worst(*vs):
    k = [ORDER[v] for v in vs if isinstance(v, str) and v in ORDER]
    return WORD[min(k)] if k else "undefined"


def headline_9(tables, sups, rset):
    rows = []
    for conv in CONV:
        t = tables[conv][0]
        s = sups[conv].set_index(["dataset", "model"])
        for _, r in t[t.headline & (t.n_instances_shapleig > 0) & ~t.incomplete].iterrows():
            key = f"e3__{r.dataset}__{r.model}"
            rs = rset.loc[key]
            vs_other = {"raw": rs.verdict_raw, "P": rs.verdict_sh, "S": rs.verdict_shhyb_vs_rawbest}[conv]
            lr_other = {"raw": rs.lr_raw, "P": rs.lr_sh, "S": rs.lr_shhyb_vs_rawbest}[conv]
            sr = s.loc[(r.dataset, r.model)]
            rows.append(dict(
                convention=conv, dataset=r.dataset, n=r.n, model=r.model,
                n_explanations=int(r.dH_n_pairs), med_nmse_hybrid_same=sr.med10_hybrid,
                med_nmse_shapleig=sr.med10_shapleig, dH=r.dH_median_log10_ratio, dH_lo=r.dH_ci_lo,
                dH_hi=r.dH_ci_hi, ratio_shapleig_over_hybrid=10 ** r.dH_median_log10_ratio, dH_verdict=r.dH_verdict,
                hybrid_won=int(round(r.dH_frac_won * r.dH_n_pairs)), dH_holm=r.dH_sign_p_holm,
                best_other=r.best_baseline, med_nmse_best_same=sr.med10_best30, dB=r.dB_median_log10_ratio,
                dB_lo=r.dB_ci_lo, dB_hi=r.dB_ci_hi, ratio_best_over_shapleig=10 ** (-r.dB_median_log10_ratio),
                dB_verdict=r.dB_verdict, dB_holm=r.dB_sign_p_holm,
                dH_floor_1e12=r["dH_floor_1e-12"], dH_failed_as_losses=r.dH_failed_as_losses,
                hyb_vs_best_same_expl=sr.hyb_vs_best10_median, hyb_vs_best_same_lo=sr.hyb_vs_best10_lo,
                hyb_vs_best_same_hi=sr.hyb_vs_best10_hi, hyb_vs_best_same_verdict=sr.hyb_vs_best10_verdict,
                best_same_expl=sr.best10, shapleig_rank_unpaired=sr.shapleig_rank_among_baselines,
                hyb_vs_best_other_30=lr_other, hyb_vs_best_other_30_verdict=vs_other,
                combined_verdict=worst(r.dH_verdict, vs_other)))
    return pd.DataFrame(rows)


def count_26(h9, rset):
    """The 26 outside-class settings: the 9 with ShaplEIG (combined verdict) + the other 17 (item R)."""
    rows = []
    out = rset[(rset.in_class == 0) & (rset.block != "F")]
    for conv in CONV:
        col = {"raw": "verdict_raw", "P": "verdict_sh", "S": "verdict_shhyb_vs_rawbest"}[conv]
        h = h9[h9.convention == conv].set_index(["dataset", "model"])
        for key, r in out.iterrows():
            if r.block == "e3" and (r.dataset, r.model) in h.index:
                v, src = h.loc[(r.dataset, r.model)].combined_verdict, "ShaplEIG included (worst of the two)"
            else:
                v, src = worst(r[col]), "item R (no ShaplEIG)"
            rows.append(dict(convention=conv, key=key, verdict=v, source=src))
    return pd.DataFrame(rows)


# =========================================================================== summary
def f2(x, nd=2):
    return "" if not np.isfinite(x) else f"{x:.{nd}f}"


def e1(x):
    return "" if not np.isfinite(x) else f"{x:.1e}"


def g2(x):
    return "" if not np.isfinite(x) else (f"{x:.3g}" if x < 100 else f"{x:.0f}")


def ci(m, lo, hi):
    return f"{f2(m)} [{f2(lo)}, {f2(hi)}]"


def vshort(v):
    return {"hybrid better": "better", "hybrid worse": "worse", "ShaplEIG better": "ShaplEIG better",
            "best baseline better": "best better", "not distinguished": "n.d."}.get(v, v)


def summary(df, tables, sups, h9, c26, eff, sbest, gt, idc, best_check, instances, rob, bfac):
    L = []
    say = L.append
    n_expl = sorted(int(x) for x in h9[h9.convention == "raw"].n_explanations.unique())
    say("# Item I with the efficiency shift (generated by analyze_shift.py; do not edit)")
    say("")
    say(f"Source rows: `{rel(os.path.join(G.RESULTS, 'merged_e3_rows.csv'))}`. ShaplEIG explanations present: "
        f"{len(instances)} ({min(instances)}-{max(instances)}); explanations per headline setting: {n_expl}.")
    say("Conventions: **raw** = raw against raw (gate); **P** = all methods shifted, best other baseline re-selected "
        "among shifted baselines; **S** = our rules shifted, ShaplEIG and the stored baselines as published. "
        "d = median log10(nmse comparator / nmse rule under test) with 95 % percentile-bootstrap interval; floor 1e-16. "
        "Item I's own functions, seeds and resample counts.")
    say("")
    say("## Gate (raw against raw)")
    num = gt[gt.max_abs_diff.notna()]
    txt = gt[gt.equal_text.notna()]
    say(f"- Largest absolute difference against the stored `table_gp.csv` and `supplement_settings.csv`: "
        f"{num.max_abs_diff.max():.1e} over {len(num)} numeric columns; NaN mismatches {int(num.nan_mismatch.sum())}; "
        f"text columns equal {int(txt.equal_text.sum())} of {len(txt)}.")
    say(f"- Stored best baseline (paired.csv) equals item R's raw re-selection in {best_check[0]} of {best_check[1]} E3 settings.")
    say("")
    say("## Identity check")
    for _, r in idc.iterrows():
        if "clipped_rows" in r and np.isfinite(r.clipped_rows):
            say(f"- {r.check}: rows clipped at 0: {int(r.clipped_rows)}")
        else:
            say(f"- {r.check}: {e1(r.largest_abs_nmse_difference)}")
    say("")
    say("## Do ShaplEIG's values add up? (raw ok calls, hybrid budget)")
    say("")
    say("| setting | calls | max |gap|/|v(N)-v(0)| ShaplEIG | median | share of sq. error removed (median, max) | "
        "median nmse raw → shifted (factor) | hybrid: max gap_rel, median share, factor |")
    say("|---|---|---|---|---|---|---|")
    e = eff.set_index(["method", "dataset", "model"])
    for (ds, model), _ in eff[eff.method == G.METHOD].groupby(["dataset", "model"], sort=False):
        a = e.loc[(G.METHOD, ds, model)]
        b = e.loc[("hybrid", ds, model)] if ("hybrid", ds, model) in e.index else None
        say(f"| {DSL[ds]} {LABEL[model]} | {a.calls} | {e1(a.gap_rel_max)} | {e1(a.gap_rel_median)} | "
            f"{f2(a.gap_share_median, 3)}, {f2(a.gap_share_max, 3)} | {e1(a.med_nmse_raw)} → {e1(a.med_nmse_sh)} "
            f"({f2(a.factor)}) | " + (f"{e1(b.gap_rel_max)}, {f2(b.gap_share_median, 3)}, {f2(b.factor)} |" if b is not None else "|"))
    hs = eff[(eff.method == G.METHOD) & eff.headline]
    say("")
    say(f"- Headline settings: largest relative gap of ShaplEIG {e1(hs.gap_rel_max.max())}; "
        f"median factor of its median nmse {f2(hs.factor.median())} (range {f2(hs.factor.min())}-{f2(hs.factor.max())}); "
        f"hybrid on the same games: factor {f2(eff[(eff.method == 'hybrid') & eff.headline].factor.median())} "
        f"(range {f2(eff[(eff.method == 'hybrid') & eff.headline].factor.min())}-"
        f"{f2(eff[(eff.method == 'hybrid') & eff.headline].factor.max())}).")
    ok = df[(df.method == G.METHOD) & df.valid]
    say(f"- |efficiency gap| of ShaplEIG over all ok calls: median {ok.efficiency_gap.abs().median():.2e}, "
        f"max {ok.efficiency_gap.abs().max():.2e} (as in item I's report).")
    say("")
    say("## Outcome 1: hybrid against ShaplEIG (d_H; positive: hybrid more accurate)")
    say("")
    say("| setting | k | median nmse hybrid raw / P / S | median nmse ShaplEIG raw / P (S = raw) | d_H raw | d_H P | d_H S | "
        "ratio raw / P / S | verdict raw / P / S | won raw / P / S | Holm raw / P / S |")
    say("|---|---|---|---|---|---|---|---|---|---|---|")
    H = {c: h9[h9.convention == c].set_index(["dataset", "model"]) for c in CONV}
    for idx in H["raw"].index:
        r, p, s = H["raw"].loc[idx], H["P"].loc[idx], H["S"].loc[idx]
        say(f"| {DSL[idx[0]]} {LABEL[idx[1]]} | {r.n_explanations} | {e1(r.med_nmse_hybrid_same)} / {e1(p.med_nmse_hybrid_same)} / "
            f"{e1(s.med_nmse_hybrid_same)} | {e1(r.med_nmse_shapleig)} / {e1(p.med_nmse_shapleig)} | "
            f"{ci(r.dH, r.dH_lo, r.dH_hi)} | {ci(p.dH, p.dH_lo, p.dH_hi)} | {ci(s.dH, s.dH_lo, s.dH_hi)} | "
            f"{g2(r.ratio_shapleig_over_hybrid)} / {g2(p.ratio_shapleig_over_hybrid)} / {g2(s.ratio_shapleig_over_hybrid)} | "
            f"{vshort(r.dH_verdict)} / {vshort(p.dH_verdict)} / {vshort(s.dH_verdict)} | "
            f"{r.hybrid_won}/{r.n_explanations} / {p.hybrid_won} / {s.hybrid_won} | "
            f"{f2(r.dH_holm, 3)} / {f2(p.dH_holm, 3)} / {f2(s.dH_holm, 3)} |")
    for conv in CONV:
        t = tables[conv][0]
        poly = t[~t.headline & (t.n_instances_shapleig > 0)]
        say(f"- Poly settings ({conv}): ShaplEIG median nmse {e1(poly.med_nmse_shapleig.min())} to "
            f"{e1(poly.med_nmse_shapleig.max())}; d_H {f2(poly.dH_median_log10_ratio.min(), 1)} to "
            f"{f2(poly.dH_median_log10_ratio.max(), 1)}; verdicts {poly.dH_verdict.value_counts().to_dict()}; "
            f"Holm {f2(poly.dH_sign_p_holm.min(), 3)}-{f2(poly.dH_sign_p_holm.max(), 3)}; "
            f"bounds {poly.dH_bound.astype(str).value_counts().to_dict()}.")
    say("")
    say(f"Stability of the d_H interval ends (independent bootstrap, {ROBUST_B:,} resamples, seed {ROBUST_SEED}; "
        "verdicts above use item I's own bootstrap). Third decimals of interval ends are resampling noise.")
    say("")
    say("| setting | robust interval raw | robust interval P | robust interval S | share of resampled medians ≤ 0 raw / P / S |")
    say("|---|---|---|---|---|")
    rb = rob.set_index(["convention", "dataset", "model"])
    for idx in H["raw"].index:
        q = {c: rb.loc[(c,) + idx] for c in CONV}
        say(f"| {DSL[idx[0]]} {LABEL[idx[1]]} | " + " | ".join(f"[{f2(q[c].lo_robust)}, {f2(q[c].hi_robust)}]" for c in CONV)
            + " | " + " / ".join(f2(q[c].share_boot_median_le0, 3) for c in CONV) + " |")
    say("")
    for conv in CONV:
        h = H[conv]
        vc = h.dH_verdict.value_counts().to_dict()
        say(f"- **Headline count {conv}:** hybrid better {vc.get('hybrid better', 0)}, not distinguished "
            f"{vc.get('not distinguished', 0)}, worse {vc.get('hybrid worse', 0)} of {len(h)}; point median below 0 in "
            f"{int((h.dH < 0).sum())}: {', '.join(f'{DSL[a]} {LABEL[b]}' for a, b in h[h.dH < 0].index)}.")
    say("")
    say("## Outcome 2: ShaplEIG against the best other baseline (d_B; positive: that baseline more accurate)")
    say("")
    say("| setting | best raw / P | its median nmse (same expl.) raw / P | d_B raw (= S) | d_B P | ratio best/ShaplEIG raw / P | "
        "verdict raw / P | Holm raw / P |")
    say("|---|---|---|---|---|---|---|---|")
    for idx in H["raw"].index:
        r, p = H["raw"].loc[idx], H["P"].loc[idx]
        say(f"| {DSL[idx[0]]} {LABEL[idx[1]]} | {r.best_other} / {p.best_other} | {e1(r.med_nmse_best_same)} / "
            f"{e1(p.med_nmse_best_same)} | {ci(r.dB, r.dB_lo, r.dB_hi)} | {ci(p.dB, p.dB_lo, p.dB_hi)} | "
            f"{g2(r.ratio_best_over_shapleig)} / {g2(p.ratio_best_over_shapleig)} | {vshort(r.dB_verdict)} / "
            f"{vshort(p.dB_verdict)} | {f2(r.dB_holm, 3)} / {f2(p.dB_holm, 3)} |")
    same_s = bool(np.allclose(H["S"].dB.values, H["raw"].dB.values, equal_nan=True))
    say(f"- Under S both sides are \"others as published\", so d_B(S) = d_B(raw): {same_s}.")
    for conv in ("raw", "P"):
        vc = H[conv].dB_verdict.value_counts().to_dict()
        say(f"- **Headline d_B {conv}:** ShaplEIG better {vc.get('ShaplEIG better', 0)}, not distinguished "
            f"{vc.get('not distinguished', 0)}, best other better {vc.get('best baseline better', 0)}.")
    say("")
    say("## Is ShaplEIG the most accurate baseline? (medians on exactly ShaplEIG's explanations, all 14 baselines)")
    say("")
    for conv in CONV:
        sb = sbest[(sbest.convention == conv) & sbest.model.isin(G.HEADLINE_MODELS)]
        say(f"- {conv}: best in {int(sb.shapleig_is_best.sum())} of {len(sb)} headline settings"
            + ("; not best in: " + ", ".join(f"{DSL[a]} {LABEL[b]} (best {c}, {e1(m1)} vs ShaplEIG {e1(m2)})"
                                            for a, b, c, m1, m2 in sb[~sb.shapleig_is_best][
                                                ["dataset", "model", "best_other", "best_other_median", "shapleig_median"]
                                            ].itertuples(index=False)) if (~sb.shapleig_is_best).any() else "")
            + f". Unpaired rank from the supplement code: {H[conv].shapleig_rank_unpaired.astype(int).tolist()}.")
    say("")
    say("## Sensitivity analyses")
    say("")
    say("| setting | d_H floor 1e-12 raw / P / S | d_H failed calls as losses raw / P / S |")
    say("|---|---|---|")
    for idx in H["raw"].index:
        r, p, s = H["raw"].loc[idx], H["P"].loc[idx], H["S"].loc[idx]
        say(f"| {DSL[idx[0]]} {LABEL[idx[1]]} | {f2(r.dH_floor_1e12)} / {f2(p.dH_floor_1e12)} / {f2(s.dH_floor_1e12)} | "
            f"{f2(r.dH_failed_as_losses)} / {f2(p.dH_failed_as_losses)} / {f2(s.dH_failed_as_losses)} |")
    for conv in CONV:
        t = tables[conv][0]
        poly = t[~t.headline & (t.n_instances_shapleig > 0)]
        say(f"- Poly at floor 1e-12 ({conv}): d_H {f2(poly['dH_floor_1e-12'].min())} to {f2(poly['dH_floor_1e-12'].max())}.")
    say("")
    say("## Hybrid against the best of the other baselines on ShaplEIG's explanations (supplement code)")
    say("")
    say("| setting | best on these expl. raw / P / S | d raw | d P | d S | verdict raw / P / S |")
    say("|---|---|---|---|---|---|")
    for idx in H["raw"].index:
        r, p, s = H["raw"].loc[idx], H["P"].loc[idx], H["S"].loc[idx]
        say(f"| {DSL[idx[0]]} {LABEL[idx[1]]} | {r.best_same_expl} / {p.best_same_expl} / {s.best_same_expl} | "
            f"{ci(r.hyb_vs_best_same_expl, r.hyb_vs_best_same_lo, r.hyb_vs_best_same_hi)} | "
            f"{ci(p.hyb_vs_best_same_expl, p.hyb_vs_best_same_lo, p.hyb_vs_best_same_hi)} | "
            f"{ci(s.hyb_vs_best_same_expl, s.hyb_vs_best_same_lo, s.hyb_vs_best_same_hi)} | "
            f"{vshort(r.hyb_vs_best_same_verdict)} / {vshort(p.hyb_vs_best_same_verdict)} / "
            f"{vshort(s.hyb_vs_best_same_verdict)} |")
    say("")
    say("## Relative errors for the Online Appendix table (sqrt of the median nmse on the same explanations, %)")
    say("")
    say("| setting | hybrid raw / P / S | ShaplEIG raw / P | prev. best raw / P |")
    say("|---|---|---|---|")
    for idx in H["raw"].index:
        r, p, s = H["raw"].loc[idx], H["P"].loc[idx], H["S"].loc[idx]
        pc = lambda x: g2(100 * np.sqrt(x))  # noqa: E731
        say(f"| {DSL[idx[0]]} {LABEL[idx[1]]} | {pc(r.med_nmse_hybrid_same)} / {pc(p.med_nmse_hybrid_same)} / "
            f"{pc(s.med_nmse_hybrid_same)} | {pc(r.med_nmse_shapleig)} / {pc(p.med_nmse_shapleig)} | "
            f"{pc(r.med_nmse_best_same)} / {pc(p.med_nmse_best_same)} |")
    say("")
    say("## The count over the 26 outside-class settings")
    say("")
    say("Per setting with ShaplEIG: the worse of (hybrid vs ShaplEIG on its explanations) and (hybrid vs the best other "
        "baseline on 30 explanations, item R). The other 17 settings (14 tree settings, 3 real estate): item R's verdict "
        "of the same convention (P: `verdict_sh`, S: `verdict_shhyb_vs_rawbest`).")
    say("")
    for conv in CONV:
        c = c26[c26.convention == conv]
        h = H[conv]
        say(f"- **{conv}:** 9 ShaplEIG settings: {h.combined_verdict.value_counts().to_dict()}; all 26: "
            f"{c.verdict.value_counts().to_dict()}.")
    changed = []
    for idx in H["raw"].index:
        for conv in ("P", "S"):
            if H[conv].loc[idx].dH_verdict != H["raw"].loc[idx].dH_verdict:
                changed.append(f"d_H {DSL[idx[0]]} {LABEL[idx[1]]}: raw {H['raw'].loc[idx].dH_verdict} → {conv} "
                               f"{H[conv].loc[idx].dH_verdict}")
        if H["P"].loc[idx].dB_verdict != H["raw"].loc[idx].dB_verdict:
            changed.append(f"d_B {DSL[idx[0]]} {LABEL[idx[1]]}: raw {H['raw'].loc[idx].dB_verdict} → P "
                           f"{H['P'].loc[idx].dB_verdict}")
        for conv in ("P", "S"):
            if H[conv].loc[idx].hyb_vs_best_same_verdict != H["raw"].loc[idx].hyb_vs_best_same_verdict:
                changed.append(f"hybrid vs best other on the same explanations {DSL[idx[0]]} {LABEL[idx[1]]}: raw "
                               f"{H['raw'].loc[idx].hyb_vs_best_same_verdict} → {conv} {H[conv].loc[idx].hyb_vs_best_same_verdict}")
    for conv in CONV:
        t = tables[conv][0]
        poly = t[~t.headline & (t.n_instances_shapleig > 0)].set_index(["dataset", "model"])
        if conv != "raw":
            p0 = tables["raw"][0]
            p0 = p0[~p0.headline & (p0.n_instances_shapleig > 0)].set_index(["dataset", "model"])
            for idx in poly.index:
                if poly.loc[idx].dH_verdict != p0.loc[idx].dH_verdict:
                    changed.append(f"d_H poly {DSL[idx[0]]} {idx[1]}: raw {p0.loc[idx].dH_verdict} → {conv} "
                                   f"{poly.loc[idx].dH_verdict}")
    say("")
    say("## Verdicts that change")
    say("")
    L += [f"- {c}" for c in changed] or ["- none"]
    say("")
    say("## Weaker for us, or helps a competitor")
    say("")
    hP = H["P"]
    rP = rb.loc["P"]
    for idx in hP.index:
        r, p = H["raw"].loc[idx], hP.loc[idx]
        q = rP.loc[idx]
        if p.dH_verdict == "not distinguished":
            say(f"- d_H {DSL[idx[0]]} {LABEL[idx[1]]} stays not distinguished under P: {ci(p.dH, p.dH_lo, p.dH_hi)}, "
                f"won {p.hybrid_won}/{p.n_explanations}; robust interval [{f2(q.lo_robust, 3)}, {f2(q.hi_robust, 3)}], "
                f"{100 * q.share_boot_median_le0:.0f} % of resampled medians ≤ 0.")
        if p.dH < r.dH:
            say(f"- d_H {DSL[idx[0]]} {LABEL[idx[1]]} is lower under P than raw: {f2(r.dH, 3)} → {f2(p.dH, 3)}.")
        if np.isfinite(p.dB) and p.dB > r.dB:
            say(f"- d_B {DSL[idx[0]]} {LABEL[idx[1]]}: the shift helps the best other baseline relative to ShaplEIG "
                f"({f2(r.dB, 3)} → {f2(p.dB, 3)}).")
    for conv in ("P",):
        t, t0 = tables[conv][0], tables["raw"][0]
        poly = t[~t.headline & (t.n_instances_shapleig > 0)].set_index(["dataset", "model"])
        p0 = t0[~t0.headline & (t0.n_instances_shapleig > 0)].set_index(["dataset", "model"])
        lower = [f"{DSL[a]} {b} {f2(p0.loc[(a, b)].dH_median_log10_ratio)} → {f2(poly.loc[(a, b)].dH_median_log10_ratio)}"
                 for a, b in poly.index if poly.loc[(a, b)].dH_median_log10_ratio < p0.loc[(a, b)].dH_median_log10_ratio - 5e-3]
        sp = eff[(eff.method == G.METHOD) & ~eff.headline]
        say(f"- Poly settings: the shift lowers ShaplEIG's median nmse by factors {f2(sp.factor.min(), 3)} to "
            f"{f2(sp.factor.max(), 3)}, while the hybrid stays at the 1e-16 floor; d_H falls in: "
            + ("; ".join(lower) if lower else "none") + " (all still better).")
    sh = eff[(eff.method == G.METHOD) & eff.headline]
    big = sh.loc[sh.gap_share_median.idxmax()]
    say(f"- Largest share of ShaplEIG's own squared error removed by the shift (headline): {DSL[big.dataset]} "
        f"{LABEL[big.model]}, median {100 * big.gap_share_median:.1f} %, max {100 * big.gap_share_max:.0f} %.")
    sei_ds = set(df[df.method == G.METHOD].dataset)
    fb = bfac[(bfac.kind == "baseline") & (bfac.method != G.METHOD) & bfac.model.isin(G.HEADLINE_MODELS)
              & bfac.dataset.isin(sei_ds)]
    moved = fb.groupby("method").factor.agg(["min", "max"])
    moved = moved[(moved["max"] > 1 + 1e-3) | (moved["min"] < 1 - 1e-3)]
    say("- Stored baselines whose median nmse the shift changes (headline settings, ShaplEIG's explanations): "
        + ", ".join(f"{m} factor {f2(r['min'], 3)}-{f2(r['max'], 3)}" for m, r in moved.iterrows())
        + "; all others factor 1 (they already add up, or at these budgets the change is below 0.1 %).")
    say("- The shift moves every feature by the same amount gap/n, so a feature without effect no longer gets "
        "exactly 0 from a rule that left the gap open (nmse already counts this).")
    say(f"- Everything rests on {min(n_expl)}-{max(n_expl)} explanations per setting and one ShaplEIG seed.")
    say("")
    say("Unchanged by the shift: seconds per call, timeouts, budgets, GP warnings (no new model call).")
    return "\n".join(L) + "\n"


def main() -> int:
    df, frames, diffs, ur, ub = load_frames()
    bests, best_check = best_tables()
    instances = sorted(int(i) for i in df[df.method == G.METHOD].instance.unique())
    tables = run_tables(frames, bests)
    sups = run_supplements(frames, instances)
    rset = pd.read_csv(os.path.join(R_RESULTS, "settings.csv")).set_index("key")
    h9 = headline_9(tables, sups, rset)
    c26 = count_26(h9, rset)
    eff = efficiency_of_shapleig(df, ur)
    sbest = shapleig_best_paired(frames, instances)
    gt = gate(tables, sups)
    idc = identity_check(df, diffs, ur, ub)
    rob = robust_bootstrap(frames)
    bfac = baseline_factors(frames, instances)
    for name, d in (("robust_bootstrap.csv", rob), ("baseline_shift_factors.csv", bfac), ("headline_9.csv", h9), ("count_26.csv", c26), ("shapleig_efficiency.csv", eff),
                    ("shapleig_best_paired.csv", sbest), ("gate.csv", gt), ("identity_check.csv", idc)):
        write(name, d)
    text = summary(df, tables, sups, h9, c26, eff, sbest, gt, idc, best_check, instances, rob, bfac)
    with open(os.path.join(OUT, "summary_shift.md"), "w") as f:
        f.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
