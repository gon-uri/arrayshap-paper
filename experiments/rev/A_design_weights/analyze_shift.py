"""Item A re-scored with the shift.

The rules are defined with the shift phi_sh = phi_raw - gap/n, gap = sum(phi_raw) - (v(N) - v(empty)).
For any estimate sq_err_sh = sq_err_raw - gap^2/n (orthogonal projection), so every row of item A is
re-scored from its stored columns ``sq_err``, ``efficiency_gap`` (= sum(estimate) - (v(N) - v(empty)),
one value per row, i.e. per seed: ``alib.metrics`` / ``common.run_call``), ``n`` and ``exact_norm_sq``
(``r_lib.nmse_sh_from_stored``: clipped at 0).  No model call.

Three conventions, each run through the item's own analysis (``analyze.analyze``, same seed, same
order of bootstrap draws), on the row set of ``results/checks_accepted/`` (the three rows that failed
a check at the edge of its tolerance are accepted):

    raw/        (R) raw against raw: must reproduce results/checks_accepted/ exactly (the gate)
    shift_P/    (P) all shifted: every row (rules, references, every regression, own-sample rows)
    shift_S/    (S) ours shifted (kinds "rule" and "reference": hybrid, H(2,2), H22@E, Simpson@E,
                    hybrid-effcorr@E, hybrid-exactmid@E), every regression as stored (raw)

Each folder holds the item's own CSVs and summary.md.  This script adds, in results_shift/:

    gate_raw.csv            raw outputs against results/checks_accepted/ (largest difference per file)
    identity_check.csv      shifted hybrid by the identity against the directly shifted hybrid
                            (hybrid-effcorr@E, same unit) and against item R's direct shifted nmse
    verdict_changes.csv     every (setting, comparison) whose verdict differs from raw, under P and S
    template_games.csv      per game: shifted H(2,2) against kADD-SHAP-3 on D(2,2) (nmse level)
    decomposition_with_D.csv  the coalitions/weights split with item D's own-sample rows at n >= 79
    template_values.csv     (--values) values of shifted H(2,2) and of kADD-SHAP-3 on D(2,2),
                            recomputed from the saved 2^n tables (E3, E2 n <= 15): no model call
    template_random.csv     (--values) the same two maps on random games (is it an identity?)
    summary_shift.md        GENERATED: every number, raw | P | S

    PYTHONPATH=experiments/vendor:experiments .venv/bin/python \
        experiments/rev/A_design_weights/analyze_shift.py [--values]
"""
from __future__ import annotations

import argparse
import contextlib
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze as A  # noqa: E402
import alib as L  # noqa: E402

sys.path.insert(0, os.path.join(L.REV, "R_shift"))
import r_lib as R  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RES = L.RESULTS
ACCEPTED = os.path.join(RES, "checks_accepted")
OUT = os.path.join(HERE, "results_shift")
FL = 1e-16
OURS_KINDS = ("rule", "reference")
CSVS = ("cells", "paired", "verdicts", "settings", "references", "template", "decomposition", "inside", "descriptive")
CONV = ("raw", "P", "S")
CONV_DIR = {"raw": "raw", "P": "shift_P", "S": "shift_S"}
D_DIR = os.path.join(L.REV, "D_baselines_large", "results")


def rel(p: str) -> str:
    return os.path.relpath(p, L.ROOT)


# ============================================================================= rows
def load_accepted() -> pd.DataFrame:
    """The item's rows (analyze.load) with the three check-failure rows accepted, as checks_accepted/."""
    df = A.load(RES)
    acc = df.status.str.startswith("error:check")
    df.loc[acc, "status"] = "ok"
    df["valid"] = df.status.str.startswith("ok") & np.isfinite(df.nmse)
    df["accepted_check_row"] = acc
    return df


def shifted_nmse(d: pd.DataFrame) -> np.ndarray:
    sh = R.nmse_sh_from_stored(d.sq_err, d.efficiency_gap, d.n, d.exact_norm_sq)
    return np.where(np.isfinite(d.nmse.values), sh, np.nan)


def apply_shift(df: pd.DataFrame, conv: str) -> pd.DataFrame:
    if conv == "raw":
        return df
    d = df.copy()
    sel = np.ones(len(d), bool) if conv == "P" else d.kind.isin(OURS_KINDS).values
    new = shifted_nmse(d)
    d.loc[sel, "nmse"] = new[sel]
    d.loc[sel, "sqrt_nmse"] = np.sqrt(new[sel])
    return d


def own_rows(shift: bool, extra_dirs: list[str]) -> pd.DataFrame:
    """analyze.own_sample_rows with the same filters, carrying the columns the shift needs; the raw
    frame is checked to equal analyze.own_sample_rows."""
    frames = []
    cols = ["dataset", "n", "model", "instance", "method", "budget_tag", "nmse", "status", "sq_err",
            "efficiency_gap", "exact_norm_sq"]
    for study in ("e2", "e3"):
        d = pd.read_csv(os.path.join(L.EXP, "results", study, "all_rows.csv"), usecols=cols, low_memory=False)
        d = d[d.method.isin(A.OWN_SAMPLE) & A.at_hybrid_budget(d.budget_tag)
              & d.status.astype(str).str.startswith("ok") & np.isfinite(d.nmse) & d.instance.isin(L.INSTANCES)]
        frames.append(d.assign(study=study, source=f"stored {study.upper()} pool"))
    for dd in extra_dirs:
        d = pd.read_csv(os.path.join(dd, "all_rows.csv"), low_memory=False)
        d = d[d.method.isin(["kADDSHAP-3", "OddSHAP-eta5"]) & (d.n >= L.LARGE_N) & A.at_hybrid_budget(d.budget_tag)
              & d.status.astype(str).str.startswith("ok") & np.isfinite(d.nmse) & d.instance.isin(L.INSTANCES)]
        frames.append(d.assign(study="e2", source="from item D")[cols + ["study", "source"]])
    o = pd.concat(frames, ignore_index=True)
    if shift:
        o["nmse"] = shifted_nmse(o)
    return o


@contextlib.contextmanager
def patched(df: pd.DataFrame, own: pd.DataFrame):
    """Run analyze.analyze on given rows: its loader and own-sample loader are replaced for the call."""
    old = A.load, A.own_sample_rows
    A.load = lambda results: df
    A.own_sample_rows = lambda extra: own
    try:
        yield
    finally:
        A.load, A.own_sample_rows = old


def run_convention(df: pd.DataFrame, conv: str) -> dict:
    out = os.path.join(OUT, CONV_DIR[conv])
    os.makedirs(out, exist_ok=True)
    d = apply_shift(df, conv)
    own = own_rows(conv == "P", [])
    with patched(d, own):
        info = A.analyze(out, diagnostic=False, extra_own_dirs=[], figure=False)
    if info["problems"]:
        raise SystemExit(f"{conv}: gate problems {info['problems']}")
    t = {name: pd.read_csv(os.path.join(out, f"{name}.csv")) for name in CSVS}
    t["df"] = d
    t["own"] = own
    return t


# ============================================================================= gate (R)
def gate_raw() -> pd.DataFrame:
    rows = []
    for name in CSVS:
        a = pd.read_csv(os.path.join(OUT, "raw", f"{name}.csv"))
        b = pd.read_csv(os.path.join(ACCEPTED, f"{name}.csv"))
        same_shape = a.shape == b.shape and list(a.columns) == list(b.columns)
        num_max, obj_diff = np.nan, np.nan
        if same_shape:
            num = [c for c in a.columns if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c])]
            diffs = [float(np.nanmax(np.abs(a[c].astype(float) - b[c].astype(float)).values))
                     if (a[c].notna() | b[c].notna()).any() else 0.0 for c in num]
            nan_mismatch = sum(int((a[c].isna() != b[c].isna()).sum()) for c in num)
            num_max = max(diffs) if diffs else 0.0
            obj = [c for c in a.columns if c not in num]
            obj_diff = sum(int(((a[c].astype(str) != b[c].astype(str)) & ~(a[c].isna() & b[c].isna())).sum())
                           for c in obj) + nan_mismatch
        rows.append(dict(file=f"{name}.csv", rows_raw=len(a), rows_accepted=len(b), same_shape=same_shape,
                         max_abs_numeric_diff=num_max, differing_text_or_nan_cells=obj_diff))
    for name in ("summary.md", "table_design_weights.tex"):
        if not os.path.exists(os.path.join(ACCEPTED, name)):    # text outputs, compared when present
            continue
        a = open(os.path.join(OUT, "raw", name)).read()
        b = open(os.path.join(ACCEPTED, name)).read()
        rows.append(dict(file=name, same_shape=a == b, max_abs_numeric_diff=np.nan,
                         differing_text_or_nan_cells=0 if a == b else sum(x != y for x, y in zip(a.splitlines(), b.splitlines()))))
    return pd.DataFrame(rows)


# ============================================================================= identity checks
def identity_check(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df.valid]
    k = ["study", "dataset", "n", "model", "instance"]
    h = d[d.method == "hybrid"]
    h = h.assign(identity=shifted_nmse(h)).set_index(k)
    e = d[d.method == "hybrid-effcorr@E"].set_index(k)
    j = pd.concat([h.identity, e.nmse.rename("direct")], axis=1).dropna()
    rows = []

    def summ(label, a, b, n_games, index=None):
        lr = np.abs(np.log10(np.maximum(a, FL) / np.maximum(b, FL)))
        big = np.maximum(a, b) > 1e-12
        rd = np.abs(a - b)[big] / np.maximum(a, b)[big]
        # over every game with an nmse above 1e-20 (not only above 1e-12), and where the largest one is
        nz = np.maximum(a, b) > 1e-20
        rda = np.where(nz, np.abs(a - b) / np.where(nz, np.maximum(a, b), 1.0), 0.0)
        i = int(np.argmax(rda))
        where = (" ".join(str(x) for x in index[i]) if index is not None else "")
        rows.append(dict(check=label, games=n_games, max_abs_log10_ratio_floor_1e16=float(lr.max()),
                         median_abs_log10_ratio=float(np.median(lr)), games_above_1e12=int(big.sum()),
                         max_rel_diff_above_1e12=float(rd.max()) if big.any() else np.nan,
                         games_above_1e20=int(nz.sum()), max_rel_diff_above_1e20=float(rda.max()),
                         max_rel_diff_above_1e20_at=where, nmse_there=float(max(a[i], b[i])),
                         max_abs_diff_nmse=float(np.abs(a - b).max())))
    summ("hybrid: identity from stored gap vs hybrid-effcorr@E (library efficient_values, same unit)",
         j.identity.values, j.direct.values, len(j), list(j.index))
    g = pd.read_csv(os.path.join(L.REV, "R_shift", "results", "games.csv"))
    g["study"] = np.where(g.block == "e3", "e3", "e2")
    for m in ("hybrid", "hermite(2,2)"):
        x = d[d.method == m].copy()
        x["identity"] = shifted_nmse(x)
        y = g[g.method == m].set_index(k)
        jj = pd.concat([x.set_index(k).identity, y.nmse_sh.rename("R_direct"), y.nmse.rename("R_raw"),
                        x.set_index(k).nmse.rename("A_raw")], axis=1).dropna()
        summ(f"{m}: identity from item A's rows vs item R's directly shifted nmse (games.csv)",
             jj.identity.values, jj.R_direct.values, len(jj), list(jj.index))
        summ(f"{m}: raw nmse of item A vs raw nmse of item R (context for the line above)",
             jj.A_raw.values, jj.R_raw.values, len(jj), list(jj.index))
    # R's own identity column over every rule (direct vs identity, same estimate)
    rows.append(dict(check="item R games.csv: |direct - identity| / |phi|^2 over all 1,650 games and rules",
                     games=len(g), max_abs_diff_nmse=float(g.identity_abs.max())))
    return pd.DataFrame(rows)


# ============================================================================= digests
OUTSIDE_N = 26


def cls_of(verds: list[str]) -> str:
    if any(x.startswith(A.VERDICT_NOTHING) for x in verds):
        return "worse"
    if all(x == A.VERDICT_CLOSED for x in verds):
        return "better"
    return "nd"


def short(vd: str) -> str:
    if vd.startswith(A.VERDICT_NOTHING):
        return "tie" if "tie" in vd else "worse"
    return {"the closed form is more accurate": "better", "not distinguished": "nd"}.get(vd, vd)


def setting_classes(v: pd.DataFrame, weighting: str, ests=L.PRIMARY) -> pd.DataFrame:
    p = v[(v.weighting == weighting) & v.estimator.isin(ests) & v.outside.fillna(False).astype(bool)
          & v.reported.fillna(False).astype(bool)]
    rows = []
    for key, g in p.groupby(["study", "dataset", "n", "model"]):
        rows.append(dict(zip(["study", "dataset", "n", "model"], key), cls=cls_of(g.verdict.tolist()),
                         best_est=g.loc[g.median_log10_ratio.idxmin(), "estimator"],
                         best_ratio=float(g.median_log10_ratio.min())))
    return pd.DataFrame(rows)


def counts(series) -> str:
    c = pd.Series(series).value_counts()
    return ", ".join(f"{k} {int(c.get(k, 0))}" for k in ("better", "nd", "worse", "tie") if c.get(k, 0)) or "none"


def rng10(x) -> str:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return "–"
    return f"{g3(10 ** x.min())} to {g3(10 ** x.max())}"


def g3(x) -> str:
    if not np.isfinite(x):
        return "–"
    return f"{x:.3g}" if 1e-3 <= abs(x) < 1e4 else f"{x:.2e}"


def lab(r) -> str:
    return f"{r['study'].upper()} {r['dataset']} ({int(r['n'])}) {r['model']}"


def digest(t: dict) -> dict:
    """Every number, from one convention's outputs."""
    v, refs, tmpl, dec, paired, df = t["verdicts"], t["references"], t["template"], t["decomposition"], t["paired"], t["df"]
    v = v.copy()
    v["short"] = v.verdict.astype(str).map(short)
    o = {}
    own = setting_classes(v, "own")
    o["own_cls"] = own
    o["own_counts"] = counts(own.cls)
    fam = own.assign(f=own.study + " " + own.model).groupby("f").cls.apply(lambda s: f"{(s == 'better').sum()}/{len(s)}")
    o["own_family"] = "; ".join(f"{k} {x}" for k, x in fam.items())
    o["own_not_better"] = "; ".join(f"{lab(r)}: {r['cls']}" for _, r in own[own.cls != "better"].iterrows()) or "none"
    for w in ("strat", "kernel"):
        c = setting_classes(v, w)
        o[f"{w}_cls"] = c
        o[f"{w}_counts"] = counts(c.cls)
        o[f"{w}_not_better"] = "; ".join(f"{lab(r)}: {r['cls']} (lowest {r['best_est']} {r['best_ratio']:+.2f})"
                                         for _, r in c[c.cls != "better"].iterrows()) or "none"
    out = v[v.outside.fillna(False).astype(bool) & v.reported.fillna(False).astype(bool)]
    o["per_method"] = out.groupby("method").short.apply(counts)
    o["per_method_range"] = out.groupby("method").median_log10_ratio.agg(["min", "max"])
    k5 = out[out.estimator == "kADDSHAP-5"]
    o["k5"] = "; ".join(f"{w}: {counts(g.short)}" for w, g in k5.groupby("weighting"))
    o["k5_nd"] = "; ".join(sorted({lab(r) for _, r in k5[k5.short != "better"].iterrows()})) or "none"
    # strat exception and the kNN cells
    def cell(ds, model, est, w):
        r = v[(v.study == "e3") & (v.dataset == ds) & (v.model == model) & (v.estimator == est) & (v.weighting == w)]
        if r.empty:
            return "–"
        r = r.iloc[0]
        return (f"{r.median_log10_ratio:+.2f} [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}] {short(r.verdict)}, "
                f"err hybrid / err regression {g3(10 ** -r.median_log10_ratio)}, regression wins {r.frac_regression_wins:.0%}")
    o["cells"] = {f"{ds} {m} {e} {w}": cell(ds, m, e, w)
                  for ds, m in (("breast_cancer", "knn"), ("bike_sharing", "knn"), ("breast_cancer", "mlp"))
                  for e, w in (("kADDSHAP-3", "own"), ("kADDSHAP-3", "strat"), ("PolySHAP-3", "strat"),
                               ("OddSHAP", "own"), ("OddSHAP-eta5", "own"), ("kADDSHAP-5", "own"))}
    # best@E (after the fact)
    b = paired[(paired.rule == "hybrid") & paired.is_best.astype(bool)].copy()
    b["outside"] = ~b.model.isin(L.INSIDE)
    bo = b[b.outside]
    def pv(r):
        if r["bound"] == "=":
            return "tie"
        return "better" if r["ci_lo"] > 0 else ("worse" if r["ci_hi"] < 0 else "nd")
    bo = bo.assign(short=bo.apply(pv, axis=1))
    o["best_counts"] = counts(bo.short)
    o["best_not_better"] = "; ".join(f"{r['dataset']} ({int(r['n'])}) {r['model']}: {r['short']} vs {r['baseline'][6:]} "
                                     f"{r['median_log10_ratio']:+.2f} [{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}]"
                                     for _, r in bo[bo.short != "better"].iterrows()) or "none"
    bi = b[~b.outside].assign(short=lambda x: x.apply(pv, axis=1))
    o["best_inside"] = counts(bi.short)
    # (2) error ratios: best regression on E (lowest median ratio among primary, own) and K3 own
    small, large = own[own.n <= 16], own[own.n >= 30]
    o["best_small"] = rng10(small.best_ratio)
    o["best_large"] = rng10(large.best_ratio)
    o["best_small_better"] = rng10(small[small.cls == "better"].best_ratio)
    k3 = out[(out.method == "kADDSHAP-3@E/own")]
    o["k3_small"] = rng10(k3[k3.n <= 16].median_log10_ratio)
    o["k3_large"] = rng10(k3[k3.n >= 30].median_log10_ratio)
    o["k3_lowest"] = int((own.best_est.isin(["kADDSHAP-3", "PolySHAP-3"])).sum())
    o["lowest_other"] = "; ".join(f"{lab(r)}: {r['best_est']} {r['best_ratio']:+.3f} (K3 "
                                  f"{float(k3[(k3.dataset == r['dataset']) & (k3.model == r['model']) & (k3.study == r['study'])].median_log10_ratio.iloc[0]):+.3f})"
                                  for _, r in own[~own.best_est.isin(["kADDSHAP-3", "PolySHAP-3"])].iterrows()) or "none"
    marg = []
    for _, r in own[~own.best_est.isin(["kADDSHAP-3", "PolySHAP-3"])].iterrows():
        kk = k3[(k3.dataset == r["dataset"]) & (k3.model == r["model"]) & (k3.study == r["study"])].median_log10_ratio
        marg.append(float(kk.iloc[0]) - float(r["best_ratio"]))
    o["lowest_other_margin"] = (f"largest {max(marg):.4f} decades (factor {10 ** max(marg):.3f}), smallest {min(marg):.4f}"
                                if marg else "none")
    h = df[df.valid & (df.method == "hybrid") & (df.study == "e2") & (df.dataset == "nhanesi") & (df.model == "xgb6")]
    o["nhanes_exact"] = int((h.nmse < FL).sum())
    nh = own[(own.dataset == "nhanesi") & (own.model == "xgb6")]
    o["nhanes_best"] = g3(10 ** nh.best_ratio.iloc[0]) if len(nh) else "–"
    # (3) decomposition, K3, outside, n <= 30
    dk = dec[(dec.estimator == "kADDSHAP-3") & dec.outside.astype(bool) & (dec.n <= 30)]
    o["dec_n"] = len(dk)
    o["dec_coal"] = f"{rng10(dk.coalition_set_part)} (median {g3(10 ** dk.coalition_set_part.median())})"
    o["dec_est"] = f"median {g3(10 ** dk.estimator_part.median())}, range {rng10(dk.estimator_part)}"
    dk16 = dk[dk.n <= 16]
    o["dec_est16"] = f"median {g3(10 ** dk16.estimator_part.median())}, range {rng10(dk16.estimator_part)}"
    o["dec_est30"] = "; ".join(f"{r['model']} {g3(10 ** r['estimator_part'])}" for _, r in dk[dk.n == 30].iterrows())
    neg = dec[dec.outside.astype(bool) & (dec.estimator.isin(["KernelSHAP", "OddSHAP", "OddSHAP-eta5"])) & (dec.n >= 30)]
    o["ks_odd_worse_on_E"] = f"{int((neg.coalition_set_part < 0).sum())} of {len(neg)} (range {neg.coalition_set_part.min():+.2f} to {neg.coalition_set_part.max():+.2f})"
    # (4) template
    to = tmpl[tmpl.outside.astype(bool)]
    tv = to.apply(lambda r: "tie" if r["bound"] == "=" else ("better" if r["ci_lo"] > 0 else ("worse" if r["ci_hi"] < 0 else "nd")), axis=1)
    o["tmpl_counts_rule_view"] = counts(tv)       # rule = H(2,2): better = H(2,2) more accurate
    o["tmpl_factor"] = f"{g3(1 / to.ratio_err_kadd_over_rule.max())} to {g3(1 / to.ratio_err_kadd_over_rule.min())}"
    o["tmpl_med_range"] = f"{to.median_log10_ratio.min():+.2e} to {to.median_log10_ratio.max():+.2e}"
    ti = tmpl[~tmpl.outside.astype(bool)]
    o["tmpl_inside_bound"] = counts(ti.bound.map(lambda x: "tie" if x == "=" else "nd"))
    if "stored_median_log10_ratio" in to.columns:
        o["tmpl_vs_stored"] = float((to.median_log10_ratio - to.stored_median_log10_ratio).abs().max())
    # (6) references (outside)
    ro = refs[refs.outside.astype(bool)]
    for ref in A.REFERENCES:
        r = ro[ro.reference == ref]
        rv = r.apply(lambda x: "tie" if x["bound"] == "=" else ("better" if x["ci_lo"] > 0 else ("worse" if x["ci_hi"] < 0 else "nd")), axis=1)
        # orientation: log10(nmse ref / nmse hybrid); "worse" = the reference is more accurate
        o[f"ref_{ref}"] = (f"reference more accurate in {(rv == 'worse').sum()} of {len(r)}, hybrid more accurate in "
                           f"{(rv == 'better').sum()}, nd {(rv == 'nd').sum()}, tie {(rv == 'tie').sum()}; "
                           f"median log ratio {r.median_log10_ratio.min():+.3g} to {r.median_log10_ratio.max():+.3g}; "
                           f"err hybrid / err reference {rng10(-r.median_log10_ratio)}")
    # (5) inside: games exact (seed mean < 1e-16) and verdicts of the hybrid inside
    d = df[df.valid & ~df.outside & df.budget_tag.isin(["hybrid", "hermite(2,2)"])]
    gm = d.groupby(["study", "dataset", "n", "model", "method", "instance"]).nmse.mean().reset_index()
    o["inside_exact"] = gm.groupby("method").nmse.agg(lambda s: f"{int((s < FL).sum())} of {len(s)}")
    vi = v[~v.outside.fillna(False).astype(bool) & v.reported.fillna(False).astype(bool)]
    o["inside_verdicts"] = vi.groupby("method").short.apply(counts)
    return o


# ============================================================================= extra analyses
def verdict_changes(T: dict) -> pd.DataFrame:
    keys = ["study", "dataset", "n", "model", "method"]
    rows = []
    def vv(t, name):
        x = t[name].copy()
        if name == "verdicts":
            x["short"] = x.verdict.astype(str).map(short)
            x["what"] = "hybrid vs " + x.method
            return x.set_index(["study", "dataset", "n", "model", "what"])[["short", "median_log10_ratio", "ci_lo", "ci_hi"]]
        if name == "references":
            x["what"] = "hybrid vs " + x.reference
        elif name == "template":
            x["what"] = "H(2,2) vs kADDSHAP-3@D22/kernel"
        x["short"] = x.apply(lambda r: "tie" if r["bound"] == "=" else ("better" if r["ci_lo"] > 0 else ("worse" if r["ci_hi"] < 0 else "nd")), axis=1)
        return x.set_index(["study", "dataset", "n", "model", "what"])[["short", "median_log10_ratio", "ci_lo", "ci_hi"]]
    for name in ("verdicts", "references", "template"):
        r = vv(T["raw"], name)
        for c in ("P", "S"):
            s = vv(T[c], name)
            j = r.join(s, suffixes=("_raw", "_shift"), how="outer")
            ch = j[j.short_raw.astype(str) != j.short_shift.astype(str)]
            for idx, x in ch.iterrows():
                rows.append(dict(zip(["study", "dataset", "n", "model", "comparison"], idx), convention=c,
                                 outside=idx[3] not in L.INSIDE, verdict_raw=x.short_raw, verdict_shift=x.short_shift,
                                 med_raw=x.median_log10_ratio_raw, ci_raw=f"[{x.ci_lo_raw:+.3f}, {x.ci_hi_raw:+.3f}]",
                                 med_shift=x.median_log10_ratio_shift,
                                 ci_shift=f"[{x.ci_lo_shift:+.3f}, {x.ci_hi_shift:+.3f}]"))
    # best@E rows (paired.csv)
    def bb(t):
        b = t["paired"]
        b = b[(b.rule == "hybrid") & b.is_best.astype(bool)].copy()
        b["short"] = b.apply(lambda r: "tie" if r["bound"] == "=" else ("better" if r["ci_lo"] > 0 else ("worse" if r["ci_hi"] < 0 else "nd")), axis=1)
        return b.set_index(["dataset", "n", "model"])
    r = bb(T["raw"])
    for c in ("P", "S"):
        s = bb(T[c])
        j = r.join(s, suffixes=("_raw", "_shift"))
        for idx, x in j[j.short_raw != j.short_shift].iterrows():
            rows.append(dict(study="", dataset=idx[0], n=idx[1], model=idx[2], comparison="hybrid vs best@E",
                             convention=c, outside=idx[2] not in L.INSIDE, verdict_raw=x.short_raw,
                             verdict_shift=x.short_shift, med_raw=x.median_log10_ratio_raw,
                             ci_raw=f"[{x.ci_lo_raw:+.3f}, {x.ci_hi_raw:+.3f}] {x.baseline_raw}",
                             med_shift=x.median_log10_ratio_shift,
                             ci_shift=f"[{x.ci_lo_shift:+.3f}, {x.ci_hi_shift:+.3f}] {x.baseline_shift}"))
    ch = pd.DataFrame(rows)
    if len(ch):   # comparisons of two estimates that agree to rounding: |median| below 1e-6 decades
        ch["rounding_level"] = ch.med_shift.abs().lt(1e-6)
    return ch


def template_games(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per game: shifted H(2,2) (identity) against kADD-SHAP-3 on D(2,2), raw and shifted."""
    d = df[df.valid]
    k = ["study", "dataset", "n", "model", "instance"]
    h = d[d.method == "hermite(2,2)"].copy()
    h["h_raw"] = h.nmse
    h["h_sh"] = shifted_nmse(h)
    kk = d[d.method == A.TEMPLATE].copy()
    kk["k_raw"] = kk.nmse
    kk["k_sh"] = shifted_nmse(kk)
    kk["k_gap_rel"] = kk.efficiency_gap.abs() / np.sqrt(kk.exact_norm_sq)
    kk["k_rank"] = kk["rank"]
    kk["k_underdet"] = kk["underdetermined"]
    j = h.set_index(k)[["h_raw", "h_sh", "exact_norm_sq"]].join(kk.set_index(k)[["k_raw", "k_sh", "k_gap_rel"]], how="inner").reset_index()
    j["outside"] = ~j.model.isin(L.INSIDE)
    mx = np.maximum(j.h_sh, j.k_raw)
    j["rel_diff"] = np.where(mx > 0, np.abs(j.h_sh - j.k_raw) / np.where(mx > 0, mx, 1), 0.0)
    j["abs_log10_ratio"] = np.abs(np.log10(np.maximum(j.h_sh, FL) / np.maximum(j.k_raw, FL)))
    j["abs_diff"] = np.abs(j.h_sh - j.k_raw)
    s = []
    for (study, ds, n, model), g in j.groupby(["study", "dataset", "n", "model"]):
        big = np.maximum(g.h_sh, g.k_raw) > 1e-12
        s.append(dict(study=study, dataset=ds, n=n, model=model, outside=model not in L.INSIDE, games=len(g),
                      games_above_1e12=int(big.sum()),
                      max_rel_diff_nmse_above_1e12=float(g.rel_diff[big].max()) if big.any() else np.nan,
                      max_abs_log10_ratio=float(g.abs_log10_ratio.max()), max_abs_diff_nmse=float(g.abs_diff.max()),
                      median_nmse_h22_raw=float(g.h_raw.median()), median_nmse_h22_shifted=float(g.h_sh.median()),
                      median_nmse_k3_d22=float(g.k_raw.median()), max_k3_gap_over_norm=float(g.k_gap_rel.max())))
    return j, pd.DataFrame(s)


def decomposition_with_D(T: dict) -> pd.DataFrame:
    """The split at 79 and 101 features with item D's own-sample rows for kADD-SHAP-3 and OddSHAP-eta5
    (supplementary: these rows did not exist when the item's report was written)."""
    if not os.path.exists(os.path.join(D_DIR, "all_rows.csv")):
        return pd.DataFrame()
    out = []
    for c in CONV:
        own = own_rows(c == "P", [D_DIR])
        own = own[own.source == "from item D"]
        dec = A.decomposition(T[c]["df"], own)
        out.append(dec.assign(convention=c))
    return pd.concat(out, ignore_index=True)


# ============================================================================= values (--values)
def template_values(instances: int) -> pd.DataFrame:
    """Shifted H(2,2) and kADD-SHAP-3 on D(2,2) (kernel weighting, as the item's units), recomputed from the
    saved 2^n tables (E3; E2 n <= 15 from item B).  Exact values from the table (E3.shapley_direct).
    No model call."""
    import common as C
    import e3_blackbox as E3
    from shared import fixed_sampler as FS

    S2 = R.S2
    stored = A.load(RES)
    stored = stored[stored.method.isin(["hermite(2,2)", A.TEMPLATE])].set_index(["study", "dataset", "model", "instance", "method"]).nmse
    rows = []
    sets = [("e3", ds, n, m) for ds, n in L.E3_DATASETS.items() for m in L.E3_MODELS]
    sets += [("e2", ds, n, m) for ds, n in L.E2_DATASETS.items() if n <= 15 for m in L.E2_MODELS]
    Dcache = {}
    for study, ds, n, model in sets:
        if n not in Dcache:
            Dcache[n] = L.build_E(n, 0)[1]
        D = Dcache[n]
        for inst in range(instances):
            path = E3.table_path(ds, model, inst) if study == "e3" else os.path.join(S2.E2_TABLES, f"{E3.stem(ds, model, inst)}.npy")
            t = np.load(path)
            phi = np.asarray(E3.shapley_direct(t, n), dtype=float)
            game = E3.LookupGame(t, n)
            vals = np.asarray(game(D), dtype=float)
            v0, vN = float(t[0]), float(t[-1])
            h = np.asarray(C.build_rule("hermite(2,2)", n, inst)(FS.FixedGame(D, values=vals)), dtype=float)
            k3 = np.asarray(L.shapiq_fn("kADDSHAP-3", n, inst, D, np.zeros(len(D)))(FS.FixedGame(D, values=vals)), dtype=float)
            hs, gap = R.shift(h, v0, vN)
            scale = float(np.abs(phi).max())
            ns = float(phi @ phi)
            st_h = stored.get((study, ds, model, inst, "hermite(2,2)"), np.nan)
            st_k = stored.get((study, ds, model, inst, A.TEMPLATE), np.nan)
            nh, nk = float((h - phi) @ (h - phi)) / ns, float((k3 - phi) @ (k3 - phi)) / ns
            rows.append(dict(study=study, dataset=ds, n=n, model=model, instance=inst, outside=model not in L.INSIDE,
                             max_abs_value_diff_over_max_phi=float(np.abs(hs - k3).max()) / scale,
                             max_abs_value_diff_raw_h22_over_max_phi=float(np.abs(h - k3).max()) / scale,
                             k3_gap_over_max_phi=float(k3.sum() - (vN - v0)) / scale, h22_gap_over_max_phi=gap / scale,
                             nmse_h22=nh, nmse_k3=nk, nmse_h22_shifted=float((hs - phi) @ (hs - phi)) / ns,
                             stored_nmse_h22=st_h, stored_nmse_k3=st_k,
                             gate_h22_rel=abs(nh - st_h) / max(st_h, 1e-300), gate_k3_rel=abs(nk - st_k) / max(st_k, 1e-300)))
    return pd.DataFrame(rows)


def template_random(ns=(4, 5, 6, 8, 10, 12, 14, 16), reps: int = 5) -> pd.DataFrame:
    """The two maps on random games (standard normal values on all of D(2,2)): if shifted H(2,2) equals
    kADD-SHAP-3 on D(2,2) on random inputs, the two linear maps of the D(2,2) values coincide."""
    import common as C
    from shared import fixed_sampler as FS

    from shared import kadd_kernel as KK

    rng = np.random.default_rng(20261117)
    rows = []
    for n in ns:
        D = L.build_E(n, 0)[1]
        w = L.kernel_weights(D, "kernel")
        for r in range(reps):
            vals = rng.normal(size=len(D)) * rng.exponential()
            empty = ~D.any(1)
            full = D.all(1)
            v0, vN = float(vals[empty][0]), float(vals[full][0])
            h = np.asarray(C.build_rule("hermite(2,2)", n, 0)(FS.FixedGame(D, values=vals)), dtype=float)
            k3 = np.asarray(L.shapiq_fn("kADDSHAP-3", n, r, D, np.zeros(len(D)))(FS.FixedGame(D, values=vals)), dtype=float)
            hs, _ = R.shift(h, v0, vN)
            sc = float(np.abs(k3).max())
            # the same kADD-SHAP-3 fit by the shared solver, which holds efficiency exactly (minimum-norm
            # solution when the fit is underdetermined, n >= 7): separates solver noise from a real gap
            kk = np.asarray(KK.solve_kadd(D, w, vals, order=3).phi, dtype=float).reshape(-1)
            rows.append(dict(n=n, rep=r, size_D=len(D), max_abs_diff_over_max=float(np.abs(hs - k3).max()) / sc,
                             max_abs_diff_raw_over_max=float(np.abs(h - k3).max()) / sc,
                             shared_solver_vs_shifted_h22=float(np.abs(hs - kk).max()) / float(np.abs(kk).max()),
                             shapiq_vs_shared_solver=float(np.abs(k3 - kk).max()) / float(np.abs(kk).max()),
                             shapiq_k3_gap_over_max=float(k3.sum() - (vN - v0)) / sc))
    return pd.DataFrame(rows)


# ============================================================================= summary_shift.md
def write_summary(T, Dg, gate, ident, ch, tg_s, dwd, tv, tr):
    L_ = ["# Item A re-scored with the shift (GENERATED by analyze_shift.py; do not edit)", "",
          "Rule under test: the hybrid **with the shift** (phi - gap/n). Ratios log10(nmse comparator / nmse rule), "
          "floor 1e-16, percentile bootstrap 95 % interval of the median (2,000 resamples, the item's seed 20261114, "
          "same order of draws); verdicts by the bootstrap interval of the median. Row set: `results/checks_accepted/`. "
          "Shifted errors from the stored sq_err and efficiency_gap (sq_err - gap^2/n, clipped at 0); no model call.", "",
          "Conventions: **raw** = raw against raw (the gate, must equal `results/checks_accepted/`); "
          "**P** = all shifted (every rule, reference and regression, own-sample rows too); "
          "**S** = ours shifted (hybrid, H(2,2), H22@E, Simpson@E, exact-midpoint reference), regressions as stored.", "",
          "## Gate (raw against raw)", ""]
    ok = bool(gate.same_shape.all() and (gate.max_abs_numeric_diff.fillna(0) == 0).all()
              and (gate.differing_text_or_nan_cells.fillna(0) == 0).all())
    L_.append(f"Reproduces `results/checks_accepted/` exactly: **{'yes' if ok else 'NO'}** (file by file in `gate_raw.csv`).")
    L_ += ["", "## Identity check", ""]
    for _, r in ident.iterrows():
        L_.append(f"* {r['check']}: {int(r['games'])} games; largest |log10 ratio| {g3(r.get('max_abs_log10_ratio_floor_1e16', np.nan))}, "
                  f"largest relative difference {g3(r.get('max_rel_diff_above_1e20', np.nan))} over the "
                  f"{int(r['games_above_1e20']) if pd.notna(r.get('games_above_1e20')) else '–'} games with nmse > 1e-20 "
                  f"(at {r.get('max_rel_diff_above_1e20_at', '–')}, nmse {g3(r.get('nmse_there', np.nan))}), "
                  f"{g3(r.get('max_rel_diff_above_1e12', np.nan))} over the games with nmse > 1e-12, "
                  f"largest absolute difference of nmse {g3(r['max_abs_diff_nmse'])}")
    L_ += ["", "## Every number of the item: raw | P | S", "",
           "| quantity | raw | P (all shifted) | S (ours shifted) |", "|---|---|---|---|"]
    def row(label, key, f=lambda x: x):
        L_.append(f"| {label} | " + " | ".join(str(f(Dg[c][key])) for c in CONV) + " |")
    row("Primary (own weights): class over the 26 outside settings", "own_counts")
    row("  by model family (better / settings)", "own_family")
    row("  settings not 'better'", "own_not_better")
    row("Stratified weighting: class", "strat_counts")
    row("  settings not 'better'", "strat_not_better")
    row("Kernel weighting: class", "kernel_counts")
    row("  settings not 'better'", "kernel_not_better")
    row("kADD-SHAP-5 on E, per weighting", "k5")
    row("  kADD-SHAP-5 settings not 'better'", "k5_nd")
    row("best@E (after the fact), outside", "best_counts")
    row("  best@E not 'better'", "best_not_better")
    row("best@E, inside settings", "best_inside")
    row("Error ratio best regression on E / hybrid, n <= 16", "best_small")
    row("  same, settings with verdict 'better'", "best_small_better")
    row("Error ratio best regression on E / hybrid, n >= 30", "best_large")
    row("Error ratio kADD-SHAP-3 (own) / hybrid, n <= 16", "k3_small")
    row("Error ratio kADD-SHAP-3 (own) / hybrid, n >= 30", "k3_large")
    row("Settings where K3 (= P3) has the lowest ratio (of 26)", "k3_lowest")
    row("  where another estimator is lower", "lowest_other")
    row("  margin by which that estimator is below K3 (median log ratios)", "lowest_other_margin")
    row("NHANES I xgb6: hybrid exact (nmse < 1e-16), of 30", "nhanes_exact")
    row("NHANES I xgb6: best ratio (lower bound)", "nhanes_best")
    row("Decomposition K3 (n <= 30 outside): settings", "dec_n")
    row("  coalition factor (own sample / on E)", "dec_coal")
    row("  further factor from the closed form (on E / hybrid)", "dec_est")
    row("  same, n <= 16 only", "dec_est16")
    row("  same, n = 30", "dec_est30")
    row("KS/O10/O5 worse on E than on own sample at n >= 30", "ks_odd_worse_on_E")
    row("Template: H(2,2) vs K3 on D(2,2), outside (better = H(2,2) more accurate)", "tmpl_counts_rule_view")
    row("  factor err(H(2,2)) / err(K3 on D22)", "tmpl_factor")
    row("  median log ratio range", "tmpl_med_range")
    row("  inside settings (29)", "tmpl_inside_bound")
    row("  recomputed minus stored E2/E3 K3-vs-H22 (largest, decades; stored is raw)", "tmpl_vs_stored", lambda x: f"{x:.3f}")
    for ref in A.REFERENCES:
        row(f"Reference {ref} vs hybrid (outside)", f"ref_{ref}")
    L_ += ["", "## Per estimator and weighting, outside settings: verdict counts and median log ratio range", "",
           "| method | raw | P | S |", "|---|---|---|---|"]
    for m in Dg["raw"]["per_method"].index:
        cells = []
        for c in CONV:
            pr = Dg[c]["per_method_range"]
            cells.append(f"{Dg[c]['per_method'].get(m, '–')}; {pr.loc[m, 'min']:+.2f} to {pr.loc[m, 'max']:+.2f}" if m in pr.index else "–")
        L_.append(f"| {m} | " + " | ".join(cells) + " |")
    L_ += ["", "## Deciding cells (E3)", "", "| cell | raw | P | S |", "|---|---|---|---|"]
    for k in Dg["raw"]["cells"]:
        L_.append(f"| {k} | " + " | ".join(Dg[c]["cells"][k] for c in CONV) + " |")
    L_ += ["", "## Inside the class (29 settings)", "", "Games exact (mean over seeds < 1e-16):", "",
           "| method | raw | P | S |", "|---|---|---|---|"]
    for m in Dg["raw"]["inside_exact"].index:
        L_.append(f"| {m} | " + " | ".join(str(Dg[c]["inside_exact"].get(m, "–")) for c in CONV) + " |")
    L_ += ["", "Verdicts of the hybrid against each regression on E, inside settings:", "",
           "| method | raw | P | S |", "|---|---|---|---|"]
    for m in Dg["raw"]["inside_verdicts"].index:
        L_.append(f"| {m} | " + " | ".join(str(Dg[c]["inside_verdicts"].get(m, "–")) for c in CONV) + " |")
    L_ += ["", "## Every verdict that changes against raw (`verdict_changes.csv`)", ""]
    if len(ch):
        for (c, out, rl), g in ch.groupby(["convention", "outside", "rounding_level"]):
            L_.append(f"* {c}, {'outside' if out else 'inside'}, {'two estimates equal to rounding (|median| < 1e-6 decades; the verdict is bootstrap noise of a zero difference)' if rl else 'substantive'}: {len(g)} changes: " + "; ".join(
                f"{r['study']} {r['dataset']} ({int(r['n'])}) {r['model']}, {r['comparison']}: {r['verdict_raw']} -> {r['verdict_shift']} "
                f"({r['med_raw']:+.3f} -> {r['med_shift']:+.3f})" for _, r in g.iterrows()))
    else:
        L_.append("* none")
    L_ += ["", "## Template at game level: shifted H(2,2) against K3 on D(2,2) (`template_games.csv`)", ""]
    for out, g in tg_s.groupby("outside"):
        L_.append(f"* {'outside' if out else 'inside'} ({len(g)} settings, {int(g.games.sum())} games): largest relative "
                  f"difference of nmse (games with nmse > 1e-12: {int(g.games_above_1e12.sum())}) {g3(g.max_rel_diff_nmse_above_1e12.max())}; "
                  f"largest |log10 ratio| (floor 1e-16) {g3(g.max_abs_log10_ratio.max())}; largest absolute difference "
                  f"{g3(g.max_abs_diff_nmse.max())}; largest |gap of K3| / |phi| {g3(g.max_k3_gap_over_norm.max())}")
    if tv is not None and len(tv):
        L_ += ["", "Values recomputed from the saved tables (`template_values.csv`, no model call):", ""]
        for out, g in tv.groupby("outside"):
            L_.append(f"* {'outside' if out else 'inside'}: {len(g)} games; max |shifted H(2,2) - K3| / max|phi| "
                      f"{g3(g.max_abs_value_diff_over_max_phi.max())} (raw H(2,2): {g3(g.max_abs_value_diff_raw_h22_over_max_phi.max())}); "
                      f"recomputed nmse vs stored: H(2,2) {g3(g.gate_h22_rel.max())}, K3 {g3(g.gate_k3_rel.max())} (relative)")
    if tr is not None and len(tr):
        L_ += ["", "Random games on D(2,2) (`template_random.csv`):", ""]
        for n, g in tr.groupby("n"):
            L_.append(f"* n = {n} (|D| = {int(g.size_D.iloc[0])}): max |shifted H(2,2) - K3 (shapiq)| / max|K3| {g3(g.max_abs_diff_over_max.max())} "
                      f"(raw H(2,2): {g3(g.max_abs_diff_raw_over_max.max())}); against K3 from the shared exact-efficiency "
                      f"solver: {g3(g.shared_solver_vs_shifted_h22.max())}; shapiq vs shared solver {g3(g.shapiq_vs_shared_solver.max())}")
    if len(dwd):
        L_ += ["", "## Split at 79 and 101 features with item D's own-sample rows (`decomposition_with_D.csv`, supplementary)", "",
               "| setting | estimator | convention | coalition factor | further factor from the closed form |", "|---|---|---|---|---|"]
        for _, r in dwd[dwd.outside.astype(bool)].sort_values(["dataset", "model", "estimator", "convention"]).iterrows():
            L_.append(f"| {r['dataset']} ({int(r['n'])}) {r['model']} | {r['estimator']} | {r['convention']} | "
                      f"{g3(10 ** r['coalition_set_part'])} | {g3(10 ** r['estimator_part'])} |")
    L_ += ["", "Files: `raw/`, `shift_P/`, `shift_S/` (the item's own outputs per convention), `gate_raw.csv`, "
           "`identity_check.csv`, `verdict_changes.csv`, `template_games.csv`, `template_settings.csv`, "
           "`decomposition_with_D.csv`, `template_values.csv`, `template_random.csv`.", ""]
    with open(os.path.join(OUT, "summary_shift.md"), "w") as fh:
        fh.write("\n".join(L_))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--values", action="store_true", help="recompute template values from the saved tables")
    ap.add_argument("--instances", type=int, default=30)
    a = ap.parse_args(argv)
    os.makedirs(OUT, exist_ok=True)
    df = load_accepted()
    raw_own = A.own_sample_rows([])
    mine = own_rows(False, [])
    assert raw_own.reset_index(drop=True).equals(mine[raw_own.columns].reset_index(drop=True)), "own-sample loader differs"
    T = {c: run_convention(df, c) for c in CONV}
    gate = gate_raw()
    gate.to_csv(os.path.join(OUT, "gate_raw.csv"), index=False)
    ident = identity_check(df)
    ident.to_csv(os.path.join(OUT, "identity_check.csv"), index=False)
    ch = verdict_changes(T)
    ch.to_csv(os.path.join(OUT, "verdict_changes.csv"), index=False)
    tg, tg_s = template_games(df)
    tg.to_csv(os.path.join(OUT, "template_games.csv"), index=False)
    tg_s.to_csv(os.path.join(OUT, "template_settings.csv"), index=False)
    dwd = decomposition_with_D(T)
    dwd.to_csv(os.path.join(OUT, "decomposition_with_D.csv"), index=False)
    tv = tr = None
    if a.values:
        tv = template_values(a.instances)
        tv.to_csv(os.path.join(OUT, "template_values.csv"), index=False)
        tr = template_random()
        tr.to_csv(os.path.join(OUT, "template_random.csv"), index=False)
    else:
        for name in ("template_values", "template_random"):
            p = os.path.join(OUT, f"{name}.csv")
            if os.path.exists(p):
                if name == "template_values":
                    tv = pd.read_csv(p)
                else:
                    tr = pd.read_csv(p)
    Dg = {c: digest(T[c]) for c in CONV}
    write_summary(T, Dg, gate, ident, ch, tg_s, dwd, tv, tr)
    print(gate.to_string())
    print(f"written to {rel(OUT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
