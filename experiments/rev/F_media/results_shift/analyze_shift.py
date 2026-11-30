#!/usr/bin/env python
"""Item F re-scored with the shift. Re-runnable; no model call.

    PYTHONPATH=experiments/vendor:experiments .venv/bin/python experiments/rev/F_media/results_shift/analyze_shift.py

The shift: phi_sh = phi_raw - gap/n, gap = sum(phi_raw) - (v(N) - v(empty)). It is an orthogonal projection,
so for any estimate sq_err_sh = sq_err_raw - gap^2/n (clipped at 0). Every stored row of item F carries
sq_err, efficiency_gap (= sum(estimate) - (v_grand - v_empty), written per call by common.run_call, so one
per seed and per budget), n and exact_norm_sq; the shifted error of every row follows from them:
nmse_sh = nmse - gap^2/(n |phi|^2), taken off the stored nmse column (item R's
``r_lib.nmse_sh_from_stored`` takes it off sq_err; both are reported in the identity check). Per-feature estimates (results/units/methods/*.json) are shifted
directly (``r_lib.shift``) for the ranking measures.

Three conventions, each run through the item's own ``analyze.analyze`` (same rows, same bootstrap seed and
order, same selection of the best baseline):
  raw : raw against raw; must reproduce results/ (F1) and results/f2/ (F2): the gate
  P   : primary, every estimator shifted (our rules, FFD-RD, every baseline); best baseline re-selected
  S   : secondary, our rules shifted (H(a,b), Simpson, hybrid); FFD-RD and the baselines as stored (raw)
Writes only into this folder (experiments/rev/F_media/results_shift/).
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import sys
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FDIR = os.path.dirname(HERE)
REV = os.path.dirname(FDIR)
sys.path.insert(0, FDIR)
import fcommon as F  # noqa: E402
import analyze as A  # noqa: E402

sys.path.insert(0, os.path.join(REV, "R_shift"))
import r_lib as R  # noqa: E402  (pure functions of item R: shift, error_record, nmse_sh_from_stored)

sys.path.insert(0, F.EXP)
import e2_summarize as S  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
OUT = HERE
OURS = ["hermite(1,1)", "hermite(2,1)", "hermite(2,2)", "hermite(3,2)", "simpson_oa", "hybrid"]
VARIANTS = ("raw", "P", "S")
VLABEL = {"raw": "raw (R gate)", "P": "shifted, all (P)", "S": "ours shifted, others raw (S)"}
BLOCKS = {"f1": dict(src=F.RESULTS, families=None, fams=["f1_image", "f1_text"]),
          "f2": dict(src=os.path.join(F.RESULTS, "f2"), families=["f2_image", "f2_text"], fams=["f2_image", "f2_text"])}
INPUTS = ("games.csv", "checks.csv", "validation.json")
GATE_FILES = ("cells.csv", "paired.csv", "primary.csv", "rule_vs_rule.csv", "curves.csv", "calls_to_target.csv",
              "recovery.csv", "pairs.csv", "check_calibration.csv", "seed_spread.csv", "noise_floor.csv",
              "adjusted_vs_raw.csv", "spectrum.csv")
RNG_SEED = A.RNG_SEED
ORIG_LOAD_JSON = A.load_json


def rel(p: str) -> str:
    return os.path.relpath(p, F.ROOT)


# =========================================================================== rows of one convention
def shifted_mask(df: pd.DataFrame, v: str) -> pd.Series:
    if v == "raw":
        return pd.Series(False, index=df.index)
    if v == "P":
        return pd.Series(True, index=df.index)
    return df.method.isin(OURS)


NEGLIGIBLE = 1e-9      # gap^2/n below this share of sq_err is under the rows' storage precision (10 decimals)


def nmse_sh_rows(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(shifted nmse by the identity, mask of rows where the correction is above storage precision). Rows
    whose correction is negligible (estimators that already add up: every baseline except SVARM, at
    rounding level) keep their stored nmse, so they are exactly unchanged.

    The correction is taken off the stored nmse column (the column analyze.py reads):
    nmse_sh = nmse - gap^2/(n |phi|^2). Taking it off sq_err/|phi|^2 instead (item R's
    nmse_sh_from_stored) mixes two columns that are each rounded to 10 decimals, which makes rows that
    do not change (RegressionMSR at 3,200) look changed by more than 1e-6 relative."""
    corr = d.efficiency_gap.astype(float).values ** 2 / d.n.astype(float).values
    sh = np.maximum(d.nmse.astype(float).values - corr / d.exact_norm_sq.astype(float).values, 0.0)
    real = corr > NEGLIGIBLE * d.sq_err.astype(float).values
    return np.where(real, sh, d.nmse.astype(float).values), real


def rows_variant(df: pd.DataFrame, v: str) -> pd.DataFrame:
    d = df.copy()
    sh, real = nmse_sh_rows(d)
    m = shifted_mask(d, v) & np.isfinite(d.nmse.astype(float)) & real
    d.loc[m, "nmse"] = sh[m.values]
    d.loc[m, "sq_err"] = (sh * d.exact_norm_sq.astype(float).values)[m.values]
    d.loc[m, "sqrt_nmse"] = np.sqrt(sh[m.values])
    return d


def make_loader(v: str):
    """analyze.load_json for one convention: methods units get shifted per-feature estimates."""
    def load(p):
        d = ORIG_LOAD_JSON(p)
        if v == "raw" or os.sep + "methods" + os.sep not in p:
            return d
        gi = d["ginfo"]
        v0, vN = float(gi["v_empty"]), float(gi["v_grand"])
        d["hybrid_raw"] = R.shift(np.asarray(d["hybrid_raw"], float), v0, vN)[0].tolist()
        if d.get("seed_spread"):
            d["seed_spread"] = {k: R.shift(np.asarray(e, float), v0, vN)[0].tolist() for k, e in d["seed_spread"].items()}
        if v == "P":
            d["baseline_estimates_at_hybrid_budget"] = {
                k: (R.shift(np.asarray(e, float), v0, vN)[0].tolist() if isinstance(e, list) else e)
                for k, e in d["baseline_estimates_at_hybrid_budget"].items()}
        return d
    return load


def run_variant(block: str, v: str, rows: pd.DataFrame) -> str:
    b = BLOCKS[block]
    out = os.path.join(OUT, f"{block}_{v}")
    os.makedirs(out, exist_ok=True)
    for f in INPUTS:
        shutil.copyfile(os.path.join(b["src"], f), os.path.join(out, f))
    F.write_csv_atomic(os.path.join(out, "all_rows.csv"), rows_variant(rows, v))
    A.load_json = make_loader(v)
    try:
        A.analyze(out, F.UNITS, b["families"], figure=False)
    finally:
        A.load_json = ORIG_LOAD_JSON
    for f in INPUTS + ("all_rows.csv",):                 # inputs are copies; the rows are rows_shift.csv
        os.remove(os.path.join(out, f))
    if v != "raw":                                       # labels written by analyze.py name raw values
        lab_h = "hybrid (shifted)"
        lab_b = "best baseline (shifted): " if v == "P" else "best baseline (raw): "
        p = os.path.join(out, "recovery.csv")
        rc = pd.read_csv(p)
        rc["estimator"] = rc.estimator.str.replace("hybrid (raw)", lab_h, regex=False) \
                                      .str.replace("best baseline: ", lab_b, regex=False)
        F.write_csv_atomic(p, rc)
        p = os.path.join(out, "summary.md")
        with open(p) as fh:
            txt = fh.read()
        txt = txt.replace("hybrid (raw)", lab_h).replace("best baseline: ", lab_b)
        txt = txt.replace("# Item F: results summary",
                          f"# Item F: results summary, convention {VLABEL[v]} (generated by "
                          f"results_shift/analyze_shift.py through analyze.py; 'hybrid' is the shifted hybrid)")
        F.write_text_atomic(p, txt)
    return out


# =========================================================================== gate
def compare_csv(a: str, b: str) -> dict:
    sa, sb = os.path.getsize(a) <= 1, os.path.getsize(b) <= 1
    if sa or sb:                                         # empty tables (e.g. no seed spread in F1)
        return dict(file=rel(b), rows_ours=0, rows_stored=0, max_abs=0.0, max_rel=0.0, text_mismatch=int(sa != sb))
    x, y = pd.read_csv(a), pd.read_csv(b)
    rec = dict(file=rel(b), rows_ours=len(x), rows_stored=len(y), max_abs=0.0, max_rel=0.0, text_mismatch=0)
    if x.shape != y.shape or list(x.columns) != list(y.columns):
        rec["text_mismatch"] = -1
        return rec
    for c in x.columns:
        if pd.api.types.is_numeric_dtype(x[c]) and pd.api.types.is_numeric_dtype(y[c]):
            u, w = x[c].astype(float).values, y[c].astype(float).values
            both = np.isnan(u) & np.isnan(w)
            if (np.isnan(u) ^ np.isnan(w)).any():
                rec["text_mismatch"] += int((np.isnan(u) ^ np.isnan(w)).sum())
            d = np.abs(u - w)[~both]
            if len(d):
                rec["max_abs"] = max(rec["max_abs"], float(np.nanmax(d)))
                rec["max_rel"] = max(rec["max_rel"], float(np.nanmax(d / np.maximum(np.abs(w[~both]), 1e-300))))
        else:
            u = x[c].astype(object).where(x[c].notna(), "").astype(str).values
            w = y[c].astype(object).where(y[c].notna(), "").astype(str).values
            rec["text_mismatch"] += int((u != w).sum())
    return rec


# =========================================================================== per-instance tables
def per_instance(rows: pd.DataFrame) -> pd.DataFrame:
    d = rows.copy()
    for c, val in S.NEW_COLUMNS.items():
        if c not in d.columns:
            d[c] = val
    d["status"] = d["status"].astype(str)
    d["warnings"] = d["warnings"].astype(object).where(d["warnings"].notna(), "").astype(str)
    d["valid"] = d.status.str.startswith("ok") & np.isfinite(d.nmse)
    pi = S.per_instance(d)
    pi["family"] = pi.dataset.map(A.family_of_row)
    return pi, d


def hybrid_and_baselines(pi: pd.DataFrame, fam: str):
    g = pi[pi.family == fam]
    h = g[(g.method == "hybrid") & (g.budget_tag == "hybrid")].set_index("instance").nmse
    B = g[(g.kind == "baseline") & (g.budget_tag == "hybrid")].pivot_table(index="instance", columns="method",
                                                                           values="nmse")
    return h.sort_index(), B.sort_index()


def extras(block: str, v: str, rows_v: pd.DataFrame, out: str) -> dict:
    """Numbers of the reports that analyze.py does not write: oracle per game, median over seeds, games
    above 20 %, baselines better per game, per-game table, F2 seed spread against the best baseline."""
    pi, d = per_instance(rows_v)
    prim = pd.read_csv(os.path.join(out, "primary.csv"))
    res = dict(per_game=[], fam={}, seeds=[])
    for fam in BLOCKS[block]["fams"]:
        h, B = hybrid_and_baselines(pi, fam)
        best = prim.set_index("family").loc[fam, "best_baseline"]
        orc = B.min(axis=1)
        orc_name = B.idxmin(axis=1)
        nb = (B.lt(h, axis=0)).sum(axis=1)
        c_or = S.compare(h, orc, np.random.default_rng(RNG_SEED))
        # robustness: the best baseline's per-game median over seeds in place of the mean
        bb = d[d.valid & (d.method == best) & (d.kind == "baseline")]
        bb = S.explode_tags(bb)
        bb = bb[(bb.budget_tag == "hybrid") & (bb.dataset.map(A.family_of_row) == fam)]
        med_seed = bb.groupby("instance").nmse.median()
        c_ms = S.compare(h, med_seed, np.random.default_rng(RNG_SEED))
        lr = np.log10(np.maximum(B[best], 1e-16) / np.maximum(h, 1e-16))
        big = h[np.sqrt(h) > 0.2].sort_values(ascending=False)
        res["fam"][fam] = dict(
            best=best, oracle_won=int((orc > h).sum()), oracle_lost=int((orc < h).sum()),
            oracle_med=c_or["median_log10_ratio"], oracle_lo=c_or["ci_lo"], oracle_hi=c_or["ci_hi"],
            medseed_med=c_ms["median_log10_ratio"], medseed_lo=c_ms["ci_lo"], medseed_hi=c_ms["ci_hi"],
            medseed_won=int(round(c_ms["frac_won"] * c_ms["n_pairs"])),
            won_games=" ".join(str(i) for i in h.index[lr > 0]),
            best_of_all=int((nb == 0).sum()), best_of_all_games=" ".join(str(i) for i in h.index[nb == 0]),
            above20=" ".join(f"{i} ({100 * np.sqrt(x):.1f} %)" for i, x in big.items()), n_above20=len(big),
            n_above_1e2=int((h > 1e-2).sum()))
        for i in h.index:
            res["per_game"].append(dict(block=block, convention=v, family=fam, instance=int(i), hybrid_nmse=h[i],
                                        hybrid_rel=np.sqrt(h[i]), best_baseline=best, best_nmse=B.loc[i, best],
                                        best_rel=np.sqrt(B.loc[i, best]), log10_best_over_hybrid=lr[i],
                                        oracle_baseline=orc_name[i], oracle_nmse=orc[i],
                                        log10_oracle_over_hybrid=np.log10(max(orc[i], 1e-16) / max(h[i], 1e-16)),
                                        n_baselines_better=int(nb[i]), n_baselines=int(B.loc[i].notna().sum())))
        if fam.startswith("f2"):                          # seed spread against the best baseline (seed mean)
            for i in h.index:
                m = ORIG_LOAD_JSON(os.path.join(F.UNITS, "methods", f"{F.game_stem(fam, int(i))}.json"))
                gi = m["ginfo"]
                n = int(gi["n"])
                phi = np.array([gi[f"phi_{k}"] for k in range(n)], float)
                v0, vN = float(gi["v_empty"]), float(gi["v_grand"])
                nm = []
                for s, e in sorted(m["seed_spread"].items(), key=lambda kv: int(kv[0])):
                    rec_ = R.error_record(np.asarray(e, float), phi, v0, vN)
                    nm.append(rec_["nmse"] if v == "raw" else rec_["nmse_sh"])
                nm = np.array(nm)
                res["seeds"].append(dict(block=block, convention=v, family=fam, instance=int(i), best_baseline=best,
                                         best_nmse=B.loc[i, best], seeds=len(nm),
                                         seeds_hybrid_better=int((nm < B.loc[i, best]).sum()),
                                         hybrid_min=nm.min(), hybrid_median=float(np.median(nm)), hybrid_max=nm.max()))
    return res


# =========================================================================== identity checks
def identity_checks(rows_all: pd.DataFrame) -> pd.DataFrame:
    """Direct shifted nmse (from the stored per-feature estimates) against the identity from the rows."""
    out = []
    r = rows_all.copy()
    r["nmse_sh_id"] = nmse_sh_rows(r)[0]                                   # path used by the analysis (nmse column)
    r["nmse_sh_id_sq"] = R.nmse_sh_from_stored(r.sq_err, r.efficiency_gap, r.n, r.exact_norm_sq)  # sq_err column
    hb =r.budget_tag.astype(str).str.split("|").apply(lambda l: "hybrid" in l)
    sel = r[((r.kind == "baseline") & hb) | ((r.method == "hybrid") & (r.budget_tag == "hybrid"))]
    key = {}
    for t in sel.itertuples():
        key[(t.family, int(t.instance), t.method, None if t.method == "hybrid" else int(t.seed))] = t
    lib_diff = []
    for f in sorted(glob.glob(os.path.join(F.UNITS, "methods", "*.json"))):
        m = ORIG_LOAD_JSON(f)
        gi = m["ginfo"]
        n = int(gi["n"])
        fam, inst = gi["family"], int(gi["instance"])
        phi = np.array([gi[f"phi_{k}"] for k in range(n)], float)
        v0, vN = float(gi["v_empty"]), float(gi["v_grand"])
        items = [("hybrid", None, m["hybrid_raw"])] + [(k.split("|")[0], int(k.split("|")[1]), e) for k, e in
                                                       m["baseline_estimates_at_hybrid_budget"].items()]
        for meth, seed, e in items:
            if not isinstance(e, list):
                continue
            t = key.get((fam, inst, meth, seed))
            if t is None or not np.isfinite(t.nmse):
                continue
            rec_ = R.error_record(np.asarray(e, float), phi, v0, vN)
            out.append(dict(family=fam, instance=inst, method=meth, seed=seed, nmse_raw_direct=rec_["nmse"],
                            nmse_raw_row=t.nmse, nmse_sh_direct=rec_["nmse_sh"], nmse_sh_identity=t.nmse_sh_id,
                            nmse_sh_identity_sq=t.nmse_sh_id_sq,
                            gap_direct=rec_["gap"], gap_row=t.efficiency_gap))
        lp = os.path.join(F.UNITS, "live", f"{F.game_stem(fam, inst)}.json")
        if os.path.exists(lp):
            lv = ORIG_LOAD_JSON(lp)
            sh = R.shift(np.asarray(m["hybrid_raw"], float), v0, vN)[0]
            lib_diff.append(dict(family=fam, instance=inst,
                                 max_abs_lib_values_minus_shifted_hybrid=float(np.max(np.abs(np.asarray(lv["library"]["values"]) - sh)))))
    o = pd.DataFrame(out)
    o["abs_diff_sh"] = np.abs(o.nmse_sh_direct - o.nmse_sh_identity)
    o["rel_diff_sh"] = o.abs_diff_sh / np.maximum(o.nmse_sh_direct, 1e-300)
    o["abs_diff_sh_sq"] = np.abs(o.nmse_sh_direct - o.nmse_sh_identity_sq)
    o["rel_diff_sh_sq"] = o.abs_diff_sh_sq / np.maximum(o.nmse_sh_direct, 1e-300)
    o["rel_diff_raw"] = np.abs(o.nmse_raw_direct - o.nmse_raw_row) / np.maximum(o.nmse_raw_row, 1e-300)
    o["abs_diff_gap"] = np.abs(o.gap_direct - o.gap_row)
    return o, pd.DataFrame(lib_diff)


def adjusted_check(rows_all: pd.DataFrame) -> pd.DataFrame:
    r = rows_all[(rows_all.method == "hybrid") & (rows_all.budget_tag == "hybrid")].copy()
    r["nmse_sh_id"] = nmse_sh_rows(r)[0]
    r["nmse_sh_id_sq"] = R.nmse_sh_from_stored(r.sq_err, r.efficiency_gap, r.n, r.exact_norm_sq)
    adj = pd.concat([pd.read_csv(os.path.join(BLOCKS[b]["src"], "adjusted_vs_raw.csv")) for b in BLOCKS])
    j = adj.merge(r[["family", "instance", "nmse_sh_id", "nmse_sh_id_sq"]], on=["family", "instance"])
    j["abs_diff"] = np.abs(j.nmse_adjusted - j.nmse_sh_id)
    j["rel_diff"] = j.abs_diff / j.nmse_adjusted
    j["rel_diff_sq"] = np.abs(j.nmse_adjusted - j.nmse_sh_id_sq) / j.nmse_adjusted
    return j


# =========================================================================== null features (exact, from the tables)
def null_features() -> pd.DataFrame:
    import importlib.util

    def by_path(name):                                   # the item's modules (experiments/ has a run_units too)
        spec = importlib.util.spec_from_file_location(f"fmedia_{name}", os.path.join(FDIR, f"{name}.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    EN, RU = by_path("enumeration"), by_path("run_units")
    out = []
    for fam in F.FAMILIES:
        n = F.FAMILIES[fam]["n"]
        games = pd.read_csv(os.path.join(F.RESULTS if fam.startswith("f1") else os.path.join(F.RESULTS, "f2"),
                                         "games.csv"))
        for gi in games[games.family == fam].itertuples():
            g = int(gi.instance)
            t, _ = EN.assemble(fam, g, F.UNITS, RU.v6_tolerance(fam, g))
            if t is None:
                out.append(dict(family=fam, instance=g, status="table not assembled"))
                continue
            scale = float(np.max(np.abs(t)))
            eff = []
            for i in range(n):
                a = t.reshape(-1, 2, 1 << i)
                eff.append(float(np.max(np.abs(a[:, 1, :] - a[:, 0, :]))) / scale)
            eff = np.array(eff)
            out.append(dict(family=fam, instance=g, status="ok", n_null=int((eff <= R.NULL_TOL).sum()),
                            smallest_max_marginal_rel=float(eff.min()), feature_of_smallest=int(eff.argmin())))
    return pd.DataFrame(out)


# =========================================================================== shift factors per method
def shift_factors(block: str, rows_all: pd.DataFrame) -> pd.DataFrame:
    rows = []
    rr = rows_all[rows_all.family.isin(BLOCKS[block]["fams"])]
    pr, _ = per_instance(rows_variant(rr, "raw"))
    ps, _ = per_instance(rows_variant(rr, "P"))
    k = ["family", "method", "budget_tag", "instance"]
    j = pr[k + ["nmse", "kind"]].merge(ps[k + ["nmse"]], on=k, suffixes=("_raw", "_sh"))
    j = j[((j.kind != "baseline") & (j.budget_tag == j.method)) | ((j.kind == "baseline") & (j.budget_tag == "hybrid"))]
    for (fam, meth), g in j.groupby(["family", "method"]):
        mr, ms = float(g.nmse_raw.median()), float(g.nmse_sh.median())
        rows.append(dict(family=fam, method=meth, kind=g.kind.iloc[0], budget_tag=g.budget_tag.iloc[0],
                         median_raw=mr, median_sh=ms, factor=max(mr, 1e-16) / max(ms, 1e-16),
                         median_per_game_factor=float(np.median(np.maximum(g.nmse_raw, 1e-16) /
                                                                np.maximum(g.nmse_sh, 1e-16))),
                         games_changed=int((np.abs(g.nmse_raw - g.nmse_sh) > 1e-6 * g.nmse_raw).sum()),
                         games=len(g)))
    return pd.DataFrame(rows)


# =========================================================================== interaction cards (live library)
def cards() -> pd.DataFrame:
    shapcub = F.use_live()
    fs = [os.path.join(F.ROOT, "examples", "showcase_text", "v2_qwen3.5-4b", "expl_main.shapcub.npz")] + \
        sorted(glob.glob(os.path.join(F.ROOT, "examples", "showcase_image", "expl_*.shapcub.npz")))
    out = []
    for f in fs:
        if not os.path.exists(f):
            continue
        e = shapcub.load(f)
        out.append(dict(file=rel(f), method=e.method, n=len(e.values), coalitions=int(e.n_evaluations),
                        adjust=bool(e.provenance.get("adjust", True)), efficiency_gap=float(e.efficiency_gap),
                        max_abs_values_minus_raw=float(np.max(np.abs(np.asarray(e.values) - np.asarray(e.raw_values)))),
                        max_abs_value=float(np.max(np.abs(e.values))),
                        pair_index_rule=str(e.pair_index_rule)))
    return pd.DataFrame(out)


# =========================================================================== summary
def pc(x):
    return f"{100 * np.sqrt(x):.1f} %" if np.isfinite(x) else "n/a"


def e(x, d=2):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not np.isfinite(x):
        return "n/a"
    return f"{x:.{d}e}" if (abs(x) < 1e-2 or abs(x) >= 1e3) else f"{x:.{d + 1}g}"


def ci(m, lo, hi, d=3):
    if not np.isfinite(lo):
        return f"{m:+.{d}f} (no interval)"
    return f"{m:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]"


def table(header, rows):
    L = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    L += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return L


def summary(dirs, ext, gate, ident, adj, libd, nulls, factors, cardt, rcheck, printed, changed_b, rg) -> str:
    L = ["# Item F re-scored with the shift (generated by `results_shift/analyze_shift.py`; do not edit)", "",
         "Shift: phi_sh = phi_raw - gap/n, gap = sum(phi_raw) - (v(N) - v(empty)); shifted squared error = raw "
         "minus gap^2/n (clipped at 0), from the stored columns of every row. Ratio: log10(nmse comparator / nmse "
         "hybrid), positive = hybrid more accurate; floor 1e-16; bootstrap 95 % interval of the median "
         "(2,000 resamples, seed 12345, the item's own `analyze.py`). Per game the baselines' nmse is the mean over "
         "their 3 seeds. Relative error = sqrt(nmse).", "",
         "Conventions: **raw** = raw against raw (gate, must equal the stored results); **P** (primary) = every "
         "estimator shifted, best baseline re-selected among the shifted baselines; **S** (secondary) = our rules "
         "(H(a,b), Simpson, hybrid) shifted, FFD-RD and baselines as stored (raw).", ""]
    # ---------------------------------------------------------------- gate
    L += ["## Gate: raw against raw", ""]
    gok = bool((gate.max_rel <= 1e-9).all() and (gate.text_mismatch == 0).all())
    L.append(f"Every file written by `analyze.py` from the raw rows equals the stored file: **{'yes' if gok else 'NO'}** "
             f"({len(gate)} files; largest relative difference {gate.max_rel.max():.1e}; text mismatches "
             f"{int(gate.text_mismatch.abs().sum())}). Details: `gate.csv`.")
    L += ["", "Raw numbers of the reports that `analyze.py` does not write, recomputed here (the interval of the "
          "per-game comparison in the image report came from its own bootstrap; this script uses the item's seed):", ""]
    L += table(["quantity", "printed", "recomputed (raw)"], printed) + [""]
    L += [f"Rows whose correction gap^2/n is below {NEGLIGIBLE:g} of their squared error (below the 10-decimal storage "
          "of the rows; every baseline that already adds up) keep their stored nmse exactly. Baselines whose error "
          "the shift changes (any budget; `baseline_change.csv`): " + changed_b + ". No other baseline changes "
          "at the stored precision.", ""]
    # ---------------------------------------------------------------- identity
    L += ["## Identity check", "",
          f"* Stored per-feature estimates at the hybrid's budget (hybrid and 13 baselines x 3 seeds, {len(ident)} "
          f"estimates, all four families): direct shifted nmse against the identity from the rows: largest absolute "
          f"difference {ident.abs_diff_sh.max():.1e}, largest relative {ident.rel_diff_sh.max():.1e} (identity taken "
          f"off the stored nmse column, as the analysis does); taken off sq_err/|phi|^2 instead: "
          f"{ident.abs_diff_sh_sq.max():.1e}, relative {ident.rel_diff_sh_sq.max():.1e}. Both are rounding: the rows are "
          f"stored to 10 decimals, and the raw nmse recomputed from the estimates differs from the stored one by up to "
          f"relative {ident.rel_diff_raw.max():.1e}; gap direct against row: {ident.abs_diff_gap.max():.1e}.",
          f"* The library's returned values (`adjusted_vs_raw.csv`, {len(adj)} games) against the identity for the "
          f"hybrid: largest absolute difference {adj.abs_diff.max():.1e}, relative {adj.rel_diff.max():.1e} "
          f"(sq_err path: relative {adj.rel_diff_sq.max():.1e}).",
          f"* The live library's values against the shifted frozen hybrid, per feature: largest absolute difference "
          f"{libd.max_abs_lib_values_minus_shifted_hybrid.max():.1e} ({len(libd)} games).", ""]
    if rg is not None and len(rg):
        L += [f"* Item R, per game (`R_shift/results/games.csv`, block F: {rg.attrs.get('rows_R', len(rg))} rows, F1 only, "
              f"7 rules x 60 games; matched {len(rg)}): largest |nmse_sh(R) - nmse_sh(here)| {rg.abs_diff_sh.max():.1e} "
              f"(relative {rg.rel_diff_sh.max():.1e}); raw nmse {rg.abs_diff_raw.max():.1e}. Details: `r_games_check.csv`.", ""]
    if rcheck is not None and len(rcheck):
        L += ["Cross-check against item R (`R_shift/results/settings.csv`, rows F__f1_*; R injected direct values):", ""]
        L += table(["family", "quantity", "item R", "this script (P / S)"], rcheck)
        L += [""]
    # ---------------------------------------------------------------- per family
    for block in ("f1", "f2"):
        for fam in BLOCKS[block]["fams"]:
            lab = F.FAMILY_LABEL[fam]
            P = {v: pd.read_csv(os.path.join(dirs[(block, v)], "primary.csv")).set_index("family").loc[fam] for v in VARIANTS}
            X = {v: ext[(block, v)]["fam"][fam] for v in VARIANTS}
            L += [f"## {lab}", "", "### Primary: hybrid against the best baseline at the hybrid's budget", ""]
            rows = []

            def row(name, f):
                rows.append([name] + [f(v) for v in VARIANTS])
            row("best baseline (selected by the item's rule)", lambda v: P[v].best_baseline)
            row("budget (coalitions)", lambda v: int(P[v].hybrid_budget))
            row("hybrid median nmse (relative error)", lambda v: f"{e(P[v].hybrid_median_nmse)} ({pc(P[v].hybrid_median_nmse)})")
            row("best baseline median nmse (relative error)", lambda v: f"{e(P[v].best_median_nmse)} ({pc(P[v].best_median_nmse)})")
            row("median log10(nmse_best / nmse_hybrid) [95 % CI]", lambda v: ci(P[v].median_log10_best_over_hybrid, P[v].ci_lo, P[v].ci_hi))
            row("same, floor 1e-12", lambda v: f"{P[v].sensitivity_floor_1e12:+.3f}")
            row("games won / tied / lost", lambda v: f"{round(P[v].frac_won * P[v].games)} / {round(P[v].frac_tied * P[v].games)} / {round(P[v].frac_lost * P[v].games)} of {P[v].games}")
            row("games won (numbers)", lambda v: X[v]["won_games"] or "none")
            row("sign test p (Holm)", lambda v: e(P[v].sign_p_holm))
            row("verdict", lambda v: P[v].verdict)
            row("best baseline: median over seeds instead of mean [CI], won", lambda v: f"{ci(X[v]['medseed_med'], X[v]['medseed_lo'], X[v]['medseed_hi'], 2)}, {X[v]['medseed_won']}")
            row("against the best baseline of each game: won / lost; median [CI]", lambda v: f"{X[v]['oracle_won']} / {X[v]['oracle_lost']}; {ci(X[v]['oracle_med'], X[v]['oracle_lo'], X[v]['oracle_hi'], 2)}")
            row("games where the hybrid beats all 13 baselines", lambda v: f"{X[v]['best_of_all']} ({X[v]['best_of_all_games'] or 'none'})")
            row("games with hybrid relative error above 20 %", lambda v: f"{X[v]['n_above20']}: {X[v]['above20'] or 'none'}")
            row("games with hybrid nmse above 1e-2", lambda v: X[v]["n_above_1e2"])
            L += table(["quantity"] + [VLABEL[v] for v in VARIANTS], rows) + [""]
            # ranking and pairwise against every baseline
            L += ["### Ranking at the hybrid's budget (median over games of the seed-mean nmse) and games won by the hybrid against each", ""]
            rk = {}
            for v in VARIANTS:
                c = pd.read_csv(os.path.join(dirs[(block, v)], "cells.csv"))
                c = c[(c.family == fam) & (c.budget_tag == "hybrid")].sort_values("median_nmse")
                p = pd.read_csv(os.path.join(dirs[(block, v)], "paired.csv"))
                p = p[(p.family == fam) & (p.rule == "hybrid") & ~p.is_best & ~p.is_fixed].set_index("baseline")
                rk[v] = (c, p)
            meths = list(rk["P"][0].method)
            rows = []
            for m_ in meths:
                r_ = [m_]
                for v in VARIANTS:
                    c, p = rk[v]
                    cc = c.set_index("method")
                    pos = list(c.method).index(m_) + 1
                    s = f"{pos}. {e(cc.loc[m_, 'median_nmse'])}"
                    if m_ in p.index:
                        q = p.loc[m_]
                        s += f"; won {round(q.frac_won * q.n_pairs)}/{int(q.n_pairs)}, {q.median_log10_ratio:+.2f}"
                    r_.append(s)
                rows.append(r_)
            L += table(["estimator"] + [VLABEL[v] + ": rank. median nmse; hybrid won, median log ratio" for v in VARIANTS], rows) + [""]
            # other rules
            L += ["### The other rules against the hybrid, each at its own budget", ""]
            rows = []
            rv = {v: pd.read_csv(os.path.join(dirs[(block, v)], "rule_vs_rule.csv")) for v in VARIANTS}
            for comp in ("hermite(2,2)", "simpson_oa", "ffd_rd"):
                r_ = [comp]
                for v in VARIANTS:
                    q = rv[v][(rv[v].family == fam) & (rv[v].comparator == comp)]
                    if not len(q):
                        r_.append("n/a")
                        continue
                    q = q.iloc[0]
                    r_.append(f"{int(q.comparator_budget)}: {e(q.base_median_nmse)} vs hybrid {e(q.rule_median_nmse)}; "
                              f"{ci(q.median_log10_ratio, q.ci_lo, q.ci_hi, 2)}; hybrid better on {round(q.frac_won * q.n_pairs)}/{int(q.n_pairs)}")
                rows.append(r_)
            L += table(["rule"] + [VLABEL[v] for v in VARIANTS], rows) + [""]
            # calls to target
            L += ["### Target reached (median nmse at or below 1e-2 = 10 % and 1e-3 = 3.2 %; calls = median distinct coalitions)", ""]
            ct = {v: pd.read_csv(os.path.join(dirs[(block, v)], "calls_to_target.csv")) for v in VARIANTS}
            rows = []
            for m_ in sorted(set(ct["raw"][ct["raw"].family == fam].method)):
                r_ = [m_]
                for v in VARIANTS:
                    q = ct[v][(ct[v].family == fam) & (ct[v].method == m_)].set_index("target")
                    r_.append(" / ".join(("no" if q.loc[t, "censored"] else f"{q.loc[t, 'calls']:.0f}") for t in (1e-2, 1e-3)))
                rows.append(r_)
            L += table(["method"] + [VLABEL[v] + " (10 % / 3.2 %)" for v in VARIANTS], rows) + [""]
            # recovery
            L += ["### Ranking of the features (per game; the hybrid's seed is the game number; baseline: 3 seeds)", ""]
            rows = []
            rawrec = pd.read_csv(os.path.join(dirs[(block, "raw")], "recovery.csv"))
            hr = rawrec[(rawrec.family == fam) & (rawrec.estimator == "hybrid (raw)")].set_index("instance")
            for v in VARIANTS:
                rc = pd.read_csv(os.path.join(dirs[(block, v)], "recovery.csv"))
                rc = rc[rc.family == fam]
                for est, g in rc.groupby("estimator"):
                    if est == "library adjusted values" and v != "raw":
                        continue
                    miss = g[~g.top_player_same.astype(bool)]
                    t3 = g[g.top3_overlap < 3]
                    rows.append([VLABEL[v], est, f"{int(g.top_player_same.astype(bool).sum())}/{len(g)}",
                                 f"{g.top3_overlap.median():.0f} / {g.top3_overlap.mean():.2f}",
                                 f"{g.spearman.median():.3f}", f"{g.sign_agreement.mean():.3f}",
                                 ", ".join(f"g{int(a)}" + ("" if est.startswith("hybrid") or est.startswith("library") else f"s{int(s)}")
                                           for a, s in zip(miss.instance, miss.seed)) or "none",
                                 ", ".join(f"g{int(a)}:{int(o)}" for a, o in zip(t3.instance, t3.top3_overlap)) or "none"])
                if v != "raw":
                    hs = rc[rc.estimator == "hybrid (shifted)"].set_index("instance")
                    dsp = float(np.max(np.abs(hs.spearman - hr.spearman.reindex(hs.index))))
                    rows.append([VLABEL[v], "check: |Spearman shifted - raw| (hybrid), largest", f"{dsp:.1e}", "", "", "", "", ""])
            L += table(["convention", "estimator", "top feature right", "top-3 overlap median / mean", "Spearman median",
                        "sign agreement on large values (mean)", "top feature missed", "top-3 overlap below 3"], rows) + [""]
            # library check
            L += ["### Library check (S1): games with hybrid nmse above 1e-2, all warned?", ""]
            rows = []
            for v in VARIANTS:
                s1 = pd.read_csv(os.path.join(dirs[(block, v)], "check_calibration.csv"))
                s1 = s1[s1.family == fam]
                rows.append([VLABEL[v], int(s1.inaccurate.sum()), int((s1.verdict_class != "no_warning").sum()),
                             int(((s1.verdict_class == "no_warning") & s1.inaccurate).sum())])
            L += table(["convention", "games above 1e-2", "games warned", "inaccurate and not warned"], rows) + [""]
            if fam.startswith("f2"):
                L += ["### Per game (relative error, nmse in parentheses)", ""]
                pg = pd.DataFrame([r for v in VARIANTS for r in ext[(block, v)]["per_game"] if r["family"] == fam])
                rows = []
                for i in sorted(pg.instance.unique()):
                    r_ = [str(i)]
                    for v in VARIANTS:
                        q = pg[(pg.instance == i) & (pg.convention == v)].iloc[0]
                        r_.append(f"hybrid {pc(q.hybrid_nmse)} ({e(q.hybrid_nmse)}); {q.best_baseline} {pc(q.best_nmse)} "
                                  f"({e(q.best_nmse)}); {q.log10_best_over_hybrid:+.2f}; best of game {q.oracle_baseline} "
                                  f"{e(q.oracle_nmse)} ({q.log10_oracle_over_hybrid:+.2f}); {q.n_baselines_better} of "
                                  f"{q.n_baselines} baselines better")
                    rows.append(r_)
                L += table(["game"] + [VLABEL[v] for v in VARIANTS], rows) + [""]
                sd = pd.DataFrame([r for v in VARIANTS for r in ext[(block, v)]["seeds"] if r["family"] == fam])
                rows = [[VLABEL[v], ", ".join(f"g{int(a)}: {int(b)}/{int(c)}" for a, b, c in
                                              sd[sd.convention == v][["instance", "seeds_hybrid_better", "seeds"]].values),
                         ", ".join(f"g{int(a)}: {e(lo)} to {e(hi)}" for a, lo, hi in
                                   sd[sd.convention == v][["instance", "hybrid_min", "hybrid_max"]].values)] for v in VARIANTS]
                L += ["Seed spread (30 array seeds of the hybrid) against the best baseline's seed mean:", ""]
                L += table(["convention", "seeds on which the hybrid is more accurate", "range of the hybrid's nmse"], rows) + [""]
    # ---------------------------------------------------------------- unchanged by construction
    L += ["## What the shift does not change", ""]
    same = []
    for block in ("f1", "f2"):
        a = pd.read_csv(os.path.join(dirs[(block, "raw")], "pairs.csv"))
        for v in ("P", "S"):
            b = pd.read_csv(os.path.join(dirs[(block, v)], "pairs.csv"))
            same.append(a.equals(b))
    L += [f"* Pair index and shapiq pair estimators: `pairs.csv` identical in all conventions: {all(same)}. The library's "
          "pair index is computed from the coalition values alone (`shapcub/interactions.compute`: projected Simpson "
          "pair tables corrected to exact row sums c - a); `explanation.build_explanation` applies the shift to "
          "`values` only and passes `q.pair_index` unchanged. The shapiq estimators are not shifted.",
          "* Rank correlation of the shifted values with the exact values equals the raw one (a common additive constant "
          "keeps the order of the signed values); see the check rows above. Ranking by absolute value (top feature, "
          "top three) and the signs of values can change."]
    L += ["* Interaction cards of the paper (Section 8.2; files below): computed by enumeration of all coalitions, so "
          "the values printed on them are exact Shapley values. The stored values are the library's adjusted (shifted) "
          "values, but the gap is rounding only, so raw and shifted agree to the last digits:", ""]
    L += table(["file", "method", "n", "coalitions", "adjust", "gap", "max |values - raw|", "pair index"],
               [[r.file, r.method, r.n, r.coalitions, r.adjust, f"{r.efficiency_gap:.1e}", f"{r.max_abs_values_minus_raw:.1e}",
                 r.pair_index_rule] for r in cardt.itertuples()]) + [""]
    # ---------------------------------------------------------------- null features
    ok = nulls[nulls.status == "ok"]
    L += ["## Features without effect", "",
          f"Exact check on all {len(ok)} tables (v(S + i) = v(S) for every S, to 1e-12 of max |v|): "
          f"{int(ok.n_null.sum())} null features. Smallest largest-marginal of any feature, relative to max |v|, per family: " +
          "; ".join(f"{F.FAMILY_LABEL[f]} {g.smallest_max_marginal_rel.min():.1e}" for f, g in ok.groupby("family")) +
          ". So on these games the shift moves no feature without effect away from zero.", ""]
    # ---------------------------------------------------------------- shift factors
    L += ["## How much the shift helps each method (median nmse raw / median nmse shifted; rules at their own budget, "
          "baselines at the hybrid's)", ""]
    rows = []
    for fam, g in factors.groupby("family"):
        for r in g.sort_values("factor", ascending=False).itertuples():
            if r.games_changed > 0 or r.method in OURS + ["ffd_rd"]:
                rows.append([F.FAMILY_LABEL[fam], r.method, e(r.median_raw), e(r.median_sh), f"{r.factor:.2f}",
                             f"{r.median_per_game_factor:.2f}", f"{r.games_changed}/{r.games}"])
    L += table(["family", "method", "median raw", "median shifted", "factor of medians", "median per-game factor",
                "games changed"], rows)
    L += ["", "Baselines not listed have factor 1 (they already add up to v(N) - v(empty)).", ""]
    return "\n".join(L) + "\n"


def printed_checks(ext) -> list:
    """Raw numbers of the reports of the image games and of F2 that analyze.py does not write,
    recomputed here (gate to the printed precision)."""
    X = {f: ext[(b, "raw")]["fam"][f] for b in BLOCKS for f in BLOCKS[b]["fams"]}
    pg = pd.DataFrame([r for b in BLOCKS for r in ext[(b, "raw")]["per_game"]])
    sd = pd.DataFrame([r for b in ("f2",) for r in ext[(b, "raw")]["seeds"]])
    x = X["f1_image"]
    out = [("F1-image, best baseline per game: won, median [CI]", "5 of 30, -0.32 [-0.49, -0.17]",
            f"{x['oracle_won']} of 30, {ci(x['oracle_med'], x['oracle_lo'], x['oracle_hi'], 2)}"),
           ("F1-image, median over seeds: median [CI], won", "-0.23 [-0.37, -0.06], 8 of 30",
            f"{ci(x['medseed_med'], x['medseed_lo'], x['medseed_hi'], 2)}, {x['medseed_won']} of 30"),
           ("F1-image, games above 20 %", "7: 24 (44 %), 6, 1, 25, 4, 10, 0", f"{x['n_above20']}: {x['above20']}"),
           ("F2, best baseline per game: won", "2 of 6 images, 0 of 3 texts",
            f"{X['f2_image']['oracle_won']} of 6, {X['f2_text']['oracle_won']} of 3"),
           ("F2, best of all estimators", "2 of 9 (images 1 and 3)",
            f"{X['f2_image']['best_of_all'] + X['f2_text']['best_of_all']} of 9 (images {X['f2_image']['best_of_all_games']}; "
            f"texts {X['f2_text']['best_of_all_games'] or 'none'})"),
           ("F2, baselines better than the hybrid per game", "10, 0, 3, 0, 4, 8; 8, 3, 7",
            ", ".join(str(int(v)) for v in pg[pg.family == "f2_image"].sort_values("instance").n_baselines_better) + "; " +
            ", ".join(str(int(v)) for v in pg[pg.family == "f2_text"].sort_values("instance").n_baselines_better)),
           ("F2, seeds on which the hybrid beats RegressionMSR", "0, 22, 28, 30, 0, 0; 0, 1, 30",
            ", ".join(str(int(v)) for v in sd[sd.family == "f2_image"].seeds_hybrid_better) + "; " +
            ", ".join(str(int(v)) for v in sd[sd.family == "f2_text"].seeds_hybrid_better))]
    return [list(r) for r in out]


def r_crosscheck(dirs) -> list:
    p = os.path.join(REV, "R_shift", "results", "settings.csv")
    if not os.path.exists(p):
        return []
    st = pd.read_csv(p)
    out = []
    for fam in ("f1_image", "f1_text"):
        r = st[st.key == f"F__{fam}"]
        if not len(r):
            continue
        r = r.iloc[0]
        pp = pd.read_csv(os.path.join(dirs[("f1", "P")], "primary.csv")).set_index("family").loc[fam]
        ps = pd.read_csv(os.path.join(dirs[("f1", "S")], "primary.csv")).set_index("family").loc[fam]
        out.append([F.FAMILY_LABEL[fam], "P: best, median [CI], won",
                    f"{r.best_sh}, {ci(r.lr_sh, r.lo_sh, r.hi_sh)}, {int(r.won_sh)}",
                    f"{pp.best_baseline}, {ci(pp.median_log10_best_over_hybrid, pp.ci_lo, pp.ci_hi)}, {round(pp.frac_won * pp.games)}"])
        out.append([F.FAMILY_LABEL[fam], "S: median log ratio, verdict", f"{r.lr_shhyb_vs_rawbest:+.3f}, {r.verdict_shhyb_vs_rawbest}",
                    f"{ps.median_log10_best_over_hybrid:+.3f}, {ps.verdict}"])
    return out


def r_games_check(rows_all: pd.DataFrame) -> pd.DataFrame:
    """Per game and rule: item R's results/games.csv (block F, F1 only) against this script's rows."""
    p = os.path.join(REV, "R_shift", "results", "games.csv")
    if not os.path.exists(p):
        return pd.DataFrame()
    rg = pd.read_csv(p, low_memory=False)
    rg = rg[rg.block == "F"][["dataset", "instance", "method", "budget", "nmse", "nmse_sh", "gap"]]
    r = rows_all[(rows_all.kind != "baseline") & (rows_all.method == rows_all.budget_tag)].copy()
    r["nmse_sh_here"] = nmse_sh_rows(r)[0]
    j = rg.merge(r[["family", "instance", "method", "budget", "nmse", "nmse_sh_here", "efficiency_gap"]],
                 left_on=["dataset", "instance", "method", "budget"], right_on=["family", "instance", "method", "budget"],
                 suffixes=("_R", "_here"))
    j["abs_diff_sh"] = np.abs(j.nmse_sh - j.nmse_sh_here)
    j["rel_diff_sh"] = j.abs_diff_sh / np.maximum(j.nmse_sh, 1e-300)
    j["abs_diff_raw"] = np.abs(j.nmse_R - j.nmse_here)
    j.attrs["rows_R"] = len(rg)
    return j


def baseline_change(rs: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    """Which baselines the shift changes, under two thresholds, and by how much at the hybrid's budget."""
    b = rs[(rs.kind == "baseline") & np.isfinite(rs.nmse_raw)]
    out = []
    for m, x in b.groupby("method"):
        dec = int((x.nmse_sh.round(10) != x.nmse_raw.round(10)).sum())
        rel = int((np.abs(x.nmse_raw - x.nmse_sh) > 1e-6 * x.nmse_raw).sum())
        if dec == 0 and rel == 0:
            continue
        hb = x.budget_tag.astype(str).str.split("|").apply(lambda l: "hybrid" in l)
        for fam, g in x[hb].groupby("family"):
            pg = g.groupby("instance")[["nmse_raw", "nmse_sh"]].mean()
            out.append(dict(method=m, rows=len(x), changed_at_10_decimals=dec, changed_above_1e6_relative=rel,
                            family=fam, median_row_change_at_hybrid_budget=float(((g.nmse_raw - g.nmse_sh) / g.nmse_raw).median()),
                            median_nmse_change_at_hybrid_budget=float(1 - pg.nmse_sh.median() / pg.nmse_raw.median())))
    t = pd.DataFrame(out)
    if not len(t):
        return "none", t
    s = []
    for m, g in t.groupby("method"):
        s.append(f"{m}: {g.changed_at_10_decimals.iloc[0]} of {g.rows.iloc[0]} rows change at the 10 stored decimals, "
                 f"{g.changed_above_1e6_relative.iloc[0]} by more than 1e-6 relative; at the hybrid's budget the median "
                 f"change per row is {100 * g.median_row_change_at_hybrid_budget.min():.1f}-"
                 f"{100 * g.median_row_change_at_hybrid_budget.max():.1f} % and the change of the median nmse "
                 f"{100 * g.median_nmse_change_at_hybrid_budget.min():.1f}-{100 * g.median_nmse_change_at_hybrid_budget.max():.1f} % "
                 f"(by family: " + ", ".join(f"{F.FAMILY_LABEL[r.family]} {100 * r.median_row_change_at_hybrid_budget:.2f} / "
                                              f"{100 * r.median_nmse_change_at_hybrid_budget:.2f} %" for r in g.itertuples()) + ")")
    return "; ".join(s), t


# =========================================================================== main
def main() -> int:
    rows_all, dirs, ext, gate = [], {}, {}, []
    for block, b in BLOCKS.items():
        rows = pd.read_csv(os.path.join(b["src"], "all_rows.csv"), low_memory=False)
        rows_all.append(rows)
        for v in VARIANTS:
            out = run_variant(block, v, rows)
            dirs[(block, v)] = out
            ext[(block, v)] = extras(block, v, rows_variant(rows, v), out)
        for f in GATE_FILES:
            a, s = os.path.join(dirs[(block, "raw")], f), os.path.join(b["src"], f)
            if os.path.exists(a) and os.path.exists(s):
                gate.append(compare_csv(a, s))
    rows_all = pd.concat(rows_all, ignore_index=True)
    gate = pd.DataFrame(gate)
    F.write_csv_atomic(os.path.join(OUT, "gate.csv"), gate)
    # compact record of the re-scored rows
    rs = rows_all[["family", "dataset", "instance", "kind", "method", "budget_tag", "budget", "seed", "n", "status",
                   "n_distinct", "nmse", "efficiency_gap", "exact_norm_sq", "sq_err"]].rename(columns={"nmse": "nmse_raw"})
    rs["nmse_sh"], rs["shift_applied"] = nmse_sh_rows(rs.rename(columns={"nmse_raw": "nmse"}))
    rs.loc[~np.isfinite(rs.nmse_raw), "nmse_sh"] = np.nan
    rs["gap_share_of_sq_err"] = rs.efficiency_gap ** 2 / rs.n / rs.sq_err
    F.write_csv_atomic(os.path.join(OUT, "rows_shift.csv"), rs)
    F.write_csv_atomic(os.path.join(OUT, "per_game.csv"),
                       pd.DataFrame([r for k in ext for r in ext[k]["per_game"]]))
    F.write_csv_atomic(os.path.join(OUT, "f2_seed_spread_vs_best.csv"),
                       pd.DataFrame([r for k in ext for r in ext[k]["seeds"]]))
    F.write_csv_atomic(os.path.join(OUT, "family_extras.csv"),
                       pd.DataFrame([dict(block=k[0], convention=k[1], family=f, **x) for k in ext for f, x in ext[k]["fam"].items()]))
    ident, libd = identity_checks(rows_all)
    F.write_csv_atomic(os.path.join(OUT, "identity_check.csv"), ident)
    adj = adjusted_check(rows_all)
    F.write_csv_atomic(os.path.join(OUT, "identity_adjusted_vs_rows.csv"), adj)
    factors = pd.concat([shift_factors(b, rows_all) for b in BLOCKS], ignore_index=True)
    F.write_csv_atomic(os.path.join(OUT, "shift_factors.csv"), factors)
    nulls = null_features()
    F.write_csv_atomic(os.path.join(OUT, "null_features.csv"), nulls)
    rcheck = r_crosscheck(dirs)
    cardt = cards()                                        # imports the live library last
    if len(cardt):
        F.write_csv_atomic(os.path.join(OUT, "cards.csv"), cardt)
    elif os.path.exists(os.path.join(OUT, "cards.csv")):  # the saved explanations are not distributed
        cardt = pd.read_csv(os.path.join(OUT, "cards.csv"))
    changed_b, bch = baseline_change(rs)
    F.write_csv_atomic(os.path.join(OUT, "baseline_change.csv"), bch)
    rg = r_games_check(rows_all)
    if len(rg):
        F.write_csv_atomic(os.path.join(OUT, "r_games_check.csv"), rg)
    F.write_text_atomic(os.path.join(OUT, "summary_shift.md"),
                        summary(dirs, ext, gate, ident, adj, libd, nulls, factors, cardt, rcheck,
                                printed_checks(ext), changed_b, rg))
    print(gate.to_string())
    print(f"analyze_shift: written to {rel(OUT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
