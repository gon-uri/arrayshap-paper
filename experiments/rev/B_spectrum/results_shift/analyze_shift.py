"""Item B re-scored with the shift.

    PYTHONPATH=experiments/vendor:experiments OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        .venv/bin/python experiments/rev/B_spectrum/results_shift/analyze_shift.py [--reuse-tables]

The hybrid is defined with the shift: phi_sh = phi_raw - gap/n, gap = sum(phi_raw) - (v(N) - v(empty)).
The shift is the orthogonal projection P (removal of the mean over the features) applied to the error vector, so
the hybrid's error err = Q + A (quadrature part + array part, item B) becomes P err = P Q + P A and

    |P Q|^2 = |Q|^2 - (sum Q)^2 / n,   |P A|^2 = |A|^2 - (sum A)^2 / n,   2 PQ.PA = 2 Q.A - 2 (sum Q)(sum A) / n.

Item B's stored rows ``hybrid``, ``hybrid:exact_midpoint`` (= Q) and ``hybrid:exact_quadrature`` (= A) each carry
sq_err and efficiency_gap = sum(phi + e) - (v(N) - v(empty)) (= sum e up to rounding), so every shifted number of
the decomposition follows from stored rows (identity, clipped at 0).  On the 1,200 games with a saved table the
vectors Q, A are recomputed from the table (no model call) as a direct check, and the per-order array parts, the
flip expectation (addendum) and item S2's additional diagnostic are recomputed there.

Comparison conventions:
  (P) primary, "all shifted": hybrid and every baseline shifted (stored E2/E3 rows through the identity; item R's
      code), best baseline re-selected among shifted baselines by e2_summarize.paired_table.
  (S) secondary, "hybrid shifted, baselines as stored": shifted hybrid against the stored raw baselines.
  (R) gate, "raw against raw": must reproduce item B's results/ (settings.csv, table_decomposition.csv,
      correlations.csv, primary.json, addendum_flips.*) and S2's diag_by_class.csv.

Reads only; writes only into this folder.  Imports B's analyze.py and addendum_flips.py, item R's analyze.py and
r_lib.py, item S2's s2_lib.py and analyze.py.  No model call: tables are looked up; the S2 diagnostic's hybrid calls
run the frozen library on the saved tables (E3.LookupGame).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))           # experiments/rev/B_spectrum/results_shift
B_DIR = os.path.dirname(HERE)
REV = os.path.dirname(B_DIR)
B_RES = os.path.join(B_DIR, "results")
R_DIR = os.path.join(REV, "R_shift")
S2_DIR = os.path.join(REV, "S2_array_sensitivity")
sys.path.insert(0, B_DIR)
import spectrum_lib as L  # noqa: E402  (puts experiments/ and experiments/vendor first)
import addendum_flips as AF  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def _load(name: str, path: str):
    d = os.path.dirname(path)
    if d not in sys.path:
        sys.path.insert(0, d)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


BA = _load("b_analyze", os.path.join(B_DIR, "analyze.py"))
RA = _load("r_analyze", os.path.join(R_DIR, "analyze.py"))        # imports r_lib, s2_lib, e2_summarize
S2A = _load("s2_analyze", os.path.join(S2_DIR, "analyze.py"))
R = RA.R
S2L = R.S2
ES = RA.S                                                         # e2_summarize

warnings.filterwarnings("ignore", category=RuntimeWarning)
ROOT = os.path.dirname(L.EXP)
OUT = HERE
FLOOR = BA.FLOOR
SEED = RA.SEED                        # 12345, the benchmarks' bootstrap seed
OFF = BA.OFF_CLASSES
IN_CLASS = BA.IN_CLASS
K16 = 256.0 / 225.0
TABLE_CSV = os.path.join(OUT, "games_tables.csv")
SHIFT_DEC_COLS = ["nmse", "sqrt_nmse", "q", "a", "x", "qs", "as", "xs", "QF", "a_5", "a_6", "a_ge7"]


def rel(p: str) -> str:
    return os.path.relpath(p, ROOT)


# =========================================================================== (1) shifted decomposition from stored rows
def shifted_decomp(dec: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """Per game: gaps of err, Q, A from B's stored rows and the shifted q, a, x, nmse by the identity (clipped)."""
    key = ["dataset", "model", "instance"]
    g = {}
    for meth, tag in (("hybrid", "e"), ("hybrid:exact_midpoint", "Q"), ("hybrid:exact_quadrature", "A")):
        r = rows[rows.method == meth].set_index(key)
        g[tag] = r[["efficiency_gap", "sq_err", "exact_norm_sq", "n"]]
    d = dec.copy().set_index(key)
    for tag in ("e", "Q", "A"):
        d[f"gap_{tag}"] = g[tag].efficiency_gap.reindex(d.index).values
        d[f"sq_{tag}"] = g[tag].sq_err.reindex(d.index).values
    d = d.reset_index()
    ns = np.maximum(d.exact_norm_sq.values, 1e-300)
    n = d.n.values.astype(float)
    out = d[["block", "dataset", "n", "model", "instance", "in_class", "exact_norm_sq", "small_norm", "mid56", "tail5",
             "tail7", "gap_e", "gap_Q", "gap_A"]].copy()
    for c in SHIFT_DEC_COLS:
        out[c + "_raw"] = d[c].values
    # identity: the term removed by the shift, in nmse units
    out["dq"] = d.gap_Q.values ** 2 / (n * ns)
    out["da"] = d.gap_A.values ** 2 / (n * ns)
    out["de"] = d.gap_e.values ** 2 / (n * ns)
    out["dx"] = 2.0 * d.gap_Q.values * d.gap_A.values / (n * ns)
    out["nmse"] = np.maximum(d.nmse.values - out.de.values, 0.0)
    out["q"] = np.maximum(d.q.values - out.dq.values, 0.0)
    out["a"] = np.maximum(d.a.values - out.da.values, 0.0)
    out["x"] = d.x.values - out.dx.values
    out.loc[d.small_norm.values == 1, "nmse"] = np.nan
    out["sqrt_nmse"] = np.sqrt(out.nmse)
    ok = out.nmse.values >= 1e-16
    for c, num in (("qs", "q"), ("as", "a"), ("xs", "x")):
        out[c] = np.where(ok, out[num].values / np.where(ok, out.nmse.values, 1.0), np.nan)
    qa = out.q.values + out.a.values
    out["QF"] = np.where(qa > 0, out.q.values / np.where(qa > 0, qa, 1.0), np.nan)
    # V4 analogue for the shifted split: nmse_sh = q_sh + a_sh + x_sh (identity terms, unclipped)
    out["V4_sh_resid"] = np.abs((d.nmse.values - out.de.values) - (d.q.values - out.dq.values)
                                - (d.a.values - out.da.values) - out.x.values)
    out["gap_e_minus_QA"] = np.abs(d.gap_e.values - d.gap_Q.values - d.gap_A.values) / np.sqrt(ns)
    for c in ("a_5", "a_6", "a_ge7"):          # filled from the tables (NaN on e2_large, as in B)
        out[c] = np.nan
    return out


# =========================================================================== (1b, 3, 4) the table pass
def table_pass(dec: pd.DataFrame, log=print) -> pd.DataFrame:
    """For each of the 1,200 table games: direct shifted parts, per-order shifted array parts, a-bar shifted, null
    features, and (off-class games) item S2's diagnostic with raw and shifted values.  Table lookups only."""
    import e3_blackbox as E3
    import shapcub

    recs = []
    t0 = time.perf_counter()
    sub = dec[dec.block.isin(["e3", "e2_small"])].reset_index(drop=True)
    for k, r in enumerate(sub.itertuples(index=False)):
        n, inst = int(r.n), int(r.instance)
        t = AF.load_table(r.block, r.dataset, r.model, inst, n)
        g = AF.game_quantities(t, n, inst)
        masks, pc = L.popcounts(n)
        phi, nsd, Q, Arr = g["phi"], g["nsd"], g["Q"], g["Arr"]
        dv = float(t[-1] - t[0])
        PQ, PA = Q - Q.mean(), Arr - Arr.mean()
        rec = dict(block=r.block, dataset=r.dataset, n=n, model=r.model, instance=inst,
                   sumQ=float(Q.sum()), sumA=float(Arr.sum()), phi_sum_minus_dv=float(phi.sum() - dv),
                   q_dir=g["q"], a_dir=g["a"], x_dir=g["x"],
                   q_sh_dir=float(PQ @ PQ / nsd), a_sh_dir=float(PA @ PA / nsd), x_sh_dir=float(2 * (PQ @ PA) / nsd),
                   abar=g["abar"])
        # flip expectation of the shifted array part: E|PA|^2 = abar - (256/225) sum_U c_A(U)^2 B_U^2 / (n |phi|^2)
        _, _, cA = AF.array_of(n, inst)
        beta = g["beta"]
        BU = np.zeros(1 << n)
        for i in range(n):
            BU += beta[masks ^ (1 << i)]
        w = cA ** 2 * BU ** 2
        w[0] = 0.0
        sum_term = K16 * float(w.sum())
        rec["abar_shift_term"] = sum_term / (n * nsd)
        rec["abar_sh"] = g["abar"] - rec["abar_shift_term"]
        by = np.bincount(pc, weights=w, minlength=n + 1)
        rec["shift_term_share_U6"] = float(by[6] / w.sum()) if w.sum() > 0 else np.nan
        # a-bar shifted split by alias-set size |U| (U6 share), from the per-U contributions
        b2 = beta ** 2
        c2 = cA ** 2
        by_size = np.zeros(n + 1)
        for i in range(n):
            bit = 1 << i
            prod = b2 * c2[masks ^ bit]
            prod[bit] = 0.0
            by_size += np.bincount(pc[masks ^ bit], weights=prod, minlength=n + 1)
        tot_sh = K16 * (by_size.sum() - by.sum() / n)
        rec["share_U6_sh"] = float(K16 * (by_size[6] - by[6] / n) / tot_sh) if tot_sh > 0 else np.nan
        # per-order array parts (B: Ak = (8/15) D[k]) raw and shifted
        m = L.moebius(t, n)
        c = L.per_order_components(m, n, pc)
        A_bench = AF.array_of(n, inst)[0]
        Ak = L.MID_HYBRID * L.array_part_by_order(m, n, A_bench, c, pc)
        Ak_sh = Ak - Ak.mean(1, keepdims=True)
        for kk, nm in ((5, "a_5"), (6, "a_6")):
            rec[nm + "_dir"] = float(Ak[kk] @ Ak[kk] / nsd) if n >= kk else 0.0
            rec[nm + "_sh"] = float(Ak_sh[kk] @ Ak_sh[kk] / nsd) if n >= kk else 0.0
        s7, s7s = Ak[7:].sum(0), Ak_sh[7:].sum(0)
        rec["a_ge7_dir"], rec["a_ge7_sh"] = float(s7 @ s7 / nsd), float(s7s @ s7s / nsd)
        # null features (exact, table): Q_i = 0 raw; P Q_i = -mean(Q)
        nulls = R.null_features_table(t, n)
        mx = max(float(np.abs(phi).max()), 1e-300)
        rec["n_null"] = len(nulls)
        if nulls:
            rec["null_Q_raw_rel"] = float(np.abs(Q[nulls]).max() / mx)
            rec["null_Q_sh_rel"] = float(np.abs(PQ[nulls]).max() / mx)
            rec["null_A_raw_rel"] = float(np.abs(Arr[nulls]).max() / mx)
            rec["null_A_sh_rel"] = float(np.abs(PA[nulls]).max() / mx)
            # the value the rule returns for a null feature (phi_i = 0, so value = error = Q_i + A_i; shifted P Q + P A)
            rec["null_val_raw_rel"] = float(np.abs(Q[nulls] + Arr[nulls]).max() / mx)
            rec["null_val_sh_rel"] = float(np.abs(PQ[nulls] + PA[nulls]).max() / mx)
        # item S2's additional diagnostic (off-class games): 4 flipped arrays with the benchmark's columns
        if r.model not in IN_CLASS:
            game = E3.LookupGame(t, n)
            col_seed, _ = S2L.draw_spec(n, 0, inst)

            def one(A):
                res = shapcub.hybrid(game, n, array=A, seed=None, check_array=True, batch_size=S2L.BATCH)
                hat = np.asarray(res.values, dtype=float)
                sh = np.asarray(res.efficient_values(), dtype=float)
                gap = float(res.efficiency_gap)
                own = hat - (hat.sum() - dv) / n
                mid = L.array_contrast(A, t[L.mask_index(A)])
                return hat, sh, gap, L.MID_HYBRID * (mid - g["bz"]), float(np.abs(sh - own).max() / np.sqrt(nsd))

            hat0, sh0, gap0, A0, chk0 = one(S2L.make_array(n, col_seed, np.zeros(n, dtype=bool)))
            hats, shs, idmax, chk = [], [], 0.0, chk0
            for f in S2L.diag_flips(n, inst):
                h, s_, gp, Ar, ck = one(S2L.make_array(n, col_seed, f))
                hats.append(h)
                shs.append(s_)
                idmax = max(idmax, float(np.abs((h - hat0) - (Ar - A0)).max() / np.sqrt(nsd)))
                chk = max(chk, ck)
            hats, shs = np.array(hats), np.array(shs)
            e0, e0s = hat0 - phi, sh0 - phi
            PA0 = A0 - A0.mean()
            rec.update(dg_nmse0=float(e0 @ e0 / nsd), dg_nmse0_sh=float(e0s @ e0s / nsd),
                       dg_a0=float(A0 @ A0 / nsd), dg_a0_sh=float(PA0 @ PA0 / nsd), dg_identity_max=idmax,
                       dg_lib_shift_vs_own=chk)
            for Lk in (2, 4):
                for tag, H in (("", hats), ("_sh", shs)):
                    h = H[:Lk]
                    s2 = float(np.sum(np.var(h, axis=0, ddof=1)))
                    mean = h.mean(0)
                    rec[f"dg_pred_L{Lk}{tag}"] = s2 / nsd
                    rec[f"dg_pred_practical_L{Lk}{tag}"] = s2 / max(float(mean @ mean), 1e-300)
            # the flip mean over the 5 flip patterns of the benchmark columns (pattern 0 and the 4 diagnostic ones)
            allsh = np.vstack([sh0[None, :], shs])
            rec["flip5_mean_nmse_sh"] = float(np.mean(((allsh - phi) ** 2).sum(1)) / nsd)
        recs.append(rec)
        if (k + 1) % 100 == 0:
            log(f"  table pass {k + 1}/{len(sub)} games ({time.perf_counter() - t0:.0f} s)")
    return pd.DataFrame(recs)


def enumerate_flips() -> list[dict]:
    """All 2^n flips of the benchmark array on addendum_flips' validation games: shifted closed form against the
    mean over flips."""
    dec = pd.read_csv(os.path.join(B_RES, "decomp.csv"))
    out = []
    for block, ds, model, inst in AF.VALIDATION_GAMES:
        r = dec[(dec.block == block) & (dec.dataset == ds) & (dec.model == model) & (dec.instance == inst)].iloc[0]
        n = int(r.n)
        t = AF.load_table(block, ds, model, inst, n)
        g = AF.game_quantities(t, n, inst)
        masks, _ = L.popcounts(n)
        _, rows, cA = AF.array_of(n, inst)
        BU = np.zeros(1 << n)
        for i in range(n):
            BU += g["beta"][masks ^ (1 << i)]
        w = cA ** 2 * BU ** 2
        w[0] = 0.0
        abar_sh = g["abar"] - K16 * float(w.sum()) / (n * g["nsd"])
        mids = AF.flipped_midpoints(t, rows, np.arange(1 << n, dtype=np.int64), n)
        Af = L.MID_HYBRID * (mids - g["bz"][None, :])
        PAf = Af - Af.mean(1, keepdims=True)
        PQ = g["Q"] - g["Q"].mean()
        a_sh_f = (PAf ** 2).sum(1) / g["nsd"]
        err_sh = PQ[None, :] + PAf
        nm_sh = (err_sh ** 2).sum(1) / g["nsd"]
        q_sh = float(PQ @ PQ / g["nsd"])
        out.append(dict(game=f"{block} {ds} {model} i{inst}", n=n, abar=g["abar"], abar_sh=abar_sh,
                        enum_mean_a_sh=float(a_sh_f.mean()),
                        rel_diff=abs(float(a_sh_f.mean()) - abar_sh) / max(abar_sh, 1e-300),
                        max_abs_mean_PA_over_phi=float(np.abs(PAf.mean(0)).max() / np.sqrt(g["nsd"])),
                        q_sh_plus_abar_sh=q_sh + abar_sh, enum_mean_nmse_sh=float(nm_sh.mean()),
                        nmse_rel_diff=abs(float(nm_sh.mean()) - (q_sh + abar_sh)) / max(q_sh + abar_sh, 1e-300),
                        a_sh_flip0=float(a_sh_f[0]), abar_sh_over_abar=abar_sh / g["abar"]))
    return out


def mc_check_s2(tab: pd.DataFrame, log=print) -> pd.DataFrame:
    """Shifted closed form against item S2's stored flip-arm draws (results_shift/rows.csv): per game, mean over the
    200 flip draws of nmse_sh against q_sh + mean over draws of abar_sh(array of the draw)."""
    rows = pd.read_csv(os.path.join(S2_DIR, "results_shift", "rows.csv"),
                       usecols=["block", "dataset", "n", "model", "instance", "part", "small_norm", "draw", "arm",
                                "col_seed", "flip", "nmse", "nmse_sh", "q", "abar"], low_memory=False)
    rows = rows[(rows.part == "T") & (rows.arm == "flip") & (rows.draw >= 1) & (~rows.model.isin(IN_CLASS))
                & (rows.small_norm == 0)]
    tq = tab.set_index(["block", "dataset", "model", "instance"])
    out = []
    t0 = time.perf_counter()
    cache_c2: dict = {}
    for (n, inst), gi in rows.groupby(["n", "instance"]):
        n, inst = int(n), int(inst)
        draws = sorted(gi.draw.unique())
        C2 = np.empty((len(draws), 1 << n))
        for j, d in enumerate(draws):
            cs, f = S2L.draw_spec(n, int(d), inst, "flip")
            C2[j] = S2L.char_sums(S2L.make_array(n, cs, f)) ** 2
        C2[:, 0] = 0.0
        dpos = {d: j for j, d in enumerate(draws)}
        masks, _ = L.popcounts(n)
        for (block, ds, model), gg in gi.groupby(["block", "dataset", "model"]):
            t = AF.load_table(block, ds, model, inst, n)
            beta = AF.wht(t, n) / (1 << n)
            BU = np.zeros(1 << n)
            for i in range(n):
                BU += beta[masks ^ (1 << i)]
            tr = tq.loc[(block, ds, model, inst)]
            idx = np.array([dpos[d] for d in gg.draw])
            term = K16 * (C2[idx] @ (BU ** 2))            # (256/225) sum_U c_A(U)^2 B_U^2 per draw
            ns = float(tr.ns)
            abar_sh = gg.abar.values - term / (n * ns)
            q_sh = float(tr.q_sh_dir)
            out.append(dict(block=block, dataset=ds, n=n, model=model, instance=inst, n_draws=len(gg),
                            mc_nmse=float(gg.nmse.mean()), exp_nmse=float(gg.q.mean() + gg.abar.mean()),
                            mc_nmse_sh=float(gg.nmse_sh.mean()), exp_nmse_sh=q_sh + float(abar_sh.mean()),
                            abar_mean=float(gg.abar.mean()), abar_sh_mean=float(abar_sh.mean())))
    log(f"  S2 flip draws: {len(out)} games ({time.perf_counter() - t0:.0f} s)")
    return pd.DataFrame(out)


# =========================================================================== (2) baselines, conventions P / S / R
def best_frames(paired: pd.DataFrame, pi: pd.DataFrame, src: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    h = paired[(paired.rule == "hybrid") & paired.is_best].copy()
    h["best"] = h.baseline.str.replace("best: ", "", regex=False)
    h["src"] = src
    b = pi[(pi.kind == "baseline") & (pi.budget_tag == "hybrid")]
    b = b.merge(h[["dataset", "model", "best"]].rename(columns={"best": "method"}), on=["dataset", "model", "method"])
    bpi = b[["dataset", "model", "instance", "nmse"]].rename(columns={"nmse": "nmse_best"})
    return h, bpi


def conventions(log=print) -> dict:
    """paired tables and per-instance best-baseline nmse for (R) raw, (P) all shifted, (S) hybrid shifted only."""
    out = {k: dict(best=[], bpi=[], paired={}) for k in ("R", "P", "S")}
    checks = {}
    for src in ("e2", "e3"):
        st = RA.load_stored(src)                          # nmse_raw, nmse_sh (identity from stored sq_err, gap)
        pi_r, p_r, pi_p, p_p = RA.analyse_block(st)
        mixed = st.copy()
        mixed["nmse_sh"] = np.where(mixed.kind == "baseline", mixed.nmse_raw, mixed.nmse_sh)
        _, _, pi_s, p_s = RA.analyse_block(mixed)
        for tag, P_, PI in (("R", p_r, pi_r), ("P", p_p, pi_p), ("S", p_s, pi_s)):
            b, bpi = best_frames(P_, PI, src)
            out[tag]["best"].append(b)
            out[tag]["bpi"].append(bpi)
            out[tag]["paired"][src] = P_
        # checks: raw against the stored paired.csv; P against item R's shifted paired table
        sp = pd.read_csv(os.path.join(L.EXP, "results", src, "paired.csv"))
        a = sp[(sp.rule == "hybrid") & sp.is_best].set_index(["dataset", "model"])
        b = p_r[(p_r.rule == "hybrid") & p_r.is_best].set_index(["dataset", "model"])
        j = a.join(b, rsuffix="_me", how="inner")
        rp = pd.read_csv(os.path.join(R_DIR, "results", f"paired_{src}.csv"))
        rp = rp[(rp.variant == "shifted") & (rp.rule == "hybrid") & rp.is_best.astype(bool)].set_index(["dataset", "model"])
        bb = p_p[(p_p.rule == "hybrid") & p_p.is_best].set_index(["dataset", "model"])
        jr = rp.join(bb, rsuffix="_me", how="inner")
        checks[src] = dict(
            raw_settings=len(j), raw_best_equal=int((j.baseline == j.baseline_me).sum()),
            raw_max_median_diff=float(np.nanmax(np.abs(j.median_log10_ratio - j.median_log10_ratio_me))),
            raw_max_ci_diff=float(np.nanmax(np.abs(np.r_[j.ci_lo - j.ci_lo_me, j.ci_hi - j.ci_hi_me]))),
            P_vs_R_settings=len(jr), P_vs_R_best_equal=int((jr.baseline == jr.baseline_me).sum()),
            P_vs_R_max_median_diff=float(np.nanmax(np.abs(jr.median_log10_ratio - jr.median_log10_ratio_me))),
            P_vs_R_max_ci_diff=float(np.nanmax(np.abs(np.r_[jr.ci_lo - jr.ci_lo_me, jr.ci_hi - jr.ci_hi_me]))))
        log(f"  {src}: {checks[src]}")
    for k in out:
        out[k]["best"] = pd.concat(out[k]["best"], ignore_index=True)
        out[k]["bpi"] = pd.concat(out[k]["bpi"], ignore_index=True)
    out["checks"] = checks
    return out


# =========================================================================== comparisons with the stored report
def max_dev(a: pd.DataFrame, b: pd.DataFrame, keys: list[str]) -> tuple[float, str, int]:
    """Largest relative deviation over the numeric columns common to a and b (rows matched on keys); also the
    number of mismatching string cells."""
    m = a.merge(b, on=keys, suffixes=("_a", "_b"))
    worst, where, nstr = 0.0, "", 0
    for c in a.columns:
        if c in keys or c + "_b" not in m:
            continue
        x, y = m[c + "_a"], m[c + "_b"]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            x, y = x.astype(float).values, y.astype(float).values
            both_nan = ~np.isfinite(x) & ~np.isfinite(y)
            d = np.where(both_nan, 0.0, np.abs(x - y) / np.maximum(np.abs(y), 1e-300))
            d = np.where(np.isfinite(d), d, np.inf)
            d = np.where(np.abs(x - y) <= 1e-300, 0.0, d)
            if d.size and d.max() > worst:
                worst, where = float(d.max()), c
        else:
            nstr += int((x.astype(str) != y.astype(str)).sum())
    return worst, where, nstr


# =========================================================================== output helpers
def fe(x) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.2e}"


def f2(x) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.2f}"


def f3(x) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.3f}"


def md(df: pd.DataFrame, fmts: dict | None = None) -> str:
    fmts = fmts or {}
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append(fmts.get(c, fe)(float(v)))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def setting_name(r) -> str:
    return f"{r.block} {r.dataset} {r.model}"


# =========================================================================== main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse-tables", action="store_true", help="reuse games_tables.csv and flip checks if present")
    a = ap.parse_args()
    T0 = time.perf_counter()
    log = print
    dec = pd.read_csv(os.path.join(B_RES, "decomp.csv"))
    brows = pd.read_csv(os.path.join(B_RES, "all_rows.csv"), low_memory=False)

    # ---------------------------------------------------------------- shifted split (identity) per game
    sd = shifted_decomp(dec, brows)

    # ---------------------------------------------------------------- table pass (direct checks, by order, flips, S2)
    if a.reuse_tables and os.path.exists(TABLE_CSV):
        tab = pd.read_csv(TABLE_CSV)
    else:
        log("table pass (1,200 games; table lookups and library calls on tables only)")
        tab = table_pass(dec, log)
        tab.to_csv(TABLE_CSV, index=False)
    tab = tab.merge(dec[["block", "dataset", "model", "instance", "exact_norm_sq"]], on=["block", "dataset", "model",
                                                                                          "instance"])
    tab["ns"] = tab.exact_norm_sq
    enum_csv = os.path.join(OUT, "addendum_flips_shift_enumeration.csv")
    mc_csv = os.path.join(OUT, "addendum_flips_shift_s2_draws.csv")
    if a.reuse_tables and os.path.exists(enum_csv) and os.path.exists(mc_csv):
        enum, mc = pd.read_csv(enum_csv), pd.read_csv(mc_csv)
    else:
        log("enumeration of all flips on the validation games")
        enum = pd.DataFrame(enumerate_flips())
        enum.to_csv(enum_csv, index=False)
        log("closed form against S2's stored flip draws")
        mc = mc_check_s2(tab, log)
        mc.to_csv(mc_csv, index=False)

    # fill per-order shifted array parts; checks identity vs direct
    key = ["block", "dataset", "model", "instance"]
    sdm = sd.merge(tab, on=key + ["n"], how="left", suffixes=("", "_tab"))
    tabg = sdm.q_sh_dir.notna()
    for c in ("a_5", "a_6", "a_ge7"):
        sdm.loc[tabg, c] = sdm.loc[tabg, c + "_sh"]
    off = ~sdm.model.isin(IN_CLASS)

    def idev(ident, direct, mask):
        i, d = sdm.loc[mask, ident].values, sdm.loc[mask, direct].values
        return float(np.nanmax(np.abs(i - d)))

    sel = tabg & off
    ident = dict(
        q_abs=idev("q", "q_sh_dir", sel), a_abs=idev("a", "a_sh_dir", sel), x_abs=idev("x", "x_sh_dir", sel),
        gapQ_vs_sumQ=float(np.nanmax(np.abs(sdm.loc[tabg, "gap_Q"] - sdm.loc[tabg, "sumQ"]) / np.sqrt(sdm.loc[tabg, "ns"]))),
        gapA_vs_sumA=float(np.nanmax(np.abs(sdm.loc[tabg, "gap_A"] - sdm.loc[tabg, "sumA"]) / np.sqrt(sdm.loc[tabg, "ns"]))),
        v4_sh=float(np.nanmax(sdm.V4_sh_resid)), gap_e_minus_QA=float(np.nanmax(sdm.gap_e_minus_QA)),
        a5_raw_vs_B=float(np.nanmax(np.abs(sdm.loc[tabg, "a_5_dir"] - sdm.loc[tabg, "a_5_raw"]))),
        a6_raw_vs_B=float(np.nanmax(np.abs(sdm.loc[tabg, "a_6_dir"] - sdm.loc[tabg, "a_6_raw"]))),
        age7_raw_vs_B=float(np.nanmax(np.abs(sdm.loc[tabg, "a_ge7_dir"] - sdm.loc[tabg, "a_ge7_raw"]))),
        abar_vs_addendum=np.nan)
    # relative identity deviation where the shifted value is not at rounding level
    big = sel & (sdm.q_sh_dir > 1e-14)
    ident["q_rel_big"] = float(np.nanmax(np.abs(sdm.loc[big, "q"] - sdm.loc[big, "q_sh_dir"]) / sdm.loc[big, "q_sh_dir"]))
    big = sel & (sdm.a_sh_dir > 1e-14)
    ident["a_rel_big"] = float(np.nanmax(np.abs(sdm.loc[big, "a"] - sdm.loc[big, "a_sh_dir"]) / sdm.loc[big, "a_sh_dir"]))
    add = pd.read_csv(os.path.join(B_RES, "addendum_flips.csv"))
    am = add.merge(tab[key + ["abar"]], on=key, suffixes=("", "_me"))
    ident["abar_vs_addendum"] = float(np.nanmax(np.abs(am.abar - am.abar_me) / np.maximum(am.abar, 1e-300)
                                                * (am.abar > 1e-20)))
    # hybrid's shifted nmse: B's stored row identity against item R's direct recomputation (games.csv)
    rg = pd.read_csv(os.path.join(R_DIR, "results", "games.csv"), usecols=["dataset", "model", "instance", "method",
                                                                         "nmse", "nmse_sh", "gap"])
    rg = rg[rg.method == "hybrid"]
    jj = sd.merge(rg, on=["dataset", "model", "instance"], suffixes=("", "_R"))
    ident["hyb_vs_R_direct_abs"] = float(np.nanmax(np.abs(jj.nmse - jj.nmse_sh)))
    ident["hyb_vs_R_direct_rel_big"] = float(np.nanmax((np.abs(jj.nmse - jj.nmse_sh) / jj.nmse_sh)[jj.nmse_sh > 1e-14]))
    ident["hyb_gap_vs_R"] = float(np.nanmax(np.abs(jj.gap_e - jj.gap) / np.sqrt(jj.exact_norm_sq)))
    ident["n_R_games"] = len(jj)
    log(f"identity checks: {ident}")

    # ---------------------------------------------------------------- conventions
    conv = conventions(log)

    # ---------------------------------------------------------------- (R) gate: B's own analysis, raw
    best_B = pd.concat([BA.stored_best("e2").assign(src="e2"), BA.stored_best("e3").assign(src="e3")], ignore_index=True)
    bpi_B = pd.concat([BA.best_per_instance("e2", best_B[best_B.src == "e2"]),
                       BA.best_per_instance("e3", best_B[best_B.src == "e3"])], ignore_index=True)
    st_B, gates_B = BA.per_setting(dec, best_B, bpi_B)
    st_R, gates_R = BA.per_setting(dec, conv["R"]["best"], conv["R"]["bpi"])
    st_old = pd.read_csv(os.path.join(B_RES, "settings.csv"))
    ct_old = pd.read_csv(os.path.join(B_RES, "table_decomposition.csv"))
    cor_old = pd.read_csv(os.path.join(B_RES, "correlations.csv"))
    prim_old = json.load(open(os.path.join(B_RES, "primary.json")))
    sk = ["block", "dataset", "n", "model"]
    ct_R = BA.class_table(st_R)
    cor_R = BA.correlations(st_R)
    gate = dict(
        settings_B_code=max_dev(st_B, st_old, sk), settings_pipeline=max_dev(st_R, st_old, sk),
        classes=max_dev(ct_R, ct_old, ["cls"]), correlations=max_dev(cor_R, cor_old, ["predictor"]),
        gates_B=gates_B, gates_R=gates_R)
    p1_R, p1q_R, p2_R = BA.p1_rule(st_R), BA.p1_rule(st_R, "QF_med"), BA.p2_rule(st_R)
    gate["P1"] = (p1_R["verdict"] == prim_old["P1"]["verdict"],
                  abs(p1_R["min_target"] - prim_old["P1"]["min_target"]),
                  abs(p1_R["max_comparison"] - prim_old["P1"]["max_comparison"]))
    gate["P2"] = max(abs(p2_R[k] - prim_old["P2"][k]) for k in ("G_h", "G_b", "D", "s_h"))
    log(f"gate (R): {gate}")

    # ---------------------------------------------------------------- shifted analyses
    dec_sh = dec.copy().set_index(key)
    sdi = sdm.set_index(key)
    for c in SHIFT_DEC_COLS:
        dec_sh[c] = sdi[c].reindex(dec_sh.index).values
    for c in ("s_nmse", "s_q", "s_a", "s_x", "h22_nmse", "h22_pred_nmse"):
        dec_sh[c] = np.nan                            # Simpson / H(2,2) columns: not part of B's report
    dec_sh = dec_sh.reset_index()[dec.columns]
    st_P, gates_P = BA.per_setting(dec_sh, conv["P"]["best"], conv["P"]["bpi"])
    st_S, gates_S = BA.per_setting(dec_sh, conv["S"]["best"], conv["S"]["bpi"])
    log(f"consistency gates of B's per_setting: P {gates_P}; S {gates_S}")
    ct_P, ct_S = BA.class_table(st_P), BA.class_table(st_S)
    cor_P, cor_S = BA.correlations(st_P), BA.correlations(st_S)
    p1_P, p1q_P, p2_P = BA.p1_rule(st_P), BA.p1_rule(st_P, "QF_med"), BA.p2_rule(st_P)
    p2_S = BA.p2_rule(st_S)

    # extra correlations: the error itself (and its parts) against the tail of the spectrum, across off-class settings
    def err_tail(st):
        o = st[st.cls.isin(OFF)]
        lg = BA.lg
        rows = []
        for name, y, xv in (("log10 nmse_hyb vs log10 tail7", lg(o.nmse_med), lg(o.tail7_med)),
                            ("log10 q vs log10 tail7", lg(o.q_med), lg(o.tail7_med)),
                            ("log10 a vs log10 tail7", lg(o.a_med), lg(o.tail7_med)),
                            ("log10 nmse_hyb vs mid56", lg(o.nmse_med), o.mid56_med.values),
                            ("log10 a vs mid56", lg(o.a_med), o.mid56_med.values)):
            rho = BA.spearman(y, xv)
            lodo = []
            for ds in sorted(o.dataset.unique()):
                k = (o.dataset != ds).values
                lodo.append(BA.spearman(np.asarray(y)[k], np.asarray(xv)[k]))
            rows.append(dict(predictor=name, n_settings=len(o), spearman=rho, lodo_min=float(np.nanmin(lodo)),
                             lodo_max=float(np.nanmax(lodo))))
        return pd.DataFrame(rows)

    et_R, et_P = err_tail(st_R), err_tail(st_P)

    def within_err_tail(d):
        out = []
        for _, g in d[~d.model.isin(IN_CLASS) & (d.small_norm == 0)].groupby(["block", "dataset", "model"]):
            out.append(BA.spearman(BA.lg(g.nmse), BA.lg(g.tail7)))
        out = np.array(out)
        return float(np.nanmedian(out)), float(np.nanmin(out)), float(np.nanmax(out))

    wet_R, wet_P = within_err_tail(dec), within_err_tail(dec_sh)

    # ---------------------------------------------------------------- write CSVs
    sdm.to_csv(os.path.join(OUT, "decomp_shift.csv"), index=False)
    st_P.to_csv(os.path.join(OUT, "settings_shift_P.csv"), index=False)
    st_S.to_csv(os.path.join(OUT, "settings_shift_S.csv"), index=False)
    st_R.to_csv(os.path.join(OUT, "settings_raw_R.csv"), index=False)
    ct_P.to_csv(os.path.join(OUT, "table_decomposition_shift_P.csv"), index=False)
    ct_S.to_csv(os.path.join(OUT, "table_decomposition_shift_S.csv"), index=False)
    pd.concat([cor_R.assign(convention="R raw"), cor_P.assign(convention="P all shifted"),
               cor_S.assign(convention="S hybrid shifted, baselines raw")]).to_csv(
        os.path.join(OUT, "correlations_shift.csv"), index=False)
    pd.concat([et_R.assign(convention="raw"), et_P.assign(convention="shifted")]).to_csv(
        os.path.join(OUT, "correlations_error_tail_shift.csv"), index=False)
    with open(os.path.join(OUT, "primary_shift.json"), "w") as fh:
        json.dump(dict(R=dict(P1=p1_R, P1_QF=p1q_R, P2=p2_R), P=dict(P1=p1_P, P1_QF=p1q_P, P2=p2_P),
                       S=dict(P2=p2_S), gate=dict((k, v) for k, v in gate.items()), identity=ident,
                       baseline_checks=conv["checks"]), fh, indent=1, default=float)

    # ---------------------------------------------------------------- addendum: shifted flip expectation
    addm = add.merge(tab[key + ["abar_sh", "abar_shift_term", "share_U6_sh", "q_sh_dir", "a_sh_dir"]], on=key)
    addm = addm.merge(sd[key + ["q", "a", "nmse", "x"]].rename(columns={"q": "q_shid", "a": "a_shid", "nmse": "nmse_shid",
                                                                        "x": "x_shid"}), on=key)
    ash = addm.copy()
    ash["q"], ash["a"], ash["nmse"], ash["x"] = addm.q_shid, addm.a_shid, addm.nmse_shid, addm.x_shid
    ash["abar"] = addm.abar_sh
    ash["a_over_abar"] = np.where(addm.abar_sh >= AF.RATIO_FLOOR, ash.a / addm.abar_sh, np.nan)
    qa = ash.q + ash.a
    ash["QF"] = np.where(qa > 0, ash.q / qa, np.nan)
    qab = ash.q + ash.abar
    ash["QFbar"] = np.where(qab > 0, ash.q / qab, np.nan)
    ash["nmse_flip_expected"] = qab
    ash["nmse_over_expected"] = np.where(qab >= AF.RATIO_FLOOR, ash.nmse / qab, np.nan)
    ash["share_U6"] = addm.share_U6_sh
    ash["share_T_without_i"] = np.nan
    ash.to_csv(os.path.join(OUT, "addendum_flips_shift.csv"), index=False)
    ad_st_R, ad_st_P = AF.per_setting(add), AF.per_setting(ash)
    ad_cr_R, ad_cr_P = pd.DataFrame(AF.class_rows(ad_st_R)), pd.DataFrame(AF.class_rows(ad_st_P))
    ad_cr_P.to_csv(os.path.join(OUT, "addendum_flips_shift_classes.csv"), index=False)
    ad_st_P.to_csv(os.path.join(OUT, "addendum_flips_shift_settings.csv"), index=False)

    # ---------------------------------------------------------------- S2 diagnostic
    dg_old = pd.read_csv(os.path.join(S2_DIR, "results_shift", "diag.csv"))
    dg_old_res = pd.read_csv(os.path.join(S2_DIR, "results", "diag.csv"))
    tq = tab[tab.dg_nmse0.notna()].copy()
    mk = ["block", "dataset", "model", "instance"]
    dchk = tq.merge(dg_old[dg_old.part == "T"][mk + ["nmse0", "a0", "abar0", "pred_L2", "pred_L4", "pred_practical_L4",
                                                    "identity_max"]], on=mk)
    big = (dchk.nmse0 > 1e-20).values                  # relative deviations above rounding level (nmse units)
    dgate = dict(games=len(dchk), n_rounding=int((~big).sum()),
                 **{c: float(np.nanmax((np.abs(dchk[f"dg_{c}"] - dchk[c]) / np.maximum(np.abs(dchk[c]), 1e-300))[big]))
                    for c in ("nmse0", "a0", "pred_L2", "pred_L4", "pred_practical_L4")},
                 abar0=float(np.nanmax((np.abs(dchk.abar - dchk.abar0) / dchk.abar0)[big])),
                 abs_max=float(np.nanmax(np.abs(np.r_[dchk.dg_nmse0 - dchk.nmse0, dchk.abar - dchk.abar0]))),
                 lib_shift_vs_own=float(tq.dg_lib_shift_vs_own.max()), identity_max=float(tq.dg_identity_max.max()))
    base_cols = ["block", "dataset", "n", "model", "instance", "small_norm"]
    tq = tq.merge(dec[["block", "dataset", "model", "instance", "small_norm"]], on=mk)

    def diag_frame(tag):
        d = tq[base_cols].copy()
        d["part"] = "T"
        d["identity_max"] = tq.dg_identity_max.values
        s = "_sh" if tag == "sh" else ""
        d["nmse0"] = tq[f"dg_nmse0{s}"].values
        d["a0"] = tq[f"dg_a0{s}"].values
        d["abar0"] = (tq.abar_sh if tag == "sh" else tq.abar).values
        for Lk in (2, 4):
            d[f"pred_L{Lk}"] = tq[f"dg_pred_L{Lk}{s}"].values
            d[f"pred_practical_L{Lk}"] = tq[f"dg_pred_practical_L{Lk}{s}"].values
        return d

    dgr, dgs = diag_frame("raw"), diag_frame("sh")
    dt_R, dt_P = S2A.diag_table(dgr), S2A.diag_table(dgs)
    dbc_old = pd.read_csv(os.path.join(S2_DIR, "results", "diag_by_class.csv"))
    dt_gate = max_dev(dt_R, dbc_old[dbc_old.part == "T"], ["cls", "part"])
    dgs.to_csv(os.path.join(OUT, "s2_diag_shift_games.csv"), index=False)
    pd.concat([dt_R.assign(values="raw (recomputed)"), dt_P.assign(values="shifted")]).to_csv(
        os.path.join(OUT, "s2_diag_by_class_shift.csv"), index=False)

    # ---------------------------------------------------------------- summary_shift.md
    W = []
    w = W.append
    w("# Item B re-scored with the shift — generated summary")
    w("")
    w("Generated by `analyze_shift.py` (this folder); do not edit by hand. The hybrid is the shifted rule "
      "phi_sh = phi_raw - gap/n. The shift projects the error: "
      "err_sh = P Q + P A with P the removal of the mean over the features, so the shifted quadrature part is "
      "q_sh = q - (sum Q)^2/(n|phi|^2), the shifted array part a_sh = a - (sum A)^2/(n|phi|^2), the shifted cross term "
      "x_sh = x - 2 (sum Q)(sum A)/(n|phi|^2), and nmse_sh = q_sh + a_sh + x_sh. Sums come from the efficiency_gap "
      "of B's stored rows `hybrid:exact_midpoint` (Q) and `hybrid:exact_quadrature` (A).")
    w("")
    w("Conventions: **R** raw against raw (gate; must reproduce `../results/`); **P** primary, everything shifted "
      "(hybrid and every baseline, best baseline re-selected among shifted baselines by `e2_summarize.paired_table`, "
      "bootstrap seed 12345, 2,000 resamples); **S** secondary, shifted hybrid against the stored raw baselines. "
      "Margins: log10(nmse best baseline / nmse hybrid), both clipped at 1e-16, positive = hybrid more accurate. "
      "The split q, a, x does not involve the baselines, so it is the same under P and S.")
    w("")
    w("## Gates and checks")
    w("")
    sB, sR = gate["settings_B_code"], gate["settings_pipeline"]
    w(f"* (R) B's analysis code on the stored inputs against `results/settings.csv`: largest relative deviation "
      f"{sB[0]:.1e} (column {sB[1] or '-'}), {sB[2]} differing text cells; with the baselines from this script's "
      f"pipeline (item R's loader, `paired_table`): {sR[0]:.1e} ({sR[1] or '-'}), {sR[2]} differing text cells.")
    w(f"* (R) class table against `results/table_decomposition.csv`: {gate['classes'][0]:.1e} ({gate['classes'][1] or '-'}), "
      f"{gate['classes'][2]} text cells; correlations against `results/correlations.csv`: {gate['correlations'][0]:.1e}; "
      f"P1 verdict reproduced: {gate['P1'][0]} (|diff| min_target {gate['P1'][1]:.1e}, max_comparison "
      f"{gate['P1'][2]:.1e}); P2 numbers: largest |diff| {gate['P2']:.1e}. B's own margin consistency gate: "
      f"{'passed' if not gates_R else gates_R}.")
    for src, c in conv["checks"].items():
        w(f"* {src}: raw verdicts of the stored rows reproduce `paired.csv` in {c['raw_settings']} settings (best equal in "
          f"{c['raw_best_equal']}, largest |median diff| {c['raw_max_median_diff']:.1e}, |CI diff| {c['raw_max_ci_diff']:.1e}); "
          f"shifted (P) against item R's `paired_{src}.csv` variant shifted (R injected direct values): best equal in "
          f"{c['P_vs_R_best_equal']} of {c['P_vs_R_settings']}, largest |median diff| {c['P_vs_R_max_median_diff']:.1e}, "
          f"|CI diff| {c['P_vs_R_max_ci_diff']:.1e}.")
    w(f"* B's per-setting consistency gate (recomputed margin = paired-table margin to 1e-9) on the shifted inputs: "
      f"P {'passed' if not gates_P else gates_P}; S {'passed' if not gates_S else gates_S}.")
    w(f"* Identity against direct vectors from the tables (600 off-class table games): largest |q_sh(identity) - "
      f"q_sh(direct)| = {ident['q_abs']:.1e}, a: {ident['a_abs']:.1e}, x: {ident['x_abs']:.1e} (nmse units); relative, "
      f"where the direct value exceeds 1e-14: q {ident['q_rel_big']:.1e}, a {ident['a_rel_big']:.1e}. Stored gap of Q "
      f"against sum Q from the table: {ident['gapQ_vs_sumQ']:.1e} |phi|; of A: {ident['gapA_vs_sumA']:.1e} |phi|. "
      f"gap(err) - gap(Q) - gap(A): {ident['gap_e_minus_QA']:.1e} |phi|; shifted split closes (nmse_sh = q_sh + a_sh + "
      f"x_sh) to {ident['v4_sh']:.1e}.")
    w(f"* Hybrid's shifted nmse (B's stored row, identity) against item R's direct recomputation (`games.csv`, "
      f"{ident['n_R_games']} games): largest abs. difference {ident['hyb_vs_R_direct_abs']:.1e}, relative where above "
      f"1e-14 {ident['hyb_vs_R_direct_rel_big']:.1e}; gap {ident['hyb_gap_vs_R']:.1e} |phi|.")
    w(f"* Per-order array parts recomputed from the tables against B (raw): a_5 {ident['a5_raw_vs_B']:.1e}, a_6 "
      f"{ident['a6_raw_vs_B']:.1e}, a_ge7 {ident['age7_raw_vs_B']:.1e} (abs., nmse units); a-bar against "
      f"`addendum_flips.csv`: {ident['abar_vs_addendum']:.1e} relative.")
    w("")

    # ---- P1
    w("## Primary outcome P1 (quadrature share), raw and shifted")
    w("")
    w("P1 does not involve the baselines: P and S coincide.")
    w("")
    p1t = pd.DataFrame([dict(quantity="verdict (qs rule)", raw=p1_R["verdict"], shifted=p1_P["verdict"]),
                        dict(quantity="smallest per-setting median qs, 8 mlp/knn settings", raw=fe(p1_R["min_target"]),
                             shifted=fe(p1_P["min_target"])),
                        dict(quantity="largest per-setting median qs, 11 svm/rf settings", raw=fe(p1_R["max_comparison"]),
                             shifted=fe(p1_P["max_comparison"])),
                        dict(quantity="settings with undefined qs", raw=str(p1_R["n_undefined"]), shifted=str(p1_P["n_undefined"])),
                        dict(quantity="verdict (secondary, QF rule)", raw=p1q_R["verdict"], shifted=p1q_P["verdict"])]
                       + [dict(quantity=f"class median qs, {k}", raw=fe(v), shifted=fe(p1_P["class_medians"].get(k, np.nan)))
                          for k, v in p1_R["class_medians"].items()]
                       + [dict(quantity=f"class median QF, {k}", raw=fe(v), shifted=fe(p1q_P["class_medians"].get(k, np.nan)))
                          for k, v in p1q_R["class_medians"].items()])
    w(md(p1t))
    w("")

    # ---- class table
    w("## Decomposition table by class (medians over settings of per-setting medians)")
    w("")
    w("Columns `raw` = `../results/table_decomposition.csv` (reproduced), `P` and `S` the two shifted conventions "
      "(identical except for nmse_best, margin and verdicts). a_5, a_6, a_ge7: shifted per-order array parts |P A_k|^2 "
      "from the tables (n/a at n >= 30, as raw).")
    w("")
    qcols = ["nmse_med", "sqrt_nmse_med", "q_med", "a_med", "x_med", "qs_med", "qs_med_lo", "qs_med_hi", "as_med",
             "xs_med", "QF_med", "a_5_med", "a_6_med", "a_ge7_med", "tail7_med", "mid56_med", "nmse_best_med", "margin",
             "margin_lo", "margin_hi", "verdicts"]
    lr = []
    for cls in OFF:
        r0 = ct_R[ct_R.cls == cls]
        rp = ct_P[ct_P.cls == cls]
        rs = ct_S[ct_S.cls == cls]
        if r0.empty:
            continue
        r0, rp, rs = r0.iloc[0], rp.iloc[0], rs.iloc[0]
        for c in qcols:
            v0, vp, vs = r0[c], rp[c], rs[c]
            if c == "verdicts":
                lr.append(dict(cls=cls, quantity=c, raw=v0, P=vp, S=vs))
            else:
                ff_ = f2 if c.startswith("margin") else fe
                lr.append(dict(cls=cls, quantity=c, raw=ff_(v0), P=ff_(vp), S=ff_(vs)))
    w(md(pd.DataFrame(lr)))
    w("")

    # ---- P2
    w("## Primary outcome P2 (margin split)")
    w("")
    w(md(pd.DataFrame([dict(quantity=k, raw=f3(p2_R[k]) if k != "label" else p2_R[k],
                            P=f3(p2_P[k]) if k != "label" else p2_P[k],
                            S=f3(p2_S[k]) if k != "label" else p2_S[k]) for k in ("G_h", "G_b", "D", "s_h", "label")])))
    w("")
    rows2 = []
    for cls in OFF:
        a0, ap, as_ = (x[x.cls == cls] for x in (ct_R, ct_P, ct_S))
        if a0.empty:
            continue
        a0, ap, as_ = a0.iloc[0], ap.iloc[0], as_.iloc[0]
        rows2.append(dict(cls=cls, margin_raw=a0.margin, margin_P=ap.margin, margin_S=as_.margin,
                          log_nmse_best_raw=a0.log_nmse_best_med, log_nmse_best_P=ap.log_nmse_best_med,
                          log_nmse_hyb_raw=a0.log_nmse_hyb_med, log_nmse_hyb_sh=ap.log_nmse_hyb_med,
                          verdicts_raw=a0.verdicts, verdicts_P=ap.verdicts, verdicts_S=as_.verdicts))
    w(md(pd.DataFrame(rows2), {c: f2 for c in ("margin_raw", "margin_P", "margin_S", "log_nmse_best_raw",
                                               "log_nmse_best_P", "log_nmse_hyb_raw", "log_nmse_hyb_sh")}))
    w("")

    # ---- per setting
    w("## Per setting (off-class settings; in-class settings below)")
    w("")
    m = st_R.merge(st_P, on=sk, suffixes=("", "_P")).merge(st_S[sk + ["margin", "ci_lo", "ci_hi", "verdict", "best"]],
                                                         on=sk, suffixes=("", "_S"))
    m.to_csv(os.path.join(OUT, "settings_side_by_side.csv"), index=False)
    mo = m[m.cls.isin(OFF)].sort_values(["cls", "n", "dataset"])
    show = pd.DataFrame(dict(
        setting=[setting_name(r) for r in mo.itertuples()], n=mo.n.astype(str).values,
        best_raw=mo.best.values, best_P=mo.best_P.values,
        margin_raw=mo.margin.values, margin_P=mo.margin_P.values, margin_S=mo.margin_S.values,
        verdict_raw=mo.verdict.values, verdict_P=mo.verdict_P.values, verdict_S=mo.verdict_S.values,
        nmse_raw=mo.nmse_med.values, nmse_sh=mo.nmse_med_P.values, q_raw=mo.q_med.values, q_sh=mo.q_med_P.values,
        a_raw=mo.a_med.values, a_sh=mo.a_med_P.values, qs_raw=mo.qs_med.values, qs_sh=mo.qs_med_P.values,
        QF_raw=mo.QF_med.values, QF_sh=mo.QF_med_P.values,
        oracle_q_raw=mo.oracle_margin_q.values, oracle_q_P=mo.oracle_margin_q_P.values,
        oracle_a_raw=mo.oracle_margin_a.values, oracle_a_P=mo.oracle_margin_a_P.values))
    w(md(show, {c: f2 for c in ("margin_raw", "margin_P", "margin_S", "oracle_q_raw", "oracle_q_P", "oracle_a_raw",
                                "oracle_a_P")}))
    w("")
    mi = m[~m.cls.isin(OFF)]
    w(f"In-class settings ({len(mi)}): largest per-setting median q raw {fe(mi.q_med.max())}, shifted "
      f"{fe(mi.q_med_P.max())}; a raw {fe(mi.a_med.max())}, shifted {fe(mi.a_med_P.max())}. Verdicts raw "
      f"{dict(mi.verdict.value_counts())}; P {dict(mi.verdict_P.value_counts())}; S {dict(mi.verdict_S.value_counts())}.")
    w("")
    chg = m[(m.verdict != m.verdict_P) | (m.verdict != m.verdict_S)]
    w(f"**Verdicts that change** (any setting, P or S): {len(chg)}" + (": " + "; ".join(
        f"{setting_name(r)}: raw {r.verdict}, P {r.verdict_P}, S {r.verdict_S}" for r in chg.itertuples()) if len(chg) else "."))
    w("")
    bch = m[m.best != m.best_P]
    w(f"Best baseline re-selected differently under P: {len(bch)} settings" + (": " + "; ".join(
        f"{setting_name(r)} {r.best} -> {r.best_P}" for r in bch.itertuples()) if len(bch) else "."))
    w("")

    # ---- statements
    w("## Statements of item B, raw and shifted")
    w("")
    bc = m[(m.block == "e3") & (m.dataset == "breast_cancer") & (m.model == "knn")].iloc[0]
    w(f"* E3 breast cancer kNN, quadrature part as a share of the error (per-setting median qs): raw {f3(bc.qs_med)}, "
      f"shifted {f3(bc.qs_med_P)}; QF = q/(q + a): raw {f3(bc.QF_med)}, shifted {f3(bc.QF_med_P)}; q raw "
      f"{fe(bc.q_med)}, shifted {fe(bc.q_med_P)}; a raw {fe(bc.a_med)}, shifted {fe(bc.a_med_P)}; nmse raw "
      f"{fe(bc.nmse_med)}, shifted {fe(bc.nmse_med_P)}.")
    abc = lambda s: s[(s.block == "e3") & (s.dataset == "breast_cancer") & (s.model == "knn")].iloc[0]
    qfb_R, qfb_P = abc(ad_st_R).QFbar_med, abc(ad_st_P).QFbar_med

    def frac_word(v):
        return "about two thirds" if 0.62 <= v < 0.71 else ("more than half" if v > 0.5 else "less than half")

    w(f"  * The description 'two thirds of the error of the nearest-neighbour model on breast cancer is quadrature part' "
      f"rests on QF (raw {f3(bc.QF_med)}) and QF-bar of the addendum (raw {f3(qfb_R)}): {frac_word(bc.QF_med)}. qs was "
      f"{f3(bc.qs_med)} raw, about 60%, never two thirds. Shifted: QF {f3(bc.QF_med_P)}, QF-bar {f3(qfb_P)}, qs "
      f"{f3(bc.qs_med_P)}, so after the shift it reads '{frac_word(max(bc.QF_med_P, qfb_P))}' "
      f"(QF {frac_word(bc.QF_med_P)}, QF-bar {frac_word(qfb_P)}, qs {frac_word(bc.qs_med_P)}).")
    for tag, col, colP in (("QF > 0.5", "QF_med", "QF_med_P"), ("qs > 0.5", "qs_med", "qs_med_P")):
        a_ = mo[mo[col] > 0.5]
        b_ = mo[mo[colP] > 0.5]
        w(f"* Off-class settings with per-setting median {tag}: raw {len(a_)} ({', '.join(setting_name(r) for r in a_.itertuples()) or 'none'}); "
          f"shifted {len(b_)} ({', '.join(setting_name(r) for r in b_.itertuples()) or 'none'}).")
    xg = sdm[(sdm.model == "xgb6") & (sdm.n <= 16)]
    w(f"* E2 xgb6 (n <= 15): largest q raw {fe(xg.q_raw.max())}, shifted {fe(xg.q.max())} (P Q = 0 when Q = 0: the "
      f"structural zero survives).")
    for cls in ("E3 mlp", "E3 knn", "E3 svm", "E2 rf (n<=15)", "E2 rf (n>=30)"):
        r0, rp = ct_R[ct_R.cls == cls].iloc[0], ct_P[ct_P.cls == cls].iloc[0]
        w(f"* {cls}: class median q/a raw {fe(r0.q_med / r0.a_med)}, shifted {fe(rp.q_med / rp.a_med)}; nmse factor "
          f"(raw/shifted, class medians) {f2(r0.nmse_med / rp.nmse_med)}, q factor {f2(r0.q_med / rp.q_med) if rp.q_med > 0 else 'inf'}, "
          f"a factor {f2(r0.a_med / rp.a_med)}.")
    # per-game factors on off-class table games
    og = sdm[(~sdm.model.isin(IN_CLASS)) & (sdm.small_norm == 0)]
    # Removed share = (part_raw - part_sh)/part_raw = d/part_raw.  The value depends on which games enter: games whose
    # part sits at rounding level (below 1e-16 in nmse units; 35 off-class games have nmse < 1e-16, mostly E2 xgb6 at
    # n >= 30) give ratios of rounding noise.  Three game sets are written: "part" (each part above 1e-16, the headline),
    # "nmse" (games with raw nmse above 1e-16, same set for all parts), "all" (every off-class game, q left out where 0).
    og = og.assign(cls=[BA.class_of(b, mm, nn) for b, mm, nn in zip(og.block, og.model, og.n)])

    def removed(g, gset):
        out = {}
        for part, dcol, rcol in (("q", "dq", "q_raw"), ("a", "da", "a_raw"), ("err", "de", "nmse_raw")):
            if gset == "part":
                m = g[rcol] > 1e-16
            elif gset == "nmse":
                m = (g.nmse_raw > 1e-16) & (g[rcol] > (1e-16 if part == "q" else 0))
            else:
                m = g[rcol] > (1e-16 if part == "q" else 0)
            s = (g[dcol] / g[rcol])[m]
            out[f"{part}_removed_median"] = float(s.median()) if len(s) else np.nan
            out[f"{part}_games"] = int(m.sum())
        return out

    sets = (("part", "each part above 1e-16"), ("nmse", "raw nmse above 1e-16"),
            ("all", "all off-class games (q: above 1e-16)"))
    tot = {k: removed(og, k) for k, _ in sets}
    w("* Share of each part removed by the shift, median over off-class games. The value depends on the game set "
      "because some games sit at rounding level:")
    for k, lab in sets:
        t_ = tot[k]
        w(f"  * {lab}: quadrature part {f3(t_['q_removed_median'])} ({t_['q_games']} games), array part "
          f"{f3(t_['a_removed_median'])} ({t_['a_games']} games), whole error {f3(t_['err_removed_median'])} "
          f"({t_['err_games']} games).")
    by_cls = []
    for k, lab in sets:
        by_cls.append(dict(cls="all off-class", game_set=k, games=len(og), **tot[k],
                           cross_raw_median=float(og.x_raw.median()), cross_sh_median=float(og.x.median())))
        for cls, g in og.groupby("cls"):
            by_cls.append(dict(cls=cls, game_set=k, games=len(g), **removed(g, k),
                               cross_raw_median=float(g.x_raw.median()), cross_sh_median=float(g.x.median())))
    bct = pd.DataFrame(by_cls)
    bct.to_csv(os.path.join(OUT, "removed_share_by_class.csv"), index=False)
    w("")
    w(md(bct[["cls", "game_set", "games", "q_removed_median", "a_removed_median", "a_games", "err_removed_median",
              "err_games", "cross_raw_median", "cross_sh_median"]],
         {"q_removed_median": f3, "a_removed_median": f3, "err_removed_median": f3}))
    w("")
    rl = og[og.nmse_raw <= 1e-16]
    w(f"The sets differ through {len(rl)} off-class games whose raw nmse is at rounding level ("
      f"{', '.join(f'{c}: {k}' for c, k in rl.groupby('cls').size().items())}; raw nmse {fe(rl.nmse_raw.min())} to "
      f"{fe(rl.nmse_raw.max())}). Their ratios are rounding noise, so the 'part' set is the headline; it moves most "
      f"in the n >= 30 classes.")
    w("")
    nl = sdm[sdm.n_null > 0] if "n_null" in sdm else pd.DataFrame()
    if len(nl):
        nlo = nl[~nl.model.isin(IN_CLASS)]
        nli = nl[nl.model.isin(IN_CLASS)]
        w(f"* Features without effect (null features), {len(nl)} table games with one ({len(nlo)} off-class, "
          f"{len(nli)} in-class); all values as a share of max|phi|, largest over the game's null features.")
        w(f"  * Value the rule returns for a null feature, off-class: raw median {fe(nlo.null_val_raw_rel.median())}, "
          f"largest {fe(nlo.null_val_raw_rel.max())}; shifted median {fe(nlo.null_val_sh_rel.median())}, largest "
          f"{fe(nlo.null_val_sh_rel.max())}. In-class: raw largest {fe(nli.null_val_raw_rel.max())}, shifted largest "
          f"{fe(nli.null_val_sh_rel.max())}. Off-class the raw hybrid never returned exactly 0 for a null feature "
          f"(its array part is not 0), so the shift does not break an exact zero there; it changes the value slightly. "
          f"In-class the value stays at rounding level.")
        w(f"  * Quadrature part alone: raw exactly 0 (largest {fe(nl.null_Q_raw_rel.max())}); shifted it is -mean(Q): "
          f"off-class median {fe(nlo.null_Q_sh_rel.median())}, largest {fe(nlo.null_Q_sh_rel.max())}. Array part alone: "
          f"raw median {fe(nlo.null_A_raw_rel.median())}, largest {fe(nlo.null_A_raw_rel.max())}; shifted (P A) median "
          f"{fe(nlo.null_A_sh_rel.median())}, largest {fe(nlo.null_A_sh_rel.max())}.")
    w("")

    # ---- correlations
    w("## Secondary outcomes: correlations with the spectrum")
    w("")
    w("Spearman across the 26 off-class settings of the margin with each predictor (B's `correlations`), "
      "leave-one-data-set-out range in brackets.")
    w("")
    cr = []
    for (_, a0), (_, ap), (_, as_) in zip(cor_R.iterrows(), cor_P.iterrows(), cor_S.iterrows()):
        cr.append(dict(predictor=a0.predictor,
                       raw=f"{f2(a0.spearman)} [{f2(a0.lodo_min)}, {f2(a0.lodo_max)}]",
                       P=f"{f2(ap.spearman)} [{f2(ap.lodo_min)}, {f2(ap.lodo_max)}]",
                       S=f"{f2(as_.spearman)} [{f2(as_.lodo_min)}, {f2(as_.lodo_max)}]"))
    w(md(pd.DataFrame(cr)))
    w("")
    w("In P the predictors log10 q and log10 a are the shifted parts and log10 nmse_best is the shifted best baseline; "
      "in S the parts are shifted and the baseline raw. tail7 and mid56 are properties of the game (unchanged).")
    w("")
    off_R, off_P, off_S = (x[x.cls.isin(OFF)] for x in (st_R, st_P, st_S))
    for nm, o in (("raw", off_R), ("P", off_P), ("S", off_S)):
        w(f"* Within settings ({nm}): Spearman of the per-instance log ratio with log10 q: median "
          f"{f2(np.nanmedian(o.within_rho_q))} [{f2(np.nanmin(o.within_rho_q))}, {f2(np.nanmax(o.within_rho_q))}]; "
          f"with log10 tail7: median {f2(np.nanmedian(o.within_rho_tail7))} [{f2(np.nanmin(o.within_rho_tail7))}, "
          f"{f2(np.nanmax(o.within_rho_tail7))}].")
    w("")
    w("The hybrid's error itself against the tail of the spectrum (added here; across the 26 off-class settings, "
      "per-setting medians):")
    w("")
    et = et_R.merge(et_P, on=["predictor", "n_settings"], suffixes=("_raw", "_sh"))
    w(md(pd.DataFrame(dict(
        quantity=et.predictor,
        raw=[f"{f2(r.spearman_raw)} [{f2(r.lodo_min_raw)}, {f2(r.lodo_max_raw)}]" for r in et.itertuples()],
        shifted=[f"{f2(r.spearman_sh)} [{f2(r.lodo_min_sh)}, {f2(r.lodo_max_sh)}]" for r in et.itertuples()]))))
    w("")
    w(f"Within settings, per game, Spearman of log10 nmse with log10 tail7 (26 off-class settings): raw median "
      f"{f2(wet_R[0])} [{f2(wet_R[1])}, {f2(wet_R[2])}], shifted {f2(wet_P[0])} [{f2(wet_P[1])}, {f2(wet_P[2])}].")
    w("")

    # ---- addendum
    w("## Addendum (flip-expected array part), shifted")
    w("")
    w("Under independent flips of the array's columns A_i = (16/15) sum_{U != 0} beta_{U xor {i}} c_A(U) s_U(F) with "
      "orthonormal characters s_U(F), so E[A] = 0 and E[P A] = P E[A] = 0 (the shift is linear): the cross term "
      "still averages to 0 and Q is unchanged, hence E_flips[nmse_sh] = q_sh + a-bar_sh with")
    w("")
    w("    a-bar_sh = a-bar - (256/225) sum_{U != 0} c_A(U)^2 B_U^2 / (n |phi|^2),   B_U = sum_i beta_{U xor {i}},")
    w("")
    w("since sum_i A_i = (16/15) sum_U c_A(U) B_U s_U(F). Flip-invariant, like a-bar (c_A(U)^2 is).")
    w("")
    w("Exact check, all 2^n flip patterns on the addendum's 7 validation games:")
    w("")
    w(md(enum[["game", "n", "abar", "abar_sh", "enum_mean_a_sh", "rel_diff", "max_abs_mean_PA_over_phi",
               "q_sh_plus_abar_sh", "enum_mean_nmse_sh", "nmse_rel_diff", "abar_sh_over_abar"]],
         {"rel_diff": lambda x: f"{x:.1e}", "max_abs_mean_PA_over_phi": lambda x: f"{x:.1e}",
          "nmse_rel_diff": lambda x: f"{x:.1e}", "abar_sh_over_abar": f3}))
    w("")
    mc["r"] = mc.mc_nmse / mc.exp_nmse
    mc["r_sh"] = mc.mc_nmse_sh / mc.exp_nmse_sh
    mcs = mc.groupby(["block", "dataset", "model"]).agg(r_med=("r", "median"), r_sh_med=("r_sh", "median")).reset_index()
    w(f"Check on item S2's stored flip draws (`../../S2_array_sensitivity/results_shift/rows.csv`, flip arm, "
      f"{int(mc.n_draws.median())} draws per game, {len(mc)} off-class table games): per game, mean over draws of the "
      f"stored shifted nmse against q_sh + mean over draws of a-bar_sh (each draw's own array). Per-setting median "
      f"ratio, raw {f3(mcs.r_med.min())} to {f3(mcs.r_med.max())} (S2: 0.988 to 1.008), shifted "
      f"{f3(mcs.r_sh_med.min())} to {f3(mcs.r_sh_med.max())}; pooled over all games sum(MC)/sum(expected): raw "
      f"{f3(mc.mc_nmse.sum() / mc.exp_nmse.sum())}, shifted {f3(mc.mc_nmse_sh.sum() / mc.exp_nmse_sh.sum())}.")
    mcs.to_csv(os.path.join(OUT, "addendum_flips_shift_s2_draws_by_setting.csv"), index=False)
    w("")
    w("Class table (medians over settings of per-setting medians, [min, max] over settings). Raw = "
      "`../results/addendum_flips.md` (recomputed with its own code); shifted: every quantity for the shifted rule "
      "(q_sh, a_sh, a-bar_sh, QF_sh = q_sh/(q_sh + a_sh), QF-bar_sh = q_sh/(q_sh + a-bar_sh)).")
    w("")
    rows3 = []
    for cls in AF.OFF_CLASSES:
        r0 = ad_cr_R[ad_cr_R.cls == cls].iloc[0]
        r1 = ad_cr_P[ad_cr_P.cls == cls].iloc[0]
        for c, f_ in (("q_med", fe), ("a_med", fe), ("abar_med", fe), ("a_over_abar_med", f2), ("QF_med", fe),
                      ("QFbar_med", fe), ("share_U6_med", f2), ("nmse_med", fe)):
            rows3.append(dict(cls=cls, quantity=c, raw=f"{f_(r0[c])} [{f_(r0[c + '_lo'])}, {f_(r0[c + '_hi'])}]",
                              shifted=f"{f_(r1[c])} [{f_(r1[c + '_lo'])}, {f_(r1[c + '_hi'])}]"))
    w(md(pd.DataFrame(rows3)))
    w("")
    ad_off = ash[~ash.in_class.astype(bool)]
    ad_off_r = add[~add.in_class.astype(bool)]
    w(f"Per game (off-class, 600 table games): a-bar_sh / a-bar median {f3((ash.abar / addm.abar)[~ash.in_class.astype(bool)].median())} "
      f"[{f3((ash.abar / addm.abar)[~ash.in_class.astype(bool)].min())}, {f3((ash.abar / addm.abar)[~ash.in_class.astype(bool)].max())}]; "
      f"a / a-bar range raw {f2(ad_off_r.a_over_abar.min())} to {f2(ad_off_r.a_over_abar.max())}, shifted "
      f"{f2(ad_off.a_over_abar.min())} to {f2(ad_off.a_over_abar.max())}; per-setting median a/a-bar raw "
      f"[{f2(ad_st_R[ad_st_R.cls.isin(AF.OFF_CLASSES)].a_over_abar_med.min())}, {f2(ad_st_R[ad_st_R.cls.isin(AF.OFF_CLASSES)].a_over_abar_med.max())}], "
      f"shifted [{f2(ad_st_P[ad_st_P.cls.isin(AF.OFF_CLASSES)].a_over_abar_med.min())}, {f2(ad_st_P[ad_st_P.cls.isin(AF.OFF_CLASSES)].a_over_abar_med.max())}]. "
      f"Settings with QF-bar > 0.5: raw {int((ad_st_R[ad_st_R.cls.isin(AF.OFF_CLASSES)].QFbar_med > 0.5).sum())}, shifted "
      f"{int((ad_st_P[ad_st_P.cls.isin(AF.OFF_CLASSES)].QFbar_med > 0.5).sum())}. 'T without i' share: not defined for "
      f"the shifted expectation (the removed term mixes T with and without i).")
    w("")
    so = ad_st_P[ad_st_P.cls.isin(AF.OFF_CLASSES)].merge(ad_st_R[["block", "dataset", "n", "model", "q_med", "a_med", "abar_med", "QF_med", "QFbar_med", "a_over_abar_med"]],
                                                           on=["block", "dataset", "n", "model"], suffixes=("_sh", "_raw"))
    w(md(pd.DataFrame(dict(setting=[f"{r.block} {r.dataset} {r.model}" for r in so.itertuples()],
                           abar_raw=so.abar_med_raw, abar_sh=so.abar_med_sh, a_over_abar_raw=so.a_over_abar_med_raw,
                           a_over_abar_sh=so.a_over_abar_med_sh, QFbar_raw=so.QFbar_med_raw, QFbar_sh=so.QFbar_med_sh)),
         {"a_over_abar_raw": f2, "a_over_abar_sh": f2}))
    w("")

    # ---- S2 diagnostic
    w("## Item S2's additional diagnostic (spread over flipped arrays predicts the array part), shifted")
    w("")
    w(f"Recomputed on the {len(tq)} off-class table games (part T) by running the frozen library's hybrid on the saved "
      f"tables with the benchmark's columns and the 4 diagnostic flip patterns (`s2_lib.diag_flips`); shifted values = "
      f"the library's `efficient_values()` (equal to values - gap/n to {dgate['lib_shift_vs_own']:.1e} |phi|). Gate "
      f"against `../../S2_array_sensitivity/results_shift/diag.csv` (raw): nmse0 {dgate['nmse0']:.1e}, a0 "
      f"{dgate['a0']:.1e}, pred_L2 {dgate['pred_L2']:.1e}, pred_L4 {dgate['pred_L4']:.1e}, practical L4 "
      f"{dgate['pred_practical_L4']:.1e}, a-bar {dgate['abar0']:.1e} (relative, on the {dgate['games'] - dgate['n_rounding']} games with nmse0 above 1e-20; the other {dgate['n_rounding']} are at rounding level, largest absolute difference over all games {dgate['abs_max']:.1e} in nmse units); identity of Section 5.2 "
      f"{dgate['identity_max']:.1e}. Raw class table against `results/diag_by_class.csv` (part T rows): "
      f"{dt_gate[0]:.1e} ({dt_gate[1] or '-'}).")
    w("")
    w("Shifted: pred = sum over features of the sample variance of the shifted values over L flipped arrays / |phi|^2 "
      "(= raw spread - variance of the gap / n); compared with draw 0's shifted nmse (rho), shifted array part |P A_0|^2 "
      "(pred/a, rho_a) and a-bar_sh (pred/a-bar).")
    w("")
    rows4 = []
    for _, r0 in dt_R.iterrows():
        r1 = dt_P[(dt_P.cls == r0.cls) & (dt_P.part == r0.part)].iloc[0]
        for c in ("rho_nmse_L4", "pred_over_a_L4", "pred_over_abar_L4", "rho_a_L4", "rho_nmse_L2", "pred_over_a_L2",
                  "pred_over_abar_L2", "rho_a_L2", "rho_nmse_practical_L4"):
            rows4.append(dict(cls=r0.cls, part=r0.part, quantity=c, raw=f3(r0[c]), shifted=f3(r1[c])))
    w(md(pd.DataFrame(rows4)))
    w("")
    w(f"Ranges over the classes (part T only here): rank correlation with 4 flips raw "
      f"{f2(dt_R.rho_nmse_L4.min())}-{f2(dt_R.rho_nmse_L4.max())}, shifted {f2(dt_P.rho_nmse_L4.min())}-{f2(dt_P.rho_nmse_L4.max())}; "
      f"ratio pred/a with 4 flips raw {f2(dt_R.pred_over_a_L4.min())}-{f2(dt_R.pred_over_a_L4.max())}, shifted "
      f"{f2(dt_P.pred_over_a_L4.min())}-{f2(dt_P.pred_over_a_L4.max())}; rank correlation with 2 flips raw "
      f"{f2(dt_R.rho_nmse_L2.min())}-{f2(dt_R.rho_nmse_L2.max())}, shifted {f2(dt_P.rho_nmse_L2.min())}-{f2(dt_P.rho_nmse_L2.max())}. "
      f"The raw part-M rows (E2 rf and xgb6 at 30, 79, 101 features) are not redone: the diagnostic's flipped-array values "
      f"are not stored and recomputing them needs model calls; S2's shifted units do not include n = 79, 101.")
    w("")

    # ---- every change that is weaker or worse for the rule
    w("## Changes that are weaker or worse for the rule (all found by the script)")
    w("")
    shr = mo[mo.margin_P < mo.margin]
    w(f"* Off-class settings whose margin shrinks under P: {len(shr)}" + (": " + "; ".join(
        f"{setting_name(r)} {f2(r.margin)} -> {f2(r.margin_P)}" for r in shr.itertuples()) if len(shr) else
        f" (smallest change {f2((mo.margin_P - mo.margin).min())}); lowest interval end raw {f2(mo.ci_lo.min())}, "
        f"P {f2(mo.ci_lo_P.min())}."))
    lo_dn = mo[mo.ci_lo_P < mo.ci_lo]
    w(f"* Off-class settings whose lower interval end falls under P: {len(lo_dn)}" + (": " + "; ".join(
        f"{setting_name(r)} {f2(r.ci_lo)} -> {f2(r.ci_lo_P)}" for r in lo_dn.itertuples()) if len(lo_dn) else "."))
    w(f"* P1 (the quadrature part matters more for mlp/knn than for svm/rf): verdict raw '{p1_R['verdict']}', shifted "
      f"'{p1_P['verdict']}'; the quadrature share shrinks: smallest mlp/knn qs {fe(p1_R['min_target'])} -> "
      f"{fe(p1_P['min_target'])}, largest svm/rf qs {fe(p1_R['max_comparison'])} -> {fe(p1_P['max_comparison'])}.")
    w(f"* E3 breast cancer kNN: QF {f3(bc.QF_med)} -> {f3(bc.QF_med_P)}, QF-bar {f3(qfb_R)} -> {f3(qfb_P)} "
      f"('two thirds' becomes 'more than half').")
    w(f"* Within settings, Spearman of the per-instance log ratio with log10 tail7 (off-class median): raw "
      f"{f3(np.nanmedian(off_R.within_rho_tail7))}, P {f3(np.nanmedian(off_P.within_rho_tail7))}; with log10 q: raw "
      f"{f3(np.nanmedian(off_R.within_rho_q))}, P {f3(np.nanmedian(off_P.within_rho_q))}.")
    neg_q = int(((sdm.q_raw - sdm.dq) < 0)[~sdm.model.isin(IN_CLASS) & (sdm.small_norm == 0)].sum())
    neg_a = int(((sdm.a_raw - sdm.da) < 0)[~sdm.model.isin(IN_CLASS) & (sdm.small_norm == 0)].sum())
    w(f"* Off-class games where the identity gives a shifted part below 0 before clipping (rounding level): "
      f"q {neg_q}, a {neg_a}.")
    sa = so.assign(d_raw=np.abs(np.log(so.a_over_abar_med_raw)), d_sh=np.abs(np.log(so.a_over_abar_med_sh)))
    fa = sa[sa.d_sh > sa.d_raw]
    w(f"* Addendum, per-setting median a/a-bar further from 1 after the shift: {len(fa)} of {len(sa)} settings: " +
      "; ".join(f"{r.block} {r.dataset} {r.model} {f3(r.a_over_abar_med_raw)} -> {f3(r.a_over_abar_med_sh)}"
                for r in fa.itertuples()) + ".")
    worse = []
    for _, r0 in dt_R.iterrows():
        r1 = dt_P[(dt_P.cls == r0.cls) & (dt_P.part == r0.part)].iloc[0]
        for c in ("rho_nmse_L4", "rho_nmse_L2", "rho_a_L4", "rho_a_L2"):
            if r1[c] < r0[c]:
                worse.append(f"{r0.cls} {c} {f3(r0[c])} -> {f3(r1[c])}")
        for c in ("pred_over_a_L4", "pred_over_a_L2", "pred_over_abar_L4"):
            if abs(np.log(r1[c])) > abs(np.log(r0[c])):
                worse.append(f"{r0.cls} {c} {f3(r0[c])} -> {f3(r1[c])}")
    w(f"* S2 diagnostic, class statistics that get worse (rank correlation lower, or ratio further from 1): "
      f"{len(worse)}: " + "; ".join(worse) + ".")
    w("")
    w(f"Compute: {time.perf_counter() - T0:.0f} s, one process.")
    with open(os.path.join(OUT, "summary_shift.md"), "w") as fh:
        fh.write("\n".join(W) + "\n")
    log(f"wrote {rel(os.path.join(OUT, 'summary_shift.md'))} ({time.perf_counter() - T0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
