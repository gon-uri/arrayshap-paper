"""Independent verification of item B re-scored with the shift (efficient normalisation).

An independent recomputation: it does not import the code that wrote results_shift/; it reads
results_shift/ files only at the very end, to compare numbers.  It imports only the item's own
analysis functions (B: analyze.py, spectrum_lib.py, addendum_flips.py; S2: s2_lib.py, analyze.diag_table;
the benchmark summariser e2_summarize).

Run from the repository root (one process, a few minutes, no model call):

    PYTHONPATH=experiments/vendor:experiments OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        .venv/bin/python experiments/rev/B_spectrum/verify_shift.py

Writes only experiments/rev/B_spectrum/verify_shift.txt.

Shift: phi_sh = phi_raw - gap/n, gap = sum(phi_raw) - (v(N) - v(empty)).  Identity per row:
sq_err_sh = sq_err - gap^2/n (clipped at 0).  For the split err = Q + A of the hybrid: q_sh = q - (sum Q)^2/(n|phi|^2),
a_sh = a - (sum A)^2/(n|phi|^2), x_sh = x - 2 sumQ sumA/(n|phi|^2); sums of Q and A from the gap columns of B's oracle
rows (each carries the common rounding term sum(phi) - (v(N) - v(empty))) and, on table games, directly from the
vectors.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import importlib.util  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
EXP = os.path.dirname(REV)
ROOT = os.path.dirname(EXP)
S2_DIR = os.path.join(REV, "S2_array_sensitivity")
for p in (os.path.join(EXP, "vendor"), EXP, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import e2_summarize as S  # noqa: E402
import spectrum_lib as L  # noqa: E402
import addendum_flips as AF  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


BA = _load("b_analyze", os.path.join(HERE, "analyze.py"))
sys.path.insert(0, S2_DIR)
import s2_lib as S2  # noqa: E402
S2A = _load("s2_analyze", os.path.join(S2_DIR, "analyze.py"))

OUT = os.path.join(HERE, "verify_shift.txt")
FLOOR = 1e-16
LINES: list[str] = []
T0 = time.perf_counter()


def say(*a):
    s = " ".join(str(x) for x in a)
    LINES.append(s)
    print(s, flush=True)


def lg(x):
    return np.log10(np.maximum(np.asarray(x, dtype=float), FLOOR))


def relmax(a, b, floor=0.0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b) & (np.abs(b) > floor)
    if not ok.any():
        return float("nan")
    return float(np.max(np.abs(a[ok] - b[ok]) / np.abs(b[ok])))


def spearman(a, b):
    return BA.spearman(a, b)


# =========================================================================== 1. stored benchmark rows
def load_src(src):
    d = pd.read_csv(os.path.join(EXP, "results", src, "all_rows.csv"), low_memory=False)
    for c, v in S.NEW_COLUMNS.items():
        if c not in d.columns:
            d[c] = v
    d["status"] = d.status.astype(str)
    d["warnings"] = d["warnings"].astype(object).where(d["warnings"].notna(), "").astype(str)
    d["nmse_raw"] = d.nmse.astype(float)
    pre = d.sq_err - d.efficiency_gap ** 2 / d.n
    d["clip_neg"] = pre < -1e-12 * d.sq_err.abs().clip(lower=1e-300)
    d["nmse_shid"] = np.maximum(pre, 0.0) / d.exact_norm_sq
    d.loc[~np.isfinite(d.nmse_raw), "nmse_shid"] = np.nan
    return d


def run_paired(d, col_rule, col_base):
    """e2_summarize's own pipeline (cell_table consumes the rng first, as summarize() does)."""
    x = d.copy()
    x["nmse"] = np.where(x.kind == "baseline", x[col_base], x[col_rule])
    x["valid"] = x.status.str.startswith("ok") & np.isfinite(x.nmse)
    rng = np.random.default_rng(12345)
    pi = S.per_instance(x)
    att = S.attempted(x)
    S.cell_table(pi, att, rng)
    paired, _ = S.paired_table(pi, att, rng)
    return pi, paired


def own_best(d, col):
    """Own implementation of the best-baseline selection at the hybrid's budget (no bootstrap)."""
    v = d[d.status.str.startswith("ok") & np.isfinite(d[col])].copy()
    v = v.assign(budget_tag=v.budget_tag.astype(str).str.split("|")).explode("budget_tag")
    v = v[v.budget_tag == "hybrid"]
    h = v[(v.method == "hybrid")].groupby(["dataset", "model", "instance"])[col].mean()
    b = v[v.kind == "baseline"].groupby(["dataset", "model", "method", "instance"])[col].mean()
    out = {}
    for (ds, model), hs in h.groupby(level=[0, 1]):
        hs = hs.droplevel([0, 1])
        bb = b.loc[(ds, model)] if (ds, model) in b.index.droplevel([2, 3]) else None
        meds = {}
        for name, s in bb.groupby(level=0):
            s = s.droplevel(0)
            if 2 * len(s.index.intersection(hs.index)) >= len(hs):
                meds[name] = float(s.median())
        best = min(meds, key=meds.get)
        s = bb.loc[best]
        j = pd.concat([hs.rename("h"), s.rename("b")], axis=1, join="inner").dropna()
        out[(ds, model)] = dict(best=best, margin=float(np.median(lg(j.b) - lg(j.h))), per_inst=s)
    return out


say("# Verification of item B with the shift (independent recomputation)")
say("")
say("## 1. Stored benchmark rows, best baseline, margins")
st_src = {}
for src in ("e2", "e3"):
    d = load_src(src)
    hyb = d[(d.method == "hybrid") & (d.budget_tag == "hybrid")]
    base = d[d.kind == "baseline"]
    say(f"{src}: rows {len(d)}; baseline rows with negative sq_err - gap^2/n beyond 1e-12 relative (clipped): "
        f"{int(base.clip_neg.sum())}; hybrid rows clipped {int(hyb.clip_neg.sum())}")
    pi_r, pr = run_paired(d, "nmse_raw", "nmse_raw")
    pi_p, pp = run_paired(d, "nmse_shid", "nmse_shid")
    pi_s, ps = run_paired(d, "nmse_shid", "nmse_raw")
    stored = pd.read_csv(os.path.join(EXP, "results", src, "paired.csv"))
    key = ["dataset", "model", "rule", "baseline"]
    a = stored[stored.is_best & (stored.rule == "hybrid")].set_index(["dataset", "model"])
    b = pr[pr.is_best & (pr.rule == "hybrid")].set_index(["dataset", "model"])
    j = a.join(b, rsuffix="_v", how="inner")
    say(f"  gate (R) paired.csv hybrid best rows: {len(j)} of {len(a)}; same best {int((j.baseline == j.baseline_v).sum())}; "
        f"max |median diff| {np.nanmax(np.abs(j.median_log10_ratio - j.median_log10_ratio_v)):.2e}; "
        f"max |ci_lo diff| {np.nanmax(np.abs(j.ci_lo - j.ci_lo_v)):.2e}; max |ci_hi diff| {np.nanmax(np.abs(j.ci_hi - j.ci_hi_v)):.2e}")
    ob_r, ob_p = own_best(d, "nmse_raw"), own_best(d, "nmse_shid")
    pb = pp[pp.is_best & (pp.rule == "hybrid")].set_index(["dataset", "model"])
    agree_r = sum(ob_r[k]["best"] == b.loc[k, "baseline"].replace("best: ", "") for k in ob_r)
    agree_p = sum(ob_p[k]["best"] == pb.loc[k, "baseline"].replace("best: ", "") for k in ob_p)
    dm = max(abs(ob_p[k]["margin"] - pb.loc[k, "median_log10_ratio"]) for k in ob_p)
    say(f"  own best-baseline selection agrees with paired_table: raw {agree_r}/{len(ob_r)}, shifted {agree_p}/{len(ob_p)}; "
        f"own shifted margin vs paired_table max diff {dm:.1e}")
    st_src[src] = dict(d=d, pr=pr, pp=pp, ps=ps, pi_r=pi_r, pi_p=pi_p, own_p=ob_p)

# =========================================================================== 2. B rows and decomposition
dec = pd.read_csv(os.path.join(HERE, "results", "decomp.csv"))
rows = pd.read_csv(os.path.join(HERE, "results", "all_rows.csv"), low_memory=False)
gk = ["block", "dataset", "model", "instance"]
gp = rows[rows.method.isin(["hybrid", "hybrid:exact_midpoint", "hybrid:exact_quadrature"])].pivot_table(
    index=gk, columns="method", values="efficiency_gap", aggfunc="first")
gp.columns = ["gH", "gQ", "gA"]
sqH = rows[rows.method == "hybrid"].set_index(gk).sq_err.rename("sqH")
dec = dec.join(gp, on=gk).join(sqH, on=gk)
dec["eps"] = dec.gQ + dec.gA - dec.gH           # = sum(phi) - (v(N) - v(empty)) (common rounding term)
nsd = dec.exact_norm_sq.clip(lower=1e-300)
nn = dec.n.astype(float)
dec["nmse_sh"] = np.maximum(dec.nmse - dec.gH ** 2 / (nn * nsd), 0.0)
dec["q_sh"] = np.maximum(dec.q - dec.gQ ** 2 / (nn * nsd), 0.0)
dec["a_sh"] = np.maximum(dec.a - dec.gA ** 2 / (nn * nsd), 0.0)
dec["x_sh"] = dec.x - 2 * dec.gQ * dec.gA / (nn * nsd)
off_g = (dec.in_class == 0) & (dec.small_norm == 0)
say("")
say("## 2. Decomposition from stored gaps")
say(f"games {len(dec)}; max |eps|/|phi| (rounding term common to the three gaps) over all games "
    f"{np.nanmax(np.abs(dec.eps) / np.sqrt(nsd)):.2e}")
say(f"split adds up, off-class: max |nmse_sh - (q_sh+a_sh+x_sh)| {np.nanmax(np.abs(dec.nmse_sh - dec.q_sh - dec.a_sh - dec.x_sh)[off_g]):.2e} (nmse units)")
neg = {c: int(((dec[c.replace('_sh', '')] - (dec['g' + c[0].upper() if c != 'nmse_sh' else 'gH'] ** 2) / (nn * nsd)) < 0)[off_g].sum())
       for c in ("q_sh", "a_sh", "nmse_sh")}
say(f"off-class games where the identity went below 0 before clipping: {neg}")

# R's direct shifted hybrid
Rg = pd.read_csv(os.path.join(REV, "R_shift", "results", "games.csv"), low_memory=False)
Rh = Rg[Rg.method == "hybrid"].set_index(gk)[["nmse_sh", "nmse"]].rename(columns={"nmse_sh": "R_sh", "nmse": "R_raw"})
jj = dec.join(Rh, on=gk)
ok = jj.small_norm == 0
say(f"identity (B gaps) vs R direct shifted hybrid on {int(jj.R_sh.notna().sum())} games: max abs {np.nanmax(np.abs(jj.nmse_sh - jj.R_sh)[ok]):.2e}, "
    f"max rel (where R_sh > 1e-14) {relmax(jj.nmse_sh[ok & (jj.R_sh > 1e-14)], jj.R_sh[ok & (jj.R_sh > 1e-14)]):.2e}")

# =========================================================================== 3. table loop
say("")
say("## 3. Table games: direct vectors, per-order array part, flips, S2 draws, S2 diagnostic")
s2rows = pd.read_csv(os.path.join(S2_DIR, "results_shift", "rows.csv"), low_memory=False)
s2T = s2rows[(s2rows.part == "T")]
s2diag_stored = pd.read_csv(os.path.join(S2_DIR, "results_shift", "diag.csv"))
tab = dec[dec.block.isin(["e3", "e2_small"])].copy()
per_game, per_draw, enum_checks = [], [], []
ENUM = {("e3", "bike_sharing", "mlp", 0), ("e2_small", "bike_sharing", "rf", 0), ("e2_small", "forest_fires", "xgb6", 4)}
c2_cache: dict = {}


def c2_of(n, col_seed):
    k = (n, int(col_seed))
    if k not in c2_cache:
        A = S2.make_array(n, int(col_seed), np.zeros(n, dtype=bool))
        c2_cache[k] = S2.char_sums(A) ** 2
    return c2_cache[k]


for (n, inst), grp in tab.groupby(["n", "instance"]):
    n, inst = int(n), int(inst)
    masks, pc = L.popcounts(n)
    c2_cache.clear()
    sd = s2T[(s2T.n == n) & (s2T.instance == inst) & (s2T.arm == "flip") & (s2T.draw >= 1)]
    seeds = sorted(sd.col_seed.unique())
    for _, r in grp.iterrows():
        blk, ds, model = r.block, r.dataset, r.model
        t = AF.load_table(blk, ds, model, inst, n)
        g = AF.game_quantities(t, n, inst)
        ns = float(r.exact_norm_sq)
        nsd_ = max(ns, 1e-300)
        Q, Arr, bz = g["Q"], g["Arr"], g["bz"]
        sQ, sA = float(Q.sum()), float(Arr.sum())
        # per-order array part
        m = L.moebius(t, n)
        c = L.per_order_components(m, n, pc)
        Abench, rows_b, cA = AF.array_of(n, inst)
        Dk = L.array_part_by_order(m, n, Abench, c, pc)
        Ak = L.MID_HYBRID * Dk
        PAk = Ak - Ak.mean(1, keepdims=True)
        a5 = float((Ak[5] ** 2).sum() / nsd_) if n >= 5 else 0.0
        a6 = float((Ak[6] ** 2).sum() / nsd_) if n >= 6 else 0.0
        a7 = float((Ak[7:].sum(0) ** 2).sum() / nsd_) if n >= 7 else 0.0
        a5s = float((PAk[5] ** 2).sum() / nsd_) if n >= 5 else 0.0
        a6s = float((PAk[6] ** 2).sum() / nsd_) if n >= 6 else 0.0
        a7s = float((PAk[7:].sum(0) ** 2).sum() / nsd_) if n >= 7 else 0.0
        # flip expectation, raw and shifted
        beta = g["beta"]
        b2 = beta ** 2
        W = np.zeros(1 << n)
        Bs = np.zeros(1 << n)
        for i in range(n):
            W += b2[masks ^ (1 << i)]
            Bs += beta[masks ^ (1 << i)]
        B2 = Bs ** 2
        W[0] = 0.0
        B2[0] = 0.0

        def abar_pair(c2):
            raw = (256.0 / 225.0) * float(c2 @ W) / nsd_
            return raw, raw - (256.0 / 225.0) * float(c2 @ B2) / (n * nsd_)

        abar_r, abar_s = abar_pair(cA ** 2)
        # null features
        mx = float(np.abs(t).max())
        null = [i for i in range(n) if float(np.abs(t[masks | (1 << i)] - t[masks]).max()) <= 1e-12 * max(mx, 1e-300)]
        phi_t = g["phi"]
        maxphi = float(np.abs(phi_t).max())
        gH = float(r.gH)
        # S2 diagnostic: 4 flipped arrays, column seed = instance
        flips = S2.diag_flips(n, inst)
        Af_list, hat_list = [], []
        vN, v0 = float(t[-1]), float(t[0])
        for f in flips:
            Af = S2.make_array(n, inst, f)
            mid = L.array_contrast(Af, t[L.mask_index(Af)])
            A_f = L.MID_HYBRID * (mid - bz)
            Af_list.append(A_f)
            hat = phi_t + Q + A_f
            hat_list.append(hat)
        Afs = np.array(Af_list)
        hats = np.array(hat_list)
        hats_sh = hats - ((hats.sum(1) - (vN - v0)) / n)[:, None]
        rec = dict(block=blk, dataset=ds, n=n, model=model, instance=inst, in_class=int(r.in_class), small_norm=int(r.small_norm),
                   exact_norm_sq=ns, sQ=sQ, sA=sA, q_dir=float(Q @ Q / nsd_), a_dir=float(Arr @ Arr / nsd_),
                   q_sh_dir=float((Q - Q.mean()) @ (Q - Q.mean()) / nsd_), a_sh_dir=float((Arr - Arr.mean()) @ (Arr - Arr.mean()) / nsd_),
                   x_sh_dir=float(2 * (Q - Q.mean()) @ (Arr - Arr.mean()) / nsd_),
                   a_5=a5, a_6=a6, a_ge7=a7, a_5_sh=a5s, a_6_sh=a6s, a_ge7_sh=a7s,
                   abar=abar_r, abar_addendum=g["abar"], abar_sh=abar_s,
                   n_null=len(null),
                   null_Q_raw=max((abs(Q[i]) for i in null), default=np.nan) / maxphi if null else np.nan,
                   null_Q_sh=max((abs(Q[i] - Q.mean()) for i in null), default=np.nan) / maxphi if null else np.nan,
                   null_val_raw=max((abs(Q[i] + Arr[i]) for i in null), default=np.nan) / maxphi if null else np.nan,
                   null_val_sh=max((abs(Q[i] + Arr[i] - gH / n) for i in null), default=np.nan) / maxphi if null else np.nan)
        for Lk in (2, 4):
            h = hats[:Lk]
            hs = hats_sh[:Lk]
            s2r = float(np.sum(np.var(h, axis=0, ddof=1)))
            s2s = float(np.sum(np.var(hs, axis=0, ddof=1)))
            mr, ms = h.mean(0), hs.mean(0)
            rec[f"pred_L{Lk}"] = s2r / nsd_
            rec[f"pred_practical_L{Lk}"] = s2r / max(float(mr @ mr), 1e-300)
            rec[f"pred_sh_L{Lk}"] = s2s / nsd_
            rec[f"pred_practical_sh_L{Lk}"] = s2s / max(float(ms @ ms), 1e-300)
        # S2 stored flip draws of this game
        gd = sd[(sd.block == blk) & (sd.dataset == ds) & (sd.model == model)]
        if len(gd):
            ar, ash = [], []
            for cs in gd.col_seed.values:
                x1, x2 = abar_pair(c2_of(n, cs))
                ar.append(x1)
                ash.append(x2)
            ar, ash = np.array(ar), np.array(ash)
            rec.update(n_draws=len(gd), mc_raw=float(gd.nmse.mean()), mc_sh=float(gd.nmse_sh.mean()),
                       abar_draw_mean=float(ar.mean()), abar_sh_draw_mean=float(ash.mean()),
                       abar_draw_vs_stored=relmax(ar, gd.abar.values, 1e-25))
        # exact enumeration of all flips on a few games
        if (blk, ds, model, inst) in ENUM:
            allf = np.arange(1 << n, dtype=np.int64)
            mids = AF.flipped_midpoints(t, rows_b, allf, n)
            A_all = L.MID_HYBRID * (mids - bz[None, :])
            PA = A_all - A_all.mean(1, keepdims=True)
            e_sh = float(((PA ** 2).sum(1) / nsd_).mean())
            Pe = (Q - Q.mean())[None, :] + PA
            e_nm = float(((Pe ** 2).sum(1) / nsd_).mean())
            q_sh_d = rec["q_sh_dir"]
            enum_checks.append(dict(game=f"{blk} {ds} {model} i{inst}", n=n, abar_sh=abar_s, enum_mean_a_sh=e_sh,
                                    rel=abs(e_sh - abar_s) / abar_s, nmse_sh_rel=abs(e_nm - (q_sh_d + abar_s)) / (q_sh_d + abar_s),
                                    mean_PA=float(np.abs(PA.mean(0)).max() / np.sqrt(nsd_))))
        per_game.append(rec)
    say(f"  n={n} instance={inst}: {len(grp)} games, {time.perf_counter() - T0:.0f} s")

TG = pd.DataFrame(per_game)
TG = TG.merge(dec[gk + ["n", "nmse", "q", "a", "x", "nmse_sh", "q_sh", "a_sh", "x_sh", "gQ", "gA", "gH", "eps"]], on=gk + ["n"])
offT = (TG.in_class == 0) & (TG.small_norm == 0)
say("")
say(f"table games {len(TG)} (off-class {int(offT.sum())})")
say(f"  q, a from tables vs decomp.csv (off-class, rel where > 1e-14): q {relmax(TG.q_dir[offT & (TG.q > 1e-14)], TG.q[offT & (TG.q > 1e-14)]):.1e}, "
    f"a {relmax(TG.a_dir[offT], TG.a[offT]):.1e}")
for c in ("q_sh", "a_sh", "x_sh"):
    dd = np.abs(TG[c + "_dir"] - TG[c])[offT]
    big = offT & (TG[c].abs() > 1e-14)
    say(f"  {c} identity (stored gaps) vs direct vectors: max abs {dd.max():.1e}; max rel where |value|>1e-14 "
        f"{relmax(TG[c][big], TG[c + '_dir'][big]):.1e}")
say(f"  sum Q (table) vs gap of exact_midpoint row - eps: max abs/|phi| {np.nanmax(np.abs(TG.sQ - (TG.gQ - TG.eps)) / np.sqrt(TG.exact_norm_sq)):.1e}; "
    f"sum A vs gA: {np.nanmax(np.abs(TG.sA - TG.gA) / np.sqrt(TG.exact_norm_sq)):.1e}")
say(f"  my a-bar vs addendum a-bar (off-class, rel): {relmax(TG.abar[offT], TG.abar_addendum[offT], 1e-20):.1e}")
say(f"  S2 draws: my per-draw a-bar vs stored abar column: max rel {np.nanmax(TG.abar_draw_vs_stored[offT]):.1e}")
say("  exact enumeration over all 2^n flips (shifted):")
for e in enum_checks:
    say(f"    {e['game']} n={e['n']}: a-bar_sh {e['abar_sh']:.6e} enum mean {e['enum_mean_a_sh']:.6e} rel {e['rel']:.1e}; "
        f"E nmse_sh vs q_sh + a-bar_sh rel {e['nmse_sh_rel']:.1e}; max|mean PA|/|phi| {e['mean_PA']:.1e}")

# =========================================================================== 4. settings: raw (gate), P, S
say("")
say("## 4. Settings, class table, P1, P2, correlations")
stored_settings = pd.read_csv(os.path.join(HERE, "results", "settings.csv"))
dec = dec.merge(TG[gk + ["a_5_sh", "a_6_sh", "a_ge7_sh", "abar", "abar_sh"]], on=gk, how="left")
dec["cls"] = [BA.class_of(b, m, n) for b, m, n in zip(dec.block, dec.model, dec.n)]


def shares(df, sfx):
    nm, q, a, x = df["nmse" + sfx], df["q" + sfx], df["a" + sfx], df["x" + sfx]
    ok = nm >= 1e-16
    df["qs" + sfx] = np.where(ok, q / nm.where(ok, 1), np.nan)
    df["as" + sfx] = np.where(ok, a / nm.where(ok, 1), np.nan)
    df["xs" + sfx] = np.where(ok, x / nm.where(ok, 1), np.nan)
    df["QF" + sfx] = np.where(q + a > 0, q / (q + a).where(q + a > 0, 1), np.nan)
    df["sqrt_nmse" + sfx] = np.sqrt(nm)


dec["nmse_"] = dec.nmse
for c in ("q", "a", "x"):
    dec[c + "_"] = dec[c]
shares(dec, "_")
shares(dec, "_sh")


def settings_for(conv):
    """conv: 'R' raw/raw, 'P' all shifted, 'S' rule shifted, baselines raw."""
    sfx = "_" if conv == "R" else "_sh"
    out = []
    for (block, ds, n, model), g in dec.groupby(["block", "dataset", "n", "model"]):
        use = g[g.small_norm == 0]
        src = "e3" if block == "e3" else "e2"
        P = {"R": st_src[src]["pr"], "P": st_src[src]["pp"], "S": st_src[src]["ps"]}[conv]
        pi = st_src[src]["pi_r" if conv in ("R", "S") else "pi_p"]
        sb = P[P.is_best & (P.rule == "hybrid") & (P.dataset == ds) & (P.model == model)].iloc[0]
        best = sb.baseline.replace("best: ", "")
        bpi = pi[(pi.dataset == ds) & (pi.model == model) & (pi.method == best) & (pi.budget_tag == "hybrid")].set_index("instance").nmse
        nb = bpi.reindex(use.instance.values).values
        nh = use["nmse" + sfx].values
        r = dict(block=block, dataset=ds, n=int(n), model=model, cls=g.cls.iloc[0], n_games=len(g))
        for c in ("nmse", "sqrt_nmse", "q", "a", "x", "qs", "as", "xs", "QF"):
            v = use[c + sfx].astype(float)
            r[c + "_med"] = float(np.nanmedian(v)) if np.isfinite(v).any() else np.nan
        for c in ("a_5", "a_6", "a_ge7"):
            v = use[c if conv == "R" else c + "_sh"].astype(float)
            r[c + "_med"] = float(np.nanmedian(v)) if np.isfinite(v).any() else np.nan
        for c in ("mid56", "tail7"):
            r[c + "_med"] = float(np.nanmedian(use[c]))
        lr = lg(nb) - lg(nh)
        r.update(best=best, margin=float(sb.median_log10_ratio), ci_lo=float(sb.ci_lo), ci_hi=float(sb.ci_hi),
                 verdict=BA.verdict(float(sb.ci_lo), float(sb.ci_hi)), margin_recomputed=float(np.median(lr)),
                 log_nmse_best_med=float(np.median(lg(nb))), log_nmse_hyb_med=float(np.median(lg(nh))),
                 nmse_best_med=float(np.median(nb)), within_rho_q=spearman(lr, lg(use["q" + sfx].values)),
                 within_rho_tail7=spearman(lr, lg(use.tail7.values)))
        out.append(r)
    return pd.DataFrame(out)


ST = {c: settings_for(c) for c in ("R", "P", "S")}
# gate (R) against B's settings.csv
m = ST["R"].merge(stored_settings, on=["block", "dataset", "n", "model"], suffixes=("", "_st"))
gate = {}
for c in ("nmse_med", "q_med", "a_med", "x_med", "qs_med", "as_med", "QF_med", "a_5_med", "a_6_med", "a_ge7_med", "margin",
          "ci_lo", "ci_hi", "log_nmse_best_med", "log_nmse_hyb_med", "nmse_best_med", "within_rho_q"):
    gate[c] = relmax(m[c], m[c + "_st"], 1e-300)
say(f"gate (R) vs results/settings.csv ({len(m)} settings): " + ", ".join(f"{k} {v:.1e}" for k, v in gate.items()))
say(f"  verdicts equal: {int((m.verdict == m.verdict_st).sum())}/{len(m)}; best equal {int((m.best == m.best_st).sum())}/{len(m)}; "
    f"margin_recomputed vs paired median max diff {np.nanmax(np.abs(m.margin_recomputed - m.margin)[m.n_games == 30]):.1e}")
for conv in ("P", "S"):
    s = ST[conv]
    say(f"  {conv}: margin_recomputed vs paired_table median max diff {np.nanmax(np.abs(s.margin_recomputed - s.margin)):.1e}")

OFF = BA.OFF_CLASSES
cmp = ST["R"][["block", "dataset", "n", "model", "cls", "best", "margin", "ci_lo", "ci_hi", "verdict"]].merge(
    ST["P"][["block", "dataset", "n", "model", "best", "margin", "ci_lo", "ci_hi", "verdict", "nmse_med", "nmse_best_med"]],
    on=["block", "dataset", "n", "model"], suffixes=("_R", "_P")).merge(
    ST["S"][["block", "dataset", "n", "model", "best", "margin", "ci_lo", "ci_hi", "verdict"]].rename(
        columns={"best": "best_S", "margin": "margin_S", "ci_lo": "ci_lo_S", "ci_hi": "ci_hi_S", "verdict": "verdict_S"}),
    on=["block", "dataset", "n", "model"])
cmp["off"] = cmp.cls.isin(OFF)
for conv in ("P", "S"):
    for grp_name, mask in (("off-class", cmp.off), ("in-class", ~cmp.off)):
        vc = cmp[mask]["verdict_" + conv].value_counts().to_dict()
        ch = cmp[mask & (cmp["verdict_" + conv] != cmp.verdict_R)]
        say(f"  {conv} {grp_name}: verdicts {vc}; changed {len(ch)}: "
            + "; ".join(f"{r.block} {r.dataset} {r.model} {r.verdict_R}->{r['verdict_' + conv]}" for _, r in ch.iterrows()))
say(f"  P best baseline changed in {int((cmp.best_R != cmp.best_P).sum())} of {len(cmp)} settings: "
    + "; ".join(f"{r.block} {r.dataset} {r.model} {r.best_R}->{r.best_P}" for _, r in cmp[cmp.best_R != cmp.best_P].iterrows()))
say(f"  P vs S margin max |diff| {np.nanmax(np.abs(cmp.margin_P - cmp.margin_S)):.1e}")
dn = cmp[cmp.off & (cmp.margin_P < cmp.margin_R - 1e-12)]
say(f"  off-class settings whose margin SHRINKS under P (shift helps the best baseline more): {len(dn)}: "
    + "; ".join(f"{r.block} {r.dataset} {r.model} {r.margin_R:.3f}->{r.margin_P:.3f}" for _, r in dn.iterrows()))
dn = cmp[~cmp.off & (np.abs(cmp.margin_P - cmp.margin_R) > 1e-9)]
say(f"  in-class settings whose margin moves under P: {len(dn)}: "
    + "; ".join(f"{r.block} {r.dataset} {r.model} {r.margin_R:.3f}->{r.margin_P:.3f} ({r.verdict_P})" for _, r in dn.iterrows()))
say(f"  smallest off-class ci_lo: R {cmp[cmp.off].ci_lo_R.min():.3f}, P {cmp[cmp.off].ci_lo_P.min():.3f}, S {cmp[cmp.off].ci_lo_S.min():.3f}")
say("")
say("Per off-class setting (margin and interval R | P | S; best R/P):")
for _, r in cmp[cmp.off].sort_values(["block", "model", "dataset"]).iterrows():
    say(f"  {r.block:8s} {r.dataset:22s} {r.model:5s} R {r.margin_R:5.2f} [{r.ci_lo_R:5.2f},{r.ci_hi_R:5.2f}] | "
        f"P {r.margin_P:5.2f} [{r.ci_lo_P:5.2f},{r.ci_hi_P:5.2f}] | S {r.margin_S:5.2f} [{r.ci_lo_S:5.2f},{r.ci_hi_S:5.2f}]  {r.best_R}/{r.best_P}")

CT = {c: BA.class_table(ST[c]) for c in ("R", "P", "S")}
ctab = pd.read_csv(os.path.join(HERE, "results", "table_decomposition.csv"))
g = CT["R"].set_index("cls")
h = ctab.set_index("cls")
num = [c for c in g.columns if c not in ("verdicts",) and c in h.columns]
say("")
say(f"gate (R) class table vs table_decomposition.csv: max rel diff {max(relmax(g[c], h[c], 1e-300) for c in num):.1e}; "
    f"verdict strings equal {bool((g.verdicts == h.verdicts).all())}")
say("Class table (R -> P; S margin):")
cols = ["nmse_med", "q_med", "a_med", "x_med", "qs_med", "qs_med_lo", "qs_med_hi", "as_med", "xs_med", "QF_med", "a_5_med", "a_6_med",
        "a_ge7_med", "margin", "margin_lo", "margin_hi"]
for cls in g.index:
    gr, gp_ = CT["R"].set_index("cls").loc[cls], CT["P"].set_index("cls").loc[cls]
    gs = CT["S"].set_index("cls").loc[cls]
    say(f"  {cls}: " + "; ".join(f"{c} {gr[c]:.3g}->{gp_[c]:.3g}" for c in cols) + f"; margin S {gs['margin']:.3g}; verdicts P '{gp_['verdicts']}' S '{gs['verdicts']}'")

for conv in ("R", "P", "S"):
    p1, p1q, p2 = BA.p1_rule(ST[conv]), BA.p1_rule(ST[conv], "QF_med"), BA.p2_rule(ST[conv])
    say(f"P1 {conv}: {p1['verdict']}; min target {p1['min_target']:.3e}; max comparison {p1['max_comparison']:.3e}; "
        + ", ".join(f"{k} {v:.3e}" for k, v in p1["class_medians"].items()))
    say(f"P1-QF {conv}: {p1q['verdict']}; min target {p1q['min_target']:.3e}; max comparison {p1q['max_comparison']:.3e}; "
        + ", ".join(f"{k} {v:.3e}" for k, v in p1q["class_medians"].items()))
    say(f"P2 {conv}: G_h {p2['G_h']:.4f} G_b {p2['G_b']:.4f} D {p2['D']:.4f} s_h {p2['s_h']:.3f} {p2['label']}")

say("")
bc = {c: ST[c].set_index(["block", "dataset", "model"]).loc[("e3", "breast_cancer", "knn")] for c in ("R", "P", "S")}
say("E3 breast_cancer knn: " + "; ".join(f"{c}: qs {bc[c].qs_med:.4f} QF {bc[c].QF_med:.4f} as {bc[c].as_med:.4f} xs {bc[c].xs_med:.4f} "
                                          f"q {bc[c].q_med:.3e} a {bc[c].a_med:.3e} nmse {bc[c].nmse_med:.3e} margin {bc[c].margin:.3f}"
                                          for c in ("R", "P")))
for conv in ("R", "P"):
    o = ST[conv][ST[conv].cls.isin(OFF)]
    hi = o[o.qs_med > 0.5]
    hiq = o[o.QF_med > 0.5]
    say(f"  {conv}: off-class settings with per-setting median qs > 0.5: {len(hi)} ({', '.join(hi.dataset + ' ' + hi.model)}); "
        f"QF > 0.5: {len(hiq)} ({', '.join(hiq.dataset + ' ' + hiq.model)})")
# game-level share q/(nmse) for bc knn, mean form
gbc = dec[(dec.block == "e3") & (dec.dataset == "breast_cancer") & (dec.model == "knn")]
say(f"  breast_cancer knn game level: median q/nmse raw {np.median(gbc.q / gbc.nmse):.3f} shifted {np.median(gbc.q_sh / gbc.nmse_sh):.3f}; "
    f"sum q / sum nmse raw {gbc.q.sum() / gbc.nmse.sum():.3f} shifted {gbc.q_sh.sum() / gbc.nmse_sh.sum():.3f}")

# removed shares
o = dec[(dec.cls.isin(OFF)) & (dec.small_norm == 0)]
okq = o.q > 1e-16
say(f"removed share, off-class games (median): q {np.median(1 - o.q_sh[okq] / o.q[okq]):.4f} (games with q>1e-16: {int(okq.sum())}), "
    f"a {np.median(1 - o.a_sh / o.a):.4f}, nmse {np.median(1 - o.nmse_sh / o.nmse):.4f}")
for cls in OFF:
    oc = o[o.cls == cls]
    okc = oc.q > 1e-16
    say(f"  {cls}: q {np.median(1 - oc.q_sh[okc] / oc.q[okc]) if okc.any() else float('nan'):.3f} a {np.median(1 - oc.a_sh / oc.a):.3f} "
        f"nmse {np.median(1 - oc.nmse_sh / oc.nmse):.3f}")
# cross term sign
for cls in OFF:
    oc = o[o.cls == cls]
    say(f"  cross term {cls}: share of games x>0 raw {np.mean(oc.x > 0):.2f} shifted {np.mean(oc.x_sh > 0):.2f}; "
        f"games with q_sh + a_sh < nmse_sh: {int(((oc.q_sh + oc.a_sh) < oc.nmse_sh).sum())} of {len(oc)} (raw q+a<nmse: {int(((oc.q + oc.a) < oc.nmse).sum())})")

# correlations
say("")
for conv in ("R", "P", "S"):
    cr = BA.correlations(ST[conv])
    say(f"correlations {conv}: " + "; ".join(f"{r.predictor} {r.spearman:.4f} [{r.lodo_min:.3f},{r.lodo_max:.3f}]" for _, r in cr.iterrows()))
    o = ST[conv][ST[conv].cls.isin(OFF)]
    say(f"  {conv}: Spearman settings nmse_med vs log10 tail7 {spearman(lg(o.nmse_med), lg(o.tail7_med)):.4f}; "
        f"within rho q median {np.nanmedian(o.within_rho_q):.3f} [{np.nanmin(o.within_rho_q):.3f},{np.nanmax(o.within_rho_q):.3f}]; "
        f"within rho tail7 median {np.nanmedian(o.within_rho_tail7):.3f} [{np.nanmin(o.within_rho_tail7):.3f},{np.nanmax(o.within_rho_tail7):.3f}]")
ccsv = pd.read_csv(os.path.join(HERE, "results", "correlations.csv"))
say(f"gate (R) correlations.csv max abs diff: {np.nanmax(np.abs(BA.correlations(ST['R'])[['spearman','lodo_min','lodo_max']].values - ccsv[['spearman','lodo_min','lodo_max']].values)):.1e}")

# =========================================================================== 5. addendum shifted
say("")
say("## 5. Flip expectation (addendum), shifted")
TG["cls"] = [BA.class_of(b, m_, n) for b, m_, n in zip(TG.block, TG.model, TG.n)]
To = TG[TG.cls.isin(OFF) & (TG.small_norm == 0)].copy()
To["r_raw"] = np.where(To.abar > 1e-20, To.a / To.abar, np.nan)
To["r_sh"] = np.where(To.abar_sh > 1e-20, To.a_sh / To.abar_sh, np.nan)
To["QFbar"] = To.q / (To.q + To.abar)
To["QFbar_sh"] = To.q_sh / (To.q_sh + To.abar_sh)
sg = To.groupby(["block", "dataset", "model", "cls"]).agg(r_raw=("r_raw", "median"), r_sh=("r_sh", "median"),
                                                          QFbar=("QFbar", "median"), QFbar_sh=("QFbar_sh", "median"),
                                                          abar=("abar", "median"), abar_sh=("abar_sh", "median")).reset_index()
say(f"per-setting median a/a-bar: raw [{sg.r_raw.min():.3f}, {sg.r_raw.max():.3f}], shifted [{sg.r_sh.min():.3f}, {sg.r_sh.max():.3f}]")
for _, r in sg.iterrows():
    say(f"  {r.block} {r.dataset} {r.model}: a/abar {r.r_raw:.3f}->{r.r_sh:.3f}; QFbar {r.QFbar:.3e}->{r.QFbar_sh:.3e}; abar {r.abar:.3e}->{r.abar_sh:.3e}")
cm = sg.groupby("cls")[["QFbar", "QFbar_sh", "r_raw", "r_sh"]].median()
say("class medians QF-bar raw -> shifted: " + "; ".join(f"{k} {v.QFbar:.3e}->{v.QFbar_sh:.3e}" for k, v in cm.iterrows()))
say(f"games with negative a-bar_sh: {int((To.abar_sh < 0).sum())}; a_sh > a: {int((To.a_sh > To.a + 1e-30).sum())}")
# MC vs closed form on S2 draws
mc = To.dropna(subset=["mc_sh"]).copy()
mc["ratio_raw"] = mc.mc_raw / (mc.q + mc.abar_draw_mean)
q_sh_rows = mc.q_sh_dir
mc["ratio_sh"] = mc.mc_sh / (q_sh_rows + mc.abar_sh_draw_mean)
ms = mc.groupby(["block", "dataset", "model"]).agg(raw=("ratio_raw", "median"), sh=("ratio_sh", "median"), nd=("n_draws", "min")).reset_index()
say(f"S2 draws: {len(mc)} games, draws per game min {int(mc.n_draws.min())}; per-setting median of MC mean / closed form: "
    f"raw [{ms.raw.min():.4f}, {ms.raw.max():.4f}], shifted [{ms.sh.min():.4f}, {ms.sh.max():.4f}]; per-game range shifted "
    f"[{mc.ratio_sh.min():.3f}, {mc.ratio_sh.max():.3f}]")
s2set = pd.read_csv(os.path.join(S2_DIR, "results", "settings.csv"))
s2set = s2set[s2set.part == "T"].dropna(subset=["mc_over_expected_med"])
mm = ms.merge(s2set[["block", "dataset", "model", "mc_over_expected_med"]], on=["block", "dataset", "model"])
say(f"  gate (R): raw per-setting MC ratio vs S2 results/settings.csv max abs diff {np.max(np.abs(mm.raw - mm.mc_over_expected_med)):.1e} ({len(mm)} settings)")

# =========================================================================== 6. S2 diagnostic shifted
say("")
say("## 6. S2 diagnostic (part T), shifted")
b0 = s2T[(s2T.draw == 0) & (s2T.arm == "bench")].set_index(gk)[["nmse", "nmse_sh", "a", "abar"]]
D = TG.join(b0, on=gk, rsuffix="_s2")
D["part"] = "T"
D["identity_max"] = 0.0
D["nmse0"], D["a0"], D["abar0"] = D.nmse_s2, D.a_s2, D.abar_s2
raw = D.copy()
sh = D.copy()
sh["nmse0"] = D.nmse_sh_s2
sh["a0"] = D.a_sh_dir
sh["abar0"] = D.abar_sh
for Lk in (2, 4):
    sh[f"pred_L{Lk}"] = D[f"pred_sh_L{Lk}"]
    sh[f"pred_practical_L{Lk}"] = D[f"pred_practical_sh_L{Lk}"]
dr, ds_ = S2A.diag_table(raw), S2A.diag_table(sh)
stored_dg = pd.read_csv(os.path.join(S2_DIR, "results", "diag_by_class.csv"))
stored_dg = stored_dg[stored_dg.part == "T"].set_index("cls")
dr_i = dr.set_index("cls")
numc = [c for c in dr_i.columns if c.startswith(("rho", "pred"))]
say(f"gate (R): my raw diag table vs S2 results/diag_by_class.csv part T, max abs diff {max(np.nanmax(np.abs(dr_i[c] - stored_dg.loc[dr_i.index, c])) for c in numc):.1e}")
dsg = s2diag_stored[s2diag_stored.part == "T"].set_index(gk)
jd = D.join(dsg[["pred_L4", "nmse0"]], on=gk, rsuffix="_st")
okd = (jd.in_class == 0) & (jd.small_norm == 0)
say(f"  my pred_L4 (from table vectors) vs results_shift/diag.csv pred_L4: max rel (where > 1e-25) "
    f"{relmax(jd.pred_L4[okd & (jd.pred_L4_st > 1e-25)], jd.pred_L4_st[okd & (jd.pred_L4_st > 1e-25)]):.1e}")
dsi = ds_.set_index("cls")
for c in ("rho_nmse_L4", "pred_over_a_L4", "rho_nmse_L2", "pred_over_a_L2", "rho_a_L4", "pred_over_abar_L4"):
    say(f"  {c}: raw [{dr_i[c].min():.3f}, {dr_i[c].max():.3f}] shifted [{dsi[c].min():.3f}, {dsi[c].max():.3f}]  per class raw/shifted: "
        + ", ".join(f"{k} {dr_i.loc[k, c]:.3f}/{dsi.loc[k, c]:.3f}" for k in dr_i.index))

# null features
nf = TG[TG.n_null > 0]
nfo = nf[nf.cls.isin(OFF)] if "cls" in nf else nf
say("")
say(f"null features: table games with a null feature {len(nf)} (off-class {len(nfo)}); off-class, as share of max|phi|: "
    f"quadrature part raw max {nfo.null_Q_raw.max():.1e} shifted median {nfo.null_Q_sh.median():.1e} max {nfo.null_Q_sh.max():.1e}; "
    f"hybrid value raw median {nfo.null_val_raw.median():.1e} max {nfo.null_val_raw.max():.1e}; shifted median {nfo.null_val_sh.median():.1e} max {nfo.null_val_sh.max():.1e}")
nfi = nf[~nf.cls.isin(OFF)]
say(f"  in-class games with a null feature: {len(nfi)}; hybrid value raw max {nfi.null_val_raw.max():.1e}, shifted max {nfi.null_val_sh.max():.1e}")

# =========================================================================== 7. compare with the analyst (read only now)
say("")
say("## 7. Comparison with the analyst's files (read only after the numbers above)")
AD = os.path.join(HERE, "results_shift")
try:
    sbs = pd.read_csv(os.path.join(AD, "settings_shift_P.csv"))
    mm = ST["P"].merge(sbs, on=["block", "dataset", "n", "model"], suffixes=("", "_an"))
    for c in ("margin", "ci_lo", "ci_hi", "qs_med", "QF_med", "q_med", "a_med", "x_med", "nmse_med", "log_nmse_hyb_med", "log_nmse_best_med",
              "a_5_med", "a_6_med", "a_ge7_med"):
        if c + "_an" in mm:
            say(f"  settings_shift_P {c}: max rel diff {relmax(mm[c], mm[c + '_an'], 1e-300):.1e}")
    if "verdict_an" in mm:
        say(f"  verdicts equal {int((mm.verdict == mm.verdict_an).sum())}/{len(mm)}; best equal {int((mm.best == mm.best_an).sum())}/{len(mm)}")
except Exception as e:  # noqa: BLE001
    say(f"  settings_shift_P.csv: {type(e).__name__} {e}")
for fn in ("table_decomposition_shift_P.csv", "correlations_shift.csv", "addendum_flips_shift_settings.csv", "s2_diag_by_class_shift.csv",
           "addendum_flips_shift_s2_draws_by_setting.csv", "removed_share_by_class.csv", "correlations_error_tail_shift.csv"):
    p = os.path.join(AD, fn)
    if os.path.exists(p):
        x = pd.read_csv(p)
        say(f"  {fn}: columns {list(x.columns)[:14]}")
        say("    " + x.head(8).to_string(max_cols=14, float_format=lambda v: f"{v:.4g}").replace("\n", "\n    "))
try:
    import json

    pj = json.load(open(os.path.join(AD, "primary_shift.json")))
    say("  primary_shift.json: " + json.dumps(pj, default=str)[:1500])
except Exception as e:  # noqa: BLE001
    say(f"  primary_shift.json: {type(e).__name__} {e}")

say("")
say(f"Total {time.perf_counter() - T0:.0f} s, one process, no model call.")
with open(OUT, "w") as fh:
    fh.write("\n".join(LINES) + "\n")
