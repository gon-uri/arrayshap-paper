#!/usr/bin/env python
"""Item J re-scored with the shift.

    PYTHONPATH=experiments/vendor:experiments .venv/bin/python \
        experiments/rev/J_controlled_games/results_shift/analyze_shift.py

Reads results/all_rows.csv and results/games.csv of item J (read only) and writes into this folder.
No model call.  The shift: phi_sh = phi_raw - gap/n, gap = sum(phi_raw) - (v(N) - v(empty)); for any
estimate nmse_sh = nmse_raw - gap^2 / (n |phi|^2) (orthogonal projection).

Shifted values used here:
  * rules and oracles: the stored "+eff" rows (computed by J's units from the estimate vector; the library's
    additive correction), checked against the identity applied to the raw row (largest deviation reported);
  * baselines and the regressions on E: the identity from the stored sq_err and efficiency_gap (one seed per
    game and budget in J; clipped at 0);
  * the error split of the hybrid, Simpson and the flip averages (q, a, x): Q = exactmid - phi and
    A = est - exactmid have sums gap(exactmid) and gap(est) - gap(exactmid), so the shifted parts are
    q - gQ^2/(n|phi|^2), a - gA^2/(n|phi|^2), x - 2 gQ gA/(n|phi|^2) (checked: q_sh + a_sh + x_sh = nmse(+eff),
    q_sh = nmse(exactmid+eff));
  * null features: J's null_max_abs of the raw and "+eff" rows, divided by max_j |phi_j| regenerated from
    J's closed forms (games.make_game).

Three conventions, each run through J's own analysis functions (analyze.py, imported; same seeds and
10,000 resamples):
  (R) raw against raw  -> must reproduce results/*.csv (gate; table gate_raw.csv);
  (P) all shifted      -> rules and oracles shifted, every baseline and regression shifted, best re-selected;
  (S) ours shifted, others as published -> shifted rules against the stored raw baselines.
The frozen predictions of the raw error (pred_q, pred_a, pred_flip_nmse) are not carried into (P) and (S), so
flips_P/S.csv (observed / predicted flip error) are empty by design; efficiency_P/S.csv are empty because the
'+eff' rows are the rules themselves there (the raw-against-'+eff' gain is results/efficiency.csv, unchanged).
"""
from __future__ import annotations

import io
import os
import sys

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True      # import J's, R's and the figure's modules without writing into their folders
HERE = os.path.dirname(os.path.abspath(__file__))
JDIR = os.path.dirname(HERE)
REV = os.path.dirname(JDIR)
ROOT = os.path.dirname(os.path.dirname(REV))
SRC = os.path.join(JDIR, "results")
import importlib.util  # noqa: E402


def _load(name: str, path: str):
    """Import a module from its file (item J and item R both have an analyze.py)."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


if JDIR not in sys.path:
    sys.path.insert(0, JDIR)
R = _load("r_lib", os.path.join(REV, "R_shift", "r_lib.py"))          # item R: nmse_sh_from_stored
JG = _load("games", os.path.join(JDIR, "games.py"))                    # item J's games (closed forms)
A = _load("j_analyze", os.path.join(JDIR, "analyze.py"))               # item J's analysis

FLOOR = A.FLOOR
NS = A.NS
VAL = ["nmse", "sq_err", "rel_err", "max_abs_err", "efficiency_gap", "gap_rel", "null_max_abs", "null_rms",
       "null_rel", "n_zero"]
SPLIT = ["q", "a", "x", "qs", "as", "xs", "QF"]
PRED = ["pred_q", "pred_a", "pred_flip_nmse"]
RULES = ["hybrid", "hermite(2,2)", "simpson_oa", "hybrid_flipL1", "hybrid_flipL4", "hybrid_flipL16",
         "simpson_flipL1", "simpson_flipL4", "simpson_flipL16", "hybrid_exactmid", "simpson_exactmid"]
CONV = ("raw", "P", "S")
CONV_NAME = {"raw": "(R) raw", "P": "(P) all shifted", "S": "(S) ours shifted, others as published"}


def rel(p: str) -> str:
    return os.path.relpath(p, ROOT)


# =============================================================================== shifted rows
def identity_check(rows: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Stored '+eff' nmse against the identity applied to the raw row of the same game and rule."""
    ok = A.ok_rows(rows)
    raw = ok[ok.kind.isin(["rule", "oracle"])].set_index(["game_id", "method"])
    eff = ok[ok.kind.isin(["rule_effcorr", "oracle_effcorr"])].copy()
    eff["base"] = eff.method.str.replace("+eff", "", regex=False)
    eff = eff.set_index(["game_id", "base"])
    ix = raw.index.intersection(eff.index)
    r, e = raw.loc[ix], eff.loc[ix]
    ident = R.nmse_sh_from_stored(r.sq_err, r.efficiency_gap, r.n, r.exact_norm_sq)
    d = pd.DataFrame(dict(nmse_raw=r.nmse.values, nmse_eff=e.nmse.values, nmse_identity=ident), index=ix)
    d["abs_dev"] = (d.nmse_eff - d.nmse_identity).abs()
    d["rel_dev"] = d.abs_dev / d.nmse_raw.where(d.nmse_raw > 0)
    d["gap_eff_rel"] = np.abs(e.efficiency_gap.values) / np.sqrt(r.exact_norm_sq.values)
    big = d.nmse_eff > 1e-16
    s = dict(pairs=len(d), missing=len(raw) - len(ix), max_abs_dev=float(d.abs_dev.max()),
             max_rel_dev_of_raw=float(d.rel_dev.max()),
             max_rel_dev_of_shifted=float((d.abs_dev[big] / d.nmse_eff[big]).max()),
             worse_than_raw=int((d.nmse_eff > d.nmse_raw * (1 + 1e-12) + 1e-28).sum()),
             max_gap_after=float(d.gap_eff_rel.max()))
    # strict count: '+eff' nmse above the raw nmse at all, and by more than 1e-15 relative
    exc = d.nmse_eff - d.nmse_raw
    up = exc > 0
    real = up & (exc > 1e-12 * d.nmse_raw) & (d.nmse_raw > 1e-20)      # above rounding of a non-exact estimate
    s.update(worse_strict=int(up.sum()), worse_max_excess_abs=float(exc[up].max()) if up.any() else 0.0,
             worse_max_excess_rel_nonexact=float((exc[up & (d.nmse_raw > 1e-20)] / d.nmse_raw[up & (d.nmse_raw > 1e-20)]).max())
             if (up & (d.nmse_raw > 1e-20)).any() else 0.0,
             worse_exact_rows=int((up & (d.nmse_raw <= 1e-20)).sum()),
             worse_exact_max_eff=float(d.nmse_eff[up & (d.nmse_raw <= 1e-20)].max()) if (up & (d.nmse_raw <= 1e-20)).any() else 0.0,
             worse_beyond_rounding=int(real.sum()))
    d["eff_above_raw"] = up.values
    return d.reset_index(), s


def shifted_split(rows: pd.DataFrame) -> pd.DataFrame:
    """Shifted q, a, x of the rows that carry a split (raw rule rows with q), indexed like ``rows``."""
    ok = rows[rows.kind == "rule"]
    has = ok[ok.q.notna()]
    gaps = rows[rows.kind == "oracle"].set_index(["game_id", "method"]).efficiency_gap
    em = np.where(has.method.str.startswith("hybrid"), "hybrid_exactmid", "simpson_exactmid")
    gQ = gaps.reindex(pd.MultiIndex.from_arrays([has.game_id.values, em])).values
    gA = has.efficiency_gap.values - gQ
    c = has.n.values * has.exact_norm_sq.values
    q = has.q.values - gQ ** 2 / c
    a = has.a.values - gA ** 2 / c
    x = has.x.values - 2 * gQ * gA / c
    out = pd.DataFrame(dict(q=q, a=a, x=x), index=has.index)
    out["gQ"], out["gA"] = gQ, gA
    return out


def build(rows: pd.DataFrame, shift_baselines: bool) -> tuple[pd.DataFrame, dict]:
    """Rows with every rule/oracle carrying its shifted values (from its '+eff' row) and, if
    ``shift_baselines``, every baseline and regression on E shifted through the identity.  The '+eff'
    rows themselves are dropped (the rules are now defined with the shift)."""
    r = rows.copy()
    m_eff = r.kind.isin(["rule_effcorr", "oracle_effcorr"])
    eff = r[m_eff].copy()
    eff["base"] = eff.method.str.replace("+eff", "", regex=False)
    effi = eff.drop_duplicates(["game_id", "base"]).set_index(["game_id", "base"])
    r = r[~m_eff].copy()
    is_rule = r.kind.isin(["rule", "oracle"]).values
    idx = pd.MultiIndex.from_arrays([r.game_id.values[is_rule], r.method.values[is_rule]])
    for c in VAL:
        r.loc[is_rule, c] = effi[c].reindex(idx).values
    # split
    sp = shifted_split(rows[~m_eff])
    chk = {}
    if len(sp):
        nm = r.loc[sp.index, "nmse"].values
        tot = sp.q + sp.a + sp.x
        emn = effi.nmse.reindex(pd.MultiIndex.from_arrays(
            [r.loc[sp.index, "game_id"].values,
             np.where(r.loc[sp.index, "method"].str.startswith("hybrid"), "hybrid_exactmid", "simpson_exactmid")])).values
        chk = dict(split_rows=len(sp), split_sum_max_abs_dev=float(np.nanmax(np.abs(tot.values - nm))),
                   q_vs_exactmid_eff_max_abs_dev=float(np.nanmax(np.abs(sp.q.values - emn))),
                   split_min_q=float(sp.q.min()), split_min_a=float(sp.a.min()))
        q, a, x = sp.q.clip(lower=0), sp.a.clip(lower=0), sp.x
        r.loc[sp.index, "q"], r.loc[sp.index, "a"], r.loc[sp.index, "x"] = q, a, x
        big = nm >= 1e-16
        r.loc[sp.index, "qs"] = np.where(big, q / np.where(big, nm, 1), np.nan)
        r.loc[sp.index, "as"] = np.where(big, a / np.where(big, nm, 1), np.nan)
        r.loc[sp.index, "xs"] = np.where(big, x / np.where(big, nm, 1), np.nan)
        r.loc[sp.index, "QF"] = np.where(q + a > 0, q / (q + a).where(q + a > 0, 1), np.nan)
    r.loc[is_rule, PRED] = np.nan
    if shift_baselines:
        b = r.kind.isin(["baseline", "regression_on_E"]).values & r.nmse.notna().values
        sh = R.nmse_sh_from_stored(r.sq_err[b], r.efficiency_gap[b], r.n[b], r.exact_norm_sq[b])
        big = r.nmse[b] > 1e-16
        chk.update(baseline_rows=int(b.sum()),
                   baseline_max_abs_gap=float(np.abs(r.efficiency_gap[b]).max()),
                   baseline_max_abs_nmse_change=float(np.max(np.abs(r.nmse[b] - sh))),
                   baseline_min_nmse_factor=float(np.min(sh[big.values] / r.nmse[b][big])))
        r.loc[b, "sq_err"] = np.maximum(r.sq_err[b] - r.efficiency_gap[b] ** 2 / r.n[b], 0.0)
        r.loc[b, "nmse"] = sh
        r.loc[b, "rel_err"] = np.sqrt(sh)
        r.loc[b, ["efficiency_gap", "gap_rel"]] = 0.0
    return r, chk


# =============================================================================== J's analysis per convention
def run_j(rows: pd.DataFrame, games: pd.DataFrame, pred) -> dict:
    cells = A.cell_table(rows)
    pdf = A.paired_table(rows)
    hyp, extra = A.hypotheses(rows, pdf, cells, games, pred)
    sec = A.secondary(rows, games, pred, None)
    s9 = pd.concat([A.paired_named(rows, "hybrid", m, "hybrid", "hybrid") for m in ("kADDSHAP-3@E", "KernelSHAP@E")],
                   ignore_index=True)
    flipeq = pd.concat([A.paired_named(rows, f"hybrid_flipL{L}", "PermutationAntithetic", f"hybrid_flipL{L}",
                                       f"hybrid_flipL{L}") for L in (4, 16)], ignore_index=True)
    return dict(rows=rows, cells=cells, paired=pdf, primary=pdf[(pdf.dataset == "J_order") & pdf.is_best],
                hypotheses=hyp, crossover=extra["crossover"], s9=s9, flipeq=flipeq, **sec)


TABLES = {"cells": "cells.csv", "paired": "paired.csv", "primary": "primary.csv", "hypotheses": "hypotheses.csv",
          "crossover": "crossover.csv", "decomposition": "decomposition.csv", "jumps": "jumps.csv",
          "nulls": "nulls.csv", "efficiency": "efficiency.csv", "warnings": "warnings.csv",
          "threshold": "threshold.csv", "flips": "flips.csv", "s9": "regression_on_E.csv",
          "flipeq": "flips_equal_count.csv"}


def roundtrip(df: pd.DataFrame) -> pd.DataFrame:
    return pd.read_csv(io.StringIO(df.to_csv(index=False)), low_memory=False)


def gate_table(out: dict) -> pd.DataFrame:
    """(R) against the stored tables of item J: same shape, same strings, numbers to rounding."""
    g = []
    for k, f in TABLES.items():
        old = pd.read_csv(os.path.join(SRC, f), low_memory=False)
        new = roundtrip(out[k])
        row = dict(table=f, rows_stored=len(old), rows_recomputed=len(new),
                   same_columns=list(old.columns) == list(new.columns))
        maxabs, maxrel, nstr, nnan = 0.0, 0.0, 0, 0
        if row["same_columns"] and len(old) == len(new):
            for c in old.columns:
                a, b = old[c], new[c]
                if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
                    a, b = a.astype(float).values, b.astype(float).values
                    fa, fb = np.isfinite(a), np.isfinite(b)
                    nnan += int((fa != fb).sum())
                    both = fa & fb
                    if both.any():
                        d = np.abs(a[both] - b[both])
                        maxabs = max(maxabs, float(d.max()))
                        maxrel = max(maxrel, float((d / np.maximum(np.abs(a[both]), 1e-300)).max()))
                else:
                    sa = a.astype(object).where(a.notna(), "<missing>").astype(str).values
                    sb = b.astype(object).where(b.notna(), "<missing>").astype(str).values
                    nstr += int((sa != sb).sum())
        row.update(max_abs_diff=maxabs, max_rel_diff=maxrel, string_mismatches=nstr, nan_mismatches=nnan)
        row["reproduced"] = bool(row["same_columns"] and len(old) == len(new) and nstr == 0 and nnan == 0
                                 and maxrel <= 1e-9)
        g.append(row)
    return pd.DataFrame(g)


# =============================================================================== null features
def null_table(rows: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Per game and rule: largest |value| of a null feature over max_j |phi_j|, raw and shifted, plus the
    zero estimate's shifted error (for the prediction 'hybrid vs returning 0 for the residual')."""
    phimax, zero = {}, {}
    for gid in games.game_id:
        sw, ns, lab, rep = gid.split("|")
        gm = JG.make_game(sw, int(ns[1:]), lab, int(rep[1:]))
        phi = gm.shapley()
        phimax[gid] = float(np.abs(phi).max())
        # zero estimate for the residual: error = -phi(lam r); phi(lam r) from the residual draws
        if gm.resid_coefs is not None and len(gm.resid_groups) and gm.lam != 0.0:
            pr = np.zeros(gm.n)
            for T, c in zip(gm.resid_groups, gm.resid_coefs):
                pr[list(T)] += gm.lam * c / len(T)
            ns2 = float(phi @ phi)
            zero[gid] = (float(pr @ pr) / ns2, float(pr @ pr - pr.sum() ** 2 / gm.n) / ns2)
    ok = A.ok_rows(rows)
    raw = ok[ok.method.isin(RULES)].set_index(["game_id", "method"])
    eff = ok[ok.method.isin([m + "+eff" for m in RULES])].copy()
    eff["base"] = eff.method.str.replace("+eff", "", regex=False)
    eff = eff.set_index(["game_id", "base"])
    ix = raw.index.intersection(eff.index)
    ix.names = ["game_id", "method"]
    t = pd.DataFrame(dict(dataset=raw.loc[ix, "dataset"].values, n=raw.loc[ix, "n"].values,
                          model=raw.loc[ix, "model"].values, null_raw=raw.loc[ix, "null_max_abs"].values,
                          null_sh=eff.loc[ix, "null_max_abs"].values), index=ix).reset_index()
    t["phimax"] = t.game_id.map(phimax)
    t["k"] = t.model.map(A.k_of)
    t["raw_rel"] = t.null_raw / t.phimax
    t["sh_rel"] = t.null_sh / t.phimax
    t["raw_exact0"] = t.null_raw == 0.0
    t["raw_zero_1e12"] = t.raw_rel <= 1e-12
    t["sh_zero_1e12"] = t.sh_rel <= 1e-12
    z = pd.DataFrame([(g, a, b) for g, (a, b) in zero.items()], columns=["game_id", "zero_nmse", "zero_nmse_sh"])
    return t, z


def null_summary(t: pd.DataFrame) -> pd.DataFrame:
    """Per dataset, rule and k (J_order: per k over the six n; other sweeps: per sweep)."""
    g = []
    for keys, x in t.groupby(["dataset", "method", "k"]):
        g.append(dict(zip(["dataset", "method", "k"], keys), games=len(x),
                      raw_exact_zero=int(x.raw_exact0.sum()), raw_zero_1e12=int(x.raw_zero_1e12.sum()),
                      sh_zero_1e12=int(x.sh_zero_1e12.sum()),
                      raw_median_rel=float(np.median(x.raw_rel)), raw_max_rel=float(x.raw_rel.max()),
                      sh_median_rel=float(np.median(x.sh_rel)), sh_max_rel=float(x.sh_rel.max()),
                      sh_further_from_0=int((x.sh_rel > x.raw_rel + 1e-6).sum()),
                      sh_closer_to_0=int((x.sh_rel < x.raw_rel - 1e-6).sum())))
    return pd.DataFrame(g)


# =============================================================================== formatting helpers
def f2(x):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:+.2f}"


def g3(x):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.3g}"


def pct(x, nd=2):
    """Percent with nd significant figures; from 100 % on, 3 significant figures written out (107 %, 5,630 %)."""
    if x is None or not np.isfinite(x):
        return "—"
    v = 100 * x
    if abs(v) >= 100:
        return f"{float(f'{v:.3g}'):,.0f} %"
    return f"{v:.{nd}g} %"


def rng(v, fmt=g3):
    v = [x for x in v if x is not None and np.isfinite(x)]
    if not v:
        return "—"
    lo, hi = min(v), max(v)
    return fmt(lo) if fmt(lo) == fmt(hi) else f"{fmt(lo)} to {fmt(hi)}"


VS = {"better": "better", "worse": "worse", "not distinguished": "n.d.", "no interval": "no interval"}


def vcount(s) -> str:
    s = pd.Series(s)
    return " / ".join(str(int((s == v).sum())) for v in ("better", "not distinguished", "worse"))


# =============================================================================== summary
class Doc:
    def __init__(self):
        self.L, self.nums = [], []

    def p(self, s=""):
        self.L.append(s)

    def num(self, section, quantity, raw, P, S=None, source=""):
        self.nums.append(dict(section=section, quantity=quantity, raw=raw, shifted_P=P,
                              shifted_S=P if S is None else S, source=source))

    def flush_nums(self, section):
        rows = [r for r in self.nums if r["section"] == section]
        if not rows:
            return
        self.p("| quantity | raw (R) | shifted (P) | shifted (S) |")
        self.p("|---|---|---|---|")
        for r in rows:
            self.p(f"| {r['quantity']} | {r['raw']} | {r['shifted_P']} | {r['shifted_S']} |")
        self.p("")


def prim(o):
    p = o["primary"]
    return p[p.rule == "hybrid"].copy()


def counts_primary(p):
    rm, bm = np.maximum(p.rule_median_nmse, FLOOR), np.maximum(p.base_median_nmse, FLOOR)
    return (f"lower {int((rm < bm).sum())}, higher {int((rm > bm).sum())} of {len(p)}; verdict better "
            f"{int((p.verdict == 'better').sum())}, n.d. {int((p.verdict == 'not distinguished').sum())}, worse "
            f"{int((p.verdict == 'worse').sum())}")


def summarize(out: dict, ident: dict, chk: dict, gate: pd.DataFrame, nt: pd.DataFrame, ns_: pd.DataFrame,
              zero: pd.DataFrame, rshift_cells: pd.DataFrame | None, figrows: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    D = Doc()
    p = D.p
    p("# Item J re-scored with the shift — generated summary")
    p("")
    p("Generated by `analyze_shift.py` (do not edit by hand). Sources: `results/all_rows.csv`, `results/games.csv` "
      "of item J (read only). No model call. Orientation as in J: log10(nmse comparator / nmse hybrid), positive = "
      "the hybrid more accurate; floor 1e-16; bootstrap 95 % interval of the median, 10,000 resamples, J's seeds; "
      "usual medians. Conventions: **(R)** raw against raw (gate), **(P)** all shifted (best baseline re-selected among "
      "shifted baselines; primary), **(S)** our rules shifted against the stored raw baselines.")
    p("")
    # ------------------------------------------------------------------ 0
    p("## 0. Gates")
    p("")
    p(f"* Identity on the stored '+eff' rows ({ident['pairs']} rule/oracle rows): largest |nmse(+eff) − (sq_err − gap²/n)/|φ|²| "
      f"= {ident['max_abs_dev']:.2e} (nmse units); relative to the shifted nmse (where above 1e-16) {ident['max_rel_dev_of_shifted']:.1e}; largest |gap| after the shift {ident['max_gap_after']:.1e} of |φ|.")
    p(f"* '+eff' nmse above the raw nmse (the projection cannot raise the error in exact arithmetic): {ident['worse_strict']} "
      f"rows; largest excess {ident['worse_max_excess_abs']:.1e} nmse. Where the raw nmse is above 1e-20 the largest relative "
      f"excess is {ident['worse_max_excess_rel_nonexact']:.1e} (machine precision); the other {ident['worse_exact_rows']} rows are "
      f"exact estimates (raw nmse <= 1e-20, shifted at most {ident['worse_exact_max_eff']:.1e}). Above rounding: "
      f"{ident['worse_beyond_rounding']} rows. So 'never worse' holds only up to rounding (column eff_above_raw of identity_check.csv).")
    p(f"* Shifted error split: q_sh + a_sh + x_sh against nmse(+eff): largest deviation {chk['split_sum_max_abs_dev']:.1e}; "
      f"q_sh against nmse(exactmid+eff): {chk['q_vs_exactmid_eff_max_abs_dev']:.1e} ({chk['split_rows']} rows; smallest "
      f"q_sh {chk['split_min_q']:.1e}, a_sh {chk['split_min_a']:.1e} before clipping at 0).")
    p(f"* Baselines and regressions on E ({chk['baseline_rows']} rows): largest |gap| {chk['baseline_max_abs_gap']:.1e} "
      f"(efficient by construction); largest change of nmse {chk['baseline_max_abs_nmse_change']:.1e}; smallest factor "
      f"nmse_sh/nmse_raw where nmse_raw > 1e-16: {chk['baseline_min_nmse_factor']:.12f}. "
      "So (P) and (S) differ only by rounding-size changes of the baselines.")
    allok = bool(gate.reproduced.all())
    p(f"* **(R) reproduces J's stored tables: {'yes, every table' if allok else 'NO — see gate_raw.csv'}** "
      f"({len(gate)} tables; largest relative difference {gate.max_rel_diff.max():.1e}, string mismatches "
      f"{int(gate.string_mismatches.sum())}).")
    if rshift_cells is not None:
        p(f"* Against item R's `J_cells.csv` (2,000 resamples, R's seed): raw verdict equal in "
          f"{int(rshift_cells.raw_equal.sum())} of {len(rshift_cells)} cells, shifted verdict equal to (P) in "
          f"{int(rshift_cells.sh_equal.sum())}.")
    p("")
    # ------------------------------------------------------------------ 1 primary
    pr = {c: prim(out[c]).set_index(["n", "k"]) for c in CONV}
    p("## 1. Primary outcome (J_order, hybrid against the best baseline at its own budget)")
    p("")
    D.num("1", "cells: hybrid median lower / higher; verdicts", counts_primary(pr["raw"]), counts_primary(pr["P"]),
          counts_primary(pr["S"]), "primary_*.csv")
    cx = {c: out[c]["crossover"] for c in CONV}
    kb = {c: ", ".join(str(cx[c][(cx[c].against == "best") & (cx[c].n == n)].k_star.iloc[0]) for n in NS) for c in CONV}
    D.num("1", "k*(n) at ρ = 0.3 against the best, n = 16, 17, 32, 33, 64, 65", kb["raw"], kb["P"], kb["S"], "crossover_*.csv")
    bc = {c: "; ".join(f"{k} {v}" for k, v in pr[c].best_name.value_counts().items()) for c in CONV}
    D.num("1", "best baseline (cells)", bc["raw"], bc["P"], bc["S"], "primary_*.csv")
    for kk, lab in (((4,), "k = 4"), ((5, 6, 7, 8), "k = 5–8"), ((10,), "k = 10"), ((12,), "k = 12"), ((15,), "k = 15"),
                    ((19,), "k = 19"), ((24,), "k = 24")):
        v = {c: rng([np.sqrt(x) for x in pr[c][pr[c].index.get_level_values("k").isin(kk)].rule_median_nmse], pct)
             for c in CONV}
        D.num("1", f"hybrid median relative error, {lab} (range over n)", v["raw"], v["P"], v["S"])
    v = {c: rng([np.sqrt(x) for x in pr[c][pr[c].index.get_level_values("k") >= 5].base_median_nmse], pct) for c in CONV}
    D.num("1", "best baseline median relative error, k >= 5", v["raw"], v["P"], v["S"])
    po = {c: out[c]["paired"][(out[c]["paired"].dataset == "J_order") & (out[c]["paired"].rule == "hybrid")] for c in CONV}
    for nm in A.NAMED:
        v = {c: f"{vcount(po[c][po[c].baseline == nm].verdict)} ({int((po[c].baseline == nm).sum())} cells)" for c in CONV}
        D.num("1", f"against {nm}: better / n.d. / worse", v["raw"], v["P"], v["S"], "paired_*.csv")
    kc = {c: out[c]["cells"] for c in CONV}

    def kadd(c, ks):
        x = kc[c][(kc[c].dataset == "J_order") & (kc[c].method == "kADDSHAP-3") & (kc[c].budget_tag == "hybrid")
                  & kc[c].k.isin(ks)]
        return x.median_nmse.values
    D.num("1", "kADD-SHAP-3 median nmse at k = 5", *[rng(kadd(c, [5])) for c in CONV])
    D.num("1", "kADD-SHAP-3 smallest median nmse at k >= 12", *[g3(kadd(c, [12, 15, 19, 24]).min()) for c in CONV])
    D.flush_nums("1")
    # grid
    p("Per cell: median log10 ratio and verdict, raw → (P); (S) where it differs from (P). Best baseline in (P) "
      "if it differs from the raw one.")
    p("")
    ks = sorted(pr["raw"].index.get_level_values("k").unique())
    p("| k | " + " | ".join(f"n = {n}" for n in NS) + " |")
    p("|---|" + "---|" * len(NS))
    changed = []
    for k in ks:
        cells_ = []
        for n in NS:
            if (n, k) not in pr["raw"].index:
                cells_.append("—")
                continue
            a, b, s = pr["raw"].loc[(n, k)], pr["P"].loc[(n, k)], pr["S"].loc[(n, k)]
            t = f"{f2(a.median_log10_ratio)} {VS[a.verdict]} → {f2(b.median_log10_ratio)} {VS[b.verdict]}"
            if s.verdict != b.verdict or abs(s.median_log10_ratio - b.median_log10_ratio) > 0.005:
                t += f" (S: {f2(s.median_log10_ratio)} {VS[s.verdict]})"
            if a.best_name != b.best_name:
                t += f" [best {a.best_name} → {b.best_name}]"
            if a.verdict != b.verdict or a.verdict != s.verdict:
                changed.append((n, k, a.verdict, b.verdict, s.verdict, a.median_log10_ratio, b.median_log10_ratio))
            cells_.append(t)
        p(f"| {k} | " + " | ".join(cells_) + " |")
    p("")
    if changed:
        p("Verdicts that change in J_order: " + "; ".join(
            f"n = {n}, k = {k}: {a} → (P) {b} / (S) {s} ({f2(ra)} → {f2(rb)})" for n, k, a, b, s, ra, rb in changed) + ".")
    else:
        p("No verdict changes in the 55 primary cells under (P) or (S).")
    p("")
    # crossover table
    p("Crossover k*(n) (smallest tested k from which on the hybrid's median nmse exceeds the comparator's), raw → (P) [(S)]:")
    p("")
    p("| against | " + " | ".join(str(n) for n in NS) + " |")
    p("|---|" + "---|" * len(NS))
    for ag in ["best"] + A.NAMED:
        row = []
        for n in NS:
            vals = []
            for c in CONV:
                x = cx[c][(cx[c].against == ag) & (cx[c].n == n)].k_star
                vals.append(str(x.iloc[0]) if len(x) and not (isinstance(x.iloc[0], float) and not np.isfinite(x.iloc[0])) else "—")
            row.append(f"{vals[0]} → {vals[1]}" + (f" [{vals[2]}]" if vals[2] != vals[1] else ""))
        p(f"| {ag} | " + " | ".join(row) + " |")
    p("")
    # all cells with baselines (amplitude and threshold sweeps too)
    allc = {c: out[c]["paired"][out[c]["paired"].is_best & (out[c]["paired"].rule == "hybrid")]
            .set_index(["dataset", "n", "model"]) for c in CONV}
    tr = pd.crosstab(allc["raw"].verdict, allc["P"].reindex(allc["raw"].index).verdict)
    p(f"All {len(allc['raw'])} cells with baselines (J_order, J_amplitude, J_threshold), verdict raw (rows) against (P) (columns):")
    p("")
    p("| raw \\ (P) | " + " | ".join(tr.columns) + " |")
    p("|---|" + "---|" * len(tr.columns))
    for i, r in tr.iterrows():
        p(f"| {i} | " + " | ".join(str(x) for x in r.values) + " |")
    p("")
    trS = (allc["raw"].verdict != allc["S"].reindex(allc["raw"].index).verdict).sum()
    trPS = (allc["P"].verdict != allc["S"].reindex(allc["P"].index).verdict).sum()
    p(f"(S) differs from raw in {int(trS)} cells and from (P) in {int(trPS)}. Every changed cell is listed in "
      "`cells_verdicts.csv`.")
    p("")
    am = {c: allc[c].loc["J_amplitude"] for c in CONV}
    p("Exploratory amplitude sweep (k = 8, 5 games per cell), against the best: raw → (P).")
    p("")
    rhos = ["rho0", "rho1e-12", "rho1e-09", "rho1e-06", "rho0.001", "rho0.03", "rho0.3", "rho3", "pure"]
    p("| ρ | " + " | ".join(f"n = {n}" for n in NS) + " |")
    p("|---|" + "---|" * len(NS))
    for rh in rhos:
        mdl = f"k8_s8_pm_{rh}"
        if not any((n, mdl) in am["raw"].index for n in NS):
            continue
        row = []
        for n in NS:
            if (n, mdl) in am["raw"].index:
                a, b = am["raw"].loc[(n, mdl)], am["P"].loc[(n, mdl)]
                row.append(f"{f2(a.median_log10_ratio)} {VS[a.verdict]} → {f2(b.median_log10_ratio)} {VS[b.verdict]}")
            else:
                row.append("—")
        p(f"| {rh.replace('rho', '')} | " + " | ".join(row) + " |")
    p("")
    th = {c: allc[c].loc["J_threshold"].reset_index() for c in CONV}
    D.num("1t", "threshold sweep (54 cells) vs best: better / n.d. / worse", *[vcount(th[c].verdict) for c in CONV])

    def s7(c):
        x = th[c]
        x = x[(x.n >= 32) & x.model.str.contains("gfull") & x.model.str.endswith("rho0.3")]
        return f"{int((x.verdict == 'worse').sum())} / {len(x)} worse ({rng(x.median_log10_ratio.values, f2)})"
    D.num("1t", "S7: n >= 32, g = full, ρ = 0.3: hybrid worse than the best", *[s7(c) for c in CONV])

    def s7s(c):
        x = th[c]
        x = x[(x.n < 32) & x.model.str.contains("gfull") & x.model.str.endswith("rho0.3")]
        return f"{int((x.verdict == 'worse').sum())} / {len(x)}"
    D.num("1t", "the same at n = 16, 17", *[s7s(c) for c in CONV])
    p("Threshold sweep (outside the class):")
    p("")
    D.flush_nums("1t")
    s7c = []
    for c in ("P", "S"):
        a = th["raw"][th["raw"].model.str.contains("gfull") & th["raw"].model.str.endswith("rho0.3")].set_index(["n", "model"])
        b = th[c].set_index(["n", "model"]).reindex(a.index)
        for ix in a.index[a.verdict != b.verdict]:
            s7c.append(f"({c}) n = {ix[0]} {ix[1]}: {a.loc[ix, 'verdict']} {f2(a.loc[ix, 'median_log10_ratio'])} → "
                       f"{b.loc[ix, 'verdict']} {f2(b.loc[ix, 'median_log10_ratio'])} [{f2(b.loc[ix, 'ci_lo'])}, {f2(b.loc[ix, 'ci_hi'])}]")
    p("S7 cells (g = full, ρ = 0.3) whose verdict against the best changes: " + ("; ".join(s7c) if s7c else "none") + ".")
    p("")
    # direction of every changed verdict (all paired comparisons and S9)
    order = {"worse": 0, "not distinguished": 1, "better": 2}
    allp = {c: pd.concat([out[c]["paired"].assign(baseline=lambda d: d.baseline.str.replace(r"^best: .*", "best", regex=True)),
                          out[c]["s9"]], ignore_index=True).set_index(["dataset", "n", "model", "rule", "baseline"]) for c in CONV}
    dirs = []
    for c in ("P", "S"):
        a = allp["raw"].verdict.map(order)
        b = allp[c].verdict.reindex(allp["raw"].index).map(order)
        dirs.append(f"({c}) {int((b > a).sum())} toward the hybrid, {int((b < a).sum())} away")
    p(f"Direction of changed verdicts over all {len(allp['raw'])} comparisons (hybrid against every baseline and the best, "
      "K3@E and KernelSHAP@E, every sweep): " + "; ".join(dirs) + ".")
    p("")
    # the other rules
    p("### 1b. The other rules (J_order, median nmse per cell; range over n)")
    p("")
    p("Factor = median nmse raw / median nmse shifted (both clipped at 1e-16) of the same rule; 'cells beating the hybrid' = "
      "cells where the rule's median nmse is below the hybrid's, raw → shifted (both rules shifted).")
    p("")
    p("| k | hybrid factor | H(2,2) factor | Simpson factor | hybrid_exactmid factor | H(2,2) cells beating the hybrid | Simpson cells beating the hybrid |")
    p("|---|---|---|---|---|---|---|")
    cr, cp = (kc[c][kc[c].dataset == "J_order"] for c in ("raw", "P"))

    def medk(cc, m, k):
        return cc[(cc.method == m) & (cc.k == k) & ((cc.budget_tag == m) | (cc.kind == "oracle"))].set_index("n").median_nmse
    for k in sorted(cr.k.unique()):
        fac = []
        for m in ("hybrid", "hermite(2,2)", "simpson_oa", "hybrid_exactmid"):
            a, b = medk(cr, m, k), medk(cp, m, k)
            fac.append(rng((np.maximum(a, FLOOR) / np.maximum(b, FLOOR)).values, lambda v: f"{v:.3g}"))
        beat = []
        for m in ("hermite(2,2)", "simpson_oa"):
            a = int((np.maximum(medk(cr, m, k), FLOOR) < np.maximum(medk(cr, "hybrid", k), FLOOR)).sum())
            b = int((np.maximum(medk(cp, m, k), FLOOR) < np.maximum(medk(cp, "hybrid", k), FLOOR)).sum())
            beat.append(f"{a} → {b} of {len(medk(cr, m, k))}")
        p(f"| {k} | " + " | ".join(fac + beat) + " |")
    p("")
    # ------------------------------------------------------------------ 2 hypotheses
    p("## 2. Hypotheses re-evaluated")
    p("")
    hy = {c: out[c]["hypotheses"].reset_index(drop=True) for c in CONV}
    p("| hypothesis | scope | raw s/c/i | (P) s/c/i | (S) s/c/i | note raw | note (P) |")
    p("|---|---|---|---|---|---|---|")
    hch = []
    for i in range(len(hy["raw"])):
        a, b, s = hy["raw"].loc[i], hy["P"].loc[i], hy["S"].loc[i]
        assert a.hypothesis == b.hypothesis == s.hypothesis and a.scope == b.scope == s.scope
        t = lambda r: f"{r.supported}/{r.contradicted}/{r.inconclusive}"  # noqa: E731
        p(f"| {a.hypothesis} | {a.scope} | {t(a)} | {t(b)} | {t(s)} | {a.note if isinstance(a.note, str) else ''} | "
          f"{b.note if isinstance(b.note, str) else ''} |")
        if t(a) != t(b) or t(a) != t(s):
            hch.append(f"{a.hypothesis} ({a.scope}): {t(a)} → (P) {t(b)}, (S) {t(s)}")
    p("")
    p("Changes: " + ("; ".join(hch) if hch else "none") + ".")
    p("")
    # H3 cell by cell: the prediction is 'hybrid worse'; a cell that turns 'better' contradicts it, n.d. is inconclusive
    h3lab = {"worse": "supported", "better": "contradicted", "not distinguished": "inconclusive"}
    h3c = []
    for c in ("P", "S"):
        pp = {cc: out[cc]["paired"] for cc in ("raw", c)}
        for cc in pp:
            x = pp[cc]
            x = x[(x.dataset == "J_order") & (x.rule == "hybrid") & (x.k >= 15) & ((x.n >= 32) | ((x.n == 17) & (x.k == 15)))]
            pp[cc] = x.assign(baseline=x.baseline.str.replace(r"^best: .*", "best", regex=True)).set_index(["n", "k", "baseline"])
        a, b = pp["raw"], pp[c].reindex(pp["raw"].index)
        for ix in a.index[a.verdict != b.verdict]:
            h3c.append(f"({c}) n = {ix[0]}, k = {ix[1]} vs {ix[2]}: {a.loc[ix, 'verdict']} {f2(a.loc[ix, 'median_log10_ratio'])} "
                       f"[{f2(a.loc[ix, 'ci_lo'])}, {f2(a.loc[ix, 'ci_hi'])}] → {b.loc[ix, 'verdict']} "
                       f"{f2(b.loc[ix, 'median_log10_ratio'])} [{f2(b.loc[ix, 'ci_lo'])}, {f2(b.loc[ix, 'ci_hi'])}] "
                       f"(H3 {h3lab[a.loc[ix, 'verdict']]} → {h3lab[b.loc[ix, 'verdict']]})")
    p("H3 cells whose verdict changes (H3 predicts the hybrid worse: 'better' contradicts it, n.d. leaves it "
      "inconclusive): " + ("; ".join(h3c) if h3c else "none") + ".")
    p("")
    # H1 detail
    h1 = {c: out[c]["rows"] for c in CONV}

    def h1v(c):
        r = A.ok_rows(h1[c])
        x = r[(r.dataset == "J_order") & (r.method == "hybrid") & (r.model.map(A.k_of) == 4)].nmse
        return f"{int((x <= 1e-20).sum())} / {len(x)} (largest {x.max():.1e})"
    D.num("2", "H1: k = 4 hybrid nmse <= 1e-20", *[h1v(c) for c in CONV])
    # H5 range of the medians of the per-n differences is in the notes; H2 range
    D.num("2", "H2: k = 5–8 vs best, range of median log ratio",
          *[rng(pr[c][pr[c].index.get_level_values("k").isin([5, 6, 7, 8])].median_log10_ratio.values, f2) for c in CONV])

    def h3k(c):
        x = po[c][po[c].baseline == "kADDSHAP-3"]
        x = x[((x.n >= 32) & (x.k >= 15)) | ((x.n == 17) & (x.k == 15))]
        return rng(x.median_log10_ratio.values, f2)
    D.num("2", "H3: against kADD-SHAP-3 (hybrid better), range", *[h3k(c) for c in CONV])
    D.flush_nums("2")
    # 2.2 frozen predictions
    p("### 2.2 Frozen predictions (`predictions.csv`); the predictions are of the raw error")
    p("")
    dec = {c: out[c]["decomposition"] for c in CONV}
    jo = {c: A.ok_rows(out[c]["rows"]) for c in CONV}
    jo = {c: x[x.dataset == "J_order"] for c, x in jo.items()}

    def qmed(c, k):
        x = jo[c][(jo[c].method == "hybrid") & (jo[c].model.map(A.k_of) == k)]
        return float(np.median(x.q))
    for k in (10, 12, 15, 19, 24):
        D.num("2.2", f"nmse_quad_rho0.3 (median q of the hybrid over all n), k = {k}", g3(qmed("raw", k)), g3(qmed("P", k)))

    def qsurv(k):
        r = jo["raw"][(jo["raw"].method == "hybrid") & (jo["raw"].model.map(A.k_of) == k)].set_index("game_id").q
        s = jo["P"][(jo["P"].method == "hybrid") & (jo["P"].model.map(A.k_of) == k)].set_index("game_id").q
        return float(np.median(s / r.reindex(s.index)))
    p("")
    for k in (7, 8, 10, 12, 15, 19, 24):
        D.num("2.2", f"share of the quadrature part kept by the shift (median q_sh/q), k = {k}", "1", g3(qsurv(k)))
    ce = {c: kc[c][(kc[c].dataset == "J_order")] for c in CONV}

    def emid(c, m, k):
        return rng(ce[c][(ce[c].method == m) & (ce[c].k == k)].median_nmse.values)
    for k in (15, 19):
        D.num("2.2", f"hybrid_exactmid vs Simpson_exactmid median nmse, k = {k}",
              f"{emid('raw', 'hybrid_exactmid', k)} vs {emid('raw', 'simpson_exactmid', k)}",
              f"{emid('P', 'hybrid_exactmid', k)} vs {emid('P', 'simpson_exactmid', k)}")
    zz = zero.merge(pd.Series({g: 1 for g in jo["raw"].game_id.unique()}, name="o").rename_axis("game_id").reset_index(),
                    on="game_id")
    zz["k"] = zz.game_id.str.split("|").str[2].map(A.k_of)
    zz["n"] = zz.game_id.str.split("|").str[1].str[1:].astype(int)
    for k in (15, 19):
        zr = zz[zz.k == k].groupby("n").zero_nmse.median().values
        zs = zz[zz.k == k].groupby("n").zero_nmse_sh.median().values
        hr = ce["raw"][(ce["raw"].method == "hybrid") & (ce["raw"].k == k)].median_nmse.values
        hs = ce["P"][(ce["P"].method == "hybrid") & (ce["P"].k == k)].median_nmse.values
        D.num("2.2", f"hybrid vs zero estimate for the residual (median nmse over n), k = {k}",
              f"{rng(hr)} vs {rng(zr)}", f"{rng(hs)} vs {rng(zs)} (zero estimate shifted too)")
    jm = {c: out[c]["jumps"] for c in CONV}
    for k in (5, 6):
        jr_ = jm["raw"][(jm["raw"].method == "hybrid_flipL1") & (jm["raw"].k == k)].sort_values("n")
        jp_ = jm["P"][(jm["P"].method == "hybrid_flipL1") & (jm["P"].k == k)].sort_values("n")
        D.num("2.2", f"array_ms_flip_one_group: mean array part / prediction, k = {k}, n = 16 … 65",
              ", ".join(f"{x:.2f}" for x in jr_.ratio_to_pred), ", ".join(f"{x:.2f}" for x in jp_.mean_a_rel_r / jr_.pred_array_ms.values))
        jr_ = jm["raw"][(jm["raw"].method == "hybrid") & (jm["raw"].k == k)].sort_values("n")
        jp_ = jm["P"][(jm["P"].method == "hybrid") & (jm["P"].k == k)].sort_values("n")
        D.num("2.2", f"p_exact_s8 (fraction of exact hybrids, nmse <= 1e-20), k = {k}; prediction "
              + ", ".join(f"{x:.2f}" for x in jr_.pred_p_exact),
              ", ".join(f"{x:.2f}" for x in jr_.frac_exact), ", ".join(f"{x:.2f}" for x in jp_.frac_exact))
    thr = {c: out[c]["threshold"] for c in CONV}
    D.num("2.2", "threshold_relerr: max |exact-midpoint relative error − closed form| (pure threshold cells)",
          f"{thr['raw'].abs_diff.max():.1e}", f"{thr['P'].abs_diff.max():.2g} (the closed form is of the raw error)")
    D.flush_nums("2.2")
    # 2.3 secondary
    p("### 2.3 Secondary predictions")
    p("")

    def s1(c):
        x = jo[c][(jo[c].method == "hybrid") & jo[c].model.map(A.k_of).isin([5, 6]) & (jo[c].nmse > 1e-20)]
        return f"{len(x)} games: min as {x['as'].min():.12f}, max q {x.q.max():.0e}, max |x| {x.x.abs().max():.0e}"
    D.num("2.3", "S1 k = 5, 6, games with non-zero error", s1("raw"), s1("P"))
    dh = {c: dec[c][(dec[c].dataset == "J_order") & (dec[c].method == "hybrid")].assign(
        k=lambda d: d.model.map(A.k_of)).sort_values("n") for c in CONV}
    D.num("2.3", "S1 median as at k = 7, n = 16 … 65", *[", ".join(f"{x:.2f}" for x in dh[c][dh[c].k == 7].as_med) for c in ("raw", "P")])
    D.num("2.3", "S1 largest median as at k >= 10", *[g3(dh[c][dh[c].k >= 10].as_med.max()) for c in ("raw", "P")])

    def s2ord(c, k):
        x = jm[c][(jm[c].method == "hybrid") & (jm[c].k == k)].set_index("n").mean_a_rel_r
        return "; ".join(f"{x[a]:.2g} {'>' if x[a] > x[b] else '<=' } {x[b]:.2g}" for a, b in ((16, 17), (32, 33), (64, 65)))
    for k in (5, 6):
        D.num("2.3", f"S2 mean array part (of ‖φ(λr)‖²) ordered 16>17, 32>33, 64>65, k = {k}", s2ord("raw", k), s2ord("P", k))

    def s2jump(c):
        tot = [0, 0]
        x = kc[c][(kc[c].dataset == "J_order") & (kc[c].method == "hybrid") & (kc[c].budget_tag == "hybrid") & (kc[c].k >= 10)]
        x = x.set_index(["k", "n"]).median_nmse
        o = []
        for a, b in ((16, 17), (32, 33), (64, 65)):
            d = [abs(np.log10(x[(k, b)] / x[(k, a)])) for k in (10, 12, 15, 19, 24) if (k, a) in x.index and (k, b) in x.index]
            o.append(f"{max(d):.3f} ({a}→{b})")
            tot[0] += len(d)
            tot[1] += sum(v < np.log10(1.26) for v in d)
        return ", ".join(o) + f"; within ×1.26 in {tot[1]} of {tot[0]}"
    D.num("2.3", "S2 k >= 10: largest |Δlog10 median nmse| across each jump",
          s2jump("raw") + " (J's report prints 11 / 11; the k >= 10 grid has 12 jumps: 3 at k = 10, 12 and 2 at k = 15, 19, 24)",
          s2jump("P"))
    sp = {c: A.ok_rows(out[c]["rows"]) for c in ("raw", "P")}

    def s3s(c):
        x = sp[c][(sp[c].dataset == "J_sparsity") & (sp[c].method == "hybrid")].copy()
        x = x[x.model.str.startswith("k6_") & x.model.str.contains("_pm_")]
        gm = out["games"].set_index("game_id")
        x = x.join(gm[["phi_norm", "phi_lam_r_norm", "s"]], on="game_id")
        x["arel"] = np.sqrt(x.a * x.phi_norm ** 2 / x.phi_lam_r_norm ** 2)
        m = x.groupby(["n", "s"]).arel.median().unstack()
        return ", ".join(f"{n}: ×{r.max() / r.min():.2f}" if r.min() > 1e-9 * r.max() else
                         f"{n}: median 0 at s = {','.join(str(int(v)) for v in r.index[r <= 1e-9 * r.max()])}"
                         for n, r in m.iterrows())
    D.num("2.3", "S3 median relative array part (k = 6, pm), max/min over s (definition: median sqrt(a)·‖φ‖/‖φ(λr)‖)",
          s3s("raw"), s3s("P"))
    D.num("2.3", "S4/S5: see section 4 (null features) and the efficiency gain (definitional, unchanged)", "", "")
    ws = {c: out[c]["warnings_summary"] for c in CONV}
    D.num("2.3", "S6 (c) silent failures (rel. err. > 1 % and no value check)",
          *[f"{ws[c]['silent_failures']} of {ws[c]['n_rel_err_gt_1pct']}" for c in ("raw", "P")])
    hT = {c: sp[c][(sp[c].dataset == "J_threshold") & (sp[c].method == "hermite(2,2)") & (sp[c].model.str.endswith("pure"))]
          .join(out["games"].set_index("game_id")[["q"]].rename(columns={"q": "tq"}), on="game_id") for c in ("raw", "P")}
    D.num("2.3", "S7 q >= 3: H(2,2) relative error on pure threshold games (range)",
          *[rng(np.sqrt(hT[c][hT[c].tq >= 3].nmse.values), lambda v: f"{v:.4f}") for c in ("raw", "P")])
    D.num("2.3", "S9 K3@E on J_order (better / n.d. / worse for the hybrid)", *[
        vcount(out[c]["s9"][(out[c]["s9"].dataset == "J_order") & (out[c]["s9"].baseline == "kADDSHAP-3@E")].verdict) for c in CONV])
    D.flush_nums("2.3")
    # ------------------------------------------------------------------ 3 split
    p("## 3. Error split across the order sweep (hybrid, J_order; medians over 20 games)")
    p("")
    p("Shifted split: Q and A projected onto the sum-zero hyperplane (see the script's docstring).")
    p("")
    p("| k | as raw | as shifted | qs raw | qs shifted | xs raw | xs shifted |")
    p("|---|---|---|---|---|---|---|")
    for k in sorted(dh["raw"].k.unique()):
        a, b = dh["raw"][dh["raw"].k == k], dh["P"][dh["P"].k == k]
        p(f"| {k} | {', '.join(f'{v:.2g}' for v in a.as_med)} | {', '.join(f'{v:.2g}' for v in b.as_med)} | "
          f"{', '.join(f'{v:.2g}' for v in a.qs_med)} | {', '.join(f'{v:.2g}' for v in b.qs_med)} | "
          f"{rng(a.xs_med.values, lambda v: f'{v:+.2f}')} | {rng(b.xs_med.values, lambda v: f'{v:+.2f}')} |")
    p("")
    ds = {c: dec[c][(dec[c].dataset == "J_order") & (dec[c].method == "simpson_oa")] for c in ("raw", "P")}
    D.num("3", "Simpson: largest median as", *[g3(ds[c].as_med.max()) for c in ("raw", "P")])
    df16 = {c: dec[c][(dec[c].dataset == "J_order") & (dec[c].method == "hybrid_flipL16") & (dec[c].model.map(A.k_of) == 8)]
            for c in ("raw", "P")}
    D.num("3", "flipL16: median as at k = 8 (range over n)", *[rng(df16[c].as_med.values, lambda v: f"{v:.2f}") for c in ("raw", "P")])
    D.num("3", "hybrid: smallest median qs at k >= 12 (interpretation: 'at least 98 % quadrature')",
          *[g3(dh[c][dh[c].k >= 12].qs_med.min()) for c in ("raw", "P")])
    D.flush_nums("3")
    # ------------------------------------------------------------------ 4 nulls
    p("## 4. Features without effect, every rule")
    p("")
    p("Largest |value| of a null feature as a share of the game's largest |φ_j| (max|φ| regenerated from J's closed "
      "forms). 'exact 0' counts games where the raw value is exactly 0.0; '≤1e-12' counts games at or below 1e-12 of "
      "max|φ| (rounding). Shifted values are J's '+eff' rows. Per-cell detail: `nulls_by_cell.csv`; per game: `nulls_games.csv`.")
    p("")
    for ds_ in ("J_order", "J_threshold", "J_amplitude", "J_signs", "J_sparsity"):
        x = nt[nt.dataset == ds_]
        p(f"**{ds_}**, per rule over all games:")
        p("")
        p("| rule | games | raw exact 0 | raw ≤1e-12 | shifted ≤1e-12 | raw median | raw max | shifted median | shifted max | further from 0 |")
        p("|---|---|---|---|---|---|---|---|---|---|")
        for m in RULES:
            y = x[x.method == m]
            if y.empty:
                continue
            p(f"| {m} | {len(y)} | {int(y.raw_exact0.sum())} | {int(y.raw_zero_1e12.sum())} | {int(y.sh_zero_1e12.sum())} | "
              f"{pct(np.median(y.raw_rel))} | {pct(y.raw_rel.max())} | {pct(np.median(y.sh_rel))} | {pct(y.sh_rel.max())} | "
              f"{int((y.sh_rel > y.raw_rel + 1e-6).sum())} |")
        p("")
    p("**All five sweeps together** (3,260 games), per rule:")
    p("")
    p("| rule | games | raw exact 0 | raw ≤1e-12 | shifted ≤1e-12 | raw median | raw max | shifted median | shifted max | further from 0 |")
    p("|---|---|---|---|---|---|---|---|---|---|")
    down, up = [], []
    for m in RULES:
        y = nt[nt.method == m]
        if y.empty:
            continue
        p(f"| {m} | {len(y)} | {int(y.raw_exact0.sum())} | {int(y.raw_zero_1e12.sum())} | {int(y.sh_zero_1e12.sum())} | "
          f"{pct(np.median(y.raw_rel))} | {pct(y.raw_rel.max())} | {pct(np.median(y.sh_rel))} | {pct(y.sh_rel.max())} | "
          f"{int((y.sh_rel > y.raw_rel + 1e-6).sum())} |")
        (down if y.sh_rel.max() < y.raw_rel.max() else up).append(f"{m} {pct(y.raw_rel.max())} → {pct(y.sh_rel.max())}")
    p("")
    p("Largest null share over all games, raw → shifted. Smaller after the shift: " + ("; ".join(down) if down else "none")
      + ". Larger: " + "; ".join(up) + ".")
    p("")
    p("J_order, per k (median and maximum over the 6 n × 20 games), hybrid, H(2,2), Simpson, raw → shifted:")
    p("")
    p("| k | hybrid median | hybrid max | H(2,2) median | H(2,2) max | Simpson median | Simpson max |")
    p("|---|---|---|---|---|---|---|")
    jx = ns_[ns_.dataset == "J_order"]
    for k in sorted(jx.k.unique()):
        cl = []
        for m in ("hybrid", "hermite(2,2)", "simpson_oa"):
            r = jx[(jx.method == m) & (jx.k == k)].iloc[0]
            cl += [f"{pct(r.raw_median_rel)} → {pct(r.sh_median_rel)}", f"{pct(r.raw_max_rel)} → {pct(r.sh_max_rel)}"]
        p(f"| {k} | " + " | ".join(cl) + " |")
    p("")
    hj = nt[(nt.dataset == "J_order") & (nt.method == "hybrid")]
    D.num("4", "hybrid, J_order: largest null share over all 1,100 games", pct(hj.raw_rel.max()), pct(hj.sh_rel.max()))
    for kk, lab in (((4, 5, 6, 7, 8), "k <= 8"), ((10,), "k = 10"), ((12,), "k = 12"), ((15,), "k = 15"), ((19,), "k = 19"), ((24,), "k = 24")):
        y = hj[hj.k.isin(kk)]
        cm = y.groupby("n").raw_rel.max().values, y.groupby("n").sh_rel.max().values
        D.num("4", f"hybrid, J_order, {lab}: per-n maxima (range)", rng(cm[0], pct), rng(cm[1], pct))
    y = hj[hj.k == 10]
    D.num("4", "hybrid k = 10 per-n medians (n = 16 … 65)", ", ".join(pct(v) for v in y.groupby("n").raw_rel.median()),
          ", ".join(pct(v) for v in y.groupby("n").sh_rel.median()))
    y = hj[hj.k.isin([5, 6]) & (hj.n == 65)]
    D.num("4", "hybrid n = 65, k = 5, 6: games with a null value <= 1e-12 of max|φ|",
          f"{int(y.raw_zero_1e12.sum())} / {len(y)}", f"{int(y.sh_zero_1e12.sum())} / {len(y)}")
    y = hj[hj.k <= 4]
    D.num("4", "hybrid k = 4: games with a null value <= 1e-12 of max|φ|", f"{int(y.raw_zero_1e12.sum())} / {len(y)}",
          f"{int(y.sh_zero_1e12.sum())} / {len(y)}")
    for m in ("hermite(2,2)", "hybrid_exactmid", "simpson_exactmid"):
        y = nt[nt.method == m]
        D.num("4", f"{m}, all 3,260 games: null value <= 1e-12 of max|φ|", f"{int(y.raw_zero_1e12.sum())} / {len(y)}",
              f"{int(y.sh_zero_1e12.sum())} / {len(y)} (largest {pct(y.sh_rel.max())})")
    tt = nt[(nt.dataset == "J_threshold") & (nt.method == "hybrid")]
    D.num("4", "hybrid, threshold games, ρ = 0.3: largest null share", pct(tt[tt.model.str.endswith("rho0.3")].raw_rel.max()),
          pct(tt[tt.model.str.endswith("rho0.3")].sh_rel.max()))
    D.num("4", "hybrid, pure threshold games: largest null share", pct(tt[tt.model.str.endswith("pure")].raw_rel.max()),
          pct(tt[tt.model.str.endswith("pure")].sh_rel.max()))
    ah = nt[nt.method == "hybrid"]
    D.num("4", "hybrid, all 3,260 games: null value <= 1e-12 of max|φ|", f"{int(ah.raw_zero_1e12.sum())} / {len(ah)}",
          f"{int(ah.sh_zero_1e12.sum())} / {len(ah)}")
    so = nt[nt.method == "simpson_oa"]
    D.num("4", "simpson_oa, all 3,260 games: null value <= 1e-12 of max|φ|; largest null share",
          f"{int(so.raw_zero_1e12.sum())} / {len(so)}; {pct(so.raw_rel.max())}",
          f"{int(so.sh_zero_1e12.sum())} / {len(so)}; {pct(so.sh_rel.max())}")
    D.num("4", "hybrid, all 3,260 games: median / max null share", f"{pct(np.median(ah.raw_rel))} / {pct(ah.raw_rel.max())}",
          f"{pct(np.median(ah.sh_rel))} / {pct(ah.sh_rel.max())}; further from 0 in {int((ah.sh_rel > ah.raw_rel + 1e-6).sum())} games")
    r0 = A.ok_rows(out["raw"]["rows"])
    hg = r0[(r0.dataset == "J_order") & (r0.method == "hybrid")].assign(k=lambda d: d.model.map(A.k_of))
    D.num("4", "hybrid efficiency gap, median |gap|/Σ|φ| per k (range over n), J_order",
          "; ".join(f"k={k}: {rng(g.groupby('n').gap_rel.median().values)}" for k, g in hg.groupby("k")),
          "0 by construction (shifted rows: largest |gap| " + f"{ident['max_gap_after']:.0e} of |φ|)")
    D.num("4", "baselines: |null value| change from the shift", "", f"at most |gap|/n <= {chk['baseline_max_abs_gap']:.0e} (not recomputed)")
    D.flush_nums("4")
    # ------------------------------------------------------------------ 5 warnings
    p("## 5. Warning check against the shifted error")
    p("")
    D.num("5", "games with relative error > 1 %; detection rate; silent failures",
          f"{ws['raw']['n_rel_err_gt_1pct']}; {ws['raw']['detection_rate']:.3f}; {ws['raw']['silent_failures']}",
          f"{ws['P']['n_rel_err_gt_1pct']}; {ws['P']['detection_rate']:.3f}; {ws['P']['silent_failures']}")
    D.num("5", "P(fired_values | nmse <= 1e-20) (games)", f"{ws['raw']['false_alarm_rate']:.3f} ({ws['raw']['n_exact']})",
          f"{ws['P']['false_alarm_rate']:.3f} ({ws['P']['n_exact']})")

    def band(c):
        h = A.ok_rows(out[c]["rows"])
        h = h[(h.method == "hybrid") & h.warn_status.notna()]
        x = h[(h.nmse > 1e-20) & (np.sqrt(h.nmse) <= 1e-3) & (np.sqrt(h.nmse) >= 1e-10)]
        return f"{int(x.fired_values.astype(float).sum())} of {len(x)}"
    D.num("5", "games with relative error in [1e-10, 1e-3] that fired", band("raw"), band("P"))
    D.flush_nums("5")
    # ------------------------------------------------------------------ 6 regression on E
    p("## 6. Regression on the hybrid's own coalitions (S9), better / n.d. / worse for the hybrid")
    p("")
    for m in ("kADDSHAP-3@E", "KernelSHAP@E"):
        for ds_ in ("J_order", "J_signs", "J_sparsity", "J_amplitude", "J_threshold"):
            v = {c: out[c]["s9"] for c in CONV}
            D.num("6", f"{m}, {ds_}", *[vcount(v[c][(v[c].dataset == ds_) & (v[c].baseline == m)].verdict) for c in CONV])
    D.flush_nums("6")
    s9c = {c: out[c]["s9"].set_index(["dataset", "n", "model", "baseline"]) for c in CONV}
    ch = s9c["raw"].verdict != s9c["P"].reindex(s9c["raw"].index).verdict
    p("Changed verdicts in S9 (raw → (P)): " + ("; ".join(
        f"{i[0]} n={i[1]} {i[2]} vs {i[3]}: {s9c['raw'].loc[i].verdict} → {s9c['P'].loc[i].verdict}"
        for i in s9c["raw"].index[ch.values]) or "none") + ".")
    p("")
    # ------------------------------------------------------------------ 7 jumps
    p("## 7. Across the jumps in array size")
    p("")
    hk = {c: kc[c][(kc[c].dataset == "J_order") & (kc[c].method == "hybrid") & (kc[c].budget_tag == "hybrid")] for c in ("raw", "P")}
    D.num("7", "hybrid median nmse at k = 10, n = 16 … 65", *[", ".join(f"{v:.2g}" for v in hk[c][hk[c].k == 10].sort_values("n").median_nmse) for c in ("raw", "P")])
    for k in (5, 6):
        D.num("7", f"exact games (nmse <= 1e-20) at k = {k}, n = 16 … 65",
              *[", ".join(f"{100 * v:.0f} %" for v in jm[c][(jm[c].method == "hybrid") & (jm[c].k == k)].sort_values("n").frac_exact) for c in ("raw", "P")])
    D.num("7", "mean array part at k = 6, n = 64 → 65", *[" → ".join(f"{v:.2g}" for v in jm[c][(jm[c].method == "hybrid") & (jm[c].k == 6) & jm[c].n.isin([64, 65])].sort_values("n").mean_a_rel_r) for c in ("raw", "P")])

    def odd(c):
        x = kc[c][(kc[c].dataset == "J_order") & (kc[c].method == "OddSHAP") & (kc[c].budget_tag == "hybrid") & (kc[c].k >= 10)]
        x = x.set_index(["k", "n"]).median_nmse
        return rng([np.log10(x[(k, 64)] / x[(k, 65)]) for k in (10, 12, 15, 19, 24)], lambda v: f"{v:.2f}")
    D.num("7", "OddSHAP: fall of median nmse from n = 64 to 65 (dex), k >= 10", *[odd(c) for c in CONV])
    D.flush_nums("7")
    # ------------------------------------------------------------------ 8 flips
    p("## 8. Flip averages")
    p("")
    fr = {c: out[c]["flips"] for c in CONV}
    D.num("8", "observed / predicted mean nmse of hybrid_flipL (median; share of CIs containing 1)",
          f"{fr['raw'].ratio.median():.2f}; {fr['raw'].contains_1.mean():.0%} of {len(fr['raw'])}",
          "not re-evaluable: the prediction is of the raw error")

    def l16(c, ks):
        x = A.ok_rows(out[c]["rows"])
        x = x[(x.dataset == "J_order") & x.method.isin(["hybrid_flipL1", "hybrid_flipL16"])]
        x = x.pivot_table(index=["game_id", "n", "model"], columns="method", values="nmse").reset_index()
        x["k"] = x.model.map(A.k_of)
        x = x[x.k.isin(ks)]
        r = (x.hybrid_flipL16 / x.hybrid_flipL1.where(x.hybrid_flipL1 > 0))
        return x.assign(r=r).groupby(["k", "n"]).r.median()
    for ks, lab in (((5, 6), "k = 5, 6"), ((7,), "k = 7"), ((8,), "k = 8"), ((10, 12, 15, 19, 24), "k >= 10")):
        D.num("8", f"median per-game nmse(flipL16)/nmse(flipL1), J_order, {lab} (range over n and k)",
              *[rng(l16(c, ks).values, lambda v: f"{v:.2f}") for c in ("raw", "P")])
    fe = {c: out[c]["flipeq"] for c in CONV}
    D.num("8", "flipL4 / flipL16 vs PermutationAntithetic at equal distinct count: better / n.d. / worse",
          *[f"L4 {vcount(fe[c][fe[c].rule == 'hybrid_flipL4'].verdict)}; L16 {vcount(fe[c][fe[c].rule == 'hybrid_flipL16'].verdict)}" for c in CONV])
    D.flush_nums("8")
    # ------------------------------------------------------------------ 9 interpretation numbers
    p("## 9. Numbers quoted in the article's text")
    p("")
    def k58(c):
        x = pr[c][pr[c].index.get_level_values("k").isin([5, 6, 7, 8])]
        return f"better in {int((x.verdict == 'better').sum())} of {len(x)}; factor 10^{x.median_log10_ratio.min():.2f} to 10^{x.median_log10_ratio.max():.2f}"
    D.num("9", "k = 5–8 against the best", *[k58(c) for c in CONV])
    D.num("9", "k* (n = 16, 17, 32, 33, 64, 65)", kb["raw"], kb["P"], kb["S"])
    D.num("9", "exact at n = 65, k = 5 / 6", *[" / ".join(f"{100 * v:.0f} %" for v in jm[c][(jm[c].method == "hybrid") & (jm[c].n == 65) & jm[c].k.isin([5, 6])].sort_values("k").frac_exact) for c in ("raw", "P")])
    D.num("9", "null feature, J_order: at most", pct(hj.raw_rel.max()), pct(hj.sh_rel.max()))
    D.num("9", "games flagged among rel. err. > 1 %", f"{ws['raw']['n_rel_err_gt_1pct'] - ws['raw']['silent_failures']} of {ws['raw']['n_rel_err_gt_1pct']}",
          f"{ws['P']['n_rel_err_gt_1pct'] - ws['P']['silent_failures']} of {ws['P']['n_rel_err_gt_1pct']}")
    tS = {c: allc[c].loc["J_threshold"] for c in CONV}
    D.num("9", "threshold: sampling (best baseline) better in", *[f"{int((tS[c].verdict == 'worse').sum())} of {len(tS[c])}" for c in CONV])
    D.flush_nums("9")
    p("## 10. Figure data")
    p("")
    p("`fig_controlled_shift.csv` (convention P) and `fig_controlled_shift_S.csv` (convention S) have the columns of "
      "`paper/figs/fig_controlled.csv`; `drawn_as` uses the figure's own `kind()`; cells that the "
      "current figure range cannot draw are marked.")
    p("")
    off = figrows[figrows.drawn_as.str.startswith("OUTSIDE")]
    p(f"Cells outside the current plotting range under (P): {len(off)}" + (": " + ", ".join(f"n={r.n} k={r.k}" for r in off.itertuples()) if len(off) else "") + ".")
    p("")
    return "\n".join(D.L) + "\n", pd.DataFrame(D.nums)


# =============================================================================== figure data
def fig_rows(primary: pd.DataFrame) -> pd.DataFrame:
    figs = os.path.join(ROOT, "paper", "figs")
    sys.path.insert(0, figs)
    try:
        import fig_controlled as FC  # noqa: E402
        kind = FC.kind
    except Exception as e:  # noqa: BLE001
        print(f"fig_controlled not importable ({type(e).__name__}: {e}); drawn_as left empty")
        kind = None
    finally:
        sys.path.remove(figs)
    out = []
    p = primary[primary.rule == "hybrid"]
    for n in NS:
        for k in [4, 5, 6, 7, 8, 10, 12, 15, 19, 24]:
            r = p[(p.n == n) & (p.k == k)]
            if r.empty:
                continue
            r = r.iloc[0]
            c = dict(ratio=float(r.median_log10_ratio), lo=float(r.ci_lo), hi=float(r.ci_hi), verdict=r.verdict,
                     rule_nmse=float(r.rule_median_nmse), base_nmse=float(r.base_median_nmse))
            drawn = ""
            if kind is not None:
                try:
                    kd = kind(c)
                    drawn = {"tie": "both exact: open circle on the zero line (a); triangle at the bottom edge (b)",
                             "top": "hybrid exact: triangle at the top edge (a) and the bottom edge (b)",
                             "in": "point"}[kd]
                except AssertionError:
                    drawn = "OUTSIDE the current figure's plotting range"
            out.append(dict(n=n, k=k, best_baseline=r.best_name, median_log10_ratio=f"{c['ratio']:.4f}",
                            ci95_lo=f"{c['lo']:.4f}", ci95_hi=f"{c['hi']:.4f}", verdict=r.verdict, drawn_as=drawn,
                            hybrid_median_nmse=f"{c['rule_nmse']:.4g}",
                            hybrid_median_relative_error_pct="0 (exact)" if c["rule_nmse"] < FLOOR else f"{100 * float(r.rule_sqrt_median_nmse):.3g}",
                            hybrid_exact_games=int(r.n_rule_exact), games=int(r.n_pairs)))
    return pd.DataFrame(out)


# =============================================================================== main
def main() -> int:
    rows, games, _ = A.load(SRC)
    pred = pd.read_csv(os.path.join(SRC, "predictions.csv"))
    w = lambda df, name: df.to_csv(os.path.join(HERE, name), index=False)  # noqa: E731
    idf, ident = identity_check(rows)
    w(idf, "identity_check.csv")
    rows_P, chkP = build(rows, shift_baselines=True)
    rows_S, chkS = build(rows, shift_baselines=False)
    out = {}
    for c, r in (("raw", rows), ("P", rows_P), ("S", rows_S)):
        print(f"[J shift] running J's analysis, convention {c} ...", flush=True)
        out[c] = run_j(r, games, pred)
    out["games"] = games
    gate = gate_table(out["raw"])
    w(gate, "gate_raw.csv")
    if not gate.reproduced.all():
        print("GATE: raw does not reproduce J's stored tables; see gate_raw.csv")
    for c in ("P", "S"):
        for k, f in TABLES.items():
            w(out[c][k], f.replace(".csv", f"_{c}.csv"))
    # per-cell verdicts, all three conventions
    keys = ["dataset", "n", "model", "k", "rule", "baseline"]
    pv = out["raw"]["paired"][keys + ["best_name", "median_log10_ratio", "ci_lo", "ci_hi", "verdict", "rule_median_nmse",
                                      "base_median_nmse"]].copy()
    pv.loc[pv.baseline.str.startswith("best"), "baseline"] = "best"
    for c in ("P", "S"):
        q = out[c]["paired"][keys + ["best_name", "median_log10_ratio", "ci_lo", "ci_hi", "verdict", "rule_median_nmse",
                                     "base_median_nmse"]].copy()
        q.loc[q.baseline.str.startswith("best"), "baseline"] = "best"
        pv = pv.merge(q, on=keys, how="outer", suffixes=("", f"_{c}"))
    pv["changed_P"] = pv.verdict != pv.verdict_P
    pv["changed_S"] = pv.verdict != pv.verdict_S
    w(pv, "cells_verdicts.csv")
    # nulls
    print("[J shift] null features (regenerating max|phi| from J's closed forms) ...", flush=True)
    nt, zero = null_table(rows, games)
    w(nt.drop(columns=["null_raw", "null_sh"]).assign(null_raw_abs=nt.null_raw, null_sh_abs=nt.null_sh), "nulls_games.csv")
    ns_ = null_summary(nt)
    w(ns_, "nulls_by_cell.csv")
    # figure data
    figP = fig_rows(out["P"]["primary"])
    w(figP, "fig_controlled_shift.csv")
    w(fig_rows(out["S"]["primary"]), "fig_controlled_shift_S.csv")
    # item R cross-check
    rc = None
    rpath = os.path.join(REV, "R_shift", "results", "J_cells.csv")
    if os.path.exists(rpath):
        rj = pd.read_csv(rpath)
        b = pv[(pv.baseline == "best") & (pv.rule == "hybrid")].set_index(["dataset", "n", "model"])
        rj = rj.join(b[["verdict", "verdict_P"]], on=["sweep", "n", "cell"])
        rj["raw_equal"] = rj.verdict_raw == rj.verdict
        rj["sh_equal"] = rj.verdict_sh == rj.verdict_P
        rc = rj
        w(rj, "R_shift_J_cells_check.csv")
    txt, nums = summarize(out, ident, {**chkP}, gate, nt, ns_, zero, rc, figP)
    w(nums, "numbers_shift.csv")
    with open(os.path.join(HERE, "summary_shift.md"), "w") as f:
        f.write(txt)
    print(f"[J shift] written to {rel(HERE)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
