"""Item E re-scored with the shift.

    PYTHONPATH=experiments/vendor:experiments .venv/bin/python \
        experiments/rev/E_ffd_adaptive/results_shift/analyze_shift.py

The shift: phi_sh = phi_raw - gap / n, gap = sum(phi_raw) - (v(N) - v(empty)).  It is an orthogonal
projection, so for any estimate  nmse_sh = (sq_err - gap^2 / n) / |phi|^2  (clipped at 0).  Every row
of item E (``results/all_rows.csv`` through ``collect``) and of the stored E2/E3 benchmarks carries
``sq_err``, ``efficiency_gap`` (sum of the estimate minus (v(N) - v(empty)), per row = per seed),
``exact_norm_sq`` and ``n``, so no model is called.  The item's own analysis code is imported
(``analyze.analyze_frames``, ``explore.simpson``, ``explore.branch_runs``), with its seeds and
resample counts; only the ``nmse`` column it reads is replaced.

Conventions (labelled everywhere):
  R  raw against raw (gate: must reproduce the item's stored results exactly);
  P  all shifted: every estimator gets the shift (our rules, FFD-RD Algorithm 1, Algorithm 2 and its
     variants, every rev-pool / stored baseline); best baselines re-selected by the item's rule;
  S  ours shifted (hybrid, Simpson and the other end-layer rules), everything else as published.

Writes only into this folder: comparisons_{raw,P,S}.csv, table_all_{raw,P,S}.csv,
simpson_{raw,P,S}.csv, branch_runs_{raw,P,S}.csv, exactness_{raw,P,S}.csv, gate.csv,
identity_check.csv, mult_vs_add_games.csv, mult_vs_add_settings.csv, baseline_gaps.csv,
table_outside.csv, headline_shift.csv, verdict_changes.csv, adverse.csv, gains_per_setting.csv,
gains_per_row.csv, alg2_gap_by_branch.csv and summary_shift.md (generated).
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ITEM = os.path.dirname(HERE)
REV = os.path.dirname(ITEM)
sys.path.insert(0, ITEM)
sys.path.insert(1, os.path.join(REV, "R_shift"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import alg2  # noqa: E402
import analyze as A  # noqa: E402
import collect  # noqa: E402
import explore as X  # noqa: E402
import r_lib as RL  # noqa: E402
import run_units as RU  # noqa: E402

OUT = HERE
OURS = list(RL.OURS)                       # hermite(.,.), simpson_oa, hybrid
CONV = {"raw": "R raw against raw", "P": "P all shifted", "S": "S ours shifted, others as published"}
EXTRA = ["sq_err", "exact_norm_sq", "efficiency_gap"]


def rel(p: str) -> str:
    return os.path.relpath(p, RU.ROOT)


# =========================================================================== inputs
def load_stored_full(settings: set) -> pd.DataFrame:
    """``analyze.load_stored`` plus the columns the identity needs (same filter, same row order);
    checked against ``analyze.load_stored`` in ``main``."""
    cols = ["dataset", "n", "model", "realised_order", "instance", "method", "kind", "budget_tag", "budget",
            "n_distinct", "seed", "nmse", "status"] + EXTRA
    out = []
    for bench in ("e2", "e3"):
        ds = {d for b, d, _ in settings if b == bench}
        if not ds:
            continue
        for ch in pd.read_csv(os.path.join(RU.EXP, "results", bench, "all_rows.csv"), usecols=cols,
                              chunksize=200_000, low_memory=False):
            ch = ch[ch.dataset.isin(ds) & (ch.instance < 30)]
            ch = ch[[(bench, d, m) in settings for d, m in zip(ch.dataset, ch.model)]]
            if len(ch):
                out.append(ch.assign(bench=bench))
    return pd.concat(out, ignore_index=True)


def add_shifted(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    nm = pd.to_numeric(d.nmse, errors="coerce")
    sh = RL.nmse_sh_from_stored(d.sq_err, d.efficiency_gap, d.n, d.exact_norm_sq)
    d["nmse_raw"] = nm
    d["nmse_sh"] = np.where(np.isfinite(nm), sh, np.nan)
    return d


def with_convention(d: pd.DataFrame, conv: str) -> pd.DataFrame:
    d = d.copy()
    if conv == "P":
        m = np.ones(len(d), bool)
    elif conv == "S":
        m = d.method.isin(OURS).to_numpy()
    else:
        m = np.zeros(len(d), bool)
    d.loc[m, "nmse"] = d.loc[m, "nmse_sh"]
    return d


def run_convention(conv, new, stored, details) -> dict:
    n_c, s_c = with_convention(new, conv), with_convention(stored, conv)
    res = A.analyze_frames(n_c, details, s_c)
    res["simpson"] = X.simpson(n_c, s_c, np.random.default_rng(A.RNG_SEED + 1))
    res["branch_runs"] = X.branch_runs(n_c, details)
    res["branch_summary"] = X.summarise_branches(res["branch_runs"])
    res["headline"] = A.headline(res)
    return res


# =========================================================================== gate
def frame_dev(mine: pd.DataFrame, path: str) -> dict:
    ref = pd.read_csv(path, low_memory=False)
    mine = pd.read_csv(__import__("io").StringIO(mine.to_csv(index=False)), low_memory=False)
    if list(ref.columns) != list(mine.columns) or len(ref) != len(mine):
        return dict(file=rel(path), same_shape=False, max_rel_dev=np.nan, text_mismatches=np.nan)
    dev, txt = 0.0, 0
    for c in ref.columns:
        a, b = ref[c], mine[c]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            a, b = a.astype(float).to_numpy(), b.astype(float).to_numpy()
            both_nan = np.isnan(a) & np.isnan(b)
            one_nan = np.isnan(a) ^ np.isnan(b)
            txt += int(one_nan.sum())
            ok = ~(both_nan | one_nan)
            if ok.any():
                r = np.abs(a[ok] - b[ok]) / np.maximum(np.abs(a[ok]), 1e-300)
                r[(a[ok] == b[ok])] = 0.0
                dev = max(dev, float(r.max()))
        else:
            sa = a.astype(object).where(a.notna(), "").astype(str).to_numpy()
            sb = b.astype(object).where(b.notna(), "").astype(str).to_numpy()
            txt += int((sa != sb).sum())
    return dict(file=rel(path), same_shape=True, max_rel_dev=dev, text_mismatches=txt)


# =========================================================================== identity check
def identity_check(new: pd.DataFrame, stored: pd.DataFrame) -> pd.DataFrame:
    g = pd.read_csv(os.path.join(REV, "R_shift", "results", "games.csv"), low_memory=False)
    g = g[g.block.isin(["e2_small", "e2_large", "e3"])].copy()
    g["bench"] = np.where(g.block == "e3", "e3", "e2")
    keys = ["bench", "dataset", "model", "instance", "method"]
    out = []
    srcs = [("stored E2/E3 rows", stored[stored.method.isin(["hybrid", "simpson_oa", "ffd_rd"])
                                        & (stored.method == stored.budget_tag.astype(str))]),
            ("item E stage-1 ffd_rd rows", new[(new.stage == "s1") & (new.method == "ffd_rd")])]
    for name, s in srcs:
        s = s[s.status.astype(str).str.startswith("ok")]
        m = s[keys + ["nmse_raw", "nmse_sh", "efficiency_gap"]].merge(
            g[keys + ["nmse", "nmse_sh", "gap"]].rename(columns={"nmse": "r_nmse", "nmse_sh": "r_nmse_sh", "gap": "r_gap"}),
            on=keys)
        for meth, mm in m.groupby("method"):
            d = (mm.nmse_sh - mm.r_nmse_sh).abs()
            big = mm.r_nmse_sh > A.FLOOR
            relv = (d[big] / mm.r_nmse_sh[big]) if big.any() else pd.Series([0.0])
            cat = ((mm.nmse_sh < A.FLOOR) != (mm.r_nmse_sh < A.FLOOR)).sum()
            out.append(dict(source=name, method=meth, games=len(mm), max_abs_dev_nmse_sh=float(d.max()),
                            max_rel_dev_nmse_sh_above_floor=float(relv.max()), floor_category_flips=int(cat),
                            max_abs_dev_raw_nmse=float((mm.nmse_raw - mm.r_nmse).abs().max()),
                            max_abs_dev_gap=float((mm.efficiency_gap - mm.r_gap).abs().max()),
                            gap_sign_agrees=bool((np.sign(mm.efficiency_gap) == np.sign(mm.r_gap))[mm.r_gap.abs() > 1e-12].all())))
    return pd.DataFrame(out)


# =========================================================================== multiplicative vs additive
def mult_vs_add(new: pd.DataFrame, details: pd.DataFrame):
    v = new[(new.stage == "s1") & new.status.astype(str).str.startswith("ok")]
    base = v[v.method == "ffd_rd"][A.KEYS + ["n", "realised_order", "instance", "nmse_raw", "nmse_sh",
                                             "efficiency_gap", "exact_norm_sq"]]
    shr = v[v.method == alg2.SHRINK][A.KEYS + ["instance", "nmse_raw"]].rename(columns={"nmse_raw": "nmse_mult"})
    det = details[details.method == alg2.SHRINK][A.KEYS + ["instance", "shrink_factor", "shrink_defined",
                                                         "sum_phi_tilde"]]
    r = base.rename(columns={"nmse_raw": "nmse_alg1", "nmse_sh": "nmse_add"}).merge(shr, on=A.KEYS + ["instance"]) \
        .merge(det, on=A.KEYS + ["instance"])
    fl = lambda x: np.maximum(x, A.FLOOR)  # noqa: E731
    r["in_class"] = r.realised_order <= 4
    r["l_mult_vs_add"] = np.log10(fl(r.nmse_add) / fl(r.nmse_mult))      # > 0: multiplicative lower error
    r["l_mult_vs_alg1"] = np.log10(fl(r.nmse_alg1) / fl(r.nmse_mult))    # > 0: multiplicative lowers the error
    r["l_add_vs_alg1"] = np.log10(fl(r.nmse_alg1) / fl(r.nmse_add))      # >= 0 always (projection)
    r["winner"] = np.where(r.l_mult_vs_add > 0, "multiplicative", np.where(r.l_mult_vs_add < 0, "additive", "tie"))
    r["sign_flip"] = r.shrink_factor < 0
    r["abs_f_minus_1"] = (r.shrink_factor - 1).abs()
    rows = []
    for k, g in r.groupby(A.KEYS + ["n", "in_class"]):
        rows.append(dict(zip(A.KEYS + ["n", "in_class"], k), games=len(g),
                         additive_lower=int((g.winner == "additive").sum()),
                         multiplicative_lower=int((g.winner == "multiplicative").sum()),
                         tie=int((g.winner == "tie").sum()),
                         mult_raises_error_over_alg1=int((g.l_mult_vs_alg1 < 0).sum()),
                         add_raises_error_over_alg1=int((g.l_add_vs_alg1 < -1e-9).sum()),
                         median_l_mult_vs_add=float(g.l_mult_vs_add.median()),
                         min_l_mult_vs_add=float(g.l_mult_vs_add.min()),
                         median_abs_f_minus_1=float(g.abs_f_minus_1.median()),
                         max_abs_f_minus_1=float(g.abs_f_minus_1.max()), sign_flips=int(g.sign_flip.sum()),
                         undefined=int((g.shrink_defined == 0).sum())))
    return r, pd.DataFrame(rows)


# =========================================================================== summaries
def f10(x) -> str:
    if x is None or not np.isfinite(x):
        return "-"
    v = 10 ** x
    if v >= 1e4 or v < 1e-3:
        return f"{v:.1e}"
    return f"{v:.3g}" if v < 100 else f"{v:,.0f}"


def counts(c: pd.DataFrame, comp: str, inside: bool) -> str:
    s = c[(c.comparison == comp) & (c.in_class.astype(bool) == inside)]
    v = s.verdict.astype(str)
    return (f"{int((v == 'better').sum())} b / {int(v.str.startswith('not distinguished').sum())} nd / "
            f"{int((v == 'worse').sum())} w")


def comp_stats(c: pd.DataFrame, comp: str) -> dict:
    s = c[(c.comparison == comp) & ~c.in_class.astype(bool)]
    r = s.median_log10_ratio
    b, w = s[s.verdict == "better"].median_log10_ratio, s[s.verdict == "worse"].median_log10_ratio
    return dict(out=counts(c, comp, False), inside=counts(c, comp, True),
                range=f"{f10(r.min())} to {f10(r.max())}",
                range_better=f"{f10(b.min())} to {f10(b.max())}" if len(b) else "-",
                range_worse=f"{f10(w.min())} to {f10(w.max())}" if len(w) else "-",
                median=f10(float(np.median(r))) if len(r) else "-",
                won=f"{s.frac_won.min():.0%} to {s.frac_won.max():.0%}" if len(s) else "-",
                holm=f"{int((s.sign_p_holm < 0.05).sum())} of {len(s)}" if s.sign_p_holm.notna().any() else "-",
                floor12=f"{int((s['ratio_floor_1e-12'] > 0).sum())} pos / {int((s['ratio_floor_1e-12'] < 0).sum())} neg")


def sim_stats(sim: pd.DataFrame, col: str, lo: str, hi: str, verd: str) -> dict:
    o, i = sim[~sim.in_class.astype(bool)], sim[sim.in_class.astype(bool)]

    def cnt(s):
        v = s[verd].astype(str)
        return f"{int((v == 'better').sum())} b / {int(v.str.startswith('not distinguished').sum())} nd / {int((v == 'worse').sum())} w"

    b = o[o[verd] == "better"][col]
    return dict(out=cnt(o), inside=cnt(i), range_better=f"{f10(b.min())} to {f10(b.max())}" if len(b) else "-",
                range=f"{f10(o[col].min())} to {f10(o[col].max())}")


def branch_numbers(br: pd.DataFrame) -> dict:
    o = br[~br.in_class]
    sh, sp = o[o.branch == "shrink"], o[o.branch == "spline"]
    trees = sp[sp.bench == "e2"]
    out = dict(shrink_worse=f"{int((sh.l_vs_ffd < 0).sum())} of {len(sh)}",
               shrink_better=f"{int((sh.l_vs_ffd > 0).sum())} of {len(sh)}",
               spline=f"helped {int((sp.l_vs_ffd > 0).sum())}, hurt {int((sp.l_vs_ffd < 0).sum())} of {len(sp)}",
               trees=f"hurt {int((trees.l_vs_ffd < 0).sum())} of {len(trees)}")
    for mdl in ("knn", "mlp", "svm"):
        g = sp[sp.model == mdl]
        out[mdl] = f"helped {int((g.l_vs_ffd > 0).sum())} of {len(g)}"
    bc = sp[(sp.bench == "e3") & (sp.dataset == "breast_cancer")]
    out["bc16"] = f"helped {int((bc.l_vs_ffd > 0).sum())} of {len(bc)}"
    return out


def headline_rows(res: dict) -> list[tuple]:
    """(quantity, {conv: value}) for every number of item E's report that the shift can move."""
    rows = []

    def put(q, f):
        rows.append((q, {k: f(r) for k, r in res.items()}))

    for comp, lab in (("C1b", "C1b hybrid vs FFD-RD+corr (Alg. 2)"), ("C1a", "C1a FFD-RD+corr vs FFD-RD (Alg. 1)"),
                      ("C2", "C2 FFD-RD+shrink vs FFD-RD"), ("C3b", "C3b FFD-RD+corr vs best rev-pool baseline at B_i"),
                      ("C3a", "C3a FFD-RD+corr vs best stored E2/E3 baseline (covering budget)"),
                      ("C1b_seed0", "C1b, LS seed j=0 alone"), ("C1a_seed0", "C1a, LS seed j=0 alone")):
        put(f"{lab}: verdicts outside class (26)", lambda r, c=comp: comp_stats(r["comparisons"], c)["out"])
        put(f"{lab}: verdicts inside class (29)", lambda r, c=comp: comp_stats(r["comparisons"], c)["inside"])
        if comp in ("C1b", "C1a"):
            put(f"{lab}: factor range outside (10^median)", lambda r, c=comp: comp_stats(r["comparisons"], c)["range"])
            put(f"{lab}: factor range of 'worse' settings", lambda r, c=comp: comp_stats(r["comparisons"], c)["range_worse"])
            put(f"{lab}: factor range of 'better' settings", lambda r, c=comp: comp_stats(r["comparisons"], c)["range_better"])
            put(f"{lab}: median factor over 26 settings", lambda r, c=comp: comp_stats(r["comparisons"], c)["median"])
            put(f"{lab}: share of instances won (range)", lambda r, c=comp: comp_stats(r["comparisons"], c)["won"])
            put(f"{lab}: Holm-adjusted sign test < 0.05", lambda r, c=comp: comp_stats(r["comparisons"], c)["holm"])
            put(f"{lab}: floor 1e-12 sign of median ratio", lambda r, c=comp: comp_stats(r["comparisons"], c)["floor12"])
    put("C1b: settings where FFD-RD+corr beats the hybrid (interval below 0)",
        lambda r: f"{r['headline']['corr_beats_hybrid']} (point median lower: {r['headline']['corr_lower_point_median']})")
    put("C3b: best baselines chosen (outside)", lambda r: ", ".join(sorted(set(
        r["comparisons"][(r["comparisons"].comparison == "C3b") & ~r["comparisons"].in_class.astype(bool)]
        .comparator.str.replace("best rev pool: ", "")))))
    put("C5: in-class runs that lost exactness (nmse >= 1e-16)",
        lambda r: f"{int(r['exactness'].runs_destroyed.sum())} of {int(r['exactness'].runs_ffd_exact.sum())}")
    put("C5: per-setting median nmse of those runs (range)", lambda r: (
        f"{r['exactness'].median_nmse_destroyed.min():.2g} to {r['exactness'].median_nmse_destroyed.max():.2g}"))
    put("C6: variant vs FFD-RD+corr, outside, n.d. pairs", lambda r: counts_multi(r["comparisons"], "C6_vs_corr", False))
    put("C6: variant vs FFD-RD+corr, inside, n.d. pairs", lambda r: counts_multi(r["comparisons"], "C6_vs_corr", True))
    put("C6: hybrid vs each variant, outside", lambda r: counts_multi(r["comparisons"], "C6_vs_hybrid", False))
    for k, lab in (("shrink_worse", "shrink branch runs less accurate than FFD-RD"),
                   ("shrink_better", "shrink branch runs more accurate than FFD-RD"),
                   ("spline", "spline branch runs vs FFD-RD"), ("trees", "spline branch, trees"),
                   ("knn", "spline branch, kNN"), ("mlp", "spline branch, MLP"), ("svm", "spline branch, SVM"),
                   ("bc16", "spline branch, breast cancer n=16 (3 models)")):
        put(f"Sec. 6 per run, outside: {lab}", lambda r, k=k: branch_numbers(r["branch_runs"])[k])
    put("Simpson vs FFD-RD+corr: verdicts outside", lambda r: sim_stats(r["simpson"], "sim_vs_corr", "sim_lo", "sim_hi", "sim_verdict")["out"])
    put("Simpson vs FFD-RD+corr: verdicts inside", lambda r: sim_stats(r["simpson"], "sim_vs_corr", "sim_lo", "sim_hi", "sim_verdict")["inside"])
    put("Simpson vs FFD-RD+corr: factor range where better", lambda r: sim_stats(r["simpson"], "sim_vs_corr", "sim_lo", "sim_hi", "sim_verdict")["range_better"])
    put("Simpson vs FFD-RD+corr: factor range outside", lambda r: sim_stats(r["simpson"], "sim_vs_corr", "sim_lo", "sim_hi", "sim_verdict")["range"])
    put("hybrid vs FFD-RD (Alg. 1): verdicts outside", lambda r: sim_stats(r["simpson"], "hyb_vs_ffd", "hyb_ffd_lo", "hyb_ffd_hi", "hyb_ffd_verdict")["out"])
    put("hybrid vs FFD-RD (Alg. 1): factor range outside", lambda r: sim_stats(r["simpson"], "hyb_vs_ffd", "hyb_ffd_lo", "hyb_ffd_hi", "hyb_ffd_verdict")["range"])
    put("hybrid vs FFD-RD (Alg. 1): median factor over 26 outside settings", lambda r: f10(float(
        r["simpson"][~r["simpson"].in_class.astype(bool)].hyb_vs_ffd.median())))
    return rows


def counts_multi(c, comp, inside):
    s = c[(c.comparison == comp) & (c.in_class.astype(bool) == inside)]
    v = s.verdict.astype(str)
    return (f"{int((v == 'better').sum())} b / {int(v.str.startswith('not distinguished').sum())} nd / "
            f"{int((v == 'worse').sum())} w of {len(s)}")


def outside_table(res: dict) -> pd.DataFrame:
    """Per outside setting: relative errors and every comparison under R, P, S."""
    rows = []
    t = {k: r["table"].set_index(A.KEYS) for k, r in res.items()}
    sims = {k: r["simpson"].set_index(A.KEYS) for k, r in res.items()}
    cmps = {k: r["comparisons"].set_index(["comparison"] + A.KEYS) for k, r in res.items()}
    for key, tr in t["raw"][~t["raw"].in_class.astype(bool)].iterrows():
        row = dict(zip(A.KEYS, key), n=int(tr.n), cost_ffd=tr.cost_ffd_rd, cost_corr=tr.cost_corr_median,
                   cost_hybrid=tr.cost_hybrid)
        for k in ("raw", "P", "S"):
            tk = t[k].loc[key]
            for m in ("ffd_rd", "corr", "hybrid"):
                row[f"relerr_{m}_{k}"] = tk[f"median_sqrt_nmse_{m}"]
            for comp in ("C1a", "C1b", "C3b"):
                c = cmps[k].loc[(comp,) + key]
                row[f"{comp}_{k}"] = c.median_log10_ratio
                row[f"{comp}_{k}_lo"], row[f"{comp}_{k}_hi"], row[f"{comp}_{k}_verdict"] = c.ci_lo, c.ci_hi, c.verdict
            row[f"C3b_{k}_best"] = cmps[k].loc[("C3b",) + key].comparator.replace("best rev pool: ", "")
            s = sims[k].loc[key]
            row[f"hyb_vs_ffd_{k}"], row[f"hyb_vs_ffd_{k}_verdict"] = s.hyb_vs_ffd, s.hyb_ffd_verdict
            row[f"sim_vs_corr_{k}"], row[f"sim_vs_corr_{k}_verdict"] = s.sim_vs_corr, s.sim_verdict
        rows.append(row)
    return pd.DataFrame(rows)


def _cmp_key(c: pd.DataFrame) -> pd.DataFrame:
    """Unique key per comparison row: C6 has several rows per setting (one per variant), so rule and
    comparator enter the key; for C3a/C3b the comparator is the re-selected best baseline, so it does not."""
    c = c.copy()
    c["_cmp"] = np.where(c.comparison.isin(["C3a", "C3b"]), "best", c.comparator.astype(str))
    return c.set_index(["comparison"] + A.KEYS + ["rule", "_cmp"])


def verdict_changes(res: dict) -> pd.DataFrame:
    """Every verdict change, plus every best-baseline re-selection and every same-verdict ratio move of a
    C3a/C3b row (those are not verdict changes but the report states them as 'unchanged')."""
    out = []
    raw = _cmp_key(res["raw"]["comparisons"])
    assert raw.index.is_unique
    for conv in ("P", "S"):
        c = _cmp_key(res[conv]["comparisons"])
        j = raw[["verdict", "median_log10_ratio", "comparator", "in_class"]].join(
            c[["verdict", "median_log10_ratio", "comparator"]].add_suffix("_sh"))
        vchg = j.verdict.fillna("").astype(str) != j.verdict_sh.fillna("").astype(str)
        rsel = j.comparator.astype(str) != j.comparator_sh.astype(str)
        c3 = j.index.get_level_values(0).isin(["C3a", "C3b"])
        rmov = c3 & ((j.median_log10_ratio - j.median_log10_ratio_sh).abs() > 1e-6)   # round-off moves excluded
        ch = j[vchg | rsel | rmov]
        for k, r in ch.iterrows():
            kind = "verdict" if (str(r.verdict) != str(r.verdict_sh)) else (
                "best baseline re-selected, same verdict" if str(r.comparator) != str(r.comparator_sh)
                else "ratio moved, same verdict")
            out.append(dict(convention=conv, kind=kind, comparison=k[0], bench=k[1], dataset=k[2], model=k[3],
                            in_class=r.in_class, comparator_raw=r.comparator, comparator_sh=r.comparator_sh,
                            verdict_raw=r.verdict, verdict_sh=r.verdict_sh, ratio_raw=r.median_log10_ratio,
                            ratio_sh=r.median_log10_ratio_sh))
        for col, lab in (("sim_verdict", "Simpson vs corr"), ("hyb_ffd_verdict", "hybrid vs FFD-RD")):
            a = res["raw"]["simpson"].set_index(A.KEYS)
            b = res[conv]["simpson"].set_index(A.KEYS)
            for k in a.index:
                if str(a.loc[k, col]) != str(b.loc[k, col]):
                    rc = "sim_vs_corr" if col == "sim_verdict" else "hyb_vs_ffd"
                    out.append(dict(convention=conv, kind="verdict", comparison=lab, bench=k[0], dataset=k[1], model=k[2],
                                    in_class=a.loc[k, "in_class"], verdict_raw=a.loc[k, col], verdict_sh=b.loc[k, col],
                                    ratio_raw=a.loc[k, rc], ratio_sh=b.loc[k, rc]))
    return pd.DataFrame(out)


def adverse(new: pd.DataFrame, stored: pd.DataFrame, details: pd.DataFrame, res: dict, ot: pd.DataFrame):
    """Where the shift helps a competitor more than the hybrid, and how Algorithm 2's own gap behaves.
    Returns (quantities, per-setting gains, per-method row gains, Alg. 2 gap by branch)."""
    fl = lambda x: np.maximum(x, A.FLOOR)  # noqa: E731
    q = []
    # margins of the hybrid, per outside setting (log10 factors from explore.simpson / C1b)
    for col, lab_a, lab_b in (("hyb_vs_ffd", "(a) Alg. 1 raw [S]", "(b) Alg. 1 shifted [P]"),
                              ("C1b", "(c) Alg. 2 as published [S]", "(d) Alg. 2 shifted [P]")):
        for conv, lab in (("S", lab_a), ("P", lab_b)):
            d = ot[f"{col}_{conv}"] - ot[f"{col}_raw"]
            q.append((f"hybrid margin vs {lab}, against R, outside: grows / unchanged (|d|<=1e-9 dec) / shrinks",
                      f"{int((d > 1e-9).sum())} / {int((d.abs() <= 1e-9).sum())} / {int((d < -1e-9).sum())} of {len(d)}"))
    for col, lab in (("hyb_vs_ffd", "hybrid vs Alg. 1"), ("C1b", "hybrid vs Alg. 2")):
        q.append((f"{lab}: median factor over the 26 outside settings, R | (S) | (P)",
                  f"{f10(ot[f'{col}_raw'].median())} | {f10(ot[f'{col}_S'].median())} | {f10(ot[f'{col}_P'].median())}"))
    unch = ot[(ot.hyb_vs_ffd_S - ot.hyb_vs_ffd_raw).abs() <= 1e-9]
    for r in unch.itertuples(index=False):
        q.append(("hybrid vs Alg. 1 raw: setting where the margin does not move",
                  f"{r.bench} {r.dataset} {r.model}: factor {f10(r.hyb_vs_ffd_raw)} in R and (a); hybrid median nmse "
                  f"{float(res['P']['table'].set_index(A.KEYS).loc[(r.bench, r.dataset, r.model), 'median_nmse_hybrid']):.2g}"))
    # per-setting gain of the median nmse (decades), R -> P
    tr, tp = res["raw"]["table"].set_index(A.KEYS), res["P"]["table"].set_index(A.KEYS)
    o = ~tr.in_class.astype(bool)
    gains = pd.DataFrame({m: np.log10(fl(tr.loc[o, f"median_nmse_{m}"]) / fl(tp.loc[o, f"median_nmse_{m}"]))
                          for m in ("hybrid", "ffd_rd", "corr")}).reset_index()
    gains["alg1_gains_more"] = gains.ffd_rd > gains.hybrid
    q.append(("per setting, decades the median nmse falls under the shift, median over 26: hybrid | Alg. 1 | Alg. 2",
              f"{gains.hybrid.median():.3g} | {gains.ffd_rd.median():.3g} | {gains['corr'].median():.3g}"))
    nf = pd.DataFrame({m: np.log10(tr.loc[o, f"median_nmse_{m}"] / tp.loc[o, f"median_nmse_{m}"])
                       for m in ("hybrid", "ffd_rd")})
    q.append(("settings where Alg. 1 gains more than the hybrid from the shift (floor 1e-16 | no floor)",
              f"{int(gains.alg1_gains_more.sum())} | {int((nf.ffd_rd > nf.hybrid).sum())} of {len(gains)}; "
              f"hybrid median gain without floor {nf.hybrid.median():.3g} decades"))
    # per row, outside the class: share of the squared error the shift removes
    allr = pd.concat([new.assign(src="item E"), stored.assign(src="stored E2/E3")], ignore_index=True)
    allr = allr[(allr.realised_order > 4) & np.isfinite(allr.nmse_raw) & (allr.nmse_raw > 0)]
    rows = []
    for meth in ["hybrid", "simpson_oa", "ffd_rd", alg2.MAIN, alg2.SHRINK, "SVARM", "Permutation",
                 "PermutationAntithetic", "kADDSHAP-3", "OddSHAP", "OddSHAP-eta5", "KernelSHAP"]:
        d = allr[allr.method == meth]
        if meth in ("hybrid", "simpson_oa", "ffd_rd"):
            d = d[d.budget_tag.astype(str) == meth]
        if not len(d):
            continue
        dec = np.log10(fl(d.nmse_raw) / fl(d.nmse_sh))
        share = (d.efficiency_gap ** 2 / d.n) / d.sq_err
        rows.append(dict(method=meth, rows_outside=len(d), median_decades=float(dec.median()),
                         max_decades=float(dec.max()), median_share_sq_err_removed=float(share.median())))
    rowgain = pd.DataFrame(rows)
    sh = rowgain.set_index("method").median_share_sq_err_removed
    q.append(("per row outside, median share of the squared error removed: hybrid | Simpson | Alg. 1",
              f"{sh['hybrid']:.1%} | {sh['simpson_oa']:.1%} | {sh['ffd_rd']:.1%}"))
    # Algorithm 2's own efficiency gap, by branch
    br = []
    for meth in (alg2.SHRINK, alg2.MAIN):
        d = new[(new.method == meth) & np.isfinite(new.nmse_raw)].merge(
            details[details.method == meth][A.KEYS + ["instance", "seed", "branch"]],
            on=A.KEYS + ["instance", "seed"], how="left")
        for b, g in d.groupby("branch"):
            rg = g.efficiency_gap.abs() / np.sqrt(g.exact_norm_sq)
            br.append(dict(method=meth, branch=b, rows=len(g), max_rel_gap=float(rg.max()),
                           median_rel_gap=float(rg.median()),
                           rows_nmse_moves=int((g.nmse_raw - g.nmse_sh > 1e-12 * g.nmse_raw).sum()),
                           max_log10_lowering=float(np.log10(fl(g.nmse_raw) / fl(g.nmse_sh)).max())))
    brg = pd.DataFrame(br)
    sp = brg[(brg.method == alg2.MAIN) & (brg.branch == "spline")]
    if len(sp):
        s = sp.iloc[0]
        q.append(("Alg. 2 spline branch: rows, max |gap|/|phi|, rows whose nmse the shift lowers, max lowering",
                  f"{int(s.rows)} rows; {s.max_rel_gap:.1%}; {int(s.rows_nmse_moves)}; {s.max_log10_lowering:.3g} decades"))
    return pd.DataFrame(q, columns=["quantity", "value"]), gains, rowgain, brg


def md_table(d: pd.DataFrame, fmt=None) -> str:
    if d.empty:
        return "(none)\n"
    cols = list(d.columns)
    L = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in d.itertuples(index=False):
        cells = []
        for v in r:
            if isinstance(v, (float, np.floating)):
                cells.append("-" if not np.isfinite(v) else (f"{v:.3g}" if abs(v) >= 1e-3 or v == 0 else f"{v:.2e}"))
            else:
                cells.append(str(v))
        L.append("| " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"


def vshort(v: str) -> str:
    return {"better": "b", "worse": "w"}.get(str(v), "n")


# =========================================================================== main
def main() -> int:
    units = collect.load_units()
    new, details, _ = collect.tables(units)
    settings = set(zip(new.bench, new.dataset, new.model))
    stored = load_stored_full(settings)
    ref = A.load_stored(settings)
    same = ref.reset_index(drop=True).equals(stored[ref.columns].reset_index(drop=True))
    new, stored = add_shifted(new), add_shifted(stored)

    res = {k: run_convention(k, new, stored, details) for k in ("raw", "P", "S")}

    # ---- gate R
    R0 = res["raw"]
    gate = [dict(file="stored-row loader vs analyze.load_stored", same_shape=bool(same), max_rel_dev=0.0 if same else np.nan,
                 text_mismatches=0 if same else np.nan)]
    for mine, f in ((R0["comparisons"], "comparisons.csv"), (R0["table"], "table_alg2_all.csv"),
                    (R0["branches"], "branches.csv"), (R0["exactness"], "exactness.csv"),
                    (R0["simpson"], "exploratory_simpson.csv"), (R0["branch_summary"], "exploratory_branch_runs.csv")):
        if f.startswith("exploratory_") and not os.path.exists(os.path.join(RU.RESULTS, f)):
            continue                     # written by explore.py; compared when present
        gate.append(frame_dev(mine, os.path.join(RU.RESULTS, f)))
    gate = pd.DataFrame(gate)
    gate.to_csv(os.path.join(OUT, "gate.csv"), index=False)
    gate_ok = bool(gate.same_shape.all() and (gate.max_rel_dev.fillna(1) <= 1e-12).all()
                   and (gate.text_mismatches.fillna(1) == 0).all())

    # ---- per-convention outputs
    for k, r in res.items():
        r["comparisons"].to_csv(os.path.join(OUT, f"comparisons_{k}.csv"), index=False)
        r["table"].to_csv(os.path.join(OUT, f"table_all_{k}.csv"), index=False)
        r["simpson"].to_csv(os.path.join(OUT, f"simpson_{k}.csv"), index=False)
        r["branch_summary"].to_csv(os.path.join(OUT, f"branch_runs_{k}.csv"), index=False)
        r["exactness"].to_csv(os.path.join(OUT, f"exactness_{k}.csv"), index=False)

    # ---- identity check against directly shifted estimates (item R)
    idc = identity_check(new, stored)
    idc.to_csv(os.path.join(OUT, "identity_check.csv"), index=False)

    # ---- multiplicative (Alg. 2's shrink) vs additive shift on Algorithm 1's values
    games, mva = mult_vs_add(new, details)
    games.to_csv(os.path.join(OUT, "mult_vs_add_games.csv"), index=False)
    mva.to_csv(os.path.join(OUT, "mult_vs_add_settings.csv"), index=False)

    # ---- baseline gaps (which estimators the shift moves)
    allr = pd.concat([new[new.status.astype(str).str.startswith("ok")].assign(src="item E"),
                      stored[stored.status.astype(str).str.startswith("ok")].assign(src="stored E2/E3")])
    allr = allr[np.isfinite(allr.nmse_raw)]
    allr = allr.assign(rel_gap=allr.efficiency_gap.abs() / np.sqrt(allr.exact_norm_sq),
                       lowered=np.log10(np.maximum(allr.nmse_raw, A.FLOOR) / np.maximum(allr.nmse_sh, A.FLOOR)))
    bg = allr.groupby(["src", "method"]).agg(rows=("rel_gap", "size"), median_rel_gap=("rel_gap", "median"),
                                              max_rel_gap=("rel_gap", "max"),
                                              median_log10_lowering=("lowered", "median"),
                                              max_log10_lowering=("lowered", "max")).reset_index()
    bg.to_csv(os.path.join(OUT, "baseline_gaps.csv"), index=False)

    # ---- headline and tables
    hl = headline_rows(res)
    hdf = pd.DataFrame([dict(quantity=q, raw=v["raw"], P=v["P"], S=v["S"]) for q, v in hl])
    hdf.to_csv(os.path.join(OUT, "headline_shift.csv"), index=False)
    ot = outside_table(res)
    ot.to_csv(os.path.join(OUT, "table_outside.csv"), index=False)
    vc = verdict_changes(res)
    vc.to_csv(os.path.join(OUT, "verdict_changes.csv"), index=False)
    adv, gains, rowgain, brg = adverse(new, stored, details, res, ot)
    adv.to_csv(os.path.join(OUT, "adverse.csv"), index=False)
    gains.to_csv(os.path.join(OUT, "gains_per_setting.csv"), index=False)
    rowgain.to_csv(os.path.join(OUT, "gains_per_row.csv"), index=False)
    brg.to_csv(os.path.join(OUT, "alg2_gap_by_branch.csv"), index=False)
    idmax = idc.loc[idc.max_rel_dev_nmse_sh_above_floor.idxmax()]

    # ---- summary_shift.md (generated)
    o = games[~games.in_class]
    i = games[games.in_class]
    L = ["# Item E re-scored with the shift (generated by analyze_shift.py; do not edit)", "",
         "Shift: phi_sh = phi_raw - gap/n, gap = sum(phi_raw) - (v(N) - v(empty)); shifted nmse from the stored "
         "rows through the projection identity (sq_err - gap^2/n)/|phi|^2, clipped at 0. No model call. "
         "Ratios log10(nmse comparator / nmse rule under test), positive = rule under test more accurate; factor = "
         "10^median; verdict from the item's bootstrap (analyze.analyze_frames / explore.simpson, same seeds and "
         "resamples). Conventions: " + "; ".join(f"{k}: {v}" for k, v in CONV.items()) + ". "
         "In S only the end-layer rules (hybrid, Simpson) are shifted, so every comparison between two other methods "
         "(C1a, C2, C3a, C3b, C6_vs_corr, per-run branches) is identical to R under S.", "",
         f"## Gate (R reproduces the item's stored results): {'PASSED' if gate_ok else 'FAILED'}", "",
         md_table(gate), "",
         "## Identity check against directly shifted estimates (item R, results/games.csv)", "",
         md_table(idc), "",
         f"Largest absolute deviation {idc.max_abs_dev_nmse_sh.max():.2g}; largest relative deviation above the floor "
         f"{idmax.max_rel_dev_nmse_sh_above_floor:.2g} ({idmax.method}); floor-category flips "
         f"{int(idc.floor_category_flips.sum())}. The raw nmse of games.csv differs from the stored rows by up to "
         f"{idc.max_abs_dev_raw_nmse.max():.2g} (its rounding).", "",
         "## Every number of item E's report that the shift can move: R | P | S", "",
         md_table(hdf), "",
         "## The hybrid (shifted) against FFD-RD at each rule's own cost", "",
         "(a) Alg. 1 raw = S hyb_vs_ffd; (b) Alg. 1 + additive shift = P hyb_vs_ffd; (c) Alg. 2 as published = "
         "S C1b; (d) Alg. 2 + additive shift = P C1b (Alg. 2's shrink branch already adds up; only spline-branch "
         "runs move). Raw against raw = R.", ""]
    a_b = []
    for r in ot.itertuples(index=False):
        d = r._asdict()
        a_b.append({"setting": f"{d['bench']} {d['dataset']} {d['model']} n={d['n']}",
                    "R vs Alg1": f"{f10(d['hyb_vs_ffd_raw'])} {vshort(d['hyb_vs_ffd_raw_verdict'])}",
                    "(a) vs Alg1 raw": f"{f10(d['hyb_vs_ffd_S'])} {vshort(d['hyb_vs_ffd_S_verdict'])}",
                    "(b) vs Alg1+shift": f"{f10(d['hyb_vs_ffd_P'])} {vshort(d['hyb_vs_ffd_P_verdict'])}",
                    "R vs Alg2": f"{f10(d['C1b_raw'])} {vshort(d['C1b_raw_verdict'])}",
                    "(c) vs Alg2 raw": f"{f10(d['C1b_S'])} {vshort(d['C1b_S_verdict'])}",
                    "(d) vs Alg2+shift": f"{f10(d['C1b_P'])} {vshort(d['C1b_P_verdict'])}",
                    "relerr % hyb R/sh": f"{100 * d['relerr_hybrid_raw']:.2g} / {100 * d['relerr_hybrid_P']:.2g}",
                    "relerr % Alg1 R/sh": f"{100 * d['relerr_ffd_rd_raw']:.2g} / {100 * d['relerr_ffd_rd_P']:.2g}",
                    "relerr % Alg2 R/sh": f"{100 * d['relerr_corr_raw']:.2g} / {100 * d['relerr_corr_P']:.2g}"})
    L += [md_table(pd.DataFrame(a_b)), ""]
    L += ["## Algorithm 2 against Algorithm 1 (C1a), Simpson against Algorithm 2, C3b; per setting R | P | S", ""]
    rows = []
    for r in ot.itertuples(index=False):
        d = r._asdict()
        rows.append({"setting": f"{d['bench']} {d['dataset']} {d['model']} n={d['n']}",
                     "C1a R": f"{f10(d['C1a_raw'])} {vshort(d['C1a_raw_verdict'])}",
                     "C1a P": f"{f10(d['C1a_P'])} {vshort(d['C1a_P_verdict'])}",
                     "Simpson R": f"{f10(d['sim_vs_corr_raw'])} {vshort(d['sim_vs_corr_raw_verdict'])}",
                     "Simpson P": f"{f10(d['sim_vs_corr_P'])} {vshort(d['sim_vs_corr_P_verdict'])}",
                     "Simpson S": f"{f10(d['sim_vs_corr_S'])} {vshort(d['sim_vs_corr_S_verdict'])}",
                     "C3b R": f"{f10(d['C3b_raw'])} {vshort(d['C3b_raw_verdict'])} ({d['C3b_raw_best']})",
                     "C3b P": f"{f10(d['C3b_P'])} {vshort(d['C3b_P_verdict'])} ({d['C3b_P_best']})"})
    L += [md_table(pd.DataFrame(rows)), ""]
    L += ["## Multiplicative normalisation (Alg. 2's shrink) against the additive shift, on Algorithm 1's values", "",
          "Same Algorithm-1 run (seed = instance), same coalitions. l = log10(nmse additive / nmse multiplicative), "
          "floor 1e-16 (positive: multiplicative lower).", "",
          f"- Outside the class ({len(o)} games): additive lower in {int((o.winner == 'additive').sum())}, "
          f"multiplicative lower in {int((o.winner == 'multiplicative').sum())}, tie in {int((o.winner == 'tie').sum())}.",
          f"- Inside the class ({len(i)} games): additive lower in {int((i.winner == 'additive').sum())}, "
          f"multiplicative lower in {int((i.winner == 'multiplicative').sum())}, tie in {int((i.winner == 'tie').sum())}.",
          f"- Multiplicative raises the error over Algorithm 1 in {int((o.l_mult_vs_alg1 < 0).sum())} of {len(o)} "
          f"games outside; the additive shift raises it in {int((games.l_add_vs_alg1 < -1e-9).sum())} of {len(games)} "
          "(projection).",
          f"- Median l outside: {o.l_mult_vs_add.median():.3g}; per-game l from {o.l_mult_vs_add.min():.3g} "
          f"to {o.l_mult_vs_add.max():.3g}.",
          f"- Multiplicative undefined (|sum| <= 1e-12 scale): {int((games.shrink_defined == 0).sum())} of {len(games)} games. "
          f"Negative factor (sum of Alg-1 values of opposite sign to v(N)-v(empty), every value flips sign): "
          f"{int(games.sign_flip.sum())} games; |factor - 1| > 0.5: {int((games.abs_f_minus_1 > 0.5).sum())} games.", ""]
    unstable = games[(games.abs_f_minus_1 > 0.5)].sort_values("abs_f_minus_1", ascending=False)
    L += ["Games with |factor - 1| > 0.5:", "",
          md_table(unstable[A.KEYS + ["n", "instance", "in_class", "shrink_factor", "nmse_alg1", "nmse_add", "nmse_mult"]]), "",
          "Per setting:", "", md_table(mva), "",
          "## Verdict changes against R (every comparison and convention; C3a/C3b also list best-baseline "
          "re-selections and ratio moves with the same verdict)", "", md_table(vc), "",
          "## Weaker for us: where the shift helps a competitor more than the hybrid", "", md_table(adv), "",
          "Per outside setting, decades by which the median nmse falls from R to P:", "", md_table(gains), "",
          "Per row outside the class (squared-error share removed = gap^2 / (n sq_err)):", "", md_table(rowgain), "",
          "Algorithm 2's own efficiency gap by branch (the shrink branch adds up to round-off; the spline branch "
          "does not, so (c) and (d) differ only there):", "", md_table(brg), "",
          "## Shift by estimator (relative gap |gap|/|phi|, log10 lowering of nmse per row)", "", md_table(bg), ""]
    for k in ("raw", "P", "S"):
        L += [f"## Exactness class C5, {CONV[k]}", "", md_table(res[k]["exactness"]), ""]
    with open(os.path.join(OUT, "summary_shift.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"gate {'PASSED' if gate_ok else 'FAILED'}; written {rel(os.path.join(OUT, 'summary_shift.md'))}")
    print(gate.to_string())
    print(idc.to_string())
    print(hdf.to_string())
    return 0 if gate_ok else 1


if __name__ == "__main__":
    sys.exit(main())
