"""Item R: analysis.  Reads results/units/ and stored results; writes results/.

    .venv/bin/python experiments/rev/R_shift/analyze.py

Everything here is additional.
"""
from __future__ import annotations

import glob
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r_lib as R  # noqa: E402
import e2_summarize as S  # noqa: E402  (on sys.path through r_lib -> s2_lib -> spectrum_lib)

warnings.filterwarnings("ignore", category=RuntimeWarning)
RES = R.RESULTS
EXP = R.EXP
F_DIR = os.path.join(R.REV, "F_media", "results")
J_DIR = os.path.join(R.REV, "J_controlled_games")
FLOOR = R.FLOOR
SEED = 12345                       # the benchmarks' bootstrap seed (e2_summarize.summarize)
OTHER_RULES = ["hermite(1,1)", "hermite(2,1)", "hermite(2,2)", "hermite(3,2)", "simpson_oa", "ffd_rd"]
SHORT = {"hermite(1,1)": "H(1,1)", "hermite(2,1)": "H(2,1)", "hermite(2,2)": "H(2,2)", "hermite(3,2)": "H(3,2)",
         "simpson_oa": "Simpson", "hybrid": "hybrid", "ffd_rd": "FFD-RD"}
LABEL = {"xgb2": "boosted d2", "xgb3": "boosted d3", "xgb4": "boosted d4", "xgb6": "boosted d6", "rf": "forest",
         "mlp": "network", "knn": "kNN", "svm": "SVM", "poly2": "poly2", "poly3": "poly3"}
OUT = []                           # lines of summary.md


def vc(series):
    return {str(k): int(v) for k, v in series.value_counts().items()}


def say(s=""):
    OUT.append(s)
    print(s)


def med(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else np.nan


def cl(x):
    return np.maximum(np.asarray(x, float), FLOOR)


# =========================================================================== loading
def load_units():
    r = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(R.UNITS, "*__rules.csv")))], ignore_index=True)
    bf = sorted(glob.glob(os.path.join(R.UNITS, "*__base.csv")))
    b = pd.concat([pd.read_csv(f) for f in bf], ignore_index=True)
    return r, b


def load_stored(src):
    df = pd.read_csv(os.path.join(EXP, "results", src, "all_rows.csv"), low_memory=False)
    return prep(df)


def prep(df):
    for c, v in S.NEW_COLUMNS.items():
        if c not in df.columns:
            df[c] = v
    df["status"] = df["status"].astype(str)
    df["warnings"] = df["warnings"].astype(object).where(df["warnings"].notna(), "").astype(str)
    df["valid"] = df.status.str.startswith("ok") & np.isfinite(df.nmse)
    df["nmse_raw"] = df.nmse
    df["nmse_sh"] = R.nmse_sh_from_stored(df.sq_err, df.efficiency_gap, df.n, df.exact_norm_sq)
    df.loc[~np.isfinite(df.nmse_raw), "nmse_sh"] = np.nan
    df["sh_source"] = "identity"
    return df


def inject_direct(df, ur, ub):
    """Replace the identity values by the directly computed shifted nmse where this item recomputed the
    estimate (rules on all games; baselines at the hybrid's budget on table games).  Returns the largest
    absolute difference (nmse units) between identity and direct values."""
    diffs = {}
    key_r = ["dataset", "model", "instance", "method"]
    rr = ur[ur.gate_ok == 1].set_index(key_r).nmse_sh
    m = (df.kind != "baseline") & (df.budget_tag == df.method)
    idx = pd.MultiIndex.from_frame(df.loc[m, key_r])
    v = rr.reindex(idx).values
    ok = np.isfinite(v)
    sel = df.index[m][ok]
    diffs["rules"] = float(np.nanmax(np.abs(df.loc[sel, "nmse_sh"].values - v[ok]))) if ok.any() else np.nan
    df.loc[sel, "nmse_sh"] = v[ok]
    df.loc[sel, "sh_source"] = "direct"
    if len(ub):
        key_b = ["dataset", "model", "instance", "method", "seed", "budget"]
        bb = ub[ub.gate_ok == 1].drop_duplicates(key_b).set_index(key_b).nmse_sh
        m = (df.kind == "baseline") & df.budget_tag.astype(str).str.split("|").apply(lambda l: "hybrid" in l)
        idx = pd.MultiIndex.from_frame(df.loc[m, key_b])
        v = bb.reindex(idx).values
        ok = np.isfinite(v)
        sel = df.index[m][ok]
        diffs["baselines"] = float(np.nanmax(np.abs(df.loc[sel, "nmse_sh"].values - v[ok]))) if ok.any() else np.nan
        df.loc[sel, "nmse_sh"] = v[ok]
        df.loc[sel, "sh_source"] = "direct"
    return diffs


def analyse_block(df):
    """(pi_raw, paired_raw, pi_sh, paired_sh) with the benchmarks' own procedure, same bootstrap seed."""
    out = []
    for col in ("nmse_raw", "nmse_sh"):
        d = df.copy()
        d["nmse"] = d[col]
        d["valid"] = d.status.str.startswith("ok") & np.isfinite(d.nmse)
        rng = np.random.default_rng(SEED)
        pi = S.per_instance(d)
        att = S.attempted(d)
        S.cell_table(pi, att, rng)          # consumed first, as in summarize(), so the draws match
        paired, _ = S.paired_table(pi, att, rng)
        out += [pi, paired]
    return out


# =========================================================================== outcomes per setting
def setting_rows(settings, pis, paireds, ur):
    rows = []
    rng = np.random.default_rng(20261114)
    for s in settings:
        src = s["src"]
        pi_r, pi_s = pis[src]
        p_r, p_s = paireds[src]
        ds, model = s["dataset"], s["model"]
        row = dict(key=s["key"], block=s["block"], dataset=ds, n=s["n"], model=model, in_class=int(s["in_class"]))
        g = ur[(ur.key == s["key"])]
        for rule in R.RULES:
            x = g[(g.method == rule) & (g.gate_ok == 1)]
            if x.empty:
                continue
            a, b = med(cl(x.nmse)), med(cl(x.nmse_sh))
            row[f"{rule}|med_raw"] = a
            row[f"{rule}|med_sh"] = b
            row[f"{rule}|factor"] = a / b
            row[f"{rule}|gap_share"] = med(x.gap_share)
            row[f"{rule}|gap_rel"] = med(x.gap_rel)
            row[f"{rule}|n_gate_fail"] = int((g.method == rule).sum() - len(x))
        for tag, P in (("raw", p_r), ("sh", p_s)):
            h = P[(P.dataset == ds) & (P.model == model) & (P.rule == "hybrid") & P.is_best]
            if h.empty:
                continue
            h = h.iloc[0]
            row[f"best_{tag}"] = h.baseline.replace("best: ", "")
            row[f"best_{tag}_med"] = h.base_median_nmse
            row[f"hyb_{tag}_med"] = h.rule_median_nmse
            row[f"lr_{tag}"] = h.median_log10_ratio
            row[f"lo_{tag}"] = h.ci_lo
            row[f"hi_{tag}"] = h.ci_hi
            row[f"verdict_{tag}"] = R.S2.verdict(h.ci_lo, h.ci_hi)
            row[f"won_{tag}"] = int(round(h.frac_won * h.n_pairs))
            row[f"lr1e12_{tag}"] = h.get("ratio_floor_1e-12", np.nan)
        row["changed"] = int(row.get("verdict_raw") != row.get("verdict_sh"))
        # secondary: shifted hybrid against the raw best baseline
        if "best_raw" in row:
            hs = pi_s[(pi_s.dataset == ds) & (pi_s.model == model) & (pi_s.method == "hybrid") &
                      (pi_s.budget_tag == "hybrid")].set_index("instance").nmse
            br = pi_r[(pi_r.dataset == ds) & (pi_r.model == model) & (pi_r.method == row["best_raw"]) &
                      (pi_r.budget_tag == "hybrid")].set_index("instance").nmse
            c = S.compare(hs, br, rng)
            row["lr_shhyb_vs_rawbest"] = c["median_log10_ratio"]
            row["verdict_shhyb_vs_rawbest"] = R.S2.verdict(c["ci_lo"], c["ci_hi"])
        # (d) the raw best baseline's own factor
        if "best_raw" in row:
            for tag, pi in (("raw", pi_r), ("sh", pi_s)):
                b = pi[(pi.dataset == ds) & (pi.model == model) & (pi.method == row["best_raw"]) &
                       (pi.budget_tag == "hybrid")]
                row[f"rawbest_med_{tag}"] = med(cl(b.nmse))
            row["rawbest_factor"] = row["rawbest_med_raw"] / row["rawbest_med_sh"]
            row["best_changed"] = int(row["best_raw"] != row.get("best_sh"))
        # (c) other rules against the hybrid (log10(other / hybrid); positive: hybrid more accurate)
        for rule in ("hermite(2,2)", "simpson_oa", "ffd_rd", "hermite(1,1)", "hermite(2,1)", "hermite(3,2)"):
            for tag, pi in (("raw", pi_r), ("sh", pi_s)):
                hy = pi[(pi.dataset == ds) & (pi.model == model) & (pi.method == "hybrid") &
                        (pi.budget_tag == "hybrid")].set_index("instance").nmse
                ot = pi[(pi.dataset == ds) & (pi.model == model) & (pi.method == rule) &
                        (pi.budget_tag == rule)].set_index("instance").nmse
                if hy.empty or ot.empty:
                    continue
                c = S.compare(hy, ot, rng)
                row[f"{rule}|vs_hyb_lr_{tag}"] = c["median_log10_ratio"]
                row[f"{rule}|vs_hyb_verdict_{tag}"] = R.S2.verdict(c["ci_lo"], c["ci_hi"])
        rows.append(row)
    return pd.DataFrame(rows)


def baselines_by_setting(settings, pis):
    rows = []
    for s in settings:
        pi_r, pi_s = pis[s["src"]]
        for tag, pi in (("raw", pi_r), ("sh", pi_s)):
            b = pi[(pi.dataset == s["dataset"]) & (pi.model == s["model"]) & (pi.kind == "baseline") &
                   (pi.budget_tag == "hybrid")]
            for m, g in b.groupby("method"):
                rows.append(dict(key=s["key"], n=s["n"], in_class=int(s["in_class"]), method=m, tag=tag,
                                 med=med(cl(g.nmse)), n_games=len(g)))
    d = pd.DataFrame(rows)
    w = d.pivot_table(index=["key", "n", "in_class", "method"], columns="tag", values="med").reset_index()
    w["factor"] = w.raw / w.sh
    return w


# =========================================================================== efficiency of baselines
def efficiency_table(ub, stored, ur):
    """Per baseline: relative gap on recomputed rows (table games) and on ALL stored rows (every budget,
    every setting with a recomputed v(N) - v(empty))."""
    rows = []
    dv = ur.drop_duplicates(["dataset", "model", "instance"]).set_index(["dataset", "model", "instance"])
    dv = (dv.v_grand - dv.v_empty).abs()
    st = pd.concat([stored["e2"], stored["e3"]], ignore_index=True)
    st = st[(st.kind == "baseline") & st.status.str.startswith("ok") & np.isfinite(st.efficiency_gap)]
    st = st.join(dv.rename("dv"), on=["dataset", "model", "instance"])
    st["gap_rel"] = st.efficiency_gap.abs() / st.dv
    st["factor"] = cl(st.nmse_raw) / cl(st.nmse_sh)
    for m in sorted(ub.method.unique()):
        x = ub[(ub.method == m) & (ub.status == "ok")]
        y = st[st.method == m]
        yl = y[y.n >= 30]
        fac = pd.Series(cl(x.nmse) / cl(x.nmse_sh))
        rows.append(dict(
            method=m, family=FAMILY.get(m, m), rows_recomputed=len(x), gate_pass=int(x.gate_ok.sum()),
            gap_rel_median=med(x.gap_rel), gap_rel_p90=float(np.nanpercentile(x.gap_rel, 90)),
            gap_rel_max=float(np.nanmax(x.gap_rel)), frac_rows_gap_rel_gt_tol=float((x.gap_rel > R.EFF_TOL).mean()),
            stored_vs_recomputed_gap_max=float(np.nanmax(np.abs(x.stored_gap - x.gap) /
                                                          (x.v_grand - x.v_empty).abs())),
            nmse_factor_median=med(fac), nmse_factor_max=float(np.nanmax(fac)),
            efficient_by_construction=bool(np.nanmax(x.gap_rel) <= R.EFF_TOL),
            stored_rows_all=len(y), stored_gap_rel_max_all=float(np.nanmax(y.gap_rel)) if len(y) else np.nan,
            stored_rows_n_ge_30=len(yl),
            stored_gap_rel_max_n_ge_30=float(np.nanmax(yl.gap_rel)) if len(yl) else np.nan,
            stored_factor_median_n_ge_30=med(yl.factor) if len(yl) else np.nan,
            stored_factor_max_n_ge_30=float(np.nanmax(yl.factor)) if len(yl) else np.nan))
    return pd.DataFrame(rows)


FAMILY = {"OddSHAP": "regression (sparse odd)", "OddSHAP-eta": "regression (sparse odd)",
          "OddSHAP-eta5": "regression (sparse odd)", "kADDSHAP-2": "regression", "kADDSHAP-2-unpaired": "regression",
          "kADDSHAP-3": "regression", "PolySHAP-3": "regression", "RegressionMSR": "regression adjustment",
          "LeverageSHAP": "regression", "KernelSHAP": "regression", "Permutation": "sampling",
          "PermutationAntithetic": "sampling", "SVARM": "stratified sampling"}


# =========================================================================== calls to target
def curves(pi, study):
    d = pi[(pi.kind == "baseline") | (pi.budget_tag == pi.method)]
    g = d.groupby(["dataset", "n", "model", "method", "kind", "budget_tag"])
    c = g.agg(budget=("n_distinct", "median"), median_nmse=("nmse", "median"),
              realised_order=("realised_order", "max")).reset_index()
    c = c[np.isfinite(c.median_nmse) & np.isfinite(c.budget)]
    c["median_nmse"] = c.median_nmse.clip(lower=FLOOR)
    c["study"] = study
    return c.rename(columns={"realised_order": "order_bound"})


def calls_counts(w, tag):
    out = []
    for t in R.TARGETS:
        x = w[(w.study == "e2") & np.isclose(w.target, t)]
        y = w[(w.study == "e3") & np.isclose(w.target, t) & ~w.model.str.startswith("poly")]
        out.append(dict(variant=tag, target=t,
                        e2_base_le_rules=int(x.base_le_rules.sum()), e2_base_lt_rules=int(x.base_lt_rules.sum()),
                        e2_settings=len(x), e2_cls=json.dumps(vc(x.cls)),
                        e2_hybrid_sole_or_tied=int(x.label.astype(str).str.contains("hybrid").sum()),
                        e2_hybrid_reached=int(np.isfinite(x.hybrid_calls).sum()),
                        e3_cls=json.dumps(vc(y.cls)), e3_base_lt_rules=int(y.base_lt_rules.sum()),
                        e3_rule_sole=int((y.cls == "rule").sum()),
                        e3_hybrid_sole_or_tied=int(y.label.astype(str).str.contains("hybrid").sum()),
                        e3_hybrid_reached=int(np.isfinite(y.hybrid_calls).sum()),
                        e3_censored=int(y.censored.sum()), e3_reached=int((y.cls != "none").sum())))
    return pd.DataFrame(out)


# =========================================================================== item F
def item_f():
    df = prep(pd.read_csv(os.path.join(F_DIR, "all_rows.csv"), low_memory=False))
    games = pd.read_csv(os.path.join(F_DIR, "games.csv"))
    # direct values from the stored per-feature estimates at the hybrid's budget
    direct, chk = {}, []
    for f in sorted(glob.glob(os.path.join(F_DIR, "units", "methods", "*.json"))):
        d = json.load(open(f))
        gi = d["ginfo"]
        n = int(gi["n"])
        fam, inst = gi["family"], int(gi["instance"])
        phi = np.array([gi[f"phi_{i}"] for i in range(n)], dtype=float)
        v0, vN = float(gi["v_empty"]), float(gi["v_grand"])
        rec = R.error_record(np.array(d["hybrid_raw"], float), phi, v0, vN)
        direct[(fam, inst, "hybrid", None)] = rec
        for k, est in d["baseline_estimates_at_hybrid_budget"].items():
            m, seed = k.split("|")
            est = np.asarray(est, float)
            if est.shape == (n,) and np.isfinite(est).all():
                direct[(fam, inst, m, int(seed))] = R.error_record(est, phi, v0, vN)
    hb = df.budget_tag.astype(str).str.split("|").apply(lambda l: "hybrid" in l)
    for i in df.index[(hb & (df.kind == "baseline")) | ((df.method == "hybrid") & (df.budget_tag == "hybrid"))]:
        r = df.loc[i]
        k = (r.family, int(r.instance), r.method, None if r.method == "hybrid" else int(r.seed))
        if k in direct and df.loc[i, "valid"]:
            rec = direct[k]
            chk.append(dict(raw_diff=abs(rec["nmse"] - r.nmse) / max(r.nmse, 1e-300),
                            sh_diff=abs(rec["nmse_sh"] - r.nmse_sh)))
            df.loc[i, "nmse_sh"] = rec["nmse_sh"]
            df.loc[i, "sh_source"] = "direct"
    chk = pd.DataFrame(chk)
    adj = pd.read_csv(os.path.join(F_DIR, "adjusted_vs_raw.csv"))
    h = df[(df.method == "hybrid") & (df.budget_tag == "hybrid")].set_index(["family", "instance"])
    a = adj.set_index(["family", "instance"])
    adj_diff = float(np.nanmax(np.abs(h.loc[a.index, "nmse_sh"].values - a.nmse_adjusted.values) /
                               a.nmse_adjusted.values))
    df["dataset"] = df["family"]            # one setting per family
    return df, chk, adj_diff, games


# =========================================================================== item J
def item_j():
    jr = pd.read_csv(os.path.join(J_DIR, "results", "all_rows.csv"), low_memory=False)
    jr = jr[jr.status.astype(str).str.startswith("ok") & np.isfinite(jr.nmse)].copy()
    jr["nmse_sh_id"] = R.nmse_sh_from_stored(jr.sq_err, jr.efficiency_gap, jr.n, jr.exact_norm_sq)
    rng = np.random.default_rng(20261114)
    # identity check on the stored shifted rules: nmse(m+eff) == identity(m)
    rule = jr[jr.method.isin(["hybrid", "simpson_oa", "hermite(2,2)"])].set_index(["game_id", "method"])
    eff = jr[jr.method.isin(["hybrid+eff", "simpson_oa+eff", "hermite(2,2)+eff"])].copy()
    eff["base"] = eff.method.str.replace("+eff", "", regex=False)
    eff = eff.set_index(["game_id", "base"])
    common_idx = rule.index.intersection(eff.index)
    id_diff = float(np.nanmax(np.abs(rule.loc[common_idx, "nmse_sh_id"].values - eff.loc[common_idx, "nmse"].values)))
    rows = []
    for (sw, n, cell), g in jr.groupby(["dataset", "n", "model"]):
        hyb = g[g.method == "hybrid"].set_index("instance").nmse
        hyb_sh = g[g.method == "hybrid+eff"].set_index("instance").nmse
        b = g[g.kind == "baseline"]
        if b.empty or hyb.empty:
            continue
        per_r = b.groupby(["method", "instance"]).nmse.mean()
        per_s = b.groupby(["method", "instance"]).nmse_sh_id.mean()
        row = dict(sweep=sw, n=n, cell=cell, games=len(hyb))
        for tag, per, h in (("raw", per_r, hyb), ("sh", per_s, hyb_sh)):
            meds = {}
            for m in per.index.get_level_values(0).unique():
                x = per.loc[m]
                if 2 * len(x.index.intersection(h.index)) >= len(h):
                    meds[m] = float(x.median())
            best = min(meds, key=meds.get)
            c = S.compare(h, per.loc[best], rng)
            row.update({f"best_{tag}": best, f"lr_{tag}": c["median_log10_ratio"],
                        f"verdict_{tag}": R.S2.verdict(c["ci_lo"], c["ci_hi"]),
                        f"hyb_med_{tag}": float(h.median()), f"best_med_{tag}": meds[best]})
        row["changed"] = int(row["verdict_raw"] != row["verdict_sh"])
        rows.append(row)
    cells = pd.DataFrame(rows)
    prim = pd.read_csv(os.path.join(J_DIR, "results", "primary.csv"))
    prim = prim[prim.rule == "hybrid"].set_index(["dataset", "n", "model"])
    cells["j_primary_verdict"] = [prim.verdict.get((r.sweep, r.n, r.cell), np.nan) for r in cells.itertuples()]
    # null features: |value| / max |phi| from the regenerated closed-form Shapley values
    sys.path.insert(0, J_DIR)
    import games as JG  # noqa: E402

    nl = jr[jr.method.isin(["hybrid", "hybrid+eff", "simpson_oa", "simpson_oa+eff", "hermite(2,2)",
                            "hermite(2,2)+eff"]) & np.isfinite(jr.null_max_abs)]
    phimax = {}
    for gid in nl.game_id.unique():
        sw, ns, lab, rep = gid.split("|")
        gm = JG.make_game(sw, int(ns[1:]), lab, int(rep[1:]))
        phimax[gid] = float(np.abs(gm.shapley()).max())
    nl = nl.assign(null_rel_max=nl.null_max_abs / nl.game_id.map(phimax))
    return cells, id_diff, nl



# =========================================================================== printed numbers
def printed_numbers(st, pis, paireds):
    """Raw and shifted versions of numbers printed in Section 6, same definitions as far as
    they can be read from the text; the raw column must reproduce the printed value."""
    rng = np.random.default_rng(20261115)
    out = []
    off = st[(st.block != "F") & (st.in_class == 0)]
    deep = off[off.block.str.startswith("e2")]
    bb = off[off.block == "e3"]

    def rng_txt(v, f="{:.3g}"):
        v = np.asarray(v, float)
        return f"{f.format(np.nanmin(v))}-{f.format(np.nanmax(v))}"

    def add(claim, what, raw, sh):
        out.append(dict(claim=claim, quantity=what, raw=raw, shifted=sh))

    add("6.31", "share of explanations won, deep trees (14)", rng_txt(deep.won_raw / 30, "{:.2f}"),
        rng_txt(deep.won_sh / 30, "{:.2f}"))
    add("6.31", "share won, black boxes non-poly (12)", rng_txt(bb.won_raw / 30, "{:.2f}"), rng_txt(bb.won_sh / 30, "{:.2f}"))
    nb = deep[~((deep.dataset == "nhanesi") & (deep.model == "xgb6"))]
    add("6.32", "median error ratio best/hybrid, deep trees without the bound setting (13)",
        rng_txt(10 ** nb.lr_raw), rng_txt(10 ** nb.lr_sh))
    add("6.33", "NHANES I depth 6: median log10 ratio", f"{deep[(deep.dataset == 'nhanesi') & (deep.model == 'xgb6')].lr_raw.iloc[0]:.2f}",
        f"{deep[(deep.dataset == 'nhanesi') & (deep.model == 'xgb6')].lr_sh.iloc[0]:.2f}")
    for m in ("mlp", "knn", "svm"):
        x = bb[bb.model == m]
        add("6.34", f"median error ratio best/hybrid, {m}", rng_txt(10 ** x.lr_raw), rng_txt(10 ** x.lr_sh))
    for m in ("mlp", "knn", "svm"):
        x = bb[bb.model == m]
        add("6.35", f"hybrid median nmse, median over {m} settings (rel. error)",
            f"{np.median(x.hyb_raw_med):.3g} ({100 * np.sqrt(np.median(x.hyb_raw_med)):.2g} %)",
            f"{np.median(x.hyb_sh_med):.3g} ({100 * np.sqrt(np.median(x.hyb_sh_med)):.2g} %)")
    for m in ("xgb6", "rf"):
        x = deep[deep.model == m]
        add("6.35", f"hybrid median nmse, median over {m} settings", f"{np.median(x.hyb_raw_med):.3g}",
            f"{np.median(x.hyb_sh_med):.3g}")
    small = deep[deep.n <= 15]
    h32 = [(r["hermite(3,2)|med_raw"] < r["hybrid|med_raw"], r["hermite(3,2)|med_sh"] < r["hybrid|med_sh"])
           for _, r in small.iterrows()]
    add("6.37", "H(3,2) lower median error than the hybrid, deep trees n 12-15 (of 8)", str(sum(a for a, _ in h32)),
        str(sum(b for _, b in h32)))
    # rules against the best baseline at their own budgets (paired tables)
    for rule, sel, lab in (("hermite(3,2)", bb[bb.model.isin(["mlp", "knn"])], "network and kNN (8): H(3,2) median above the best baseline's"),):
        cnt = []
        for tag, k in (("raw", 0), ("sh", 1)):
            P = paireds["e3"][k]
            c = 0
            for r in sel.itertuples():
                h = P[(P.dataset == r.dataset) & (P.model == r.model) & (P.rule == rule) & P.is_best]
                c += int(h.rule_median_nmse.iloc[0] > h.base_median_nmse.iloc[0])
            cnt.append(str(c))
        add("6.38", lab, *cnt)
    for rule, groups in (("hermite(2,1)", [("e2", small, "deep trees n<=15"), ("e3", bb[bb.model == "svm"], "SVM")]),
                         ("hermite(2,2)", [("e2", small, "deep trees n<=15"), ("e3", bb, "black boxes")]),
                         ("simpson_oa", [("e2", deep[deep.n <= 30], "deep trees n<=30"), ("e3", bb, "black boxes")])):
        for src, sel, lab in groups:
            vals = {}
            for tag, k in (("raw", 0), ("sh", 1)):
                P = paireds[src][k]
                v = []
                for r in sel.itertuples():
                    h = P[(P.dataset == r.dataset) & (P.model == r.model) & (P.rule == rule) & P.is_best]
                    v.append(10 ** h.median_log10_ratio.iloc[0])
                vals[tag] = v
            add("6.39", f"{SHORT[rule]} against the best baseline at its budget, {lab}: error ratio best/rule",
                rng_txt(vals["raw"]), rng_txt(vals["sh"]))
    for lab, sel in (("e2 off-class n<=16", deep[deep.n <= 16]), ("e3 off-class", bb)):
        add("6.57", f"hybrid against FFD-RD, {lab}: error ratio FFD-RD/hybrid",
            rng_txt(10 ** sel["ffd_rd|vs_hyb_lr_raw"]), rng_txt(10 ** sel["ffd_rd|vs_hyb_lr_sh"]))
    for lab, sel, src in (("e2 off-class n<=16", deep[deep.n <= 16], "e2"), ("e3 off-class", bb, "e3")):
        vals = {}
        for tag, k in (("raw", 0), ("sh", 1)):
            pi = pis[src][k]
            v = []
            for r in sel.itertuples():
                g = pi[(pi.dataset == r.dataset) & (pi.model == r.model)]
                a = g[(g.method == "simpson_oa") & (g.budget_tag == "simpson_oa")].set_index("instance").nmse
                b = g[(g.method == "ffd_rd") & (g.budget_tag == "ffd_rd")].set_index("instance").nmse
                v.append(10 ** S.compare(a, b, rng)["median_log10_ratio"])
            vals[tag] = v
        add("6.58", f"Simpson against FFD-RD, {lab}: error ratio FFD-RD/Simpson", rng_txt(vals["raw"]), rng_txt(vals["sh"]))
    for lab, sel in (("e2 n<=16", deep[deep.n <= 16]), ("e3", bb), ("e2 n=30", deep[deep.n == 30]), ("e2 n>=79", deep[deep.n >= 79])):
        add("6.59", f"hybrid against Simpson, {lab}: error ratio Simpson/hybrid",
            rng_txt(10 ** sel["simpson_oa|vs_hyb_lr_raw"]), rng_txt(10 ** sel["simpson_oa|vs_hyb_lr_sh"]))
    for fam in ("f1_image", "f1_text"):
        x = st[st.key == f"F__{fam}"].iloc[0]
        add("F/8", f"{fam}: hybrid against best baseline, median log10 ratio [CI], won",
            f"{x.lr_raw:+.3f} [{x.lo_raw:+.3f}, {x.hi_raw:+.3f}], {x.won_raw}/30",
            f"{x.lr_sh:+.3f} [{x.lo_sh:+.3f}, {x.hi_sh:+.3f}], {x.won_sh}/30")
    return pd.DataFrame(out)

# =========================================================================== main
def main():
    settings = R.S2.settings()
    ur, ub = load_units()
    os.makedirs(RES, exist_ok=True)
    say("# Item R: the efficiency shift on every benchmark — summary")
    say("")
    say("Generated by `analyze.py`. "
        "Ratios log10(nmse comparator / nmse rule under test), positive = rule more accurate, floor 1e-16; "
        "verdict by the bootstrap 95 % interval of the median.")
    say("")
    # ---------------------------------------------------------------- gates
    say("## Gates")
    g_r = ur.groupby("method").gate_ok.agg(["sum", "size"])
    say(f"- Rules recomputed: {len(ur)} rows on {ur.groupby(['key', 'instance']).ngroups} games; gate passed "
        f"{int(ur.gate_ok.sum())} of {len(ur)} (largest relative difference of nmse {np.nanmax(ur.gate_rel_diff):.1e}). "
        + "; ".join(f"{SHORT[m]} {int(a)}/{int(b)}" for m, (a, b) in g_r.iterrows()))
    say(f"- Projection identity on the recomputed rules: largest |nmse_sh(direct) - (nmse_raw - gap^2/(n|phi|^2))| "
        f"= {ur.identity_abs.max():.1e}; identity from the STORED sq_err and gap against direct: largest abs. "
        f"difference {np.nanmax(np.abs(ur.nmse_sh_identity_stored - ur.nmse_sh)):.1e}.")
    say(f"- Exact values on the hyperplane: largest |sum phi - (v(N) - v(empty))| / max|phi_j| = "
        f"{np.nanmax(np.abs(ur.phi_sum_minus_dv)):.1e}.")
    okb = ub[ub.status == "ok"]
    say(f"- Baselines recomputed from tables at the hybrid's budget: {len(ub)} rows ({ub.groupby(['key', 'instance']).ngroups} "
        f"games, 40 settings); {int((ub.status != 'ok').sum())} failed; gate passed {int(okb.gate_ok.sum())} of {len(okb)}; "
        f"identity on them: largest {okb.identity_abs.max():.1e}.")
    bad = okb[okb.gate_ok == 0]
    if len(bad):
        say(f"  Gate failures by baseline: {dict(bad.method.value_counts())} (their stored rows are used through the "
            f"identity; largest relative nmse difference {np.nanmax(bad.gate_rel_diff):.1e}).")
    pd.concat([ur.assign(table="rules"), ub.assign(table="baselines")])[
        ["table", "key", "instance", "method", "seed", "gate_ok", "gate_rel_diff"]].query("gate_ok == 0").to_csv(
        os.path.join(RES, "gate_failures.csv"), index=False)
    # ---------------------------------------------------------------- stored rows, shifted
    stored = {src: load_stored(src) for src in ("e2", "e3")}
    for src in ("e2", "e3"):
        dd = inject_direct(stored[src], ur, ub)
        say(f"- {src}: identity (stored columns) against direct shifted nmse, largest abs. difference: "
            + ", ".join(f"{k} {v:.1e}" for k, v in dd.items()))
    pis, paireds = {}, {}
    for src in ("e2", "e3"):
        pi_r, p_r, pi_s, p_s = analyse_block(stored[src])
        pis[src], paireds[src] = (pi_r, pi_s), (p_r, p_s)
        sp = pd.read_csv(os.path.join(EXP, "results", src, "paired.csv"))
        a = sp[(sp.rule == "hybrid") & sp.is_best].set_index(["dataset", "model"])
        b = p_r[(p_r.rule == "hybrid") & p_r.is_best].set_index(["dataset", "model"])
        j = a.join(b, rsuffix="_me", how="inner")
        say(f"- {src}: raw verdicts reproduced from the stored rows: {len(j)} settings, best baseline equal in "
            f"{int((j.baseline == j.baseline_me).sum())}, largest |median difference| "
            f"{np.nanmax(np.abs(j.median_log10_ratio - j.median_log10_ratio_me)):.1e}, largest |CI end difference| "
            f"{np.nanmax(np.abs(np.r_[j.ci_lo - j.ci_lo_me, j.ci_hi - j.ci_hi_me])):.1e}.")
    # ---------------------------------------------------------------- per setting
    st = setting_rows(settings, pis, paireds, ur)
    # F as two more settings
    fdf, fchk, fadj, fgames = item_f()
    pi_fr, p_fr, pi_fs, p_fs = analyse_block(fdf)
    frows = []
    for fam in ("f1_image", "f1_text"):
        fs = dict(key=f"F__{fam}", block="F", dataset=fam, n=int(fdf[fdf.family == fam].n.iloc[0]),
                  model=fdf[fdf.family == fam].model.iloc[0], in_class=False, src="F")
        pis["F"], paireds["F"] = (pi_fr, pi_fs), (p_fr, p_fs)
        frows.append(fs)
    fr = fdf[(fdf.kind != "baseline") & (fdf.budget_tag == fdf.method) & fdf.valid].copy()
    fr["gap_share"] = (fr.efficiency_gap ** 2 / fr.n) / fr.sq_err
    fr = fr.assign(key="F__" + fr.family, gate_ok=1, nmse=fr.nmse_raw, gap=fr.efficiency_gap)
    fr = fr.join(fgames.set_index(["family", "instance"])[["v_empty", "v_grand"]], on=["family", "instance"])
    fr["gap_rel"] = fr.gap.abs() / (fr.v_grand - fr.v_empty).abs()
    st_f = setting_rows(frows, pis, paireds, fr)
    st = pd.concat([st, st_f], ignore_index=True)
    st.to_csv(os.path.join(RES, "settings.csv"), index=False)
    # games.csv: benchmark rules (recomputed) + F rules (stored, identity/direct)
    gcols = ["key", "block", "dataset", "n", "model", "in_class", "instance", "method", "budget", "n_distinct",
             "nmse", "nmse_sh", "sq_err", "gap", "gap_rel", "gap_share", "exact_norm_sq", "identity_abs", "gate_ok",
             "stored_nmse", "v_empty", "v_grand", "n_null", "null_raw_rel", "null_sh_rel"]
    fr2 = fr.assign(block="F", stored_nmse=fr.nmse_raw, identity_abs=np.nan, n_null=0, null_raw_rel=np.nan,
                    null_sh_rel=np.nan, in_class=0)
    pd.concat([ur.reindex(columns=gcols), fr2.reindex(columns=gcols)], ignore_index=True).to_csv(
        os.path.join(RES, "games.csv"), index=False, float_format="%.10g")
    say(f"- F: per-feature estimates (hybrid and baselines at the hybrid's budget) against all_rows: largest relative "
        f"nmse difference {fchk.raw_diff.max():.1e}; identity against direct shifted: {fchk.sh_diff.max():.1e}; "
        f"shifted hybrid against the F analyst's adjusted values: largest relative difference {fadj:.1e}.")
    say("")
    # ---------------------------------------------------------------- (a)
    say("## (a) How much the shift lowers each rule's median nmse")
    say("")
    say("Factor = median raw nmse / median shifted nmse over the 30 games (both clipped at 1e-16); gap share = median "
        "over games of gap^2/(n |phi_raw - phi|^2). Over settings: median [min, max] of the per-setting values.")
    say("")
    say("| rule | group | settings | factor median [min, max] | gap share median [min, max] |")
    say("|---|---|---|---|---|")
    grp = {"outside (26)": (st.block != "F") & (st.in_class == 0), "inside (29)": (st.block != "F") & (st.in_class == 1),
           "F image": st.key == "F__f1_image", "F text": st.key == "F__f1_text"}
    for rule in R.RULES:
        for gname, m in grp.items():
            f = st.loc[m, f"{rule}|factor"].dropna()
            gsh = st.loc[m, f"{rule}|gap_share"].dropna()
            if f.empty:
                continue
            say(f"| {SHORT[rule]} | {gname} | {len(f)} | {f.median():.3g} [{f.min():.3g}, {f.max():.3g}] | "
                f"{gsh.median():.3g} [{gsh.min():.3g}, {gsh.max():.3g}] |" if len(gsh) else
                f"| {SHORT[rule]} | {gname} | {len(f)} | {f.median():.3g} [{f.min():.3g}, {f.max():.3g}] | – |")
    say("")
    # ---------------------------------------------------------------- (b)
    say("## (b) Hybrid against the best baseline at its budget: raw against shifted")
    say("")
    say("Both sides shifted, best baseline re-selected among the shifted baselines. 'changed' = verdict category differs.")
    say("")
    say("| setting | n | class | best raw | log10 ratio raw [CI] | verdict raw | best shifted | log10 ratio shifted [CI] "
        "| verdict shifted | won raw→sh | hybrid factor | best-baseline factor |")
    say("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in st.itertuples():
        d = r._asdict()
        if not isinstance(d.get("best_raw"), str):
            continue
        say(f"| {r.dataset} {LABEL.get(r.model, r.model)} | {r.n} | {'in' if r.in_class else 'out'} | {r.best_raw} | "
            f"{r.lr_raw:+.2f} [{r.lo_raw:+.2f}, {r.hi_raw:+.2f}] | {R.verdict_short(r.verdict_raw)} | {r.best_sh} | "
            f"{r.lr_sh:+.2f} [{r.lo_sh:+.2f}, {r.hi_sh:+.2f}] | {R.verdict_short(r.verdict_sh)}{' **changed**' if r.changed else ''} | "
            f"{r.won_raw}→{r.won_sh} | {st.loc[r.Index, 'hybrid|factor']:.3g} | "
            f"{r.rawbest_factor:.3g} |")
    say("")
    for gname, m in grp.items():
        x = st[m & st.best_raw.notna()]
        ct = pd.crosstab(x.verdict_raw, x.verdict_sh)
        say(f"- {gname}: verdict raw → shifted: " + "; ".join(
            f"{a} → {b}: {int(ct.loc[a, b])}" for a in ct.index for b in ct.columns if ct.loc[a, b]) +
            f"; changed {int(x.changed.sum())}; best baseline changed in {int(x.best_changed.sum())}; median log10 ratio "
            f"raw {x.lr_raw.median():+.3f}, shifted {x.lr_sh.median():+.3f}.")
    x = st[st.best_raw.notna()]
    say(f"- Secondary (shifted hybrid against the RAW best baseline): verdicts "
        f"{vc(x.verdict_shhyb_vs_rawbest)}; changed against raw: "
        f"{int((x.verdict_shhyb_vs_rawbest != x.verdict_raw).sum())}.")
    say(f"- Settings where the shift lowers the best baseline's median more than the hybrid's: "
        f"{int((x.rawbest_factor > x['hybrid|factor']).sum())} of {len(x)}: "
        + ", ".join(f"{r.key} ({r.rawbest_factor:.3g} vs {st.loc[r.Index, 'hybrid|factor']:.3g})"
                    for r in x[x.rawbest_factor > x["hybrid|factor"]].itertuples()))
    say(f"- Settings where the shift changes the hybrid's median nmse by less than 5 %: "
        f"{int((x['hybrid|factor'] < 1.05).sum())} of {len(x)}.")
    say("")
    # ---------------------------------------------------------------- (c)
    say("## (c) Other rules against the hybrid, raw and shifted")
    say("")
    say("log10(nmse rule / nmse hybrid), each at its own budget; 'better' = hybrid more accurate.")
    say("")
    for rule in ("hermite(2,2)", "simpson_oa", "ffd_rd", "hermite(1,1)", "hermite(2,1)", "hermite(3,2)"):
        for gname, m in grp.items():
            x = st[m & st[f"{rule}|vs_hyb_verdict_raw"].notna()] if f"{rule}|vs_hyb_verdict_raw" in st else st.iloc[:0]
            if x.empty:
                continue
            ch = x[x[f"{rule}|vs_hyb_verdict_raw"] != x[f"{rule}|vs_hyb_verdict_sh"]]
            say(f"- {SHORT[rule]}, {gname}: raw {vc(x[f'{rule}|vs_hyb_verdict_raw'])}, shifted "
                f"{vc(x[f'{rule}|vs_hyb_verdict_sh'])}; median log10 ratio raw "
                f"{x[f'{rule}|vs_hyb_lr_raw'].median():+.2f}, shifted {x[f'{rule}|vs_hyb_lr_sh'].median():+.2f}; changed "
                f"{len(ch)}" + (": " + ", ".join(f"{r.key} ({st.loc[r.Index, rule + '|vs_hyb_verdict_raw']} → "
                                                 f"{st.loc[r.Index, rule + '|vs_hyb_verdict_sh']})" for r in ch.itertuples())
                                 if len(ch) else ""))
    say("")
    # ---------------------------------------------------------------- (d)
    bs = baselines_by_setting(settings, pis)
    bs.to_csv(os.path.join(RES, "baselines_by_setting.csv"), index=False)
    say("## (d) Baselines")
    say("")
    eff = efficiency_table(ub, stored, ur)
    eff.to_csv(os.path.join(RES, "baselines_efficiency.csv"), index=False)
    say("| baseline | rows (table games) | rel. gap median | rel. gap max | efficient by construction (max <= 1e-8) | "
        "median nmse factor | max factor | stored rows n>=30: max rel. gap | max factor |")
    say("|---|---|---|---|---|---|---|---|---|")
    for r in eff.itertuples():
        say(f"| {r.method} | {r.rows_recomputed} | {r.gap_rel_median:.1e} | {r.gap_rel_max:.1e} | "
            f"{'yes' if r.efficient_by_construction else 'no'} | {r.nmse_factor_median:.6g} | {r.nmse_factor_max:.4g} | "
            f"{r.stored_gap_rel_max_n_ge_30:.1e} | {r.stored_factor_max_n_ge_30:.4g} |")
    say("")
    fb = bs.groupby("method").factor.agg(["median", "max"])
    say("Median-nmse factor of each baseline at the hybrid's budget over the 55 settings: " +
        "; ".join(f"{m} {a:.4g} (max {b:.4g})" for m, (a, b) in fb.iterrows()))
    big = st[(st.block == "e2_large") & st.best_raw.notna()]
    say("")
    say("Tree settings with n = 30, 79, 101 (no tables; baselines not rerun): stored best baseline, whether that type is "
        "efficient by construction (table games), and its factor from the stored gap through the identity:")
    say("")
    effc = eff.set_index("method").efficient_by_construction
    for r in big.itertuples():
        say(f"- {r.dataset} (n = {r.n}) {LABEL.get(r.model, r.model)}: {r.best_raw} "
            f"(efficient by construction: {'yes' if effc.get(r.best_raw, False) else 'no'}); identity factor "
            f"{r.rawbest_factor:.4g}; best after the shift: {r.best_sh}")
    say("")
    # ---------------------------------------------------------------- (e)
    say("## (e) Null features")
    say("")
    nl = ur[ur.n_null > 0]
    say(f"Games with at least one null feature: {nl.groupby(['key', 'instance']).ngroups} "
        f"(table games: exact test; tree games n >= 30: explained row equals all background rows). "
        "|value| of the largest null feature / max_j |phi_j|:")
    say("")
    say("| rule | games | raw median | raw max | shifted median | shifted max | games where the shift moves it further from 0 by more than 1e-6 of max abs(phi) |")
    say("|---|---|---|---|---|---|---|")
    nrows = []
    for rule in R.RULES:
        x = nl[(nl.method == rule) & (nl.gate_ok == 1)]
        if x.empty:
            continue
        further = int((x.null_sh_rel > x.null_raw_rel + 1e-6).sum())
        nrows.append(dict(source="benchmarks", rule=rule, games=len(x), raw_median=med(x.null_raw_rel),
                          raw_max=float(x.null_raw_rel.max()), sh_median=med(x.null_sh_rel),
                          sh_max=float(x.null_sh_rel.max()), further=further))
        say(f"| {SHORT[rule]} | {len(x)} | {med(x.null_raw_rel):.2e} | {x.null_raw_rel.max():.2e} | "
            f"{med(x.null_sh_rel):.2e} | {x.null_sh_rel.max():.2e} | {further} |")
    ex = ur[(ur.key == "e3__adult_census__mlp") & (ur.instance == 0) & (ur.method == "hybrid")].iloc[0]
    say("")
    say(f"Running example (E3 Adult census network, instance 0, null features {ex.nulls!r}): hybrid raw |value| "
        f"{ex.null_raw_max:.3g} ({100 * ex.null_raw_rel:.2f} % of the largest value), shifted {ex.null_sh_max:.3g} "
        f"({100 * ex.null_sh_rel:.2f} %); gap/n = {ex.gap / ex.n:.3g}.")
    say("")
    # J
    jc, jid, jn = item_j()
    jc.to_csv(os.path.join(RES, "J_cells.csv"), index=False)
    say(f"Item J (stored rows; shifted rules = J's '+eff' rows; identity check against them: largest abs. difference "
        f"{jid:.1e}). Null value / max|phi| (max|phi| from J's closed-form Shapley values):")
    say("")
    say("| rule | games | raw median | raw max | shifted median | shifted max | further from 0 (> 1e-6) |")
    say("|---|---|---|---|---|---|---|")
    jn.to_csv(os.path.join(RES, "J_nulls.csv"), index=False,
              columns=["game_id", "dataset", "n", "model", "method", "null_max_abs", "null_rel_max", "null_rel"])
    for rule in ("hybrid", "simpson_oa", "hermite(2,2)"):
        a = jn[jn.method == rule].set_index("game_id").null_rel_max
        b = jn[jn.method == rule + "+eff"].set_index("game_id").null_rel_max
        i = a.index.intersection(b.index)
        nrows.append(dict(source="J", rule=rule, games=len(i), raw_median=med(a[i]), raw_max=float(a[i].max()),
                          sh_median=med(b[i]), sh_max=float(b[i].max()), further=int((b[i] > a[i] + 1e-6).sum())))
        say(f"| {SHORT[rule]} | {len(i)} | {med(a[i]):.2e} | {a[i].max():.2e} | {med(b[i]):.2e} | {b[i].max():.2e} | "
            f"{int((b[i] > a[i] + 1e-6).sum())} |")
    pd.DataFrame(nrows).to_csv(os.path.join(RES, "nulls.csv"), index=False)
    say("")
    say(f"J cells, hybrid against the best of J's baselines: verdict raw → shifted: "
        + "; ".join(f"{a} → {b}: {c}" for (a, b), c in jc.groupby(["verdict_raw", "verdict_sh"]).size().items())
        + f"; raw verdict equal to J's primary.csv in {int((jc.verdict_raw == jc.j_primary_verdict).sum())} of "
          f"{int(jc.j_primary_verdict.notna().sum())} cells.")
    say("")
    # ---------------------------------------------------------------- (f)
    say("## (f) Evaluations to a target (paper's rule: measured budgets, no interpolation)")
    say("")
    c_raw = pd.concat([curves(pis["e2"][0], "e2"), curves(pis["e3"][0], "e3")], ignore_index=True)
    c_sh = pd.concat([curves(pis["e2"][1], "e2"), curves(pis["e3"][1], "e3")], ignore_index=True)
    c_f1 = pd.concat([c_sh[c_sh.kind != "baseline"], c_raw[c_raw.kind == "baseline"]], ignore_index=True)
    w = {k: R.winners(c) for k, c in (("raw", c_raw), ("shifted rules, raw baselines", c_f1), ("all shifted", c_sh))}
    try:
        sys.path.insert(0, os.path.join(R.ROOT, "paper", "common"))
        import calls_lib  # noqa: E402

        wo = calls_lib.winners()
        k = ["study", "dataset", "model", "target"]
        j = w["raw"].merge(wo, on=k, suffixes=("", "_orig"))
        same = (j.cls == j.cls_orig) & (np.isclose(j.calls, j.calls_orig) | (j.calls.isna() & j.calls_orig.isna()))
        say(f"- Raw winners reproduce `calls_lib.winners`: {int(same.sum())} of {len(j)} (setting, target) entries "
            f"agree in class and calls.")
    except Exception as e:  # noqa: BLE001
        say(f"- calls_lib comparison not available: {type(e).__name__}: {e}")
    cc = pd.concat([calls_counts(v, k) for k, v in w.items()], ignore_index=True)
    cc.to_csv(os.path.join(RES, "calls_counts.csv"), index=False)
    allw = pd.concat([v.assign(variant=k) for k, v in w.items()], ignore_index=True)
    allw.to_csv(os.path.join(RES, "calls_to_target.csv"), index=False)
    say("")
    say("| variant | target | E2: baseline as cheap / strictly cheaper (of 40) | E2 classes | E2 hybrid sole/tied | "
        "E3 (12) classes | E3 rule sole | E3 hybrid sole/tied | E3 censored |")
    say("|---|---|---|---|---|---|---|---|---|")
    for r in cc.itertuples():
        say(f"| {r.variant} | {r.target:g} | {r.e2_base_le_rules} / {r.e2_base_lt_rules} | {r.e2_cls} | "
            f"{r.e2_hybrid_sole_or_tied} | {r.e3_cls} | {r.e3_rule_sole} | {r.e3_hybrid_sole_or_tied} | {r.e3_censored} |")
    say("")
    k = ["study", "dataset", "model", "target"]
    for var in ("shifted rules, raw baselines", "all shifted"):
        j = w["raw"].merge(w[var], on=k, suffixes=("", "_sh"))
        d = j[(j.cls != j.cls_sh) | (j.label != j.label_sh) |
              ~(np.isclose(j.hybrid_calls, j.hybrid_calls_sh) | (np.isinf(j.hybrid_calls) & np.isinf(j.hybrid_calls_sh)))]
        say(f"- {var}: {len(d)} (setting, target) entries change winner or the hybrid's entry"
            + (": " + "; ".join(f"{r.study} {r.dataset} {r.model} {r.target:g}: {r.label} ({r.calls:.0f}) → "
                                f"{r.label_sh} ({r.calls_sh:.0f}); hybrid {r.hybrid_calls:g} → {r.hybrid_calls_sh:g}"
                                for r in d.itertuples()) if len(d) else ""))
    say("")
    # ---------------------------------------------------------------- printed numbers
    pn = printed_numbers(st, pis, paireds)
    pn.to_csv(os.path.join(RES, "printed_numbers.csv"), index=False)
    say("## Numbers printed in Section 6, raw (as printed) and shifted")
    say("")
    say("| claim | quantity | raw | shifted |")
    say("|---|---|---|---|")
    for r in pn.itertuples():
        say(f"| {r.claim} | {r.quantity} | {r.raw} | {r.shifted} |")
    say("")
    for src in ("e2", "e3", "F"):
        pd.concat([paireds[src][0].assign(variant="raw"), paireds[src][1].assign(variant="shifted")]).to_csv(
            os.path.join(RES, f"paired_{src}.csv"), index=False)
    # ---------------------------------------------------------------- table
    write_tex(st)
    with open(os.path.join(RES, "summary.md"), "w") as f:
        f.write("\n".join(OUT) + "\n")
    print(f"[R] wrote {R.rel(RES)}/summary.md, settings.csv, games.csv, baselines_efficiency.csv, table_shift.tex")


def pct(nmse):
    if not np.isfinite(nmse):
        return "--"
    if nmse < FLOOR:
        return "exact"
    v = 100 * np.sqrt(nmse)
    if v >= 1:
        return f"{v:.2g}" if v < 10 else f"{v:.0f}"
    return f"{v:.1e}".replace("e-0", "e-")


def fac(x):
    if not np.isfinite(x):
        return "--"
    return f"{x:.3g}" if x < 1000 else f"{x:.2e}"


def write_tex(st):
    L = [r"% Item R: raw and shifted median relative error, hybrid and best baseline at the hybrid's budget.",
         r"% Generated by experiments/rev/R_shift/analyze.py.  Factor = median nmse raw / median nmse shifted; best baseline re-selected after the shift.",
         r"\begin{tabular}{llr rrr rrr ll}", r"\toprule",
         r" & & & \multicolumn{3}{c}{hybrid, rel.\ error (\%)} & \multicolumn{3}{c}{best baseline, rel.\ error (\%)} "
         r"& \multicolumn{2}{c}{verdict} \\",
         r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(lr){10-11}",
         r"data / family & model & $n$ & raw & shifted & factor & raw & shifted & factor & raw & shifted \\",
         r"\midrule"]
    prev = None
    order = {"e2_small": 0, "e2_large": 1, "e3": 2, "F": 3}
    st = st.assign(_o=st.block.map(order))
    for r in st.sort_values(["in_class", "_o", "n", "dataset", "model"]).itertuples():
        if not isinstance(r.best_raw, str):
            continue
        grp = "inside" if r.in_class else "outside"
        if grp != prev:
            if prev is not None:
                L.append(r"\midrule")
            L.append(rf"\multicolumn{{11}}{{l}}{{\emph{{{grp} the hybrid's class}}}} \\")
            prev = grp
        hf = st.loc[r.Index, "hybrid|factor"]
        L.append(f"{r.dataset.replace('_', ' ')} & {LABEL.get(r.model, r.model).replace('_', ' ')} & {r.n} & "
                 f"{pct(r.hyb_raw_med)} & {pct(r.hyb_sh_med)} & {fac(hf)} & {pct(r.best_raw_med)} & "
                 f"{pct(r.best_sh_med)} & {fac(r.best_raw_med / r.best_sh_med)} & {R.verdict_short(r.verdict_raw)} & "
                 f"{R.verdict_short(r.verdict_sh)} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(RES, "table_shift.tex"), "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
