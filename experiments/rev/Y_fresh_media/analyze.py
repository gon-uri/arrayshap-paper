#!/usr/bin/env python
"""Analysis of item Y: the shifted analysis of the paper, item F's code unchanged.

    python experiments/rev/Y_fresh_media/analyze.py --gate-only     # G1 only (item F's stored rows)
    python experiments/rev/Y_fresh_media/analyze.py                 # G1, then the fresh sets and the secondary lines

Every number comes from item F's ``analyze.analyze`` run through item F's ``results_shift/analyze_shift``
(``rows_variant``: every estimator shifted for convention P, as stored for raw; ``make_loader``;
``run_variant``; ``extras``), imported and called with Y's folders. Nothing is copied from F's code.

G1 (gate, first, every run): F's own rows (instances 0-29) through this path must reproduce
``F_media/results_shift/f1_P`` and ``f1_raw`` file by file, exactly (largest relative difference 0, no
text mismatch). If G1 fails, nothing else is computed.

Primary (P1, per family, the fresh games alone, convention P): median over games of
log10(nmse_best / nmse_hybrid), best baseline re-selected on the fresh games by F's rule, bootstrap 95 %
interval (2,000 resamples, seed 12345), floor 1e-16 (1e-12 sensitivity); verdict better / worse / not
distinguished. Confirmed for a family if and only if the verdict is "better"
(and the family is complete). Secondary lines, each labelled: S1 pooled with F's first 30; S2 F's
comparator; S3 raw (ablation); S4 best baseline of each game; S5 rule against rule; S6 library check and
recovery; S7 fresh against the first 30 (ratios and spectrum, descriptive); class-clustered bootstrap
(images, sensitivity). Outputs: ``results/analysis/`` and ``results/summary_y.md``, ``results/y_primary.csv``.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import y_common as Y  # noqa: E402

F = Y.F
CONVS = ("P", "raw")
CLABEL = {"P": "every estimator shifted (P, primary convention)", "raw": "raw values (ablation)"}
RNG_SEED = 12345
N_BOOT = 2000
F_UNITS = F.UNITS                       # item F's units (kept: F.UNITS is patched while a set runs)
F_SHIFT = os.path.join(Y.FDIR, "results_shift")
NOUN = {"f1_image": "photographs", "f1_text": "sentences"}


# =========================================================================== running item F's analysis
@contextlib.contextmanager
def patched(AS, block: str, src: str, fams: list, units: str, outroot: str):
    old = (AS.OUT, AS.BLOCKS, F.UNITS)
    AS.OUT, AS.BLOCKS, F.UNITS = outroot, {block: dict(src=src, families=None, fams=fams)}, units
    try:
        yield
    finally:
        AS.OUT, AS.BLOCKS, F.UNITS = old


def run_set(name: str, rows, src: str, units: str, fams: list, outroot: str) -> tuple[dict, dict]:
    """Item F's shifted analysis (conventions P and raw) of one set of rows; ({conv: dir}, {conv: extras})."""
    AS = Y.analyze_shift()
    os.makedirs(outroot, exist_ok=True)
    dirs, ext = {}, {}
    with patched(AS, name, src, fams, units, outroot):
        for v in CONVS:
            dirs[v] = AS.run_variant(name, v, rows)
            ext[v] = AS.extras(name, v, AS.rows_variant(rows, v), dirs[v])
    return dirs, ext


def read_rows(path: str):
    import pandas as pd
    return pd.read_csv(path, low_memory=False)


# =========================================================================== G1
def gate_g1(outroot: str = Y.ANALYSIS) -> tuple[bool, "object", dict, dict]:
    import pandas as pd
    AS = Y.analyze_shift()
    rows = read_rows(os.path.join(F.RESULTS, "all_rows.csv"))
    dirs, ext = run_set("g1", rows, F.RESULTS, F_UNITS, ["f1_image", "f1_text"], outroot)
    recs = []
    for v in CONVS:
        for f in AS.GATE_FILES:
            a, b = os.path.join(dirs[v], f), os.path.join(F_SHIFT, f"f1_{v}", f)
            if os.path.exists(b):
                if not os.path.exists(a):
                    recs.append(dict(convention=v, file=f, missing=1))
                    continue
                recs.append(dict(convention=v, missing=0, **AS.compare_csv(a, b)))
    gate = pd.DataFrame(recs)
    ok = bool(len(gate) and (gate.missing == 0).all() and (gate.max_rel == 0).all()
              and (gate.text_mismatch == 0).all()
              and {"primary.csv"} <= set(gate[gate.convention == "P"].file.map(os.path.basename)))
    F.write_csv_atomic(os.path.join(outroot, "g1_gate.csv"), gate)
    F.write_json_atomic(os.path.join(outroot, "g1_gate.json"), dict(ok=ok, files=len(gate), written=F.now_iso()))
    print(f"G1: {'passed' if ok else 'FAILED'} ({len(gate)} files compared with F_media/results_shift/f1_P and f1_raw)")
    return ok, gate, dirs, ext


# =========================================================================== pooled inputs
def pooled_inputs(outroot: str, results: str = Y.RESULTS, units_y: str = Y.UNITS) -> tuple[str, str, "object"]:
    """(src folder with games/checks/validation, units folder of links, rows) for the pooled 60 + 90."""
    import pandas as pd
    src = os.path.join(outroot, "pooled_inputs")
    units = os.path.join(outroot, "pooled_units")
    shutil.rmtree(src, ignore_errors=True)
    shutil.rmtree(units, ignore_errors=True)
    os.makedirs(src)
    for f in ("games.csv", "checks.csv"):
        a, b = pd.read_csv(os.path.join(F.RESULTS, f)), pd.read_csv(os.path.join(results, f))
        F.write_csv_atomic(os.path.join(src, f), pd.concat([a, b], ignore_index=True))
    va, vb = (json.load(open(os.path.join(d, "validation.json"))) for d in (F.RESULTS, results))
    F.write_json_atomic(os.path.join(src, "validation.json"), dict(va, games={**va["games"], **vb["games"]}))
    for sub in ("methods", "live"):
        os.makedirs(os.path.join(units, sub))
        for root in (F_UNITS, units_y):
            d = os.path.join(root, sub)
            for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
                if f.startswith(("f1_image__", "f1_text__")) and f.endswith(".json") and ".FAILED" not in f:
                    os.symlink(os.path.relpath(os.path.join(d, f), os.path.join(units, sub)), os.path.join(units, sub, f))
    a = read_rows(os.path.join(F.RESULTS, "all_rows.csv"))
    a["set"] = "first30"
    b = read_rows(os.path.join(results, "all_rows.csv"))
    return src, units, pd.concat([a, b], ignore_index=True)


# =========================================================================== secondary computations
def boot_ci(x, rng, n_boot: int = N_BOOT) -> tuple[float, float, float]:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return float(np.median(x)) if len(x) else np.nan, np.nan, np.nan
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    lo, hi = np.percentile(np.median(x[idx], axis=1), [2.5, 97.5])
    return float(np.median(x)), float(lo), float(hi)


def class_bootstrap(per_game, n_boot: int = N_BOOT) -> dict:
    """Images: resample the 10 classes with replacement, all games of a drawn class; median log ratio."""
    pg = per_game.copy()
    pg["cls"] = pg.instance.map(Y.class_of_image_instance)
    groups = [g.log10_best_over_hybrid.values for _, g in pg.groupby("cls")]
    rng = np.random.default_rng(RNG_SEED)
    meds = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), size=len(groups))
        meds.append(np.median(np.concatenate([groups[i] for i in pick])))
    lo, hi = np.percentile(meds, [2.5, 97.5])
    return dict(classes=len(groups), median=float(np.median(pg.log10_best_over_hybrid)), ci_lo=float(lo), ci_hi=float(hi),
                verdict=verdict(lo, hi))


def verdict(lo: float, hi: float) -> str:
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "n/a"
    return "better" if lo > 0 else ("worse" if hi < 0 else "not distinguished")


SPEC = ("walsh_odd_share_5", "walsh_odd_share_ge7", "tail_gt4")


def fresh_vs_first(fam: str, pg_fresh, pg_first, games_fresh, games_first) -> dict:
    """S7 (descriptive): per-game log ratios and the interaction spectrum, fresh against the first 30."""
    from scipy.stats import mannwhitneyu, spearmanr
    a = pg_fresh[pg_fresh.family == fam].set_index("instance").log10_best_over_hybrid
    b = pg_first[pg_first.family == fam].set_index("instance").log10_best_over_hybrid
    out = dict(family=fam, games_fresh=len(a), games_first=len(b))
    if len(a) >= 3 and len(b) >= 3:
        rng = np.random.default_rng(RNG_SEED)
        d = [np.median(rng.choice(a.values, len(a))) - np.median(rng.choice(b.values, len(b))) for _ in range(N_BOOT)]
        out.update(median_fresh=float(a.median()), median_first=float(b.median()),
                   diff=float(a.median() - b.median()), diff_lo=float(np.percentile(d, 2.5)),
                   diff_hi=float(np.percentile(d, 97.5)), mannwhitney_p=float(mannwhitneyu(a, b).pvalue))
    gf = games_fresh[games_fresh.family == fam].set_index("instance")
    g0 = games_first[games_first.family == fam].set_index("instance")
    for c in SPEC:
        if c in gf and c in g0 and len(gf) and len(g0):
            out[f"{c}_median_fresh"] = float(gf[c].median())
            out[f"{c}_median_first"] = float(g0[c].median())
            out[f"{c}_q25_first"] = float(g0[c].quantile(0.25))
            out[f"{c}_mannwhitney_p"] = float(mannwhitneyu(gf[c], g0[c]).pvalue) if len(gf) >= 3 else np.nan
    for lab, r, g in (("fresh", a, gf), ("first", b, g0)):
        j = r.to_frame().join(g[["walsh_odd_share_ge7"]], how="inner") if "walsh_odd_share_ge7" in g else None
        out[f"spearman_ratio_vs_ge7_{lab}"] = (float(spearmanr(j.iloc[:, 0], j.iloc[:, 1]).statistic)
                                              if j is not None and len(j) >= 3 else np.nan)
    m, q = out.get("walsh_odd_share_ge7_median_fresh"), out.get("walsh_odd_share_ge7_q25_first")
    out["milder"] = bool(m is not None and q is not None and m < q)
    return out


# =========================================================================== reporting
def prim(dirs: dict, v: str, fam: str):
    import pandas as pd
    p = pd.read_csv(os.path.join(dirs[v], "primary.csv"), keep_default_na=False, na_values=[""]).set_index("family")
    return p.loc[fam] if fam in p.index else None


def fmt(x, d=2) -> str:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not np.isfinite(x):
        return "n/a"
    return f"{x:.{d}e}" if (abs(x) < 1e-2 or abs(x) >= 1e3) else f"{x:.{d + 1}g}"


def ci(m, lo, hi, d=2) -> str:
    return f"{m:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]" if np.isfinite(lo) else f"{m:+.{d}f} (no interval)"


def outcome_sentence(fam: str, r, incomplete: bool) -> str:
    """The sentence for each outcome."""
    k = int(round(r.frac_won * r.games))
    nums = f"median log10 ratio {ci(r.median_log10_best_over_hybrid, r.ci_lo, r.ci_hi)}, {k} of {int(r.games)}"
    lead = f"On {int(r.games)} further {NOUN.get(fam, 'inputs')} chosen by the same rule"
    if r.verdict not in ("better", "worse", "not distinguished"):
        return f"No interval ({int(r.games)} games, fewer than 3): no verdict."
    if incomplete:
        return f"INCOMPLETE ({int(r.games)} games): no sentence for the paper until the missing games are rerun."
    if r.verdict == "better":
        return f"{lead}, the hybrid was again more accurate than {r.best_baseline} ({nums})."
    if r.verdict == "worse":
        return f"{lead}, the hybrid was less accurate than {r.best_baseline} ({nums})."
    return f"{lead}, the hybrid and {r.best_baseline} were not distinguished ({nums})."


CONSEQUENCE = {
    ("f1_image", "better"): "Confirmed.",
    ("f1_image", "not distinguished"): "Not confirmed.",
    ("f1_image", "worse"): "Not confirmed, and worse.",
    ("f1_text", "better"): "Confirmed.",
    ("f1_text", "not distinguished"): "Not confirmed.",
    ("f1_text", "worse"): "Not confirmed, and worse.",
}


def summary(res: dict, smoke: bool = False, banner: str | None = None) -> str:
    L = ["# Item Y: fresh photographs and sentences, the rule fixed (generated by analyze.py; do not edit)", ""]
    if banner:
        L += [f"**{banner}**", ""]
    elif smoke:
        L += ["**SMOKE CASE: synthetic inputs, not part of the experiment; no conclusion is drawn from it.**", ""]
    L += ["Ratio: log10(nmse of the best baseline / nmse of the hybrid); positive = the hybrid more accurate. Every "
          "estimator shifted (convention P) unless stated. Floor 1e-16 (1e-12 sensitivity). Bootstrap 95 % interval "
          "of the median, 2,000 resamples, seed 12345. Relative error = sqrt(nmse).", "",
          "What Y can show: a confirmation on fresh photographs rules out a lucky first set of 30. The shift is an "
          "orthogonal projection that cannot increase squared error, applied to every estimator. The text arm is "
          "not a test of the shift (raw values won 30 of 30 on F's sentences). Y says nothing about black boxes "
          "above 16 features (item X_generic_blackbox).", ""]
    if res.get("g1") is not None:
        L += [f"G1 (F's rows through this path reproduce F_media/results_shift/f1_P and f1_raw exactly): "
              f"**{'passed' if res['g1'] else 'FAILED'}**.", ""]
    for fam in res["fams"]:
        lab = F.FAMILY_LABEL.get(fam, fam)
        fv = res["completeness"].get(fam, {})
        r = prim(res["fresh"], "P", fam)
        L += [f"## {lab}", ""]
        if r is None:
            L += ["No games.", ""]
            continue
        inc = bool(fv.get("incomplete"))
        L += ["### Primary (P1, the fresh games alone, every estimator shifted)", "",
              "| best baseline | games | hybrid nmse (rel.) | best nmse (rel.) | median log ratio [95 % CI] | floor 1e-12 "
              "| won / tied / lost | sign p (Holm) | verdict |", "|" + "---|" * 9,
              f"| {r.best_baseline} | {int(r.games)} | {fmt(r.hybrid_median_nmse)} ({100 * np.sqrt(r.hybrid_median_nmse):.1f} %)"
              f" | {fmt(r.best_median_nmse)} ({100 * np.sqrt(r.best_median_nmse):.1f} %) | "
              f"{ci(r.median_log10_best_over_hybrid, r.ci_lo, r.ci_hi, 3)} | {r.sensitivity_floor_1e12:+.3f} | "
              f"{round(r.frac_won * r.games)} / {round(r.frac_tied * r.games)} / {round(r.frac_lost * r.games)} | "
              f"{fmt(r.sign_p_holm)} | **{r.verdict}** |", ""]
        conf = "confirmed" if (r.verdict == "better" and not inc) else ("incomplete" if inc else "not confirmed")
        L += [f"Replication: **{conf}** (confirmed if and only if the verdict is 'better'; complete games "
              f"{fv.get('complete', '?')} of {fv.get('expected', '?')}).", "",
              f"Sentence: {outcome_sentence(fam, r, inc)}", ""]
        if not smoke and not inc:
            L += [f"Consequence: {CONSEQUENCE.get((fam, r.verdict), '')}", ""]
        L += ["### Secondary lines (each labelled; none can turn the primary into a confirmation)", ""]
        rows = []
        rr = prim(res["fresh"], "raw", fam)
        if rr is not None:
            rows.append(["S3 raw values (ablation), fresh", rr.best_baseline,
                         ci(rr.median_log10_best_over_hybrid, rr.ci_lo, rr.ci_hi), f"{round(rr.frac_won * rr.games)} of {int(rr.games)}", rr.verdict])
        if res.get("pooled"):
            for v in CONVS:
                rp = prim(res["pooled"], v, fam)
                if rp is not None:
                    rows.append([f"S1 pooled first 30 + fresh ({'shifted' if v == 'P' else 'raw'}; pools inputs seen "
                                 f"before the shift was adopted)", rp.best_baseline,
                                 ci(rp.median_log10_best_over_hybrid, rp.ci_lo, rp.ci_hi), f"{round(rp.frac_won * rp.games)} of {int(rp.games)}", rp.verdict])
        s2 = res["s2"].get(fam)
        if s2 is not None:
            rows.append([f"S2 F's comparator{'' if s2['differs'] else ' (same as re-selected)'}", s2["baseline"],
                         ci(s2["median"], s2["lo"], s2["hi"]), f"{s2['won']} of {s2['n']}", s2["verdict"]])
        x = res["ext"]["P"]["fam"].get(fam)
        if x is not None:
            rows.append(["S4 best baseline of each game (oracle), fresh", "per game",
                         ci(x["oracle_med"], x["oracle_lo"], x["oracle_hi"]), f"{x['oracle_won']} won, {x['oracle_lost']} lost", ""])
        cb = res["class_boot"].get(fam)
        if cb is not None:
            rows.append(["class-clustered bootstrap (sensitivity), fresh", r.best_baseline,
                         ci(cb["median"], cb["ci_lo"], cb["ci_hi"]), f"{cb['classes']} classes", cb["verdict"]])
        L += ["| line | comparator | median log ratio [95 % CI] | won | verdict |", "|---|---|---|---|---|"]
        L += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows] + [""]
        if x is not None:
            L += [f"Games where the hybrid beats all 13 baselines: {x['best_of_all']}; hybrid relative error above 20 %: "
                  f"{x['n_above20']} ({x['above20'] or 'none'}).", ""]
        rv = res["rule_vs_rule"]
        q = rv[rv.family == fam] if len(rv) else rv
        if len(q):
            L += ["S5 rule against rule, own budgets, shifted: " + "; ".join(
                f"{t.comparator} ({int(t.comparator_budget)}) {ci(t.median_log10_ratio, t.ci_lo, t.ci_hi)}"
                for t in q.itertuples()) + ".", ""]
        s6 = res["s6"].get(fam)
        if s6:
            L += [f"S6 library check: {s6['above']} games with shifted hybrid nmse above 1e-2, {s6['warned']} warned, "
                  f"{s6['missed']} inaccurate and not warned. Recovery (shifted hybrid): top feature right in "
                  f"{s6['top_right']} of {s6['games']}, median Spearman {s6['spearman']:.3f}.", ""]
        s7 = res["s7"].get(fam)
        if s7:
            L += ["S7 fresh against the first 30 (descriptive; decides nothing):", ""]
            if "diff" in s7:
                L += [f"* per-game log ratio (shifted): median fresh {s7['median_fresh']:+.3f}, first 30 "
                      f"{s7['median_first']:+.3f}; difference {ci(s7['diff'], s7['diff_lo'], s7['diff_hi'], 3)}; "
                      f"Mann-Whitney p {fmt(s7['mannwhitney_p'])}."]
            for c in SPEC:
                if f"{c}_median_fresh" in s7:
                    L.append(f"* {c}: median fresh {fmt(s7[c + '_median_fresh'], 3)}, first 30 {fmt(s7[c + '_median_first'], 3)} "
                             f"(first quartile {fmt(s7[c + '_q25_first'], 3)}); Mann-Whitney p {fmt(s7[c + '_mannwhitney_p'])}.")
            L.append(f"* Spearman of the per-game log ratio with walsh_odd_share_ge7: fresh "
                     f"{fmt(s7.get('spearman_ratio_vs_ge7_fresh'), 3)}, first 30 {fmt(s7.get('spearman_ratio_vs_ge7_first'), 3)}.")
            if s7.get("milder"):
                L.append(f"* The fresh {NOUN.get(fam, 'inputs')} were milder than the first 30 (median walsh_odd_share_ge7 below the "
                         f"first 30's first quartile); the confirmation is weaker evidence.")
            L.append("")
    idn = res.get("identity")
    if idn:
        L += [f"Direct shifted nmse (from the stored estimates) against the identity used above: {idn['estimates']} "
              f"estimates, largest relative difference {idn['max_rel_diff_sh']:.1e}.", ""]
    return "\n".join(L) + "\n"


# =========================================================================== main
def analyze(smoke: bool = False, results: str = Y.RESULTS, units: str = Y.UNITS, outroot: str = Y.ANALYSIS,
            fams=None, gate: bool = True, pooled: bool = True, banner: str | None = None) -> dict:
    import pandas as pd
    res: dict = dict(g1=None)
    first_ext = None
    games_first = pd.read_csv(os.path.join(F.RESULTS, "games.csv"))
    if gate:
        ok, _, _, g1ext = gate_g1(outroot)
        res["g1"] = ok
        first_ext = g1ext
        if not ok:
            raise SystemExit("G1 failed: the analysis path does not reproduce item F; nothing else is computed")
    rows = read_rows(os.path.join(results, "all_rows.csv"))
    fams = fams or [f for f in Y.FAMILIES if f in set(rows.family)]
    res["fams"] = fams
    dirs, ext = run_set("fresh" if not smoke else "smoke", rows, results, units, fams, outroot)
    res["fresh"], res["ext"] = dirs, ext
    yv = json.load(open(os.path.join(results, "y_validation.json"))) if os.path.exists(
        os.path.join(results, "y_validation.json")) else {}
    res["completeness"] = yv.get("families", {})
    res["identity"] = yv.get("identity")
    if pooled and not smoke:
        src, punits, prow = pooled_inputs(outroot, results, units)
        res["pooled"], res["pooled_ext"] = run_set("pooled", prow, src, punits, fams, outroot)
    # S2: F's comparator on the fresh games
    paired = pd.read_csv(os.path.join(dirs["P"], "paired.csv"))
    res["s2"] = {}
    for fam in fams:
        r = prim(dirs, "P", fam)
        if r is None or fam not in Y.F_SELECTED:
            continue
        name = Y.F_SELECTED[fam]
        q = paired[(paired.family == fam) & (paired.rule == "hybrid") & (paired.baseline == name)
                   & ~paired.is_best.astype(bool) & ~paired.is_fixed.astype(bool)]
        if len(q):
            q = q.iloc[0]
            res["s2"][fam] = dict(baseline=name, differs=bool(r.best_baseline != name), median=q.median_log10_ratio,
                                  lo=q.ci_lo, hi=q.ci_hi, won=int(round(q.frac_won * q.n_pairs)), n=int(q.n_pairs),
                                  verdict=verdict(q.ci_lo, q.ci_hi))
    res["rule_vs_rule"] = pd.read_csv(os.path.join(dirs["P"], "rule_vs_rule.csv")) \
        if os.path.getsize(os.path.join(dirs["P"], "rule_vs_rule.csv")) > 1 else pd.DataFrame()
    # S6
    res["s6"] = {}
    cc = pd.read_csv(os.path.join(dirs["P"], "check_calibration.csv")) \
        if os.path.getsize(os.path.join(dirs["P"], "check_calibration.csv")) > 1 else pd.DataFrame()
    rc = pd.read_csv(os.path.join(dirs["P"], "recovery.csv")) \
        if os.path.getsize(os.path.join(dirs["P"], "recovery.csv")) > 1 else pd.DataFrame()
    for fam in fams:
        c = cc[cc.family == fam] if len(cc) else cc
        h = rc[(rc.family == fam) & (rc.estimator == "hybrid (shifted)")] if len(rc) else rc
        if len(c) and len(h):
            res["s6"][fam] = dict(above=int(c.inaccurate.sum()), warned=int((c.verdict_class != "no_warning").sum()),
                                  missed=int(((c.verdict_class == "no_warning") & c.inaccurate).sum()),
                                  top_right=int(h.top_player_same.astype(bool).sum()), games=len(h),
                                  spearman=float(h.spearman.median()))
    # S7 and the class-clustered bootstrap
    pg = pd.DataFrame(ext["P"]["per_game"])
    res["s7"], res["class_boot"] = {}, {}
    games_fresh = pd.read_csv(os.path.join(results, "games.csv"))
    if first_ext is not None:
        pg0 = pd.DataFrame(first_ext["P"]["per_game"])
        for fam in fams:
            res["s7"][fam] = fresh_vs_first(fam, pg, pg0, games_fresh, games_first)
    if "f1_image" in fams and not smoke:
        res["class_boot"]["f1_image"] = class_bootstrap(pg[pg.family == "f1_image"])
    # tables
    out_rows = []
    for setname, dd in (("fresh", dirs), ("pooled", res.get("pooled"))):
        if not dd:
            continue
        for v in CONVS:
            for fam in fams:
                r = prim(dd, v, fam)
                if r is not None:
                    fv = res["completeness"].get(fam, {})
                    out_rows.append(dict(set=setname, convention=v, role="primary" if (setname, v) == ("fresh", "P")
                                         else "secondary", **r.to_dict(), family=fam,
                                         incomplete=bool(fv.get("incomplete")) if setname == "fresh" else None,
                                         confirmed=bool(r.verdict == "better" and not fv.get("incomplete"))
                                         if (setname, v) == ("fresh", "P") else None))
    target = os.path.join(results, "y_primary.csv")
    F.write_csv_atomic(target, pd.DataFrame(out_rows))
    F.write_csv_atomic(os.path.join(results, "y_per_game.csv"), pg)
    F.write_json_atomic(os.path.join(results, "y_secondary.json"),
                        dict(s2=res["s2"], s6=res["s6"], s7=res["s7"], class_boot=res["class_boot"], g1=res["g1"]))
    md = summary(res, smoke, banner)
    F.write_text_atomic(os.path.join(results, "summary_y.md"), md)
    print(f"analyze Y: {len(out_rows)} lines -> {Y.rel(target)}, {Y.rel(os.path.join(results, 'summary_y.md'))}")
    return res


REHEARSAL = os.path.join(Y.RESULTS, "rehearsal")
REHEARSAL_BANNER = ("REHEARSAL: item F's own first 30 games relabelled as instances 30-59, to exercise every line of "
                    "this analysis (pooled, S2-S7, class bootstrap) before any fresh input exists. Not a result.")


def build_rehearsal(dst: str = REHEARSAL) -> tuple[str, str]:
    """F's stored rows, games, checks and unit files relabelled 0-29 -> 30-59 (links, nothing copied from F
    changes); only Y's folder is written."""
    import pandas as pd
    shutil.rmtree(dst, ignore_errors=True)
    units = os.path.join(dst, "units")
    rows = read_rows(os.path.join(F.RESULTS, "all_rows.csv"))
    rows["instance"] += 30
    rows["set"] = "fresh"
    F.write_csv_atomic(os.path.join(dst, "all_rows.csv"), rows)
    for f in ("games.csv", "checks.csv"):
        d = pd.read_csv(os.path.join(F.RESULTS, f))
        d["instance"] += 30
        F.write_csv_atomic(os.path.join(dst, f), d)
    va = json.load(open(os.path.join(F.RESULTS, "validation.json")))
    ren = lambda stem: stem.split("__g")[0] + f"__g{int(stem.split('__g')[1][:2]) + 30:02d}"  # noqa: E731
    F.write_json_atomic(os.path.join(dst, "validation.json"), dict(va, games={ren(k): v for k, v in va["games"].items()}))
    fams = {}
    for sub in ("methods", "live"):
        os.makedirs(os.path.join(units, sub))
        for fam in Y.FAMILIES:
            for g in range(30):
                src = os.path.join(F_UNITS, sub, f"{F.game_stem(fam, g)}.json")
                os.symlink(os.path.relpath(src, os.path.join(units, sub)),
                           os.path.join(units, sub, f"{F.game_stem(fam, g + 30)}.json"))
    for fam in Y.FAMILIES:
        fams[fam] = dict(expected=30, complete=30, complete_games=list(range(30, 60)), missing=[], incomplete=False)
    F.write_json_atomic(os.path.join(dst, "y_validation.json"), dict(families=fams, rehearsal=True))
    return dst, units


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate-only", action="store_true")
    ap.add_argument("--rehearsal", action="store_true", help="every line of the analysis on F's relabelled first 30")
    a = ap.parse_args(argv)
    if a.gate_only:
        ok = gate_g1()[0]
        return 0 if ok else 1
    if a.rehearsal:
        dst, units = build_rehearsal()
        analyze(results=dst, units=units, outroot=os.path.join(dst, "analysis"), banner=REHEARSAL_BANNER)
        return 0
    analyze()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
