"""Item P: analysis from the unit files only.

Outputs in results/: estimates.csv (one row per estimate), games.csv (one row per game: exact
quantities, gate, library quantities, seed-mean comparator errors), verdicts.csv (every verdict),
settings.csv (one row per setting, the headline numbers), table_pairs.tex, summary.txt.
Orientation: d = log10(error of the comparator / error of the library quantity); positive = the
library quantity is more accurate.
"""
from __future__ import annotations

import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p_lib as P  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

LABEL_DS = {"bike_sharing": "Bike sharing", "adult_census": "Adult census", "real_estate": "Real estate",
            "breast_cancer": "Breast cancer"}
LABEL_M = {"mlp": "network", "knn": "nearest neighbours", "svm": "support-vector machine",
           "poly2": "polynomial, order 2", "poly3": "polynomial, order 3"}
SHORT_EST = {"KernelSHAPIQ": "KernelSHAP-IQ", "SVARMIQ": "SVARM-IQ", "PermutationSamplingSII": "Permutation"}


def load():
    est_rows, game_rows, meta = [], [], []
    for f in sorted(glob.glob(os.path.join(P.UNITS, "*.json"))):
        with open(f) as fh:
            u = json.load(fh)
        meta.append(dict(key=u["key"], live_tree_hash=u["live_tree_hash"], shapcub=u["shapcub_version"],
                         shapiq=u["shapiq_version"], seconds=u["seconds"]))
        for g in u["games"]:
            base = dict(dataset=u["dataset"], model=u["model"], n=u["n"], in_class=u["in_class"],
                        instance=g["instance"])
            game_rows.append(dict(base, budget=g["budget"], n_evaluations=g["n_evaluations"],
                                  pair_index_rule=g["pair_index_rule"], status=g["status"],
                                  phi_sq=g["phi_sq"], pair_sq=g["pair_sq"], pair_share=g["pair_share"],
                                  negligible_pairs=g["negligible_pairs"], gate_ok=g["gate_ok"],
                                  gate_rel_diff=g["gate_rel_diff"], budget_ok=g["budget_ok"],
                                  hybrid_values_nmse=g["hybrid_values_nmse"]))
            for r in g["estimates"]:
                est_rows.append(dict(base, **r))
    return pd.DataFrame(est_rows), pd.DataFrame(game_rows), pd.DataFrame(meta)


def per_game(est: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """games + one column per library quantity and seed-mean columns per comparator."""
    ok = est[est.get("error").isna()] if "error" in est else est
    key = ["dataset", "model", "instance"]
    g = games.set_index(key).copy()
    for q in P.LIB_QUANTITIES:
        s = ok[ok.estimator == q].set_index(key)
        for c in ("pair_nmse", "rank_exact_top_pair", "top5_overlap", "pair_err_in_values"):
            g[f"{q}__{c}"] = s[c]
    for name in P.PAIR_ESTIMATORS:
        s = ok[ok.estimator == name].groupby(key)
        g[f"{name}__pair_nmse"] = s.pair_nmse.mean()
        g[f"{name}__pair_err_in_values"] = s.pair_err_in_values.mean()
        g[f"{name}__top_first"] = s.rank_exact_top_pair.apply(lambda x: float(np.mean(x == 1)))
        g[f"{name}__top5_overlap"] = s.top5_overlap.mean()
        g[f"{name}__n_seeds"] = s.pair_nmse.count()
        g[f"{name}__calls_max"] = s.calls.max()
        g[f"{name}__distinct_max"] = s.distinct.max()
    g = g.reset_index()
    # negligible pairs: no pair error
    for c in [c for c in g.columns if c.endswith("__pair_nmse")]:
        g.loc[g.negligible_pairs, c] = np.nan
    return g


def verdict_row(d: pd.DataFrame, comp: str, rule: str, key: str, floor=P.FLOOR) -> dict:
    a, b = d[f"{comp}__pair_nmse"].to_numpy(float), d[f"{rule}__pair_nmse"].to_numpy(float)
    m = np.isfinite(a) & np.isfinite(b)
    x = P.log_ratio(a[m], b[m], floor)
    med, lo, hi = P.boot_median(x, P.boot_rng(f"{key}|{comp}|{rule}|{floor}"))
    return dict(comparator=comp, rule=rule, floor=floor, games=int(m.sum()), median_log10=med, lo=lo, hi=hi,
                verdict=P.verdict(lo, hi), rule_more_accurate=int((x > 0).sum()), rule_less_accurate=int((x < 0).sum()),
                median_err_comparator=float(np.median(a[m])) if m.any() else np.nan,
                median_err_rule=float(np.median(b[m])) if m.any() else np.nan)


def analyze():
    est, games, meta = load()
    if est.empty:
        raise SystemExit("no unit files")
    os.makedirs(P.RESULTS, exist_ok=True)
    est.to_csv(os.path.join(P.RESULTS, "estimates.csv"), index=False)
    g = per_game(est, games)
    g.to_csv(os.path.join(P.RESULTS, "games.csv"), index=False)
    vrows, srows = [], []
    for (ds, mdl), d in g.groupby(["dataset", "model"], sort=False):
        key = f"{ds}__{mdl}"
        med_err = {c: float(np.nanmedian(d[f"{c}__pair_nmse"])) for c in P.PAIR_ESTIMATORS}
        best = min(med_err, key=lambda c: (med_err[c], c))
        for comp in P.PAIR_ESTIMATORS:
            for rule in P.LIB_QUANTITIES:
                for fl in (P.FLOOR, P.FLOOR_SENS):
                    vrows.append(dict(dataset=ds, model=mdl, in_class=bool(d.in_class.iloc[0]), is_best=comp == best,
                                      **verdict_row(d, comp, rule, key, fl)))
        v = verdict_row(d, best, "pair_index", key)
        vs = verdict_row(d, best, "pair_index", key, P.FLOOR_SENS)
        vsim = verdict_row(d, best, "simpson_raw", key)
        vtrap = verdict_row(d, best, "trapezoid_raw", key)
        nonneg = d[~d.negligible_pairs]
        srows.append(dict(
            dataset=ds, model=mdl, n=int(d.n.iloc[0]), in_class=bool(d.in_class.iloc[0]), games=len(d),
            negligible=int(d.negligible_pairs.sum()), gate_fail=int((~d.gate_ok).sum()),
            budget_fail=int((~d.budget_ok).sum()), budget_min=int(d.budget.min()), budget_max=int(d.budget.max()),
            rule_names=",".join(sorted(d.pair_index_rule.unique())),
            warned=int((d.status != "no_warning").sum()),
            best=best, **{f"medianerr_{c}": med_err[c] for c in P.PAIR_ESTIMATORS},
            err_pair_index=float(np.nanmedian(d["pair_index__pair_nmse"])),
            err_simpson_raw=float(np.nanmedian(d["simpson_raw__pair_nmse"])),
            err_trapezoid_raw=float(np.nanmedian(d["trapezoid_raw__pair_nmse"])),
            max_err_pair_index=float(np.nanmax(d["pair_index__pair_nmse"])),
            max_err_simpson_raw=float(np.nanmax(d["simpson_raw__pair_nmse"])),
            max_err_trapezoid_raw=float(np.nanmax(d["trapezoid_raw__pair_nmse"])),
            exact_pair_index=int((d["pair_index__pair_nmse"] <= P.EXACT_TOL).sum()),
            exact_simpson_raw=int((d["simpson_raw__pair_nmse"] <= P.EXACT_TOL).sum()),
            exact_trapezoid_raw=int((d["trapezoid_raw__pair_nmse"] <= P.EXACT_TOL).sum()),
            med=v["median_log10"], lo=v["lo"], hi=v["hi"], verdict=v["verdict"],
            won=v["rule_more_accurate"], lost=v["rule_less_accurate"],
            verdict_sens=vs["verdict"], med_sens=vs["median_log10"],
            verdict_simpson=vsim["verdict"], med_simpson=vsim["median_log10"],
            verdict_trapezoid=vtrap["verdict"], med_trapezoid=vtrap["median_log10"],
            top_first_rule=float(np.mean(nonneg["pair_index__rank_exact_top_pair"] == 1)),
            top_first_best=float(np.mean(nonneg[f"{best}__top_first"])),
            top5_rule=float(np.median(nonneg["pair_index__top5_overlap"])),
            top5_best=float(np.median(nonneg[f"{best}__top5_overlap"])),
            pair_share=float(np.median(d.pair_share)),
            err_in_values_rule=float(np.nanmedian(nonneg["pair_index__pair_err_in_values"])),
            err_in_values_best=float(np.nanmedian(nonneg[f"{best}__pair_err_in_values"])),
            hybrid_values_nmse=float(np.median(d.hybrid_values_nmse)),
            perm_calls_max=int(d["PermutationSamplingSII__calls_max"].max()),
            comparator_seed_failures=int(sum(3 * len(d) - d[f"{c}__n_seeds"].sum() for c in P.PAIR_ESTIMATORS)),
        ))
    V = pd.DataFrame(vrows)
    S = pd.DataFrame(srows)
    V.to_csv(os.path.join(P.RESULTS, "verdicts.csv"), index=False)
    S.to_csv(os.path.join(P.RESULTS, "settings.csv"), index=False)
    meta.to_csv(os.path.join(P.RESULTS, "units_meta.csv"), index=False)
    write_tex(S)
    write_summary(S, V, meta, est)
    return S, V


def fnum(x, d=2):
    if not np.isfinite(x):
        return "--"
    if x == 0:
        return "0"
    e = int(np.floor(np.log10(abs(x))))
    if -2 <= e <= 2:
        return f"{x:.{max(d - 1 - e, 0)}f}" if e < 1 else f"{x:.0f}" if e >= 2 else f"{x:.1f}"
    m = x / 10 ** e
    return f"${m:.1f}\\cdot10^{{{e}}}$"


def write_tex(S: pd.DataFrame) -> None:
    L = [r"\begin{tabular}{llrlrlrr}", r"\toprule",
         r"Data set & Model & Index & Best comparator & Error & $\log_{10}$ ratio [95\% interval] & Top pair & Pair share \\",
         r"\midrule"]
    prev_in = None
    for r in S.sort_values(["in_class", "model", "n"]).itertuples():
        if prev_in is not None and r.in_class != prev_in:
            L.append(r"\midrule")
        prev_in = r.in_class
        ci = f"{r.med:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]"
        word = {"better": "better", "worse": "worse", "not distinguished": "n.d."}.get(r.verdict, r.verdict)
        L.append(f"{LABEL_DS[r.dataset]} & {LABEL_M[r.model]} & {fnum(r.err_pair_index)} & {SHORT_EST[r.best]} & "
                 f"{fnum(getattr(r, 'medianerr_' + r.best))} & {ci} {word} & "
                 f"{r.top_first_rule:.2f} / {r.top_first_best:.2f} & {fnum(r.pair_share)} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(P.RESULTS, "table_pairs.tex"), "w") as fh:
        fh.write("% Item P (experiments/rev/P_pairs_tabular/analyze.py). Index, Error: median normalised squared\n"
                 "% error over all pairs (library pair index; best shapiq estimator, mean of 3 seeds). Ratio:\n"
                 "% log10(error of the best comparator / error of the pair index), positive = the pair index is\n"
                 "% more accurate; bootstrap 95% interval of the median over 30 games; floor 1e-16. Best comparator\n"
                 "% chosen after the fact. Top pair: fraction of games where the exact strongest pair is ranked\n"
                 "% first (pair index / best comparator). Pair share: median sum I_ij^2 / sum phi_i^2.\n")
        fh.write("\n".join(L) + "\n")


def write_summary(S, V, meta, est) -> None:
    L = ["Item P summary (generated by analyze.py)", ""]
    L.append(f"units: {len(meta)}; library tree hashes: {sorted(meta.live_tree_hash.unique())}; "
             f"shapiq {sorted(meta.shapiq.unique())}")
    if "error" in est:
        L.append(f"failed comparator calls: {int(est.error.notna().sum())}")
    cols = ["dataset", "model", "budget_min", "budget_max", "best", "err_pair_index", "medianerr_KernelSHAPIQ",
            "medianerr_SVARMIQ", "medianerr_PermutationSamplingSII", "med", "lo", "hi", "verdict", "won", "lost",
            "verdict_sens", "med_simpson", "verdict_simpson", "med_trapezoid", "verdict_trapezoid",
            "top_first_rule", "top_first_best", "top5_rule", "top5_best", "pair_share", "err_in_values_rule",
            "err_in_values_best", "warned", "gate_fail", "budget_fail", "negligible", "hybrid_values_nmse"]
    with pd.option_context("display.width", 250, "display.max_columns", 60):
        for ic in (False, True):
            L += ["", "IN CLASS (polynomial)" if ic else "OUTSIDE THE CLASS", ""]
            L.append(S[S.in_class == ic][cols].to_string(index=False))
        L += ["", "polynomial exactness (count of games with pair nmse <= 1e-20; max pair nmse):", ""]
        L.append(S[S.in_class][["dataset", "model", "exact_pair_index", "exact_simpson_raw", "exact_trapezoid_raw",
                                "max_err_pair_index", "max_err_simpson_raw", "max_err_trapezoid_raw"]].to_string(index=False))
        L += ["", "verdicts against each named comparator (pair index, floor 1e-16):", ""]
        v = V[(V.rule == "pair_index") & (V.floor == P.FLOOR)]
        L.append(v[["dataset", "model", "comparator", "is_best", "median_log10", "lo", "hi", "verdict"]].to_string(index=False))
    with open(os.path.join(P.RESULTS, "summary.txt"), "w") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    analyze()
    print(open(os.path.join(P.RESULTS, "summary.txt")).read())
