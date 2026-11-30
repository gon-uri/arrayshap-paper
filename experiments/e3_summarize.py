#!/usr/bin/env python
"""Summarise the E3 black-box run: merge the checkpoints, E2's tables, plus the E3 tables/figures.

    python e3_summarize.py [results_dir]        # default: results/e3

Writes into the results directory
    all_rows.csv        every (game, method, budget, seed) row
    games.csv           one row per game: exact values, ground-truth checks, interaction spectrum
    cells.csv           per (dataset, model, budget, method): median nmse, bootstrap 95% interval (E2)
    paired.csv          per (dataset, model, rule, baseline): paired comparison at the rule's budget (E2)
    calls_to_target.csv per (dataset, model, method, target): evaluations needed
    summary.md          markdown tables
    error_vs_evals_<dataset>.png   one figure per dataset, one panel per model

All statistics are E2's (imported from e2_summarize): seeds averaged within an instance, medians and
percentile-bootstrap intervals over instances, exactness floor 1e-16 applied to both sides of every
comparison, sign tests (Holm within a rule in the headline table), degenerate-regime markers.
Budgets: the rule budgets (each rule's own count) and the grid 5n, 10n, 20n, 40n, 100n, 200n
(tags "grid:<k>n"); a baseline budget equal to a rule budget and a grid budget carries both tags.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e2_summarize as S  # noqa: E402

FLOOR = S.FLOOR
RULES = S.RULES
TARGETS = (1e-2, 1e-3, 1e-4, 1e-6)
MODEL_ORDER = ["poly2", "poly3", "mlp", "knn", "svm"]
MODEL_LABEL = {"poly2": "poly2 (order ≤ 2)", "poly3": "poly3 (order ≤ 3)", "mlp": "MLP 64-64",
               "knn": "k-NN, k = 10", "svm": "RBF SVM"}
POLY_DEGREE = {"poly2": 2, "poly3": 3}


def rule_order(method: str) -> int:
    if method.startswith("hermite("):
        a, b = (int(c) for c in method[8:-1].split(","))
        return a + b
    return 4 if method in ("simpson_oa", "hybrid", "ffd_rd") else -1


def load_games(out_dir: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(out_dir, "gameinfo", "*.csv")))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def model_key(m):
    return MODEL_ORDER.index(m) if m in MODEL_ORDER else 99


# =========================================================================== curves and calls-to-target
def curves(pi: pd.DataFrame) -> pd.DataFrame:
    """Per (dataset, model, method, budget tag): median budget, median / quartiles of the
    seed-averaged nmse over instances (nmse clipped at the floor)."""
    d = pi.assign(c=np.maximum(pi.nmse, FLOOR))
    g = d.groupby(["dataset", "n", "model", "method", "kind", "budget_tag"])
    out = g.agg(budget=("budget", "median"), med=("c", "median"), q25=("c", lambda s: s.quantile(0.25)),
                q75=("c", lambda s: s.quantile(0.75)), n_inst=("instance", "nunique")).reset_index()
    return out.sort_values(["dataset", "model", "method", "budget"])


MAX_DECADES_PER_DOUBLING = 1.5      # steeper drops between two measured budgets are not interpolated


def calls_to(b: np.ndarray, m: np.ndarray, tau: float, interpolate: bool):
    """First crossing of tau by the median curve m over budgets b (ascending).

    Returns (calls, qualifier, bracket_lo): calls is the budget, or the log-log interpolated
    crossing; bracket_lo the last measured budget above tau (nan if none).  Qualifiers:
    ''  measured exactly at b[0] or interpolated on a smooth segment,
    '≤' reached already at the smallest measured budget,
    '>' not reached up to the largest (calls = nan),
    '(]' the crossing lies in the bracket (bracket_lo, calls] and is NOT interpolated, because the
         segment is a regime change: the lower end of the segment is at the exactness floor or the
         drop is steeper than MAX_DECADES_PER_DOUBLING decades per doubling of the budget (e.g. a
         regression baseline jumping from under-determined to exact); calls = the measured b_j.
    """
    hit = np.nonzero(m <= tau)[0]
    if not len(hit):
        return np.nan, ">", np.nan
    j = hit[0]
    if j == 0:
        return float(b[0]), ("≤" if (interpolate and len(b) > 1) else ""), np.nan
    if not interpolate:
        return float(b[j]), "", float(b[j - 1])
    lb0, lb1, lm0, lm1 = np.log(b[j - 1]), np.log(b[j]), np.log(m[j - 1]), np.log(m[j])
    decades_per_doubling = (np.log10(m[j - 1]) - np.log10(m[j])) / max(np.log2(b[j] / b[j - 1]), 1e-12)
    if m[j] <= FLOOR or m[j - 1] <= FLOOR or decades_per_doubling > MAX_DECADES_PER_DOUBLING:
        return float(b[j]), "(]", float(b[j - 1])
    if lm1 == lm0:
        return float(b[j]), "", float(b[j - 1])
    return float(np.exp(lb0 + (np.log(tau) - lm0) * (lb1 - lb0) / (lm1 - lm0))), "", float(b[j - 1])


def calls_table(cv: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ds, n, model, method, kind), g in cv.groupby(["dataset", "n", "model", "method", "kind"]):
        g = g.drop_duplicates("budget").sort_values("budget")
        b, m = g.budget.values.astype(float), g.med.values
        for tau in TARGETS:
            if kind == "baseline":
                v, q, lo = calls_to(b, m, tau, True)
            else:
                v, q, lo = ((float(b[0]), "", np.nan) if m[0] <= tau else (np.nan, "not reached", np.nan))
            hit = np.nonzero(m <= tau)[0]
            rows.append(dict(dataset=ds, n=n, model=model, method=method, kind=kind, target=tau, calls=v,
                             qualifier=q, interpolated=int(kind == "baseline" and q == "" and np.isfinite(lo)),
                             bracket_lo=lo, bracket_hi=float(b[hit[0]]) if len(hit) else np.nan,
                             max_budget=float(b.max()), min_median_nmse=float(m.min())))
    return pd.DataFrame(rows)


def fmt_calls(r) -> str:
    if r is None:
        return ""
    if not np.isfinite(r.calls):
        return f"> {r.max_budget:.0f}" if r.qualifier == ">" else "–"
    if r.qualifier == "(]":
        return f"({r.bracket_lo:.0f}, {r.calls:.0f}]"
    return f"{r.qualifier}{r.calls:.0f}"


# =========================================================================== markdown
def md(header, rows):
    return S.md_table(header, rows)


def write_markdown(out_dir, df, games, pi, cells, paired, fixed, ct, bad_files) -> str:
    L = []
    ngames = df.groupby(["dataset", "model", "instance"]).ngroups
    per_cell = df.groupby(["dataset", "model"]).instance.nunique()
    L.append("# E3 black-box block — summary\n")
    L.append(f"{ngames} games, {len(df)} rows, {df.dataset.nunique()} datasets, {df.model.nunique()} models, "
             + (f"{per_cell.max()}" if per_cell.min() == per_cell.max() else f"{per_cell.min()} to {per_cell.max()}")
             + " instances per cell. Reference Shapley values: full enumeration of the 2^n coalitions.\n")
    st = S.run_state(out_dir, df)
    L.append((f"Run complete: **{'yes' if st['complete'] else 'NO'}** — the DONE marker covers {st['covered']} games; "
              f"{st['found']} checkpoints were read.\n") if st["done"] else
             f"Run complete: **NO** (no DONE marker; partial results from {st['found']} checkpoints).\n")
    if bad_files:
        L.append(f"**Unreadable checkpoints, left out:** {', '.join(bad_files)}.\n")
    cfg = {}
    try:
        cfg = json.load(open(os.path.join(out_dir, "run_config.json")))
    except Exception:  # noqa: BLE001
        pass
    L.append("Games: v(S) = mean over 20 background rows of f(x_S, b_notS) (E2's split, explained rows and background "
             "rows). The model is evaluated once on all 2^n coalitions; every method is served from that table through "
             "E2's counting wrapper, so it is charged once per DISTINCT coalition, and the `seconds` of a row is the "
             "method's own overhead (a coalition costs a table lookup). Exact values: marginal-contribution formula, "
             "checked against the Moebius (dividend) formula (must agree to 1e-10 relative; Walsh formula recorded too). "
             f"Code {cfg.get('code', '?')}, models {cfg.get('model_spec', '?')}, frozen shapcub {cfg.get('shapcub_snapshot', '?')}.\n")
    L.append("Statistics as in E2: nmse = ‖estimate − exact‖² / ‖exact‖², seeds averaged within an instance, medians "
             "and percentile-bootstrap 95% intervals over instances, nmse below 1e-16 is *exact* and both sides of a "
             "comparison are clipped there (≥ / ≤ mark a bound), log10 ratio = log10(nmse baseline / nmse rule), "
             "positive = rule more accurate; best baseline = lowest median nmse in the cell at that budget (an oracle "
             "choice favouring the baselines)"
             + (f"; fixed baseline = **{fixed}** (lowest mean rank over all cells)" if fixed else "")
             + ". Markers: † under-determined fit, ‡ a non-zero player estimated as exactly 0 on half of the "
             "instances or more, § paired KernelSHAP at ≤ 2n + 2 coalitions; kept in every statistic.\n")
    if cfg.get("shapleig"):
        L.append(f"*{cfg['shapleig']}*\n")

    # ---- 1. correctness on the polynomial models
    L.append("## 1. Correctness check: rules on the polynomial models\n")
    L.append("poly2 / poly3 games have interaction order ≤ 2 / ≤ 3 by construction, so every rule whose order of "
             "exactness (hermite(a,b): a + b; simpson_oa, hybrid, ffd_rd: 4) is at least the degree must be exact "
             "(nmse < 1e-16). 'numerical order' = largest dividend size with non-negligible mass in the table "
             "(Moebius transform; see games.csv).\n")
    poly = df[df.model.isin(POLY_DEGREE) & (df.kind != "baseline")]
    if len(poly):
        rows = []
        for (ds, n, model, method), g in poly.groupby(["dataset", "n", "model", "method"]):
            deg, ro = POLY_DEGREE[model], rule_order(method)
            v = g[g.valid]
            pred = ro >= deg
            nex = int((v.nmse < FLOOR).sum())
            skipped = int(g.status.str.startswith("skipped").sum())
            if pred:
                verdict = "PASS" if (len(v) and nex == len(v) and len(v) + skipped == len(g)) else "**FAIL**"
            else:
                verdict = "not predicted exact"
            gi = games[(games.dataset == ds) & (games.model == model)] if len(games) else games
            rows.append([ds, n, model, method, ro, "yes" if pred else "no", len(g), skipped, nex,
                         S.sci(v.nmse.max()) if len(v) else "–", S.sci(v.nmse.median()) if len(v) else "–",
                         (f"{int(gi.max_order.max())}" if len(gi) else "–"), verdict])
        rows.sort(key=lambda r: (r[1], model_key(r[2]), RULES.index(r[3])))
        L.append(md(["dataset", "n", "model", "rule", "rule order", "predicted exact", "games", "skipped",
                     "exact (< 1e-16)", "max nmse", "median nmse", "numerical order (max)", "verdict"], rows))
        L.append("")
    else:
        L.append("No polynomial model in this run.\n")

    # ---- 2. headline
    L.append("## 2. Each rule against the best baseline of its cell, at the rule's own budget\n")
    best = paired[paired.is_best] if len(paired) else paired
    for rule in RULES if len(best) else []:
        b = best[best.rule == rule].copy()
        if b.empty:
            continue
        b["mk"] = b.model.map(model_key)
        b = b.sort_values(["n", "mk"])
        fx = paired[paired.is_fixed & (paired.rule == rule)].set_index(["dataset", "model"])
        L.append(f"### {rule}\n")
        rows = []
        for r in b.itertuples():
            f = fx.loc[(r.dataset, r.model)] if (r.dataset, r.model) in fx.index else None
            one = f"{r.seed0_median_log10_ratio:+.2f}" if np.isfinite(r.seed0_median_log10_ratio) else "–"
            rows.append([r.dataset, r.n, r.model, S.budget_str(r.budget_min, r.budget_max), r.n_pairs, S.rule_cell(r),
                         r.baseline.replace("best: ", "") + r.base_flags, S.sci(r.base_median_nmse),
                         S.fmt_ratio(r, "sign_p_holm"), one, S.fmt_short(f), r.incomplete or ""])
        L.append(md(["dataset", "n", "model", "budget", "instances", "rule median nmse", "best baseline",
                     "its median nmse", "log10 ratio [95% CI]; won, tied, lost; Holm-adjusted sign-test p",
                     "ratio with one seed", f"against the fixed baseline ({fixed})", "baselines missing"], rows))
        L.append("")

    # ---- 3. calls to target
    L.append("## 3. Evaluations needed to reach a target accuracy\n")
    L.append("Smallest budget at which the method's median nmse over instances is at most the target. Budget = the "
             "REQUESTED number of distinct coalitions (E2's convention; the permutation samplers actually use 0.73–0.94 "
             "of it, see section 7, so their entries are conservative). Baselines: their median curve over all measured "
             "budgets (rule budgets and grid), first crossing. On a smooth segment (both ends above the 1e-16 floor and a "
             f"drop of at most {MAX_DECADES_PER_DOUBLING} decades per doubling of the budget) the crossing is log-log "
             "interpolated between the last budget above and the first below the target. Across a regime change (a jump to "
             "exactness, or a steeper drop, e.g. a regression baseline passing from under-determined to exact) nothing "
             "is interpolated and the entry is the measured bracket '(a, b]': not reached at a, reached at b. "
             "'≤ b' = already reached at the smallest measured budget, '> b' = not reached up to the largest. "
             "'best baseline' ranks by the reported value (for a bracket, its measured upper end b). "
             "Rules: their own count if their median reaches the target, '–' otherwise. "
             "Medians of the seed-averaged nmse, clipped at 1e-16. calls_to_target.csv gives the bracket of every entry.\n")
    if len(ct):
        cells_ = ct[["dataset", "n", "model"]].drop_duplicates().assign(mk=lambda d: d.model.map(model_key)).sort_values(["n", "mk"])
        for c in cells_.itertuples():
            g = ct[(ct.dataset == c.dataset) & (ct.model == c.model)]
            L.append(f"### {c.dataset} (n = {c.n}), {c.model}\n")
            methods = [m for m in RULES if m in set(g.method)] + sorted(set(g[g.kind == "baseline"].method))
            rows = []
            for m in methods + ["best baseline"]:
                row = [m]
                for tau in TARGETS:
                    if m == "best baseline":
                        x = g[(g.kind == "baseline") & (g.target == tau) & np.isfinite(g.calls)]
                        row.append(f"{fmt_calls(x.sort_values('calls').iloc[0])} ({x.sort_values('calls').iloc[0].method})"
                                   if len(x) else "> all")
                    else:
                        x = g[(g.method == m) & (g.target == tau)]
                        row.append(fmt_calls(x.iloc[0]) if len(x) else "")
                rows.append(row)
            L.append(md(["method"] + [f"nmse ≤ {t:.0e}" for t in TARGETS], rows))
            L.append("")

    # ---- 4. interaction spectrum
    L.append("## 4. Interaction spectrum of the games\n")
    L.append("From the full table of each game. Dividend spectrum: the Shapley vector splits by dividend size, "
             "φ = Σ_k φ⁽ᵏ⁾ with φ⁽ᵏ⁾_i = Σ_{T∋i, |T|=k} m(T)/k (m = Harsanyi dividends, fast Moebius transform); "
             "share_k = ‖φ⁽ᵏ⁾‖² / Σ_j ‖φ⁽ʲ⁾‖² (ignores cancellation between orders). "
             "tail>k = ‖Σ_{j>k} φ⁽ʲ⁾‖² / ‖φ‖², the nmse of truncating the game at order k, i.e. the error that a rule exact "
             "to order k cannot avoid in the worst case of its weights (it can exceed 1 when orders cancel). Walsh: "
             "share of the squared odd-order Fourier coefficients (the only ones entering the Shapley value) at order 1 / 3 / ≥ 5. "
             "Medians over the instances of the cell (games with ‖φ‖² < 1e-12 left out).\n")
    if len(games):
        g0 = games[games.small_norm == 0] if "small_norm" in games else games
        rows = []
        keys = g0[["dataset", "n", "model"]].drop_duplicates().assign(mk=lambda d: d.model.map(model_key)).sort_values(["n", "mk"])
        for c in keys.itertuples():
            g = g0[(g0.dataset == c.dataset) & (g0.model == c.model)]
            med = g.median(numeric_only=True)
            rows.append([c.dataset, c.n, c.model, len(g)]
                        + [f"{100 * med[f'div_share_{k}']:.1f}%" for k in ("1", "2", "3", "4", "5", "ge6")]
                        + [S.sci(med[f"tail_gt{k}"]) for k in (1, 2, 3, 4)]
                        + [f"{100 * med['walsh_odd_share_1']:.1f}%", f"{100 * med['walsh_odd_share_3']:.1f}%",
                           f"{100 * (med['walsh_odd_share_5'] + med['walsh_odd_share_ge7']):.1f}%",
                           f"{med['max_order']:.0f}"])
        L.append(md(["dataset", "n", "model", "games", "share 1", "share 2", "share 3", "share 4", "share 5", "share ≥6",
                     "tail>1", "tail>2", "tail>3", "tail>4", "Walsh odd 1", "Walsh odd 3", "Walsh odd ≥5",
                     "numerical order"], rows))
        L.append("")

    # ---- 5. every method in every cell (E2 section 2)
    L.append("## 5. Median nmse of every method, per (dataset, model, budget)\n")
    order = (cells[["dataset", "n", "model"]].drop_duplicates().assign(mk=lambda d: d.model.map(model_key))
             .sort_values(["n", "mk"]))
    for c in order.itertuples():
        g = cells[(cells.dataset == c.dataset) & (cells.model == c.model)]
        tags = g.groupby("budget_tag").budget_min.min().sort_values().index.tolist()
        L.append(f"### {c.dataset} (n = {c.n}), {c.model}\n")
        header = ["method"] + [f"{t} ({S.budget_str(g[g.budget_tag == t].budget_min.min(), g[g.budget_tag == t].budget_max.max())})"
                               for t in tags]
        methods = [m for m in RULES if m in set(g.method)] + sorted(set(g[g.kind == "baseline"].method))
        rows = [[m] + [S.fmt_cell(x.iloc[0]) if len(x := g[(g.method == m) & (g.budget_tag == t)]) else "" for t in tags]
                for m in methods]
        L.append(md(header, rows))
        L.append("")

    # ---- 6. paired comparisons (E2 section 3)
    L.append("## 6. Paired comparison of each rule with every baseline (at the rule's budget)\n")
    for c in order.itertuples() if len(paired) else []:
        g = paired[(paired.dataset == c.dataset) & (paired.model == c.model)]
        if g.empty:
            continue
        rules = [r for r in RULES if r in set(g.rule)]
        L.append(f"### {c.dataset} (n = {c.n}), {c.model}\n")
        plain = g[~g.is_best & ~g.is_fixed & (g.baseline != "ffd_rd (own budget)")]
        rows = []
        for b in sorted(set(plain.baseline)) + ["best"]:
            row = [b]
            for r in rules:
                x = g[(g.rule == r) & (g.is_best if b == "best" else ((g.baseline == b) & ~g.is_best & ~g.is_fixed))]
                if len(x):
                    x0 = x.iloc[0]
                    row.append(f"**{x0.baseline.replace('best: ', '')}**{x0.base_flags}: {S.fmt_ratio(x0)}" if b == "best"
                               else S.fmt_ratio(x0) + x0.base_flags)
                else:
                    row.append("")
            rows.append(row)
        L.append(md(["baseline"] + rules, rows))
        L.append("")

    # ---- 7. diagnostics
    L.append("## 7. Run diagnostics\n")
    stt = df.assign(status=df.status.str.replace(r"\(.*\)", "", regex=True).str.slice(0, 60)).groupby(["kind", "status"]).size().reset_index(name="rows")
    L.append(md(["kind", "status", "rows"], stt.values.tolist()))
    L.append("")
    sk = df[df.status.str.startswith("skipped:evaluations")].groupby(["dataset", "n", "method", "status"]).agg(
        games=("instance", "size"), lo=("budget", "min"), hi=("budget", "max")).reset_index()
    L.append(("Rules skipped (count above a quarter of 2^n):\n\n" + md(["dataset", "n", "rule", "reason", "games", "count"],
              [[r.dataset, r.n, r.method, r.status, r.games, S.budget_str(r.lo, r.hi)] for r in sk.itertuples()]) + "\n")
             if len(sk) else "Rules skipped: none.\n")
    bad = df[df.status.map(lambda s: s.startswith(("timeout", "error", "skipped:timeout")))]
    if len(bad):
        b = bad.assign(status=bad.status.str.slice(0, 80)).groupby(["dataset", "model", "method", "status"]).size().reset_index(name="rows")
        L.append("Failed calls:\n\n" + md(["dataset", "model", "method", "status", "rows"], b.values.tolist()) + "\n")
    else:
        L.append("Failed calls: none.\n")
    v = df[df.valid & (df.kind == "baseline")]
    if len(v):
        e = S.explode_tags(v)
        deg = e.groupby(["dataset", "n", "method", "budget_tag"]).agg(
            lo=("budget", "min"), hi=("budget", "max"), under=("underdetermined", lambda s: float((s == 1).mean())),
            n_zero=("n_zero", "median"), nmse=("nmse", "median")).reset_index()
        deg = deg[(deg.under > 0) | (deg.n_zero > 0)]
        if len(deg):
            agg = deg.groupby(["method"]).agg(cells=("budget_tag", "size"), max_budget=("hi", "max")).reset_index()
            L.append("Degenerate baseline regimes (under-determined fit or players set to exactly 0; kept, marked † / ‡), "
                     "number of (dataset, budget) cells and the largest budget concerned:\n\n"
                     + md(["method", "cells", "largest budget"], agg.values.tolist()) + "\n")
        fid = v.assign(frac=v.n_distinct / v.budget).groupby("method").agg(
            calls=("frac", "size"), min_fraction=("frac", "min"), mean_fraction=("frac", "mean"),
            total_seconds=("seconds", "sum"), max_seconds=("seconds", "max")).reset_index()
        L.append("Budget fidelity (distinct coalitions used / requested) and method overhead time:\n\n"
                 + md(["method", "calls", "min used/requested", "mean used/requested", "total seconds", "max seconds"],
                      [[r.method, r.calls, f"{r.min_fraction:.3f}", f"{r.mean_fraction:.3f}", f"{r.total_seconds:.1f}",
                        f"{r.max_seconds:.2f}"] for r in fid.itertuples()]) + "\n")
        blow = v[v.nmse > 1e3].groupby(["method", "budget_tag"]).size().reset_index(name="rows")
        L.append(("Baseline calls with nmse > 1e3 (kept):\n\n" + md(["method", "budget of", "rows"], blow.values.tolist()) + "\n")
                 if len(blow) else "Baseline calls with nmse > 1e3: none.\n")
    if len(games):
        gg = games.groupby(["dataset", "n", "model"]).agg(
            games=("instance", "size"), gt=("gt_rel_diff", "max"), gtw=("gt_rel_diff_walsh", "max"),
            eff=("efficiency_rel", "max"), enum_med=("enum_seconds", lambda s: s[s > 0].median() if (s > 0).any() else np.nan),
            enum_max=("enum_seconds", "max"), cached=("table_cached", "sum"), small=("small_norm", "sum"),
            active=("n_active", "median")).reset_index()
        gg["mk"] = gg.model.map(model_key)
        gg = gg.sort_values(["n", "mk"])
        L.append("Ground truth and enumeration per cell (relative distances, max over games; enumeration seconds on one "
                 "core, games whose table was reloaded from the cache count 0):\n\n"
                 + md(["dataset", "n", "model", "games", "direct vs Moebius", "direct vs Walsh", "efficiency",
                       "enumeration s (median / max)", "tables from cache", "games with ‖φ‖² < 1e-12", "active players (median)"],
                      [[r.dataset, r.n, r.model, r.games, S.sci(r.gt), S.sci(r.gtw), S.sci(r.eff),
                        f"{r.enum_med:.1f} / {r.enum_max:.1f}" if np.isfinite(r.enum_med) else "–", int(r.cached),
                        int(r.small), f"{r.active:.0f}"] for r in gg.itertuples()]) + "\n")
        strict = (games[~(games.gt_ok.astype(bool) & games.eff_ok.astype(bool))] if {"gt_ok", "eff_ok"} <= set(games)
                  else games.iloc[:0])
        L.append((f"**{len(strict)} game(s) missed the strict ground-truth check** (direct vs Moebius > 1e-10 relative or "
                  "efficiency > 1e-10); they are kept, because the direct formula is the reference and they are within the "
                  "refusal bound 1e-6: " + ", ".join(f"{r.dataset} {r.model} i{r.instance} ({r.gt_rel_diff:.1e})"
                                                     for r in strict.itertuples()) + ".\n")
                 if len(strict) else "Strict ground-truth check (1e-10 relative): passed by every game.\n")
        if "bg_rows_equal_x" in games:
            dup = games[games.bg_rows_equal_x > 0]
            L.append(("Games whose explained row also occurs among its background rows (duplicate rows in the data; that "
                      "background term is the constant f(x), which scales all Shapley values by (20 − k)/20 and leaves nmse "
                      "unchanged; E2 used the same rows): "
                      + ", ".join(f"{r.dataset} {r.model} i{r.instance} (k = {int(r.bg_rows_equal_x)})" for r in dup.itertuples())
                      + ".\n") if len(dup) else "No explained row occurs among its background rows.\n")
    ipath = os.path.join(out_dir, "model_info.csv")
    if os.path.exists(ipath):
        info = pd.read_csv(ipath)
        info = info[info.dataset.isin(df.dataset.unique()) & info.model.isin(df.model.unique())].copy()
        info["mk"] = info.model.map(model_key)
        rows = []
        for r in info.sort_values(["n", "mk"]).itertuples():
            perf = (f"acc {r.train_accuracy:.3f} / {r.test_accuracy:.3f}, AUC {r.train_auc:.3f} / {r.test_auc:.3f}"
                    if r.task == "classification" else f"R² {r.train_r2:.3f} / {r.test_r2:.3f}")
            rows.append([r.dataset, r.n, r.model, r.task, int(r.n_train),
                         f"{int(r.n_support)}" if "n_support" in info and np.isfinite(r.n_support) else "–",
                         perf, r.fit_warnings if isinstance(r.fit_warnings, str) else ""])
        L.append("Models (train / held-out). They are not tuned; they are the objects being explained, so overfitting "
                 "(train ≫ held-out) or a ConvergenceWarning (the MLP stopped at max_iter = 500 without converging) is "
                 "reported, not corrected:\n\n" + md(["dataset", "n", "model", "task", "training rows", "support vectors",
                                                        "performance (train / held-out)", "fit warnings"], rows) + "\n")
    text = "\n".join(L)
    with open(os.path.join(out_dir, "summary.md"), "w") as fh:
        fh.write(text)
    return text


# =========================================================================== figures
BASELINE_COLOURS = {          # reference categorical palette (dataviz skill), fixed order, at most 8 hues
    "KernelSHAP": "#2a78d6", "LeverageSHAP": "#eb6834", "kADDSHAP-2": "#1baf7a", "kADDSHAP-3": "#eda100",
    "PolySHAP-3": "#e87ba4", "OddSHAP-eta": "#008300", "PermutationAntithetic": "#6250d6", "SVARM": "#e34948",
}
RULE_MARKERS = {"hermite(1,1)": "o", "hermite(2,1)": "s", "hermite(2,2)": "D", "hermite(3,2)": "^",
                "simpson_oa": "v", "hybrid": "P", "ffd_rd": "X"}


def figures(out_dir: str, cv: pd.DataFrame, complete: bool) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid, surface, other = "#0b0b0b", "#52514e", "#e4e3de", "#fcfcfb", "#b9b8b1"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": grid})
    paths = []
    show_floor = 10 ** -18           # values below are drawn at this height
    show_top = 10.0                  # values above (absurd baseline fits) are drawn at the top edge
    for ds, d in cv.groupby("dataset"):
        n = int(d.n.iloc[0])
        models = sorted(d.model.unique(), key=model_key)
        fig, axes = plt.subplots(1, len(models), figsize=(3.6 * len(models) + 3.2, 4.0), sharey=False,
                                 facecolor=surface, constrained_layout=True)
        axes = np.atleast_1d(axes)
        for ax, model in zip(axes, models):
            ax.set_facecolor(surface)
            g = d[d.model == model]
            for name in sorted(set(g[g.kind == "baseline"].method)):
                c = g[(g.method == name)].drop_duplicates("budget").sort_values("budget")
                y, lo, hi = (np.clip(c[k].values, show_floor, show_top) for k in ("med", "q25", "q75"))
                col = BASELINE_COLOURS.get(name)
                if col is None:            # the other configurations: thin grey, no band
                    ax.plot(c.budget, y, color=other, lw=0.8, zorder=1)
                    continue
                ax.fill_between(c.budget, lo, hi, color=col, alpha=0.12, lw=0, zorder=1)
                ax.plot(c.budget, y, color=col, lw=1.6, zorder=2, label=name)
            for rule, mk in RULE_MARKERS.items():
                r = g[(g.method == rule) & (g.budget_tag == rule)]
                if r.empty:
                    continue
                r = r.iloc[0]
                y = min(max(r.med, show_floor), show_top)
                ax.errorbar([r.budget], [y], yerr=[[y - min(max(r.q25, show_floor), show_top)],
                                                   [min(max(r.q75, show_floor), show_top) - y]],
                            fmt=mk, ms=6.5, color=ink, mfc=ink, mec=surface, mew=1.0, elinewidth=0.8, capsize=0, zorder=4,
                            label=rule if model == models[0] else None)
            if g.q25.min() <= FLOOR:
                ax.axhline(FLOOR, color=ink2, lw=0.7, ls=(0, (3, 3)), zorder=0)
                ax.text(0.02, FLOOR * 3, "exact (nmse 1e-16)", transform=ax.get_yaxis_transform(), color=ink2,
                        fontsize=7, va="bottom")
            ax.set_xscale("log")
            ax.set_yscale("log")
            lowest = np.clip(g.q25.min(), show_floor, show_top)
            ax.set_ylim(show_floor / 5 if lowest <= FLOOR else lowest / 5, show_top * 1.5)
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.xaxis.set_major_formatter(matplotlib.ticker.LogFormatterMathtext())
            ax.grid(True, which="major", color=grid, lw=0.6)
            ax.set_title(MODEL_LABEL.get(model, model), loc="left", color=ink, fontsize=9, fontweight="bold")
            ax.set_xlabel("budget (requested distinct coalitions)", color=ink2)
            ax.tick_params(colors=ink2, length=2)
            for s in ax.spines.values():
                s.set_visible(False)
        axes[0].set_ylabel("nmse", color=ink2)
        h, lab = [], []
        for ax in axes:
            for hh, ll in zip(*ax.get_legend_handles_labels()):
                if ll not in lab:
                    h.append(hh)
                    lab.append(ll)
        h.append(plt.Line2D([], [], color=other, lw=0.8))
        lab.append("other baselines (kADD-2 unpaired, OddSHAP η=10 and η=5, RegressionMSR, Permutation)")
        fig.legend(h, lab, loc="outside right center", frameon=False, fontsize=7.5, labelcolor=ink2)
        import textwrap

        fig.suptitle(textwrap.fill(f"{ds.replace('_', ' ')} (n = {n}): error versus budget"
                     + ("   [PARTIAL RUN]" if not complete else "")
                     + ".  Baselines: median over instances (seed-averaged), band = quartiles.  Rules: black markers at their own "
                     "count (whiskers: quartiles).  nmse below 1e-18 drawn at 1e-18, above 10 at the top edge.  "
                     "Each panel has its own y-range.", width=int(14 * fig.get_figwidth())),
                     x=0.01, ha="left", color=ink2, fontsize=8.5)
        p = os.path.join(out_dir, f"error_vs_evals_{ds}.png")
        fig.savefig(p, dpi=170, facecolor=surface)
        plt.close(fig)
        paths.append(p)
    return paths


# =========================================================================== entry point
def summarize(out_dir: str) -> dict:
    out_dir = os.path.abspath(out_dir)
    rng = np.random.default_rng(12345)
    df, bad = S.load_rows(out_dir)
    df.drop(columns=["valid"]).to_csv(os.path.join(out_dir, "all_rows.csv"), index=False)
    games = load_games(out_dir)
    if len(games):
        games.to_csv(os.path.join(out_dir, "games.csv"), index=False)
    pi = S.per_instance(df)
    att = S.attempted(df)
    cells = S.cell_table(pi, att, rng)
    paired, fixed = S.paired_table(pi, att, rng)
    cv = curves(pi)
    ct = calls_table(cv)
    cells.to_csv(os.path.join(out_dir, "cells.csv"), index=False)
    paired.to_csv(os.path.join(out_dir, "paired.csv"), index=False)
    ct.to_csv(os.path.join(out_dir, "calls_to_target.csv"), index=False)
    write_markdown(out_dir, df, games, pi, cells, paired, fixed, ct, bad)
    figs = figures(out_dir, cv, S.run_state(out_dir, df)["complete"])
    print(f"[e3_summarize] {len(df)} rows from {df.groupby(['dataset', 'model', 'instance']).ngroups} games -> "
          f"{out_dir}/summary.md, all_rows.csv, games.csv, cells.csv, paired.csv, calls_to_target.csv, "
          f"{', '.join(os.path.basename(f) for f in figs)}" + (f" | unreadable: {bad}" if bad else ""), flush=True)
    return dict(rows=len(df), cells=cells, paired=paired, fixed=fixed, calls=ct, unreadable=bad)


if __name__ == "__main__":
    summarize(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results", "e3"))
