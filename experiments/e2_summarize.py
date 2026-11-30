#!/usr/bin/env python
"""Summarise the E2 regime-map run: merge the per-game checkpoints, tables, one figure.

    python e2_summarize.py [results_dir]        # default: results/e2

Writes into the results directory
    all_rows.csv        every (game, method, budget, seed) row
    cells.csv           per (dataset, model, budget, method): median nmse, bootstrap 95% interval
    paired.csv          per (dataset, model, rule, baseline): paired comparison at the rule's budget
    summary.md          the same as markdown tables, plus run diagnostics
    regime_map.png      datasets (by n) x models (by order bound), three panels

Conventions.  Seeds are averaged within an instance first (arithmetic mean of nmse); all
statistics are then over instances.  Intervals are percentile bootstrap intervals (2000 resamples
of the instances).

Numerical floor.  An nmse below FLOOR = 1e-16 (relative error 1e-8) is "exact": rules that are
exact land at 1e-33 .. 1e-27, regressions that are exact up to conditioning at 1e-31 .. 1e-20,
and no method that is not exact on a game was seen below 6e-10.  The floor is applied to BOTH
sides of every comparison: nmse is clipped at the floor, every pair of instances stays in the
ratio, win-fraction and sign-test statistics, a pair with both sides below the floor is a tie,
and a ratio against a clipped value is a bound.  The summary lists the headline cells whose
ratio changes when the floor is moved to 1e-20 or 1e-12.

Ratios are log10(nmse baseline / nmse rule), so positive numbers mean that the rule is more
accurate.  The "best baseline" of a cell is the baseline with the lowest median nmse at that
budget, chosen per cell on the same instances it is then compared on - a selection that favours
the baseline.  The "fixed baseline" is ONE configuration chosen once for the whole table (lowest
mean rank over all cells among the baselines that run at every n).
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FLOOR = 1e-16
SENSITIVITY_FLOORS = (1e-20, 1e-12)
N_BOOT = 2000
RULES = ["hermite(1,1)", "hermite(2,1)", "hermite(2,2)", "hermite(3,2)", "simpson_oa", "hybrid", "ffd_rd"]
MODEL_LABEL = {"xgb2": "boosting d2", "xgb3": "boosting d3", "xgb4": "boosting d4", "xgb6": "boosting d6",
               "rf": "forest d8"}
SHORT = {"KernelSHAP": "Kernel", "LeverageSHAP": "Leverage", "kADDSHAP-2": "kADD-2", "kADDSHAP-2-unpaired": "kADD-2 unp.",
         "kADDSHAP-3": "kADD-3", "PolySHAP-3": "Poly-3", "OddSHAP": "OddSHAP", "OddSHAP-eta": "OddSHAP-η",
         "OddSHAP-eta5": "OddSHAP η5", "RegressionMSR": "RegrMSR", "Permutation": "Perm.",
         "PermutationAntithetic": "Perm. antith.", "SVARM": "SVARM"}
NEW_COLUMNS = {"n_active": np.nan, "n_features_used": np.nan, "n_terms": np.nan, "underdetermined": np.nan,
               "n_zero": np.nan, "warnings": ""}
PAIRED_COLUMNS = ["dataset", "n", "model", "realised_order", "rule", "budget_min", "budget_max", "baseline", "is_best",
                  "is_fixed", "n_pairs", "n_rule_exact", "n_base_exact", "n_both_exact", "median_log10_ratio", "ci_lo",
                  "ci_hi", "bound", "frac_won", "frac_tied", "frac_lost", "sign_p", "sign_p_holm", "rule_median_nmse",
                  "base_median_nmse", "base_flags", "n_available", "n_rule", "incomplete", "seed0_median_log10_ratio",
                  "base_budget_min", "base_budget_max"] + [f"ratio_floor_{f:.0e}" for f in SENSITIVITY_FLOORS]


CELL_COLUMNS = ["dataset", "n", "model", "realised_order", "budget_tag", "method", "kind", "n_instances", "n_attempted",
                "n_exact", "median_nmse", "ci_lo", "ci_hi", "budget_min", "budget_max", "median_distinct", "seeds",
                "n_missing_seed", "n_terms", "frac_underdetermined", "median_n_zero", "markers"]


# =========================================================================== statistics
def boot_median(x, rng, n_boot: int = N_BOOT):
    """(median, lo, hi): percentile bootstrap 95% interval of the median over instances."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    med = float(np.median(x))
    if len(x) < 3:
        return med, np.nan, np.nan
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    lo, hi = np.percentile(np.median(x[idx], axis=1), [2.5, 97.5])
    return med, float(lo), float(hi)


def sign_test(n_pos: int, n_neg: int) -> float:
    """Two-sided exact sign test (ties dropped)."""
    from scipy.stats import binomtest

    if n_pos + n_neg == 0:
        return np.nan
    return float(binomtest(n_pos, n_pos + n_neg, 0.5).pvalue)


def holm(p) -> np.ndarray:
    """Holm step-down adjustment (NaN entries are left out of the family)."""
    p = np.asarray(p, dtype=float)
    out = np.full(len(p), np.nan)
    ok = np.where(np.isfinite(p))[0]
    if len(ok):
        order = ok[np.argsort(p[ok])]
        m = len(order)
        adj = np.maximum.accumulate([(m - k) * p[i] for k, i in enumerate(order)])
        out[order] = np.minimum(adj, 1.0)
    return out


# =========================================================================== loading
def load_rows(out_dir: str):
    """(rows, list of unreadable checkpoint files)."""
    files = sorted(glob.glob(os.path.join(out_dir, "games", "*.csv")))
    frames, bad = [], []
    for f in files:
        try:
            with open(f, "rb") as fh:
                raw = fh.read()
            if not raw.endswith(b"\n"):
                raise ValueError("truncated")
            d = pd.read_csv(f)
            if d.empty or not {"dataset", "model", "instance", "method", "nmse", "status", "seed", "budget"} <= set(d.columns):
                raise ValueError("empty or wrong columns")
            if d[["status", "seed", "budget", "method"]].isna().any().any():
                raise ValueError("incomplete rows")
            for c in ("nmse", "seed", "budget", "n_distinct", "seconds"):
                d[c] = pd.to_numeric(d[c], errors="raise")
            frames.append(d)
        except Exception as e:  # noqa: BLE001
            bad.append(f"{os.path.basename(f)} ({type(e).__name__})")
    if not frames:
        raise SystemExit(f"no readable checkpoints under {out_dir}/games" + (f" (unreadable: {bad})" if bad else ""))
    df = pd.concat(frames, ignore_index=True)
    for c, v in NEW_COLUMNS.items():          # checkpoints written before these columns existed
        if c not in df.columns:
            df[c] = v
    df["status"] = df["status"].astype(str)
    df["warnings"] = df["warnings"].astype(object).where(df["warnings"].notna(), "").astype(str)
    df["valid"] = df.status.str.startswith("ok") & np.isfinite(df.nmse)
    return df, bad


def explode_tags(d: pd.DataFrame) -> pd.DataFrame:
    """A baseline budget shared by several rules (equal evaluation counts) is listed under each."""
    d = d.copy()
    d["budget_tag"] = d.budget_tag.astype(str).str.split("|")
    return d.explode("budget_tag")


GAME_KEYS = ["dataset", "n", "model", "nominal_depth", "realised_order", "instance", "budget_tag", "method", "kind"]


def per_instance(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (game, method, budget tag): nmse averaged over seeds, plus the nmse of the
    first seed alone and the flags of the fit."""
    d = explode_tags(df[df.valid]).sort_values("seed")
    pi = d.groupby(GAME_KEYS, as_index=False).agg(
        nmse=("nmse", "mean"), nmse_seed0=("nmse", "first"), budget=("budget", "first"),
        n_distinct=("n_distinct", "mean"), n_seeds=("seed", "nunique"), seconds=("seconds", "mean"),
        n_terms=("n_terms", "first"), underdetermined=("underdetermined", "max"), n_zero=("n_zero", "max"),
        warned=("warnings", lambda s: int((s != "").any())))
    att = attempted(df).rename(columns={"seeds_attempted": "n_seeds_attempted"})
    return pi.merge(att[GAME_KEYS + ["n_seeds_attempted"]], on=GAME_KEYS, how="left")


def attempted(df: pd.DataFrame) -> pd.DataFrame:
    """Per (game, method, budget tag): the number of seeds that were supposed to run (rows that
    were skipped by design are not attempts)."""
    by_design = df.status.str.startswith(("skipped:evaluations", "skipped:equals"))
    d = explode_tags(df[~by_design])
    return d.groupby(GAME_KEYS, as_index=False).agg(seeds_attempted=("seed", "nunique"))


# =========================================================================== tables
def flags_of(g: pd.DataFrame, n: int) -> str:
    """Markers of a degenerate fit (kept in every statistic, never excluded)."""
    out = ""
    if (g.underdetermined == 1).any():
        out += "†"
    if (g.n_zero > 0).mean() >= 0.5:
        out += "‡"
    if len(g) and g.method.iloc[0] == "KernelSHAP" and g.budget.max() <= 2 * n + 2:
        out += "§"
    return out


def cell_table(pi: pd.DataFrame, att: pd.DataFrame, rng) -> pd.DataFrame:
    n_att = att.groupby(["dataset", "model", "budget_tag", "method"]).instance.nunique()
    rows = []
    for (ds, n, model, order, tag, method, kind), g in pi.groupby(
            ["dataset", "n", "model", "realised_order", "budget_tag", "method", "kind"]):
        med, lo, hi = boot_median(g.nmse.values, rng)
        rows.append(dict(dataset=ds, n=n, model=model, realised_order=order, budget_tag=tag, method=method,
                         kind=kind, n_instances=len(g), n_attempted=int(n_att.get((ds, model, tag, method), len(g))),
                         n_exact=int((g.nmse < FLOOR).sum()), median_nmse=med, ci_lo=lo, ci_hi=hi,
                         budget_min=int(g.budget.min()), budget_max=int(g.budget.max()),
                         median_distinct=float(g.n_distinct.median()), seeds=int(g.n_seeds.max()),
                         n_missing_seed=int((g.n_seeds < g.n_seeds_attempted).sum()),
                         n_terms=float(g.n_terms.median()) if g.n_terms.notna().any() else np.nan,
                         frac_underdetermined=float((g.underdetermined == 1).mean()),
                         median_n_zero=float(g.n_zero.median()) if g.n_zero.notna().any() else np.nan,
                         markers=flags_of(g, int(n))))
    return pd.DataFrame(rows, columns=CELL_COLUMNS)


def compare(rule_nmse: pd.Series, base_nmse: pd.Series, rng, floor: float = FLOOR) -> dict:
    """Paired comparison on the instances where both are available (indexed by instance).
    Both sides are clipped at ``floor``; every pair is kept; both below the floor is a tie."""
    j = pd.concat([rule_nmse.rename("r"), base_nmse.rename("b")], axis=1, join="inner").dropna()
    n = len(j)
    if n == 0:
        return dict(n_pairs=0, n_rule_exact=0, n_base_exact=0, n_both_exact=0, median_log10_ratio=np.nan,
                    ci_lo=np.nan, ci_hi=np.nan, bound="", frac_won=np.nan, frac_tied=np.nan, frac_lost=np.nan,
                    sign_p=np.nan, rule_median_nmse=np.nan, base_median_nmse=np.nan)
    r_exact, b_exact = (j.r < floor).values, (j.b < floor).values
    d = np.log10(np.maximum(j.b.values, floor) / np.maximum(j.r.values, floor))
    med, lo, hi = boot_median(d, rng)
    n_pos, n_neg = int((d > 0).sum()), int((d < 0).sum())
    both = int((r_exact & b_exact).sum())
    if 2 * both > n:
        bound = "="                      # the median pair is a tie below the floor
    elif 2 * int(r_exact.sum()) > n:
        bound = "≥"                      # the rule is below the floor: the ratio is a lower bound
    elif 2 * int(b_exact.sum()) > n:
        bound = "≤"
    else:
        bound = ""
    return dict(n_pairs=n, n_rule_exact=int(r_exact.sum()), n_base_exact=int(b_exact.sum()), n_both_exact=both,
                median_log10_ratio=med, ci_lo=lo, ci_hi=hi, bound=bound, frac_won=n_pos / n,
                frac_tied=(n - n_pos - n_neg) / n, frac_lost=n_neg / n, sign_p=sign_test(n_pos, n_neg),
                rule_median_nmse=float(j.r.median()), base_median_nmse=float(j.b.median()))


def paired_table(pi: pd.DataFrame, att: pd.DataFrame, rng):
    """(paired comparisons, name of the fixed baseline)."""
    rows, medians = [], []
    n_by_ds = pi.groupby("dataset").n.first()
    att_cell = att[att.kind == "baseline"].groupby(["dataset", "model", "budget_tag", "method"]).instance.nunique()
    cache = {}
    for (ds, n, model, order), g in pi.groupby(["dataset", "n", "model", "realised_order"]):
        for rule in RULES:
            r = g[(g.method == rule) & (g.budget_tag == rule)].set_index("instance")
            if r.empty:
                continue
            head = dict(dataset=ds, n=n, model=model, realised_order=order, rule=rule,
                        budget_min=int(r.budget.min()), budget_max=int(r.budget.max()), is_best=False, is_fixed=False,
                        n_rule=len(r))
            base = g[(g.kind == "baseline") & (g.budget_tag == rule)]
            meds, incomplete = {}, []
            names = sorted(set(base.method) | {m for (d_, m_, t_, m) in att_cell.index if (d_, m_, t_) == (ds, model, rule)})
            for name in names:
                b = base[base.method == name].set_index("instance")
                n_av = int(len(b.index.intersection(r.index)))
                if n_av < len(r):
                    incomplete.append(f"{name} ({n_av}/{len(r)})")
                if b.empty:
                    continue
                cache[(ds, model, rule, name)] = b
                rows.append(dict(head, baseline=name, n_available=n_av, base_flags=flags_of(b.reset_index(), int(n)),
                                 **compare(r.nmse, b.nmse, rng)))
                if 2 * n_av >= len(r):           # ranked only when available on at least half of the instances
                    meds[name] = float(b.nmse.median())
            if meds:
                best = min(meds, key=meds.get)
                b = cache[(ds, model, rule, best)]
                extra = {f"ratio_floor_{f:.0e}": compare(r.nmse, b.nmse, rng, f)["median_log10_ratio"]
                         for f in SENSITIVITY_FLOORS}
                rows.append(dict(head, baseline=f"best: {best}", is_best=True, n_available=len(b),
                                 base_flags=flags_of(b.reset_index(), int(n)), incomplete="; ".join(incomplete),
                                 seed0_median_log10_ratio=compare(r.nmse, b.nmse_seed0, rng)["median_log10_ratio"],
                                 **extra, **compare(r.nmse, b.nmse, rng)))
                medians.append(dict(dataset=ds, model=model, rule=rule, **meds))
            if rule == "hybrid":                 # the published rule, at its own (different) budget
                f = g[(g.method == "ffd_rd") & (g.budget_tag == "ffd_rd")].set_index("instance")
                if not f.empty:
                    rows.append(dict(head, baseline="ffd_rd (own budget)", n_available=len(f),
                                     base_budget_min=int(f.budget.min()), base_budget_max=int(f.budget.max()),
                                     **compare(r.nmse, f.nmse, rng)))
    paired = pd.DataFrame(rows)
    fixed = ""
    if medians:
        # one configuration for the whole table: lowest mean rank among the baselines that run at every n
        M = pd.DataFrame(medians).set_index(["dataset", "model", "rule"])
        universal = [c for c in M.columns if M[c].notna().groupby(level="dataset").any().all()]
        if universal:
            ranks = M[universal].rank(axis=1, na_option="bottom")
            fixed = ranks.mean().idxmin()
            add = []
            for (ds, model, rule), _ in M.iterrows():
                if (ds, model, rule, fixed) not in cache:
                    continue
                g = pi[(pi.dataset == ds) & (pi.model == model)]
                r = g[(g.method == rule) & (g.budget_tag == rule)].set_index("instance")
                b = cache[(ds, model, rule, fixed)]
                add.append(dict(dataset=ds, n=int(n_by_ds[ds]), model=model, realised_order=int(g.realised_order.iloc[0]),
                                rule=rule, budget_min=int(r.budget.min()), budget_max=int(r.budget.max()), is_best=False,
                                n_rule=len(r), is_fixed=True, baseline=f"fixed: {fixed}", n_available=len(b),
                                base_flags=flags_of(b.reset_index(), int(n_by_ds[ds])), **compare(r.nmse, b.nmse, rng)))
            paired = pd.concat([paired, pd.DataFrame(add)], ignore_index=True)
    paired = paired.reindex(columns=PAIRED_COLUMNS)
    if len(paired):
        paired["is_best"] = paired.is_best.fillna(False).astype(bool)
        paired["is_fixed"] = paired.is_fixed.fillna(False).astype(bool)
        for c in ("bound", "base_flags", "incomplete"):
            paired[c] = paired[c].astype(object).where(paired[c].notna(), "")
        for rule in RULES:                        # Holm over the headline cells of each rule
            m = paired.is_best & (paired.rule == rule)
            paired.loc[m, "sign_p_holm"] = holm(paired.loc[m, "sign_p"].values)
    return paired, fixed


# =========================================================================== markdown
def sci(x) -> str:
    return "–" if x is None or not np.isfinite(x) else f"{x:.1e}"


def fmt_cell(row) -> str:
    if row.n_exact == row.n_instances:
        s = f"exact ({row.n_exact}/{row.n_instances})"
    else:
        s = sci(row.median_nmse)
        if np.isfinite(row.ci_lo):
            s += f" [{sci(row.ci_lo)}, {sci(row.ci_hi)}]"
        if row.n_exact:
            s += f"; exact {row.n_exact}/{row.n_instances}"
    s += row["markers"]
    if row.n_instances < row.n_attempted:
        s += f" (only {row.n_instances}/{row.n_attempted} instances)"
    if row.n_missing_seed:
        s += f" ({row.n_missing_seed} inst. with a seed missing)"
    return s


def fmt_ratio(row, p_col: str = "sign_p") -> str:
    if row.n_pairs == 0 or not np.isfinite(row.median_log10_ratio):
        return "–"
    if row.n_both_exact == row.n_pairs:
        return f"both exact ({row.n_pairs}/{row.n_pairs})"
    s = f"{row.bound if row.bound in ('≥', '≤') else ''}{row.median_log10_ratio:+.2f}"
    if np.isfinite(row.ci_lo):
        s += f" [{row.ci_lo:+.2f}, {row.ci_hi:+.2f}]"
    s += f"; won {100 * row.frac_won:.0f}%, tied {100 * row.frac_tied:.0f}%, lost {100 * row.frac_lost:.0f}%"
    p = getattr(row, p_col)
    s += f"; p={p:.2g}" if np.isfinite(p) else "; p=–"
    if row.n_rule_exact or row.n_base_exact:
        s += f"; exact: rule {row.n_rule_exact}/{row.n_pairs}, baseline {row.n_base_exact}/{row.n_pairs}"
    return s


def fmt_short(row) -> str:
    if row is None or row.n_pairs == 0 or not np.isfinite(row.median_log10_ratio):
        return "–"
    if row.n_both_exact == row.n_pairs:
        return "both exact"
    return (f"{row.bound if row.bound in ('≥', '≤') else ''}{row.median_log10_ratio:+.2f}; "
            f"won {100 * row.frac_won:.0f}%")


def rule_cell(r) -> str:
    return f"exact ({r.n_rule_exact}/{r.n_pairs})" if r.n_rule_exact == r.n_pairs else sci(r.rule_median_nmse)


def md_table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def budget_str(lo, hi) -> str:
    lo, hi = int(lo), int(hi)
    return f"{lo}" if lo == hi else f"{lo}–{hi}"


def run_state(out_dir: str, df: pd.DataFrame) -> dict:
    """Is the run complete?  DONE lists the games it covers; compare with what is on disk."""
    found = {f"{d}__{m}__i{int(i):03d}.csv" for d, m, i in df[["dataset", "model", "instance"]].drop_duplicates().values}
    done = os.path.join(out_dir, "DONE")
    st = dict(done=os.path.exists(done), found=len(found), covered=None, missing=[], extra=0, complete=False)
    if st["done"]:
        try:
            info = json.load(open(done))
            cov = set(info.get("game_files", []))
            st.update(covered=len(cov) if cov else info.get("games"), missing=sorted(cov - found), extra=len(found - cov))
            st["complete"] = (not st["missing"]) if cov else (info.get("games") == len(found))
        except Exception:  # noqa: BLE001
            pass
    return st


def write_markdown(out_dir: str, df: pd.DataFrame, pi: pd.DataFrame, cells: pd.DataFrame, paired: pd.DataFrame,
                   fixed: str, bad_files: list[str]) -> str:
    L = []
    games = df.groupby(["dataset", "model", "instance"]).ngroups
    per_cell = df.groupby(["dataset", "model"]).instance.nunique()
    L.append("# E2 regime map — summary\n")
    gts = sorted(df.ground_truth.astype(str).unique())
    L.append(f"{games} games, {len(df)} rows, {df.dataset.nunique()} datasets, {df.model.nunique()} models, "
             + (f"{per_cell.max()}" if per_cell.min() == per_cell.max() else f"{per_cell.min()} to {per_cell.max()}")
             + " instances per cell. "
             f"Reference Shapley values: `{'`, `'.join(gts)}`.\n")
    st = run_state(out_dir, df)
    if st["done"]:
        L.append(f"Run complete: **{'yes' if st['complete'] else 'NO'}** — the DONE marker covers {st['covered']} games; "
                 f"{st['found']} checkpoints were read"
                 + (f", {len(st['missing'])} of the covered games are missing" if st["missing"] else "")
                 + (f", {st['extra']} are outside its scope" if st["extra"] else "") + ".\n")
    else:
        L.append(f"Run complete: **NO** (no DONE marker; partial results from {st['found']} checkpoints).\n")
    problems = []
    if len(gts) > 1:
        problems.append(f"checkpoints with different reference values are mixed: {gts}")
    seeds_cell = df[df.kind == "baseline"].groupby(["dataset", "model", "instance", "method", "budget"]).seed.nunique() \
        .groupby(level=["dataset"]).nunique()
    if (seeds_cell > 1).any():
        problems.append(f"checkpoints with different numbers of seeds per call are mixed in: {sorted(seeds_cell[seeds_cell > 1].index)}")
    if bad_files:
        problems.append(f"unreadable checkpoints, left out: {', '.join(bad_files)}")
    if problems:
        L.append("**Consistency warnings:** " + "; ".join(problems) + ".\n")
    L.append("nmse = ‖estimate − exact‖² / ‖exact‖². Seeds are averaged within an instance (arithmetic mean, i.e. the "
             "mean squared error; it is dominated by a blown-up seed, see the one-seed column); medians and "
             "percentile-bootstrap 95% intervals (2000 resamples) are over instances; no interval is given for "
             f"fewer than 3 instances. An nmse below {FLOOR:.0e} is *exact*; both sides of every comparison are clipped "
             "at that floor, every pair stays in the statistics, a pair with both sides below the floor is a tie, and "
             "≥ / ≤ mark a ratio whose median pair has the rule / the baseline below the floor (a bound). "
             "Ratios are log10(nmse baseline / nmse rule): positive = the rule is more accurate. "
             "The best baseline is chosen per cell by its median nmse on the same instances (favours the baseline; "
             "nobody can run this per-cell oracle). "
             + (f"The fixed baseline is **{fixed}**, the configuration with the lowest mean rank over all cells among "
                "the baselines that run at every n. " if fixed else "")
             + "p = two-sided sign test over instances (ties dropped); in section 1 it is Holm-adjusted over the "
             "cells of the rule's table. KernelSHAP and kADD-SHAP use shapiq's sampler, weights and regression matrix "
             "with a stable least-squares solve (shapiq's normal-equation solve returns solver noise at these "
             "budgets); for n > 30 paired kADD-SHAP of order 2 is run only where it differs from paired KernelSHAP "
             "(budgets below its number of terms).\n")
    L.append("Markers on a baseline: † = under-determined fit in at least one call (fewer distinct coalitions than "
             "model terms; the solver then returns a minimum-norm fit); ‡ = in half of the instances or more, at least "
             "one player with a non-zero Shapley value is estimated as exactly 0 (typically OddSHAP, which fits "
             "ceil(budget / η) terms and leaves the other players out); "
             "§ = paired KernelSHAP at a budget of at most 2n + 2 (n independent pairs for n unknowns). "
             "Policy: such results are **kept and never excluded** from the choice of the best baseline.\n")

    # ---- headline: rule against the best baseline
    L.append("## 1. Each rule against the best baseline of its cell, at the rule's own budget\n")
    best = paired[paired.is_best] if len(paired) else paired
    if not len(best):
        L.append("No cell has both a rule and a baseline with valid rows.\n")
    for rule in RULES if len(best) else []:
        b = best[best.rule == rule].sort_values(["n", "realised_order", "model"])
        if b.empty:
            continue
        L.append(f"### {rule}\n")
        fx = paired[paired.is_fixed & (paired.rule == rule)].set_index(["dataset", "model"])
        rows = []
        for r in b.itertuples():
            f = fx.loc[(r.dataset, r.model)] if (r.dataset, r.model) in fx.index else None
            one = f"{r.seed0_median_log10_ratio:+.2f}" if np.isfinite(r.seed0_median_log10_ratio) else "–"
            rows.append([r.dataset, r.n, r.model, r.realised_order, budget_str(r.budget_min, r.budget_max), r.n_pairs,
                         rule_cell(r), r.baseline.replace("best: ", "") + r.base_flags, sci(r.base_median_nmse),
                         fmt_ratio(r, "sign_p_holm"), one, fmt_short(f), r.incomplete or ""])
        L.append(md_table(["dataset", "n", "model", "order bound", "budget", "instances", "rule median nmse",
                           "best baseline", "its median nmse",
                           "log10 ratio [95% CI]; instances won, tied, lost; Holm-adjusted sign-test p",
                           "ratio with one seed", f"against the fixed baseline ({fixed})",
                           "baselines missing on some instances"], rows))
        L.append("")
    f = paired[paired.baseline == "ffd_rd (own budget)"].sort_values(["n", "realised_order", "model"]) if len(paired) else paired
    if len(f):
        L.append("### hybrid against FFD-RD (each at its own budget; NOT an equal-cost comparison)\n")
        L.append("The best baseline at the FFD-RD budget is in the `ffd_rd` table above, so both rules can also be "
                 "read against the same field at their own cost.\n")
        rows = [[r.dataset, r.n, r.model, r.realised_order, budget_str(r.budget_min, r.budget_max),
                 budget_str(r.base_budget_min, r.base_budget_max),
                 f"{(r.budget_min + r.budget_max) / (r.base_budget_min + r.base_budget_max):.2f}", r.n_pairs,
                 rule_cell(r), sci(r.base_median_nmse), fmt_ratio(r)] for r in f.itertuples()]
        L.append(md_table(["dataset", "n", "model", "order bound", "hybrid budget", "FFD-RD budget",
                           "budget ratio hybrid / FFD-RD", "instances", "hybrid median nmse", "FFD-RD median nmse",
                           "log10(FFD-RD / hybrid) [95% CI]; won, tied, lost; p"], rows))
        L.append("")

    # ---- every method in every cell
    L.append("## 2. Median nmse of every method, per (dataset, model, budget)\n")
    L.append("Columns are the budgets defined by the rules (number of distinct coalitions; a range when it depends "
             "on the instance's seed). A rule appears in its own column only.\n")
    order = (cells[["dataset", "n", "model", "realised_order"]].drop_duplicates()
             .sort_values(["n", "realised_order", "model"]))
    for c in order.itertuples():
        g = cells[(cells.dataset == c.dataset) & (cells.model == c.model)]
        tags = (g.groupby("budget_tag").budget_min.min().sort_values().index.tolist())
        L.append(f"### {c.dataset} (n = {c.n}), {c.model}, order bound {c.realised_order}\n")
        header = ["method"] + [f"{t} ({budget_str(g[g.budget_tag == t].budget_min.min(), g[g.budget_tag == t].budget_max.max())})" for t in tags]
        methods = [m for m in RULES if m in set(g.method)] + sorted(set(g[g.kind == "baseline"].method))
        rows = []
        for m in methods:
            row = [m]
            for t in tags:
                x = g[(g.method == m) & (g.budget_tag == t)]
                row.append(fmt_cell(x.iloc[0]) if len(x) else "")
            rows.append(row)
        L.append(md_table(header, rows))
        L.append("")

    # ---- all paired comparisons
    L.append("## 3. Paired comparison of each rule with every baseline (at the rule's budget)\n")
    L.append("Cell: median log10(nmse baseline / nmse rule) [95% CI]; instances won, tied, lost; sign-test p "
             "(uncorrected here).\n")
    for c in order.itertuples() if len(paired) else []:
        g = paired[(paired.dataset == c.dataset) & (paired.model == c.model)]
        if g.empty:
            continue
        rules = [r for r in RULES if r in set(g.rule)]
        L.append(f"### {c.dataset} (n = {c.n}), {c.model}, order bound {c.realised_order}\n")
        plain = g[~g.is_best & ~g.is_fixed & (g.baseline != "ffd_rd (own budget)")]
        rows = []
        for b in sorted(set(plain.baseline)) + ["best"]:
            row = [b]
            for r in rules:
                x = g[(g.rule == r) & (g.is_best if b == "best" else ((g.baseline == b) & ~g.is_best & ~g.is_fixed))]
                if len(x):
                    x0 = x.iloc[0]
                    cell = fmt_ratio(x0) + (f" (on {int(x0.n_pairs)} of {int(x0.n_rule)} inst.)" if x0.n_pairs < x0.n_rule else "")
                    row.append(f"**{x0.baseline.replace('best: ', '')}**{x0.base_flags}: {cell}" if b == "best"
                               else cell + x0.base_flags)
                else:
                    row.append("")
            rows.append(row)
        L.append(md_table(["baseline"] + rules, rows))
        L.append("")

    # ---- diagnostics
    L.append("## 4. Run diagnostics\n")
    stt = df.assign(status=df.status.str.replace(r"\(.*\)", "", regex=True).str.slice(0, 60)).groupby(["kind", "status"]).size().reset_index(name="rows")
    L.append("Rows by status:\n")
    L.append(md_table(["kind", "status", "rows"], stt.values.tolist()))
    L.append("")
    sk = df[df.status.str.startswith("skipped:evaluations")].groupby(["dataset", "n", "method", "status"]).agg(
        games=("instance", "size"), count_min=("budget", "min"), count_max=("budget", "max")).reset_index().sort_values(["n", "method"])
    if len(sk):
        L.append("Rules skipped (evaluation count above 60 000 or above a quarter of 2^n):\n")
        L.append(md_table(["dataset", "n", "rule", "reason", "games", "evaluations"],
                          [[r.dataset, r.n, r.method, r.status, r.games, budget_str(r.count_min, r.count_max)] for r in sk.itertuples()]))
        L.append("")
    bad = df[df.status.str.startswith(("timeout", "error", "skipped:timeout"))]
    if len(bad):
        b = bad.assign(status=bad.status.str.slice(0, 80)).groupby(["dataset", "method", "status"]).agg(
            rows=("seed", "size"), budget_min=("budget", "min"), budget_max=("budget", "max")).reset_index()
        L.append("Failed calls (stored as NaN; a call skipped after a timeout at a smaller budget counts as failed):\n")
        L.append(md_table(["dataset", "method", "status", "rows", "budgets"],
                          [[r.dataset, r.method, r.status, r.rows, budget_str(r.budget_min, r.budget_max)] for r in b.itertuples()]))
        L.append("")
    else:
        L.append("Failed calls: none.\n")
    rt = df[df.status.str.contains(":retried")]
    if len(rt):
        L.append(f"Calls run again after a timeout (one at a time, at the end of the run): {len(rt)}, of which "
                 f"{int(rt.status.str.startswith('ok').sum())} then finished.\n")
    inc = best[best.incomplete != ""] if len(best) else best
    if len(inc):
        L.append("Headline cells in which a baseline is missing on some instances (it may be the strongest one; "
                 "a baseline available on fewer than half of the instances is not eligible as best baseline):\n")
        L.append(md_table(["dataset", "model", "rule", "baselines (instances available / instances of the rule)"],
                          [[r.dataset, r.model, r.rule, r.incomplete] for r in inc.itertuples()]))
        L.append("")
    else:
        L.append("Headline cells with a baseline missing on some instances: none.\n")

    # degenerate regimes
    v = df[df.valid & (df.kind == "baseline")]
    if len(v):
        e = explode_tags(v)
        deg = e.groupby(["dataset", "n", "method", "budget_tag"]).agg(
            budget_min=("budget", "min"), budget_max=("budget", "max"), n_terms=("n_terms", "median"),
            under=("underdetermined", lambda s: float((s == 1).mean())), n_zero=("n_zero", "median"),
            nmse=("nmse", "median"), warned=("warnings", lambda s: float((s != "").mean()))).reset_index()
        deg = deg[(deg.under > 0) | (deg.n_zero > 0) | (deg.warned > 0)].sort_values(["n", "method", "budget_min"])
        if len(deg):
            L.append("Degenerate baseline regimes (kept in all statistics; marked † / ‡ in the tables). "
                     "Model terms: coefficients of the fitted model (for OddSHAP: ceil(budget / η) candidate terms):\n")
            L.append(md_table(["dataset", "n", "method", "budget of", "budget", "model terms", "calls under-determined",
                               "median number of players estimated as exactly 0", "calls with a warning", "median nmse of the calls"],
                              [[r.dataset, r.n, r.method, r.budget_tag, budget_str(r.budget_min, r.budget_max),
                                f"{r.n_terms:.0f}" if np.isfinite(r.n_terms) else "–", f"{100 * r.under:.0f}%",
                                f"{r.n_zero:.0f}" if np.isfinite(r.n_zero) else "–", f"{100 * r.warned:.0f}%", sci(r.nmse)]
                               for r in deg.itertuples()]))
            L.append("")
        w = v[v.warnings != ""]
        if len(w):
            ww = w.assign(w=w.warnings.str.replace(r"\d+", "#", regex=True).str.slice(0, 100)).groupby(["method", "w"]).size().reset_index(name="rows")
            L.append("Warnings raised by the estimators (digits replaced by #):\n")
            L.append(md_table(["method", "warning", "rows"], ww.values.tolist()))
            L.append("")
        fid = v.assign(frac=v.n_distinct / v.budget, exact=(v.n_distinct == v.budget), over=(v.n_distinct > v.budget)).groupby("method").agg(
            calls=("frac", "size"), exactly_budget=("exact", "mean"), over_budget=("over", "sum"),
            min_fraction=("frac", "min"), mean_fraction=("frac", "mean"), total_seconds=("seconds", "sum"),
            max_seconds=("seconds", "max")).reset_index()
        L.append("Budget fidelity of the baselines (distinct coalitions evaluated / budget requested) and time. "
                 "shapiq's permutation sampler budgets by rows evaluated, so it uses fewer distinct coalitions than "
                 "it is allowed; it is left as shipped:\n")
        L.append(md_table(["method", "calls", "calls using exactly the budget", "calls over budget", "min used/requested",
                           "mean used/requested", "total seconds", "max seconds"],
                          [[r.method, r.calls, f"{100 * r.exactly_budget:.0f}%", int(r.over_budget), f"{r.min_fraction:.3f}",
                            f"{r.mean_fraction:.3f}", f"{r.total_seconds:.0f}", f"{r.max_seconds:.1f}"] for r in fid.itertuples()]))
        L.append("")
        blow = v[v.nmse > 1e3].groupby(["method", "budget_tag"]).size().reset_index(name="rows")
        if len(blow):
            L.append("Baseline calls that returned a finite but absurd estimate (nmse > 1e3; kept as returned):\n")
            L.append(md_table(["method", "budget of", "rows"], blow.values.tolist()))
            L.append("")
        else:
            L.append("Baseline calls with nmse > 1e3: none.\n")
    ms = pi[pi.n_seeds < pi.n_seeds_attempted]
    if len(ms):
        m = ms.groupby(["dataset", "method"]).size().reset_index(name="cells")
        L.append("Instances whose seed average misses a seed (the mean is over the remaining seeds):\n")
        L.append(md_table(["dataset", "method", "(instance, model, budget) combinations"], m.values.tolist()))
        L.append("")

    # floor sensitivity
    if len(best):
        cols = [f"ratio_floor_{f:.0e}" for f in SENSITIVITY_FLOORS]
        ch = best[np.any([~np.isclose(best[c], best.median_log10_ratio, atol=0.005, equal_nan=True) for c in cols], axis=0)]
        sgn = lambda x: np.sign(np.round(x.astype(float), 2))  # noqa: E731
        flips = int(sum((sgn(ch[c]) != sgn(ch.median_log10_ratio)).sum() for c in cols))
        L.append(f"Sensitivity of the headline ratios to the floor ({FLOOR:.0e}): {len(ch)} of {len(best)} cells change "
                 f"when it is moved to {' or '.join(f'{f:.0e}' for f in SENSITIVITY_FLOORS)}; in {flips} cases the sign of "
                 "the ratio changes." + (" Changed cells:\n" if len(ch) else "\n"))
        if len(ch):
            L.append(md_table(["dataset", "model", "rule", "best baseline", "its median nmse", "rule median nmse",
                               f"ratio, floor {FLOOR:.0e}"] + [f"floor {f:.0e}" for f in SENSITIVITY_FLOORS],
                              [[r.dataset, r.model, r.rule, r.baseline.replace("best: ", ""), sci(r.base_median_nmse),
                                sci(r.rule_median_nmse), f"{r.median_log10_ratio:+.2f}"]
                               + [f"{ch.loc[r.Index, c]:+.2f}" for c in cols] for r in ch.itertuples()]))
            L.append("")

    ts = df.groupby(["dataset", "n", "model"]).treeshap_rel_diff.agg(["median", "max"]).reset_index().sort_values(["n", "model"])
    L.append("Distance of shap's interventional TreeSHAP from the reference, ‖TreeSHAP − reference‖ / ‖reference‖, "
             "over the games of the cell (its square is the nmse floor TreeSHAP would impose as ground truth):\n")
    L.append(md_table(["dataset", "n", "model", "median", "max"],
                      [[r.dataset, r.n, r.model, sci(r["median"]), sci(r["max"])] for _, r in ts.iterrows()]))
    L.append("")
    sn = int(df.small_norm.sum())
    L.append(f"Rows flagged small_norm (‖exact‖² < 1e-12, nmse not formed): {sn}.\n")

    # models and games
    ipath = os.path.join(out_dir, "model_info.csv")
    if os.path.exists(ipath):
        try:
            info = pd.read_csv(ipath)
            info = info[info.dataset.isin(df.dataset.unique()) & info.model.isin(df.model.unique())].sort_values(["n", "nominal_depth"])
            act = df.groupby(["dataset", "instance"]).n_active.first().groupby("dataset").agg(["min", "median", "max"])
            L.append("Models (trained once per dataset) and games. Order bound = largest number of distinct features "
                     "on a root-to-leaf path (a model-level upper bound on the interaction order of every game; the "
                     "order of an individual game can be lower). Active players = features on which the explained row "
                     "differs from at least one of the 20 background rows:\n")
            rows = []
            for r in info.itertuples():
                a = act.loc[r.dataset] if r.dataset in act.index and np.isfinite(act.loc[r.dataset, "median"]) else None
                rows.append([r.dataset, r.n, r.model, r.nominal_depth, r.realised_order, r.n_features_used,
                             f"{r.train_r2:.2f}", f"{r.test_r2:.2f}",
                             f"{a['min']:.0f} / {a['median']:.0f} / {a['max']:.0f}" if a is not None else "–"])
            L.append(md_table(["dataset", "n", "model", "nominal depth", "order bound", "features used by the model",
                               "train R²", "test R²", "active players (min / median / max over instances)"], rows))
            L.append("")
        except Exception as e:  # noqa: BLE001
            L.append(f"(model_info.csv could not be read: {e!r})\n")
    vpath = os.path.join(out_dir, "validation.json")
    if os.path.exists(vpath):
        val = json.load(open(vpath))
        L.append("Ground-truth validation (instance 0 of every model; relative distances):\n")
        rows = []
        for ds, vv in val.items():
            if ds not in set(df.dataset):
                continue
            for m, r in vv["models"].items():
                chk = "; ".join(f"{k} {r[k]:.1e}" for k in r if k.startswith(("vs_", "subgame")))
                rows.append([ds, vv["n"], m, r["realised_order"], "pass" if r["passed"] else "FAIL", chk,
                             f"{r['treeshap_vs_reference']:.1e}"])
        L.append(md_table(["dataset", "n", "model", "order bound", "result", "reference against independent computations",
                           "TreeSHAP vs reference"], rows))
        L.append("")
    text = "\n".join(L)
    with open(os.path.join(out_dir, "summary.md"), "w") as fh:
        fh.write(text)
    return text


# =========================================================================== figure
def regime_figure(out_dir: str, df: pd.DataFrame, paired: pd.DataFrame, complete: bool) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    ink, ink2, surface, not_run, failed = "#0b0b0b", "#52514e", "#fcfcfb", "#dddcd6", "#f1dfa9"
    # diverging: blue (rule more accurate) <-> red (baseline more accurate), neutral grey midpoint
    cmap = LinearSegmentedColormap.from_list(
        "blue_grey_red", ["#a32b2b", "#e34948", "#f3b5b0", "#f0efec", "#a9c8f0", "#2a78d6", "#184f95"], N=256)
    vmax = 4.0
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)

    ds_n = df.groupby("dataset").n.first().sort_values(kind="stable")
    datasets = ds_n.index.tolist()
    mo = df.groupby("model").agg(order=("realised_order", "median"), depth=("nominal_depth", "first")).sort_values(["order", "depth"])
    models = mo.index.tolist()
    ro = df.groupby(["dataset", "model"]).realised_order.first()
    n_games = df.groupby(["dataset", "model"]).instance.nunique()
    n_max = int(n_games.max())
    act = df.groupby(["dataset", "instance"]).n_active.first().groupby("dataset").median()
    rule_rows = df[df.kind != "baseline"].groupby(["dataset", "model", "method"]).agg(
        games=("instance", "nunique"), valid=("valid", "sum"),
        skipped=("status", lambda s: int(s.str.startswith("skipped:evaluations").sum())))
    base_valid = explode_tags(df[df.valid & (df.kind == "baseline")]).groupby(["dataset", "model", "budget_tag"]).size()

    def best(rule):
        return paired[(paired.rule == rule) & paired.is_best] if len(paired) else paired

    panels = [
        ("hybrid against the best baseline of the cell, at the hybrid's number of evaluations", "hybrid", best("hybrid"), "baseline"),
        ("hermite(2,2) against the best baseline of the cell, at its number of evaluations", "hermite(2,2)", best("hermite(2,2)"), "baseline"),
        ("hybrid against FFD-RD (Zhou et al. 2025), each at its OWN number of evaluations", "hybrid",
         paired[(paired.rule == "hybrid") & (paired.baseline == "ffd_rd (own budget)")] if len(paired) else paired, "FFD-RD"),
    ]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": surface, "hatch.linewidth": 0.6})
    fig, axes = plt.subplots(3, 1, figsize=(max(10.5, 1.3 * len(datasets) + 3.8), 3 * (0.62 * len(models) + 1.3) + 0.8),
                             facecolor=surface, constrained_layout=True)
    for ax, (title, rule, tab, other) in zip(axes, panels):
        ax.set_facecolor(surface)
        tab = tab.set_index(["dataset", "model"]) if len(tab) else tab
        for yi, m in enumerate(models):
            for xi, d in enumerate(datasets):
                if (d, m) not in ro.index:
                    continue
                txt, sub, face, tcol, hatch = "not run", "", not_run, ink2, True
                rr = rule_rows.loc[(d, m, rule)] if (d, m, rule) in rule_rows.index else None
                if len(tab) and (d, m) in tab.index:
                    r = tab.loc[(d, m)]
                    hatch = False
                    val = float(r.median_log10_ratio)
                    if r.n_both_exact == r.n_pairs:
                        face, txt, tcol = cmap(0.5), "both exact", ink
                    else:
                        face = cmap(norm(np.clip(val, -vmax, vmax)))
                        txt = f"{r.bound if r.bound in ('≥', '≤') else ''}{val:+.1f}"
                        tcol = "white" if abs(val) > 0.6 * vmax else ink
                    if other == "FFD-RD":
                        sub = f"{(r.budget_min + r.budget_max) / (r.base_budget_min + r.base_budget_max):.1f}× the evaluations"
                    else:
                        sub = "vs " + SHORT.get(r.baseline.replace("best: ", ""), r.baseline.replace("best: ", "")) + r.base_flags
                        if r.incomplete:
                            sub += " *"
                    if r.n_rule_exact and r.n_both_exact < r.n_pairs:
                        sub += f"\nrule exact {int(r.n_rule_exact)}/{int(r.n_pairs)}"
                    if r.n_pairs < n_max:
                        sub += f"\nn = {int(r.n_pairs)}"
                elif rr is not None and rr.skipped < rr.games and rr.valid == 0:
                    face, txt, tcol, hatch = failed, f"rule failed\n({int(rr.games)}/{int(rr.games)} games)", ink, False
                elif rr is not None and rr.valid > 0 and other == "baseline" and (d, m, rule) not in base_valid.index:
                    face, txt, tcol, hatch = failed, "no baseline\nresult", ink, False
                elif rr is not None and rr.valid > 0 and other == "FFD-RD":
                    fr = rule_rows.loc[(d, m, "ffd_rd")] if (d, m, "ffd_rd") in rule_rows.index else None
                    if fr is not None and fr.skipped < fr.games:
                        face, txt, tcol, hatch = failed, "FFD-RD failed", ink, False
                ax.add_patch(plt.Rectangle((xi - 0.5, yi - 0.5), 1, 1, facecolor=face, edgecolor=surface, linewidth=2))
                if hatch:                                 # hatched, so that it cannot be read as a value
                    ax.add_patch(plt.Rectangle((xi - 0.48, yi - 0.48), 0.96, 0.96, facecolor="none",
                                               edgecolor="#c2c1b9", linewidth=0, hatch="///"))
                big = txt[0] in "+-≥≤"
                ax.text(xi, yi + (0.2 if sub else 0), txt, ha="center", va="center", color=tcol,
                        fontsize=10 if big else 8, fontweight="bold" if big else "normal")
                if sub:
                    ax.text(xi, yi - 0.03, sub, ha="center", va="top", color=tcol, fontsize=6.2, linespacing=1.2)
                if int(ro[(d, m)]) != int(mo.order[m]):
                    ax.text(xi + 0.46, yi + 0.4, f"bound {int(ro[(d, m)])}", ha="right", va="center", color=tcol, fontsize=5.8)
        ax.set_xlim(-0.5, len(datasets) - 0.5)
        ax.set_ylim(-0.5, len(models) - 0.5)
        ax.set_xticks(range(len(datasets)))
        ax.set_xticklabels([f"{d.replace('_', ' ')}\nn = {ds_n[d]}"
                            + (f" ({act[d]:.0f} active)" if d in act.index and np.isfinite(act[d]) and round(act[d]) < ds_n[d] else "")
                            for d in datasets], color=ink2, fontsize=8)
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels([f"{MODEL_LABEL.get(m, m)}  (≤ {int(mo.order[m])})" for m in models], color=ink2)
        ax.set_ylabel("model (model-level bound on\nthe interaction order)", color=ink2, fontsize=8)
        ax.tick_params(length=0)
        ax.set_title(title, loc="left", color=ink, fontsize=10, fontweight="bold")
        for s in ax.spines.values():
            s.set_visible(False)
    axes[-1].set_xlabel("dataset, ordered by number of features n (in brackets: median number of active players, when smaller)", color=ink2)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=axes, shrink=0.5, aspect=28, pad=0.02, extend="both")
    cb.set_label("median over instances of log10(nmse other / nmse rule)\n"
                 "blue: rule more accurate  ·  red: other method more accurate", color=ink2, fontsize=8.5, labelpad=10)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=ink2, length=0)
    import textwrap

    notes = (("PARTIAL RUN.  " if not complete else "")
             + "Panels 1–2: accuracy at equal numbers of distinct coalition evaluations; panel 3: each rule at its own count "
             f"(the cell gives the ratio of the two counts).  {n_max} instances per cell unless 'n =' is printed.  "
             f"nmse is clipped at {FLOOR:.0e} on both sides ('exact' below it): ≥ / ≤ mark a bound (the rule / the other method "
             "is exact on most instances), 'both exact' is a tie.  † under-determined fit, ‡ players set to 0, "
             "* a baseline is missing on some instances.  Hatched grey: rule not run (more than 60 000 coalitions or more "
             "than a quarter of 2^n).  Yellow: a method failed.")
    fig.suptitle(textwrap.fill(notes, width=int(13.5 * fig.get_figwidth())), x=0.01, ha="left", color=ink2, fontsize=8)
    path = os.path.join(out_dir, "regime_map.png")
    fig.savefig(path, dpi=180, facecolor=surface)
    plt.close(fig)
    return path


# =========================================================================== entry point
def summarize(out_dir: str) -> dict:
    out_dir = os.path.abspath(out_dir)
    rng = np.random.default_rng(12345)
    df, bad_files = load_rows(out_dir)
    df.drop(columns=["valid"]).to_csv(os.path.join(out_dir, "all_rows.csv"), index=False)
    pi = per_instance(df)
    att = attempted(df)
    cells = cell_table(pi, att, rng)
    paired, fixed = paired_table(pi, att, rng)
    cells.to_csv(os.path.join(out_dir, "cells.csv"), index=False)
    paired.to_csv(os.path.join(out_dir, "paired.csv"), index=False)
    write_markdown(out_dir, df, pi, cells, paired, fixed, bad_files)
    fig = regime_figure(out_dir, df, paired, run_state(out_dir, df)["complete"])
    print(f"[e2_summarize] {len(df)} rows from {df.groupby(['dataset', 'model', 'instance']).ngroups} games -> "
          f"{out_dir}/summary.md, all_rows.csv, cells.csv, paired.csv, {os.path.basename(fig)}"
          + (f" | unreadable checkpoints: {bad_files}" if bad_files else ""), flush=True)
    return dict(rows=len(df), cells=cells, paired=paired, fixed=fixed, unreadable=bad_files)


if __name__ == "__main__":
    summarize(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results", "e2"))
