"""The E3 methods loop on a saved table, with the FROZEN library.

``run_methods_on_table(t, n, base, instance)`` is a copy of the methods part of ``E3.run_game``
(``experiments/e3_blackbox.py`` l.676-747: rules at their own counts, the built-in skip of rules above
2^n / 4, baselines at every rule budget and at the grid k n, three seeds, OddSHAP duplicates, timeouts)
that takes the table and the row fields as arguments instead of reading the E3 cache. It imports
``common``, ``e2_regime_map`` and ``e3_blackbox`` and modifies none of them.

Import only after ``fcommon.use_vendor()`` (run_units does it): the frozen shapcub must be the one
imported, as E3 checks.
"""
from __future__ import annotations

import os
import time

import numpy as np

import fcommon as F

EXTRA_COLUMNS = ["family", "threads", "overhead_seconds", "model_seconds", "sqrt_nmse"]


def modules():
    """(common, e2_regime_map, e3_blackbox) after checking the frozen library and the vendor hash."""
    shapcub = F.use_vendor()
    import common as C
    import e2_regime_map as E2
    import e3_blackbox as E3
    if not os.path.abspath(shapcub.__file__).startswith(E3.VENDOR + os.sep):
        raise RuntimeError(f"shapcub imported from {shapcub.__file__}, not from {E3.VENDOR}")
    h = E3.vendor_sha256()
    if h != E3.VENDOR_SHA256:
        raise RuntimeError(f"frozen shapcub hash {h} != pinned {E3.VENDOR_SHA256}")
    return C, E2, E3


def assert_oddshap_lightgbm() -> str:
    """OddSHAP's surrogate must be LightGBM's regressor."""
    from shapiq.approximator.regression.oddshap import _resolve_surrogate_model
    name = type(_resolve_surrogate_model(0, None)).__name__
    if name != "LGBMRegressor":
        raise RuntimeError(f"OddSHAP surrogate is {name}, not LGBMRegressor")
    return name


def build_ctx(t: np.ndarray, n: int, base: dict):
    """ctx for E2.call_rule / call_baseline from a table (as E3.build_context), and the game info."""
    C, _, E3 = modules()
    t = np.asarray(t, dtype=np.float64)
    if t.shape != (1 << n,) or not np.isfinite(t).all():
        raise ValueError("table of wrong shape or with non-finite entries")
    t1 = time.perf_counter()
    sp = E3.spectrum(t, n)
    gt_sec = time.perf_counter() - t1
    rec = sp["record"]
    if not rec["gt_hard_ok"]:
        raise ValueError(f"the two exact implementations disagree: rel. diff {rec['gt_rel_diff']:.2e}")
    if not rec["eff_hard_ok"]:
        raise ValueError(f"exact Shapley values not efficient: {rec['efficiency_rel']:.2e}")
    exact = sp["phi"]
    base = dict(base, gt_rel_diff=rec["gt_rel_diff"])
    norm = float(np.sum(exact ** 2))
    blank = dict(n_distinct=0, nmse=np.nan, sq_err=np.nan, exact_norm_sq=norm, small_norm=int(norm < C.SMALL_NORM),
                 max_abs_err=np.nan, efficiency_gap=np.nan, seconds=0.0, maxrss_mb=np.nan,
                 n_terms=np.nan, underdetermined=np.nan, n_zero=np.nan, warnings="")
    ctx = dict(game=E3.LookupGame(t, n), exact=exact, v_empty=float(t[0]), v_grand=float(t[-1]), n=n, base=base,
               blank=blank)
    ginfo = dict({k: base[k] for k in ("dataset", "n", "model", "instance")}, gt_seconds=gt_sec,
                 small_norm=int(norm < C.SMALL_NORM), **rec)
    for i, v in enumerate(exact):
        ginfo[f"phi_{i}"] = float(v)
    return ctx, ginfo


def run_methods_on_table(t: np.ndarray, n: int, base: dict, instance: int, timeout: float = 300.0,
                         n_seeds: int = 3, lock_dir: str | None = None, heavy_slots: int = 2,
                         model_order: int | None = None):
    """(rows DataFrame with E3.COLUMNS, game info dict). ``base`` holds dataset, n, model,
    nominal_depth, realised_order, instance, ground_truth, n_active (gt_rel_diff is filled here).
    ``model_order``: the polynomial degree for the built-in correctness check (None: no check)."""
    import pandas as pd
    C, E2, E3 = modules()
    import shapiq.approximator  # noqa: F401  (no timed call pays for an import)

    ctx, ginfo = build_ctx(t, n, base)
    base, blank = ctx["base"], ctx["blank"]
    rows = []
    t_methods = time.perf_counter()

    # ---- rules at their own counts (E2 logic: a rule above 2^n / 4 is skipped and recorded)
    budgets: dict[int, list[str]] = {}
    for rule in C.RULES:
        count = C.rule_count(rule, n, instance)
        row = dict(base, method=rule, kind=C.RULE_KIND[rule], config=f"shapcub {rule} seed={instance}",
                   budget_tag=rule, budget=count, seed=instance)
        reason = C.rule_skip_reason(count, n)
        if reason:
            row.update(blank, status=reason)
        else:
            res = E2.call_rule(ctx, rule, instance, timeout)
            if res["status"].startswith("ok"):
                budgets.setdefault(int(res["n_distinct"]), []).append(rule)
                if res["n_distinct"] != count:
                    res["status"] += f":count_differs_from_theory({count})"
            else:
                budgets.setdefault(int(count), []).append(rule)
            row.update(res)
        rows.append(row)

    # ---- built-in correctness check (polynomial games only, as E3)
    check = ""
    if model_order is not None:
        bad = []
        for r in rows:
            if E3.rule_order(r["method"]) < model_order:
                continue
            st = str(r["status"])
            if st.startswith("skipped"):
                continue
            if not st.startswith("ok"):
                bad.append(f"{r['method']}={st[:40]}")
            elif not (np.isfinite(r["nmse"]) and r["nmse"] < 1e-16):
                bad.append(f"{r['method']}={r['nmse']:.1e}")
        check = "pass" if not bad else "FAIL: " + " ".join(bad)
    ginfo["builtin_check"] = check

    # ---- baselines at every rule budget and at the grid
    timed_out: set[str] = set()
    heavy_wait = 0.0
    allb = E3.baseline_budgets(budgets, n)
    for budget in sorted(allb):
        tag = "|".join(allb[budget])
        odd_runs: dict = {}
        for name in C.baselines_for(n):
            eta = C.oddshap_factor(name, n, budget) if name.startswith("OddSHAP") else None
            for seed in C.baseline_seeds(n, instance, n_seeds):
                row = dict(base, method=name, kind="baseline", budget_tag=tag, budget=budget, seed=seed,
                           config=C.baseline_config(name, n, budget))
                skip = C.baseline_skip_reason(name, n, budget)
                if skip:
                    row.update(blank, status=skip)
                elif name in timed_out:
                    row.update(blank, status="skipped:timeout_at_smaller_budget")
                elif eta is not None and (eta, seed) in odd_runs:
                    first, res = odd_runs[(eta, seed)]
                    row.update(res, status=f"ok:same_run_as_{first}")
                else:
                    res, waited = E2.call_baseline(ctx, name, budget, seed, timeout, lock_dir, heavy_slots)
                    heavy_wait += waited
                    if res["status"].startswith("timeout"):
                        timed_out.add(name)
                    if eta is not None and res["status"] == "ok":
                        odd_runs[(eta, seed)] = (name, res)
                    row.update(res)
                rows.append(row)
    ginfo["methods_seconds"] = time.perf_counter() - t_methods
    ginfo["heavy_wait"] = heavy_wait
    df = pd.DataFrame(rows)[E3.COLUMNS]
    return df, ginfo


def vendor_estimate(t: np.ndarray, n: int, rule: str, seed: int) -> np.ndarray:
    """The frozen rule's estimate on the table (raw values; for V5, P2 and the seed spread S5)."""
    C, _, E3 = modules()
    return np.asarray(C.build_rule(rule, n, seed)(E3.LookupGame(np.asarray(t, dtype=np.float64), n)),
                      dtype=np.float64).reshape(n)


def add_extra_columns(df, family: str, sec_per_coalition: float):
    df = df.copy()
    df["family"] = family
    df["threads"] = 1
    df["overhead_seconds"] = df["seconds"]
    df["model_seconds"] = df["n_distinct"].astype(float) * float(sec_per_coalition)
    df["sqrt_nmse"] = np.sqrt(df["nmse"].astype(float))
    return df
