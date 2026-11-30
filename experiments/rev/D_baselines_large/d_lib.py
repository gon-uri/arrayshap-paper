"""Item D: budgets, unit registry, games, calls and rows.

Imported by run_units.py, collect.py, analyze.py and the tests.  Paths are relative to this file;
``experiments/common.py``, ``experiments/e2_regime_map.py``, the frozen library and
``experiments/rev/shared`` are imported read-only.
"""
from __future__ import annotations

import functools
import glob
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
if REV not in sys.path:
    sys.path.insert(0, REV)
from shared import _paths  # noqa: E402  (experiments/ and experiments/vendor first on sys.path)

import numpy as np  # noqa: E402

EXP = _paths.EXPERIMENTS
ROOT = _paths.ROOT
RESULTS = os.path.join(HERE, "results")
UNITS_DIR = os.path.join(RESULTS, "units")
LOGS_DIR = os.path.join(RESULTS, "logs")
SMOKE_DIR = os.path.join(RESULTS, "smoke")
E2_ROWS = os.path.join(EXP, "results", "e2", "all_rows.csv")
E3_ROWS = os.path.join(EXP, "results", "e3", "all_rows.csv")

ITEM = "D_baselines_large"
INSTANCES = list(range(30))
SMOKE_INSTANCES = [30, 31]
TIMEOUT = 7200.0                      # soft time-out per call
PRUNE_TARGET = 1e-6                   # smallest target of Table 3
GB = 2.0 ** 30

DATASETS_BY_N = {8: "california_housing", 12: "bike_sharing", 13: "forest_fires", 14: "adult_census",
                 15: "real_estate", 30: "breast_cancer", 79: "nhanesi", 101: "communities_and_crime"}
N_OF = {ds: n for n, ds in DATASETS_BY_N.items()}
MODELS = ["xgb2", "xgb3", "xgb4", "xgb6", "rf"]
LARGE = [79, 101]
SMALL = [8, 12, 13, 14, 15, 30]
GRID_K = [5, 10, 20, 40, 100, 200, 400]
RULE_ORDER = ["hermite(1,1)", "hermite(2,1)", "hermite(2,2)", "hermite(3,2)", "simpson_oa", "hybrid", "ffd_rd"]
BUDGET_RULES = ["hermite(1,1)", "hermite(2,1)", "hermite(2,2)", "ffd_rd", "hybrid"]
CHEAP_BUDGET_RULES = ["hermite(3,2)", "simpson_oa"]

# rev pool at n >= 79 split by memory
HEAVY = ["OddSHAP-eta5", "kADDSHAP-3"]
D1_METHODS = ["OddSHAP-eta5", "SVARM"]
D2_METHODS = ["kADDSHAP-3"]
D2P_METHODS = ["PolySHAP-3"]

EXTRA_COLUMNS = ["part", "unit", "tier", "threads", "eval_seconds", "estimator_seconds", "sqrt_nmse", "solver",
                 "surrogate", "code_hash"]
BLOCKED_EXIT = 3


class Blocked(RuntimeError):
    """An input of the unit is missing (exit code 3: the pool retries in a later job)."""


# =========================================================================== schema
@functools.lru_cache(maxsize=1)
def e3_columns() -> list[str]:
    with open(E3_ROWS) as f:
        return f.readline().strip().split(",")


def row_columns() -> list[str]:
    return e3_columns() + EXTRA_COLUMNS


# =========================================================================== stored E2 rows
@functools.lru_cache(maxsize=1)
def e2_rows():
    """The stored E2 rows (read-only), the columns item D needs."""
    import pandas as pd

    cols = ["dataset", "n", "model", "instance", "method", "kind", "budget_tag", "budget", "n_distinct", "seed",
            "nmse", "status"]
    d = pd.read_csv(E2_ROWS, usecols=cols, low_memory=False)
    d["status"] = d.status.astype(str)
    return d


def e2_rule_budgets(dataset: str, model: str, instance: int) -> dict[str, int]:
    """rule -> distinct coalitions of the rule's ok row in E2 (that game)."""
    d = e2_rows()
    g = d[(d.dataset == dataset) & (d.model == model) & (d.instance == instance) & (d.kind != "baseline")
          & d.status.str.startswith("ok")]
    return {r.method: int(r.n_distinct) for r in g.itertuples()}


def rule_budget_list(n: int, rule_budgets: dict[str, int]) -> list[tuple[int, str]]:
    """[(budget, tag)] as e2_regime_map.run_game forms them: the budget-defining rules, rules of
    equal count joined by '|' in the order of common.RULES."""
    defining = BUDGET_RULES + (CHEAP_BUDGET_RULES if n <= 30 else [])
    by_budget: dict[int, list[str]] = {}
    for rule in RULE_ORDER:
        if rule in defining and rule in rule_budgets:
            by_budget.setdefault(int(rule_budgets[rule]), []).append(rule)
    return [(b, "|".join(by_budget[b])) for b in sorted(by_budget)]


@functools.lru_cache(maxsize=None)
def b_max(n: int) -> int:
    """Largest rule budget that ran at n in E2 (any rule, FFD-RD included, max over instances)."""
    d = e2_rows()
    g = d[(d.n == n) & (d.kind != "baseline") & d.status.str.startswith("ok")]
    return int(g.n_distinct.max())


# =========================================================================== budgets
def small_grid(n: int, bmax: int | None = None) -> list[tuple[int, str]]:
    """n <= 30: grid k n (kept if <= 2^n / 4) plus 2 B_max, as [(budget, tag)] sorted by budget."""
    bmax = b_max(n) if bmax is None else bmax
    out = [(k * n, f"grid:{k}n") for k in GRID_K if k * n <= 2 ** n / 4]
    out.append((2 * bmax, "grid:2xmax"))
    return sorted(out)


def large_grid(n: int) -> list[tuple[int, str]]:
    return [(k * n, f"grid:{k}n") for k in GRID_K]


def large_below(n: int, simpson: int) -> list[tuple[int, str]]:
    """n >= 79, budgets at or below the hybrid's: grid + Simpson budget."""
    return sorted(large_grid(n) + [(int(simpson), "simpson_oa")])


def large_above(b_hyb: int) -> list[tuple[int, str]]:
    """n >= 79, above the hybrid's budget: 1.5 and 2 times B_hyb (1.5 rounded down)."""
    return [(int(1.5 * b_hyb), "grid:1.5xhybrid"), (2 * int(b_hyb), "grid:2xhybrid")]


# =========================================================================== methods
def small_methods(n: int) -> list[str]:
    import common as C

    return C.baselines_for(n)


def large_light(n: int) -> list[str]:
    from shared import pool

    return [b for b, _ in pool.rev_baselines(n, require_validated=False) if b not in HEAVY]


# =========================================================================== memory / time estimates
def oddshap_gb(name: str, n: int, budget: int) -> float:
    import common as C

    return C.estimated_bytes(name, n, budget) / GB


def kadd3_gb(n: int, budget: int) -> float:
    from shared import kadd_kernel

    rows = budget // 2
    return kadd_kernel.estimate_peak_bytes(rows, n) / GB


def polyshap_gb(n: int, budget: int) -> float:
    import polyshap_kernel as PK

    m = budget - 2
    return PK.estimate_peak_bytes(m, n, deficiency=m - PK.structural_rank_bound(n, budget)) / GB


def round_gb(x: float) -> float:
    return float(np.ceil(x * 2) / 2)


HYB = {79: 39088, 101: 43070}              # E2 hybrid budgets (equal on every game; checked in tests)
SIMPSON = {79: 32926, 101: 32970}


# =========================================================================== unit registry
def _game_units(cls: str, n: int, tier: int, mem: float, est: float, threads: int = 1, extra: str = "") -> list[dict]:
    ds = DATASETS_BY_N[n]
    return [dict(unit=f"{cls}__{ds}__{m}__i{i:02d}{extra}", cls=cls, dataset=ds, n=n, models=[m], instances=[i],
                 tier=tier, mem_gb=mem, threads=threads, est_seconds=est, where="cluster")
            for m in MODELS for i in INSTANCES]


def all_units() -> list[dict]:
    """The manifest of item D."""
    units: list[dict] = []
    for n in LARGE:
        hyb, above = HYB[n], large_above(HYB[n])
        top_below = max(b for b, _ in large_below(n, SIMPSON[n]))
        units += _game_units("d1", n, 2, round_gb(oddshap_gb("OddSHAP-eta5", n, hyb) + 1.5), 600 if n == 79 else 720)
        units += _game_units("d2", n, 3, round_gb(kadd3_gb(n, hyb) + 1.5), 180 if n == 79 else 240)
        light_mem = max(oddshap_gb("OddSHAP", n, top_below), 1.0) + 1.5
        units += _game_units("d3la", n, 5, round_gb(light_mem), 420 if n == 79 else 600)
        heavy_mem = max(oddshap_gb("OddSHAP-eta5", n, top_below), kadd3_gb(n, top_below)) + 1.5
        units += _game_units("d3lh", n, 5, round_gb(heavy_mem), 480 if n == 79 else 660)
        units += _game_units("d3lb", n, 5, round_gb(oddshap_gb("OddSHAP", n, above[-1][0]) + 1.5), 600 if n == 79 else 840)
        units += _game_units("d3lbk", n, 5, round_gb(kadd3_gb(n, above[-1][0]) + 1.5), 600 if n == 79 else 900)
        for b, tag in above:
            short = tag.split(":")[1].replace("xhybrid", "x")
            units += _game_units("d3lb5", n, 6, round_gb(oddshap_gb("OddSHAP-eta5", n, b) + 1.5),
                                 600 if tag == "grid:1.5xhybrid" else 1500, threads=4, extra=f"__{short}")
        units += _game_units("d2p", n, 6, round_gb(polyshap_gb(n, hyb) + 1.5), 1500 if n == 79 else 2400)
    for n in (8, 12, 13, 14, 15):
        ds = DATASETS_BY_N[n]
        for m in MODELS:
            units.append(dict(unit=f"d3s__{ds}__{m}", cls="d3s", dataset=ds, n=n, models=[m], instances=list(INSTANCES),
                              tier=3, mem_gb=2.0, threads=1, est_seconds={8: 300, 12: 900, 13: 1200, 14: 1500, 15: 2400}[n],
                              where="cluster"))
    units += _game_units("d3s", 30, 3, 3.0, 3000)
    for u in units:
        u["result"] = os.path.relpath(result_path(u["unit"]), ROOT)
    return units


TIER_OF_CLASS = {"d1": 2, "d2": 3, "d3s": 3, "d3la": 5, "d3lh": 5, "d3lb": 5, "d3lbk": 5, "d3lb5": 6, "d2p": 6}
PART_OF_CLASS = {"d1": "D1", "d2": "D2", "d2p": "D2", "d3s": "D3S", "d3la": "D3L", "d3lh": "D3L", "d3lb": "D3L",
                 "d3lbk": "D3L", "d3lb5": "D3L"}


def unit_by_id(uid: str) -> dict:
    for u in all_units():
        if u["unit"] == uid:
            return u
    raise KeyError(uid)


def result_path(uid: str, out_dir: str | None = None) -> str:
    return os.path.join(out_dir or UNITS_DIR, f"{uid}.csv")


def manifest_line(u: dict) -> str:
    return json.dumps({k: u[k] for k in ("unit", "mem_gb", "threads", "est_seconds", "where", "tier", "result")})


# =========================================================================== provenance
def code_hash() -> str:
    h = hashlib.sha256()
    files = [os.path.join(HERE, f) for f in ("d_lib.py", "run_units.py", "polyshap_kernel.py")]
    files += [os.path.join(REV, "shared", f) for f in ("pool.py", "kadd_kernel.py")]
    for f in files:
        with open(f, "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()[:16]


def threads_used() -> int:
    for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        try:
            return int(os.environ[v])
        except (KeyError, ValueError):
            continue
    return 0          # unknown (library default)


def write_atomic(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# =========================================================================== games and calls
class TimedGame:
    """Accumulates the seconds spent inside the game (cost record)."""

    def __init__(self, game) -> None:
        self.game = game
        self.n = self.n_players = game.n
        self.seconds = 0.0

    def __call__(self, coalitions):
        t0 = time.perf_counter()
        try:
            return self.game(coalitions)
        finally:
            self.seconds += time.perf_counter() - t0


def build_context(dataset: str, model: str, instance: int) -> dict:
    import e2_regime_map as R

    ctx = R.build_context(dataset, model, instance, "paths")
    base = dict(ctx["base"])
    base["gt_rel_diff"] = base.pop("treeshap_rel_diff")
    ctx["base"] = base
    return ctx


def make_fn(name: str, n: int, budget: int, seed: int, info: dict):
    """Callable game -> Shapley estimates.  Everything is ``shared/pool.rev_fn`` (=
    ``common.build_baseline`` except OddSHAP with the LightGBM assertion and kADD-SHAP-3 at
    n >= 79 through the shared solver), except: the harness's kADD-SHAP at n <= 30 and the
    order-2 variants at n >= 79 are built with the same constructor as ``build_baseline`` so that
    the harness's solver path (``e2_solver``) can be recorded; PolySHAP-3 at n >= 79 goes through
    the kernel route (only after its validation)."""
    import common as C
    from shared import pool

    if name == "PolySHAP-3" and n >= 79:
        import polyshap_kernel as PK

        return lambda game: PK.polyshap_kernel_estimate(game, n, budget, seed, 3, info)
    if name.startswith("kADDSHAP-") and not pool.uses_kernel_solver(name, n):
        def run(game):
            ap = C.stable_regression("kADDSHAP")(n, max_order=int(name[9]),
                                                 pairing_trick=not name.endswith("unpaired"), random_state=seed)
            out = C.sv_from_iv(ap.approximate(budget, game), n)
            info["solver"] = f"e2_solver={ap.e2_solver}"
            return out
        return run
    if n >= 79:
        return pool.rev_fn(name, n, budget, seed, info)
    if name.startswith("OddSHAP"):
        return pool.rev_fn(name, n, budget, seed, info)     # same constructor + LightGBM assertion
    return C.build_baseline(name, n, budget, seed)


def call(ctx: dict, name: str, budget: int, seed: int, timeout: float = TIMEOUT) -> dict:
    """One baseline call through ``common.run_call`` (distinct coalitions charged)."""
    import common as C

    n = ctx["n"]
    info: dict = {}
    timed = TimedGame(ctx["game"])
    # the estimator is constructed inside the timed, guarded call, as e2_regime_map.call_baseline
    # (common.build_baseline builds shapiq's approximator eagerly)
    res = C.run_call(lambda g: make_fn(name, n, budget, seed, info)(g), timed, ctx["exact"], ctx["v_empty"],
                     ctx["v_grand"], timeout)
    terms = C.baseline_terms(name, n, budget)
    res["n_terms"] = terms
    res["underdetermined"] = (int(res["n_distinct"] < terms)
                              if np.isfinite(terms) and res["status"].startswith("ok") else np.nan)
    res["eval_seconds"] = timed.seconds
    res["estimator_seconds"] = float(res["seconds"]) - timed.seconds
    res["solver"] = str(info.get("solver", ""))
    res["surrogate"] = str(info.get("surrogate", ""))
    return res


def config_of(name: str, n: int, budget: int) -> str:
    from shared import pool

    if name == "PolySHAP-3" and n >= 79:
        return ("shapiq PolySHAP order 3 paired (shapiq 1.8.0 sample and weights); minimum-norm solve by "
                "rev/D_baselines_large/polyshap_kernel (kernel route)")
    return pool.rev_config(name, n, budget)


def odd_key(name: str, n: int, budget: int, seed: int):
    from shared import pool

    return pool.oddshap_dedup_key(name, n, budget, seed)


def skip_reason(name: str, n: int, budget: int) -> str:
    from shared import pool

    return pool.rev_skip_reason(name, n, budget)


def run_calls(ctx: dict, budgets: list[tuple[int, str]], methods: list[str], seeds: list[int], meta: dict,
              timeout: float = TIMEOUT, pruned: dict[str, str] | None = None,
              timed_out: set[str] | None = None, log=print) -> list[dict]:
    """All (budget, method, seed) calls of one game, budgets in increasing order, with the E2
    rules: paired kADD-2 skip, OddSHAP de-duplication within a budget, a method that timed out is
    skipped at larger budgets.  ``pruned``: method -> status for rows not run (pruning rule)."""
    n, base, blank = ctx["n"], ctx["base"], ctx["blank"]
    pruned = pruned or {}
    timed_out = set(timed_out or ())
    rows = []
    for budget, tag in sorted(budgets):
        odd_runs: dict = {}
        for name in methods:
            key0 = odd_key(name, n, budget, 0)
            for seed in seeds:
                row = dict(base, method=name, kind="baseline", budget_tag=tag, budget=int(budget), seed=int(seed),
                           config=config_of(name, n, budget), **meta)
                skip = skip_reason(name, n, budget)
                key = odd_key(name, n, budget, seed) if key0 is not None else None
                if skip:
                    row.update(blank, status=skip)
                elif name in pruned:
                    row.update(blank, status=pruned[name])
                elif name in timed_out:
                    row.update(blank, status="skipped:timeout_at_smaller_budget")
                elif key is not None and key in odd_runs:
                    first, res = odd_runs[key]
                    row.update(res, status=f"ok:same_run_as_{first}")
                else:
                    res = call(ctx, name, budget, seed, timeout)
                    if res["status"].startswith("timeout"):
                        timed_out.add(name)
                    if key is not None and res["status"] == "ok":
                        odd_runs[key] = (name, res)
                    row.update(res)
                    log(f"  {name:22s} budget {budget:6d} seed {seed:5d}: {row['status'][:60]}  "
                        f"{row['n_distinct']} distinct, {row['seconds']:.1f} s")
                rows.append(row)
    return rows


def finish_rows(rows: list[dict]) -> list[dict]:
    for r in rows:
        for c in ("eval_seconds", "estimator_seconds"):
            r.setdefault(c, 0.0 if str(r.get("status", "")).startswith("skipped") else np.nan)
        for c in ("solver", "surrogate"):
            r.setdefault(c, "")
        v = r.get("nmse", np.nan)
        r["sqrt_nmse"] = float(np.sqrt(v)) if v is not None and np.isfinite(v) and v >= 0 else np.nan
    return rows


# =========================================================================== reference rows (pruning)
@functools.lru_cache(maxsize=None)
def _unit_rows(path: str):
    import pandas as pd

    return pd.read_csv(path, low_memory=False)


def reference_rows(dataset: str, model: str, method: str, units_dir: str | None = None):
    """Rows of ``method`` at the hybrid's budget for (dataset, model): stored E2 rows for the E2
    pool, D1 / D2 unit files for OddSHAP-eta5, SVARM, kADDSHAP-3.  Raises Blocked when one of the 30
    instances is missing."""
    import pandas as pd

    n = N_OF[dataset]
    if method in D1_METHODS or (method in D2_METHODS and n >= 79):
        cls = "d1" if method in D1_METHODS else "d2"
        frames = []
        for i in INSTANCES:
            p = result_path(f"{cls}__{dataset}__{model}__i{i:02d}", units_dir)
            if not os.path.exists(p):
                raise Blocked(f"reference rows missing: {os.path.basename(p)}")
            frames.append(_unit_rows(p))
        d = pd.concat(frames, ignore_index=True)
    else:
        d = e2_rows()
        d = d[(d.dataset == dataset) & (d.model == model)]
    d = d[(d.method == method) & d.budget_tag.astype(str).str.split("|").map(lambda t: "hybrid" in t)]
    got = set(d.instance.astype(int))
    if not set(INSTANCES) <= got:
        raise Blocked(f"reference rows of {method} at the hybrid budget missing for instances "
                      f"{sorted(set(INSTANCES) - got)[:5]}")
    return d[d.instance.isin(INSTANCES)]


def reference_median(d) -> float:
    """Median over the 30 instances of nmse (seeds averaged within an instance) at the reference
    budget; a failed or missing call counts as not reached (+inf); ok rows without nmse
    (``ok:small_norm``) are left out."""
    vals = []
    for _, g in d.groupby("instance"):
        st = g.status.astype(str)
        if not st.str.startswith("ok").all():
            vals.append(np.inf)
            continue
        x = g.nmse.astype(float).values
        x = x[np.isfinite(x)]
        if len(x):
            vals.append(float(np.mean(x)))
    return float(np.median(vals)) if vals else np.inf


def prune_decision(dataset: str, model: str, methods: list[str], units_dir: str | None = None,
                   target: float = PRUNE_TARGET) -> tuple[dict[str, str], dict[str, float], set[str]]:
    """(pruned: method -> status, medians, timed_out_at_hybrid for this game is decided by the caller)."""
    pruned, med = {}, {}
    for m in methods:
        med[m] = reference_median(reference_rows(dataset, model, m, units_dir))
        if med[m] <= target:
            pruned[m] = "skipped:target_reached_at_smaller_budget"
    return pruned, med, set()


def timed_out_at_hybrid(dataset: str, model: str, instance: int, methods: list[str],
                        units_dir: str | None = None) -> set[str]:
    """Methods whose call at the hybrid's budget timed out in this game (E2 rule, applied above B_hyb)."""
    out = set()
    for m in methods:
        d = reference_rows(dataset, model, m, units_dir)
        st = d[d.instance == instance].status.astype(str)
        if st.str.startswith(("timeout", "skipped:timeout")).any():
            out.add(m)
    return out


def list_unit_files(units_dir: str | None = None) -> list[str]:
    return sorted(glob.glob(os.path.join(units_dir or UNITS_DIR, "*.csv")))
