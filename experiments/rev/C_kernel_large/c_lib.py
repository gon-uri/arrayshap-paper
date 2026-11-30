"""Item C (benchmark "E4"): settings, inputs, games, unit planning and the call/row machinery.

Paths are relative to this file.  Inputs prepared on the laptop (``prepare.py``) live in
``inputs/`` (synced to the cluster); results in ``results/``.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
if REV not in sys.path:
    sys.path.insert(0, REV)
from shared import pool  # noqa: E402  (puts experiments/ and experiments/vendor on sys.path)

INPUTS = os.path.join(HERE, "inputs")
RESULTS = os.path.join(HERE, "results")
UNITS_DIR = os.path.join(RESULTS, "units")
SMOKE_DIR = os.path.join(RESULTS, "smoke")

# =========================================================================== settings
DATASETS = {"breast_cancer": 30, "nhanesi": 79, "communities_and_crime": 101}
MODELS = ["svm", "block_mlp"]
INSTANCES = list(range(30))
SMOKE_INSTANCE = 99
PREP_INSTANCES = INSTANCES + [SMOKE_INSTANCE]
N_SEEDS = 3
GRID = (5, 10, 20, 40, 100, 200, 400)
HEAVY_BYTES = 6 * 2 ** 30          # light/heavy split of the calls (C.estimated_bytes)
MEM_CAP_BYTES = 48 * 2 ** 30       # a heavy call estimated above this is not run (skipped:memory_cap)
TIMEOUT = {"light": 900.0, "kadd": 3600.0, "heavy": 3600.0}
THREADS = {"light": 1, "kadd": 1, "heavy": 8}
TIER = 2
GT_TOL = 1e-10                     # strict agreement (recorded flags)
GT_TOL_HARD = 1e-6                 # refusal bound
TARGET = "empirical"
VENDOR_SHA256 = "af742c1644a51ec9"

EXTRA_COLUMNS = ["seed_index", "unit", "threads", "rel_err", "target", "bg_size", "seconds_model",
                 "seconds_estimator", "model_calls", "solver", "surrogate"]


def common():
    import common as C

    return C


def e3():
    import e3_blackbox as E3

    return E3


def row_columns() -> list[str]:
    """The column schema of experiments/results/e3/all_rows.csv, then this item's extra columns."""
    return list(e3().COLUMNS) + ["n_features_used"] + EXTRA_COLUMNS


def stem(model: str, dataset: str, instance: int) -> str:
    return f"{dataset}__{model}__i{instance:03d}"


def write_atomic(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def write_json(path: str, obj) -> None:
    write_atomic(path, json.dumps(obj, indent=1, sort_keys=True, default=_jsonable) + "\n")


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))


def vendor_ok() -> bool:
    return e3().vendor_sha256() == VENDOR_SHA256


# =========================================================================== inputs
def svm_path(dataset):
    return os.path.join(INPUTS, f"svm_{dataset}.npz")


def bmlp_path(dataset):
    return os.path.join(INPUTS, f"bmlp_{dataset}.npz")


def rows_path(dataset):
    return os.path.join(INPUTS, f"rows_{dataset}.npz")


def table_path(dataset, instance):
    return os.path.join(INPUTS, "tables", f"bmlp_{dataset}_i{instance:03d}.npz")


def gameinfo_path(model, dataset, instance):
    return os.path.join(INPUTS, "gameinfo", stem(model, dataset, instance) + ".json")


BUDGETS_PATH = os.path.join(INPUTS, "budgets.json")
VALIDATION_PATH = os.path.join(INPUTS, "validation.json")
MODEL_INFO_PATH = os.path.join(INPUTS, "model_info.csv")


def game_rows(dataset: str, instance: int):
    """(x, background) of a game (E2's explained row and background rows, from inputs/)."""
    with np.load(rows_path(dataset)) as z:
        pos = int(np.nonzero(z["instances"] == instance)[0][0])
        return z["X"][pos].astype(np.float64), z["bg"][pos].astype(np.float64)


def load_gameinfo(model, dataset, instance) -> dict:
    with open(gameinfo_path(model, dataset, instance)) as f:
        return json.load(f)


def validation_passed() -> bool:
    try:
        with open(VALIDATION_PATH) as f:
            return bool(json.load(f).get("passed", False))
    except (OSError, ValueError):
        return False


# =========================================================================== games and exact values
def build_svm_game(dataset, instance):
    import productgame as PG

    p = PG.load_params(svm_path(dataset))
    x, bg = game_rows(dataset, instance)
    LU, LW, coef, const = PG.game_pairs(p, x, bg)
    return PG.ProductGame(LU, LW, coef, const), (LU, LW, coef), x, bg


def build_bmlp_game(dataset, instance):
    import block_mlp as BM

    p = BM.load(bmlp_path(dataset))
    with np.load(table_path(dataset, instance)) as z:
        tables = [z[f"t_{k}"] for k in range(p["K"])]
        const = float(z["const"])
    x, bg = game_rows(dataset, instance)
    return BM.BlockGame(tables, const, p["blocks"], DATASETS[dataset]), (tables, p["blocks"]), x, bg


def recompute_exact(model, parts, n):
    """Exact values on this machine (Implementation A for svm; per-block direct and Moebius for
    block_mlp) -> (phi, check_vector) where check_vector is a second implementation where cheap."""
    if model == "svm":
        import productgame as PG

        LU, LW, coef = parts
        phi, _ = PG.product_shapley(LU, LW, coef)
        return phi, None
    import block_mlp as BM

    tables, blocks = parts
    ex = BM.block_exact(tables, blocks, n)
    return ex["phi"], ex["phi_moebius"]


def build_context(model: str, dataset: str, instance: int) -> dict:
    """ctx for the calls (as e2_regime_map.build_context): game, exact (the stored laptop values),
    v_empty, v_grand, base row, blank row; plus the ground-truth check on this machine.  Raises
    GroundTruthRefused when the recomputed exact values disagree beyond GT_TOL_HARD."""
    C = common()
    n = DATASETS[dataset]
    gi = load_gameinfo(model, dataset, instance)
    if not (gi.get("gt_hard_ok") and gi.get("eff_hard_ok")):
        raise GroundTruthRefused(f"laptop ground truth failed: gt {gi.get('gt_rel_diff')} eff {gi.get('efficiency_rel')}")
    game, parts, x, bg = (build_svm_game if model == "svm" else build_bmlp_game)(dataset, instance)
    exact = np.array([gi[f"phi_{i}"] for i in range(n)], dtype=np.float64)
    v_empty, v_grand = (float(v) for v in game(np.array([np.zeros(n, bool), np.ones(n, bool)])))
    t0 = time.perf_counter()
    phi_here, check = recompute_exact(model, parts, n)
    nx = max(float(np.linalg.norm(exact)), 1e-300)
    here_rel = float(np.linalg.norm(phi_here - exact) / nx)
    eff_rel = float(abs(exact.sum() - (v_grand - v_empty)) / max(np.abs(exact).sum(), abs(v_grand - v_empty), 1e-300))
    floor_abs = 1e-12 * max(abs(v_empty), abs(v_grand), 1e-300)
    gt_check = dict(platform_rel_diff=here_rel, platform_eff_rel=eff_rel, gt_seconds=time.perf_counter() - t0)
    if check is not None:
        gt_check["platform_moebius_rel_diff"] = float(np.linalg.norm(check - phi_here) / nx)
    for k, v in gt_check.items():
        if k != "gt_seconds" and not (v <= GT_TOL_HARD or v * nx <= floor_abs):
            raise GroundTruthRefused(f"{k} = {v:.2e} > {GT_TOL_HARD:g}")
    order = int(gi["realised_order"])
    n_active = int((x[None, :] != bg).any(0).sum())
    base = dict(dataset=dataset, n=n, model=model, nominal_depth=order, realised_order=order, instance=instance,
                ground_truth=gi["ground_truth"], gt_rel_diff=gi["gt_rel_diff"], n_active=n_active,
                n_features_used=n, target=TARGET, bg_size=len(bg))
    norm = float(np.sum(exact ** 2))
    blank = dict(n_distinct=0, nmse=np.nan, sq_err=np.nan, exact_norm_sq=norm, small_norm=int(norm < C.SMALL_NORM),
                 max_abs_err=np.nan, efficiency_gap=np.nan, seconds=0.0, maxrss_mb=np.nan, n_terms=np.nan,
                 underdetermined=np.nan, n_zero=np.nan, warnings="", rel_err=np.nan, seconds_model=np.nan,
                 seconds_estimator=np.nan, model_calls=np.nan, solver="", surrogate="")
    return dict(game=game, exact=exact, v_empty=v_empty, v_grand=v_grand, n=n, base=base, blank=blank,
                gt_check=gt_check)


class GroundTruthRefused(RuntimeError):
    pass


class TimedGame:
    """Wraps the model-level game (below C.CountedGame): time and number of calls of the model."""

    def __init__(self, game) -> None:
        self.game, self.n, self.n_players = game, game.n, game.n
        self.seconds, self.calls = 0.0, 0

    def __call__(self, coalitions):
        t0 = time.perf_counter()
        try:
            return self.game(coalitions)
        finally:
            self.seconds += time.perf_counter() - t0
            self.calls += 1


# =========================================================================== rules and budgets
def rules_for(n: int) -> list[str]:
    """Rules run at n: every rule at n = 30; at n >= 79 H(1,1), H(2,1), H(2,2), H(3,2)
    (recorded as skipped: above C.MAX_RULE_EVALS), hybrid, FFD-RD (Simpson at n = 30 only)."""
    C = common()
    return list(C.RULES) if n <= C.CHEAP_N else [r for r in C.RULES if r != "simpson_oa"]


def budget_rules_for(n: int) -> list[str]:
    C = common()
    return list(C.BUDGET_RULES) + (list(C.CHEAP_BUDGET_RULES) if n <= C.CHEAP_N else [])


def realised_rule_count(rule: str, n: int, seed: int) -> int:
    """Distinct coalitions the rule evaluates (on a cheap linear game; the set does not depend on
    the values)."""
    C = common()
    w = np.arange(1, n + 1, dtype=np.float64)

    class Lin:
        def __init__(self):
            self.n = self.n_players = n

        def __call__(self, c):
            return np.atleast_2d(np.asarray(c, dtype=bool)) @ w

    g = C.CountedGame(Lin())
    C.build_rule(rule, n, seed)(g)
    return int(g.n_distinct)


def load_budgets() -> dict:
    with open(BUDGETS_PATH) as f:
        return json.load(f)


def rule_budgets(n: int, instance: int, budgets: dict | None = None) -> dict:
    """{rule: realised count} of the budget rules at (n, instance) (from inputs/budgets.json)."""
    b = (budgets or load_budgets())[str(n)][str(instance)]
    return {r: int(b[r]) for r in budget_rules_for(n)}


def two_hyb(n: int, budgets: dict | None = None) -> int | None:
    """grid:2hyb = n * ceil(2 * max over the 30 instances of the hybrid count / n), at n >= 79."""
    if n <= common().CHEAP_N:
        return None
    b = budgets or load_budgets()
    mx = max(int(b[str(n)][str(i)]["hybrid"]) for i in INSTANCES)
    return int(n * math.ceil(2 * mx / n))


def baseline_budgets(n: int, instance: int, budgets: dict | None = None) -> dict[int, list[str]]:
    """{budget: tags}: the rule budgets, the grid k n, and grid:2hyb at n >= 79."""
    budgets = budgets or load_budgets()
    out: dict[int, list[str]] = {}
    for rule, cnt in rule_budgets(n, instance, budgets).items():
        out.setdefault(int(cnt), []).append(rule)
    for k in GRID:
        out.setdefault(k * n, []).append(f"grid:{k}n")
    h2 = two_hyb(n, budgets)
    if h2:
        out.setdefault(h2, []).append("grid:2hyb")
    return out


def is_rule_budget(tags: list[str]) -> bool:
    return any(not t.startswith("grid:") for t in tags)


# =========================================================================== unit planning
def seeds(instance: int) -> list[int]:
    return [instance + 1000 * j for j in range(N_SEEDS)]


def call_bytes(name: str, n: int, budget: int) -> float:
    return float(common().estimated_bytes(name, n, budget))


def plan_calls(model: str, dataset: str, instance: int, j: int, part: str, budgets: dict | None = None):
    """[(budget, tag, name)] of the baseline calls of a unit, in E2's order (budget ascending, then
    pool order).  Parts: light (calls <= 6 GB, kADD-3 excluded at n >= 79), kadd (n >= 79:
    kADD-3 at the rule budgets), heavy (n >= 79: calls > 6 GB)."""
    n = DATASETS[dataset]
    allb = baseline_budgets(n, instance, budgets)
    names = [b for b, _ in pool.rev_baselines(n, require_validated=False)]
    top_rule = max(b for b, t in allb.items() if is_rule_budget(t))
    out = []
    for budget in sorted(allb):
        tags = allb[budget]
        tag = "|".join(tags)
        for name in names:
            kadd = pool.uses_kernel_solver(name, n)
            if kadd:
                # kADD-SHAP-3 also
                # runs on the grid budgets up to the largest rule budget, so that it has a curve.
                if part == "kadd" and (is_rule_budget(tags) or budget <= top_rule):
                    out.append((budget, tag, name))
                continue
            heavy = call_bytes(name, n, budget) > HEAVY_BYTES
            if (part == "heavy") == heavy and part != "kadd":
                out.append((budget, tag, name))
    return out


def parts_for(n: int) -> list[str]:
    return ["light"] if n <= common().CHEAP_N else ["light", "kadd", "heavy"]


def unit_id(model, dataset, instance, j, part) -> str:
    return f"{model}__{dataset}__i{instance:03d}__s{j}__{part}"


def parse_unit(uid: str):
    model, dataset, inst, sj, part = uid.split("__")
    return model, dataset, int(inst[1:]), int(sj[1:]), part


def all_units() -> list[str]:
    out = []
    for dataset, n in DATASETS.items():
        for part in parts_for(n):
            for model in MODELS:
                for i in INSTANCES:
                    for j in range(N_SEEDS):
                        out.append(unit_id(model, dataset, i, j, part))
    return out


def unit_result_path(uid: str) -> str:
    return os.path.join(UNITS_DIR, uid + ".csv")


def declared_gb(model, dataset, instance, j, part, budgets=None) -> float:
    """Declared peak memory (GB) of a unit."""
    n = DATASETS[dataset]
    calls = plan_calls(model, dataset, instance, j, part, budgets)
    base_gb = 1.5 if model == "svm" else 1.0
    if part == "kadd":
        from shared import kadd_kernel as KK

        top = max([b for b, _, _ in calls] or [2 * n])
        est = KK.estimate_peak_bytes(top // 2 + 1, n) / 2 ** 30
        return float(math.ceil(2 * (est + base_gb)) / 2)
    top = max([call_bytes(nm, n, b) for b, _, nm in calls if call_bytes(nm, n, b) <= MEM_CAP_BYTES] or [0.0]) / 2 ** 30
    if part == "heavy":
        return float(min(48.0, max(36.0, math.ceil(top + 2.0))))
    return float(math.ceil(2 * (top + base_gb)) / 2)


def est_seconds(model, dataset, part) -> float:
    n = DATASETS[dataset]
    if part == "light":
        return 1200.0 if n <= 30 else (2400.0 if model == "svm" else 1200.0)
    if part == "kadd":
        return 700.0 if n == 79 else 900.0
    return 2400.0 if n == 79 else 3600.0


def tier_of(part: str, j: int) -> int:
    """Light and kadd units in tier 2; the heavy units (calls
    above 6 GB, 8 threads) after them, seed 0 in tier 3 and seeds 1 and 2 in tier 5."""
    if part != "heavy":
        return TIER
    return 3 if j == 0 else 5


# =========================================================================== calls -> rows
def threads_now() -> int:
    try:
        return int(os.environ.get("OMP_NUM_THREADS", "0")) or 0
    except ValueError:
        return 0


def blas_threads_check(expected: int) -> str:
    """'' or a warning when threadpoolctl reports other than ``expected`` BLAS/OpenMP threads."""
    try:
        from threadpoolctl import threadpool_info

        bad = sorted({(d.get("internal_api"), d.get("num_threads")) for d in threadpool_info()
                      if d.get("num_threads") not in (expected, None)})
        return "" if not bad else f"threads_mismatch:{bad}"[:120]
    except Exception as e:  # noqa: BLE001
        return f"threadpoolctl:{type(e).__name__}"


def run_one(ctx, fn, timeout: float) -> dict:
    """C.run_call on a TimedGame; adds rel_err, seconds_model, seconds_estimator, model_calls."""
    C = common()
    tg = TimedGame(ctx["game"])
    res = C.run_call(fn, tg, ctx["exact"], ctx["v_empty"], ctx["v_grand"], timeout)
    res["rel_err"] = float(np.sqrt(res["nmse"])) if np.isfinite(res["nmse"]) else np.nan
    res["seconds_model"] = tg.seconds
    res["seconds_estimator"] = float(res["seconds"]) - tg.seconds if np.isfinite(res["seconds"]) else np.nan
    res["model_calls"] = tg.calls
    return res


def call_rule(ctx, rule: str, instance: int, timeout: float) -> dict:
    res = run_one(ctx, common().build_rule(rule, ctx["n"], instance), timeout)
    res.update(n_terms=np.nan, underdetermined=np.nan)
    return res


def call_baseline(ctx, name: str, budget: int, seed: int, timeout: float, kadd_validated: bool = True) -> dict:
    C = common()
    n = ctx["n"]
    info: dict = {}
    if pool.uses_kernel_solver(name, n) and not kadd_validated:
        return dict(ctx["blank"], status="skipped:kadd_solver_not_validated")
    # the estimator is constructed inside the timed, guarded call (as e2_regime_map.call_baseline);
    # pool.rev_fn builds shapiq's approximator eagerly for most baselines
    res = run_one(ctx, lambda g: pool.rev_fn(name, n, budget, seed, info)(g), timeout)
    terms = C.baseline_terms(name, n, budget)
    res["n_terms"] = terms
    res["underdetermined"] = (int(res["n_distinct"] < terms)
                              if np.isfinite(terms) and res["status"].startswith("ok") else np.nan)
    res["solver"] = str(info.get("solver", ""))
    res["surrogate"] = str(info.get("surrogate", ""))
    return res


def run_unit_rows(model, dataset, instance, j, part, timeout=None, budgets=None, only=None, log=print):
    """All rows of one unit (list of dicts).  ``only`` (smoke): a filter on (kind, method, budget_tag)."""
    import pandas as pd  # noqa: F401  (imported before any timed call)
    import shapiq.approximator  # noqa: F401

    C = common()
    n = DATASETS[dataset]
    uid = unit_id(model, dataset, instance, j, part)
    timeout = TIMEOUT[part] if timeout is None else timeout
    budgets = budgets or load_budgets()
    thr = threads_now()
    warn_thr = blas_threads_check(thr) if thr else ""
    common_cols = dict(seed_index=j, unit=uid, threads=thr)
    try:
        ctx = build_context(model, dataset, instance)
    except GroundTruthRefused as e:
        rows = []
        for budget, tag, name in plan_calls(model, dataset, instance, j, part, budgets):
            rows.append(dict(dataset=dataset, n=n, model=model, instance=instance, method=name, kind="baseline",
                             config=pool.rev_config(name, n, budget), budget_tag=tag, budget=budget,
                             seed=seeds(instance)[j], status=f"refused:ground_truth:{e}"[:160], **common_cols))
        return rows, dict(refused=str(e))
    base, blank = ctx["base"], ctx["blank"]
    rows = []
    if part == "light" and j == 0:
        own = rule_budgets(n, instance, budgets)
        for rule in rules_for(n):
            if only and not only("rule", rule, rule):
                continue
            count = C.rule_count(rule, n, instance)
            row = dict(base, method=rule, kind=C.RULE_KIND[rule], config=f"shapcub {rule} seed={instance}",
                       budget_tag=rule, budget=count, seed=instance, **common_cols)
            reason = C.rule_skip_reason(count, n)
            if reason:
                row.update(blank, status=reason)
            else:
                res = call_rule(ctx, rule, instance, timeout)
                if res["status"].startswith("ok"):
                    row["budget"] = int(res["n_distinct"])
                    if res["n_distinct"] != count:
                        res["status"] += f":count_differs_from_theory({count})"
                    if rule in own and int(res["n_distinct"]) != own[rule]:
                        res["warnings"] = (res["warnings"] + f" | budget_differs_from_inputs({own[rule]})").strip(" |")
                row.update(res)
            log(f"  {rule:14s} {row['status']:10s} nmse={row.get('nmse', np.nan):.3e} {row.get('seconds', 0):.1f}s")
            rows.append(row)
    seed = seeds(instance)[j]
    kadd_ok = pool.kadd_validated()
    timed_out: set[str] = set()
    odd_runs: dict = {}
    for budget, tag, name in plan_calls(model, dataset, instance, j, part, budgets):
        if only and not only("baseline", name, tag):
            continue
        row = dict(base, method=name, kind="baseline", budget_tag=tag, budget=budget, seed=seed,
                   config=pool.rev_config(name, n, budget), **common_cols)
        key = pool.oddshap_dedup_key(name, n, budget, seed)
        skip = pool.rev_skip_reason(name, n, budget)
        if skip:
            row.update(blank, status=skip)
        elif call_bytes(name, n, budget) > MEM_CAP_BYTES and not pool.uses_kernel_solver(name, n):
            row.update(blank, status="skipped:memory_cap")
        elif name in timed_out:
            row.update(blank, status="skipped:timeout_at_smaller_budget")
        elif key is not None and (key, budget) in odd_runs:
            first, res = odd_runs[(key, budget)]
            row.update(res, status=f"ok:same_run_as_{first}")
        else:
            res = call_baseline(ctx, name, budget, seed, timeout, kadd_ok)
            if res["status"].startswith("timeout"):
                timed_out.add(name)
            if key is not None and res["status"] == "ok":
                odd_runs[(key, budget)] = (name, res)
            row.update(res)
        if warn_thr:
            row["warnings"] = (str(row.get("warnings", "")) + " | " + warn_thr).strip(" |")
        log(f"  {name:22s} {budget:6d} {row['status'][:30]:30s} nmse={row.get('nmse', np.nan):.3e} "
            f"{row.get('seconds', 0):.1f}s")
        rows.append(row)
    return rows, dict(gt_check=ctx["gt_check"])


def rows_frame(rows):
    import pandas as pd

    cols = row_columns()
    df = pd.DataFrame(rows)
    for c in cols:
        if c not in df.columns:
            df[c] = np.nan
    return df[cols]
