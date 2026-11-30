"""Item A (design against weights): regressions fitted on the hybrid's own coalition set E.

Library used by ``run_units.py``, ``validate.py``, ``collect.py``, ``analyze.py`` and the tests.
Nothing outside this folder
is modified: ``experiments/common.py``, ``experiments/e3_blackbox.py``, the frozen library
``experiments/vendor/shapcub`` and the shared code ``experiments/rev/shared`` are imported read-only.

E(n, seed) = D(2,2) u A(n, seed) is evaluated ONCE per game (``common.CountedGame``); every estimator
then receives a ``FixedGame`` that serves only those values and raises ``OutsideSetError`` for any
other coalition.  The regressions run as shapiq 1.8.0 estimators whose sampler is replaced by the
shared ``FixedSampler`` (weighting own / strat / kernel), or through the shared minimum-norm kernel
solver (``kadd_kernel.solve_kadd``) for kADD-SHAP-3 at n >= 79, kADD-SHAP-5 at every n and the
validation duplicate kADD-SHAP-3-ks at n <= 30.
"""
from __future__ import annotations

import gc
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
if REV not in sys.path:
    sys.path.insert(0, REV)

from shared import _paths  # noqa: E402  (experiments/ and experiments/vendor on sys.path)
from shared import fixed_sampler as FS  # noqa: E402
from shared import kadd_kernel as KK  # noqa: E402
from shared import pool as POOL  # noqa: E402

import numpy as np  # noqa: E402

EXP = _paths.EXPERIMENTS
ROOT = _paths.ROOT
VENDOR = _paths.VENDOR
RESULTS = os.path.join(HERE, "results")
UNITS_DIR = os.path.join(RESULTS, "units")
SMOKE_DIR = os.path.join(RESULTS, "smoke")
INPUTS = os.path.join(HERE, "inputs")
STORED_RULES = os.path.join(INPUTS, "stored_rules.csv")
VALIDATION_DIR = os.path.join(HERE, "validation")

# ----------------------------------------------------------------------------- settings
E3_DATASETS = {"bike_sharing": 12, "adult_census": 14, "real_estate": 15, "breast_cancer": 16}
E3_MODELS = ["poly2", "poly3", "mlp", "knn", "svm"]
E2_DATASETS = {"bike_sharing": 12, "forest_fires": 13, "adult_census": 14, "real_estate": 15,
               "breast_cancer": 30, "nhanesi": 79, "communities_and_crime": 101}
E2_MODELS = ["xgb2", "xgb3", "xgb4", "xgb6", "rf"]
INSIDE = {"poly2", "poly3", "xgb2", "xgb3", "xgb4"}          # fixed from the model
ORDER2 = {"poly2", "xgb2"}                                    # KS is exact there (theory 3.1)
INSTANCES = list(range(30))
SMOKE_INSTANCE = 30
WEIGHTINGS = ("own", "strat", "kernel")
LARGE_N = 79
SMALL_N_MAX = 30
BATCH = 20_000                                               # batch_size of the rule calls (common.build_rule)

# ----------------------------------------------------------------------------- tolerances
FLOOR = 1e-16
TOL_CHECK1 = 1e-9            # recomputed rule nmse vs stored row (relative)
ROUNDOFF = 1e-20             # both stored and recomputed nmse below this: round-off, passes (as V0)
TOL_EXACT = 1e-16            # checks 4, 5
TOL_KS_EXACT = 1e-10         # check 4 for shapiq's KernelSHAP (penalised normal equations)
TOL_KS_INSIDE = 1e-6         # check 5 for shapiq's KernelSHAP rows (solver-noise guard); the
                             # exactness itself is checked by check 5k (kernel solver, order 1, < 1e-16)
TOL_CHECK6_KS = 1e-5         # KS vs K2 (relative, phi)
TOL_CHECK6_KERNEL = 1e-8     # kernel solver order 1 vs order 2 (relative, phi)
TOL_CHECK7 = 1e-6            # K3-ks vs K3 (shapiq gelsy) (relative, phi)
TIMEOUT_SMALL = 300.0
TIMEOUT_LARGE = 1800.0

# ----------------------------------------------------------------------------- estimators
SHAPIQ_ESTIMATORS = ("KernelSHAP", "kADDSHAP-2", "kADDSHAP-3", "OddSHAP", "OddSHAP-eta5", "PolySHAP-3")
PRIMARY = ("KernelSHAP", "kADDSHAP-3", "OddSHAP", "OddSHAP-eta5", "PolySHAP-3")
ODD_ETA = {"OddSHAP": 10, "OddSHAP-eta5": 5}
KERNEL_ORDER = {"kADDSHAP-3": 3, "kADDSHAP-3-ks": 3, "kADDSHAP-5": 5}

# ----------------------------------------------------------------------------- row schema
E3_COLUMNS = [
    "dataset", "n", "model", "nominal_depth", "realised_order", "instance", "method", "kind",
    "config", "budget_tag", "budget", "n_distinct", "seed", "nmse", "sq_err", "exact_norm_sq",
    "small_norm", "max_abs_err", "efficiency_gap", "seconds", "maxrss_mb", "status",
    "ground_truth", "gt_rel_diff", "n_active", "n_terms", "underdetermined", "n_zero", "warnings",
]
EXTRA_COLUMNS = ["study", "unit", "estimator", "weighting", "solver", "path", "rank", "m_kernel", "gap",
                 "min_pivot_rel", "separated", "rank_flag", "checks", "sqrt_nmse", "eval_seconds",
                 "threads", "set_size", "treeshap_rel_diff", "n_features_used"]
COLUMNS = E3_COLUMNS + EXTRA_COLUMNS


def uses_kernel(est: str, n: int) -> bool:
    """The shared kernel solver: K3 at n >= 79, K5 and the validation duplicate K3-ks everywhere."""
    return est in ("kADDSHAP-3-ks", "kADDSHAP-5") or (est == "kADDSHAP-3" and n >= LARGE_N)


def method_name(est: str, weighting: str, where: str = "E") -> str:
    return f"{est}@{where}/{weighting}"


def _common():
    import common

    return common


# ============================================================================= the coalition set
def build_E(n: int, seed: int):
    """(E, D): E = unique rows of D(2,2) u A(n, seed) exactly as the rule builds them
    (rules.py hybrid); D = D(2,2) (sizes 0, 1, 2, n-2, n-1, n)."""
    from shapcub import designs

    A = designs.assign_columns(n, None, seed)
    D = designs.end_layers(n, 2, 2)
    E = designs.unique_coalitions(np.vstack([D, A]))[0]
    D = designs.unique_coalitions(D)[0]
    return np.asarray(E, dtype=bool), np.asarray(D, dtype=bool)


def complement_closed(C) -> bool:
    C = np.asarray(C, dtype=bool)
    keys = {r.tobytes() for r in np.packbits(C, axis=1)}
    return all(r.tobytes() in keys for r in np.packbits(~C, axis=1))


def paired_subset(E, D, n_pairs: int, seed: int = 0):
    """D plus ``n_pairs`` complementary pairs of the array part of E (smoke tests only)."""
    keyD = {r.tobytes() for r in np.packbits(D, axis=1)}
    rest = np.array([i for i, r in enumerate(np.packbits(E, axis=1)) if r.tobytes() not in keyD])
    keys = {np.packbits(E[i]).tobytes(): i for i in rest}
    reps = [i for i in rest if keys[np.packbits(~E[i]).tobytes()] > i]
    rng = np.random.default_rng(seed)
    pick = rng.choice(reps, size=min(n_pairs, len(reps)), replace=False)
    rows = [E[i] for i in pick] + [~E[i] for i in pick]
    return np.vstack([D] + [np.asarray(rows, dtype=bool)])


# ============================================================================= estimators
def make_shapiq(est: str, n: int, seed: int):
    """A fresh shapiq 1.8.0 estimator exactly as ``common.build_baseline`` constructs it."""
    C = _common()
    from shapiq import approximator as A

    if est == "KernelSHAP":
        return C.stable_regression("KernelSHAP")(n, pairing_trick=True, random_state=seed)
    if est in ("kADDSHAP-2", "kADDSHAP-3", "kADDSHAP-5"):
        return C.stable_regression("kADDSHAP")(n, max_order=int(est[9]), pairing_trick=True, random_state=seed)
    if est in ODD_ETA:
        ap = A.OddSHAP(n, interaction_factor=ODD_ETA[est], random_state=seed)
        POOL.assert_lightgbm_surrogate(ap)
        return ap
    if est == "PolySHAP-3":
        return A.PolySHAP(n, max_order=3, pairing_trick=True, random_state=seed)
    raise ValueError(est)


_SIZE_PROBS: dict = {}
_LOGK: dict = {}


def size_probs(est: str, n: int) -> np.ndarray:
    """The estimator's own size distribution (read from a freshly built estimator, not re-typed).
    Kernel-solver ids use kADD-SHAP's."""
    key = ("kADDSHAP-3" if est in KERNEL_ORDER else est, n)
    if key not in _SIZE_PROBS:
        _SIZE_PROBS[key] = np.asarray(make_shapiq(key[0], n, 0)._sampler._sampling_weights, dtype=np.float64)
    return _SIZE_PROBS[key]


def kadd_log_kernel(n: int) -> np.ndarray:
    """shapiq's log kernel weights of kADD-SHAP by coalition size (``_init_log_kernel_weights(1)``,
    as ``shared.pool.shapiq_kadd_sample``)."""
    if n not in _LOGK:
        _LOGK[n] = np.asarray(make_shapiq("kADDSHAP-3", n, 0)._init_log_kernel_weights(1), dtype=np.float64)
    return _LOGK[n]


def log_adj(E, est: str, weighting: str) -> np.ndarray:
    return FS.weighting_log_adj(E, weighting, size_probs(est, E.shape[1]) if weighting == "own" else None)


def kernel_weights(E, weighting: str) -> np.ndarray:
    """shapiq's row weights exp(log_kernel(|S|) + log_adj(S)) for the kernel solver."""
    n = E.shape[1]
    return np.exp(kadd_log_kernel(n)[E.sum(1)] + log_adj(E, "kADDSHAP-3", weighting))


def shapiq_fn(est: str, n: int, seed: int, E, la):
    """Callable game -> Shapley estimates: the estimator on the fixed set E with log adjustment la."""
    C = _common()

    def run(game):
        ap = make_shapiq(est, n, seed)
        FS.install(ap, FS.FixedSampler(E, la))
        return C.sv_from_iv(ap.approximate(len(E), game), n)
    return run


def kernel_fn(order: int, E, w, info: dict):
    """Callable game -> Shapley estimates by the shared kernel solver (the game is called once, on E)."""
    def run(game):
        vals = np.asarray(game(E), dtype=np.float64)
        res = KK.solve_kadd(E, w, vals, order=order)
        info["res"] = res
        return res.phi
    return run


def n_terms_of(est: str, n: int, m: int) -> float:
    C = _common()
    if est == "KernelSHAP":
        return float(n + 1)
    if est.startswith("kADDSHAP-"):
        return float(C.n_model_terms(n, int(est[9])))
    if est == "PolySHAP-3":
        return float(C.n_model_terms(n, 3))
    if est in ODD_ETA:
        return float(min(2.0 ** n, -(-m // ODD_ETA[est])))
    return float("nan")


def estimator_config(est: str, weighting: str, n: int, where: str = "E") -> str:
    sets = {"E": "E = D(2,2) u array (hybrid's set)", "D22": "D(2,2)"}[where]
    if uses_kernel(est, n):
        order = KERNEL_ORDER[est]
        return (f"kADD-SHAP order {order} on {sets}; weighting {weighting}; minimum-norm kernel solver "
                f"rev/shared/kadd_kernel (odd block, exact efficiency, rtol {KK.DEFAULT_RTOL:g})")
    solver = {"KernelSHAP": "shapiq KernelSHAP paired (shapiq's normal-equation solve)",
              "kADDSHAP-2": "shapiq kADDSHAP order 2 paired (harness gelsy)",
              "kADDSHAP-3": "shapiq kADDSHAP order 3 paired (harness gelsy, minimum norm)",
              "OddSHAP": "shapiq OddSHAP eta=10 (LGBMRegressor surrogate)",
              "OddSHAP-eta5": "shapiq OddSHAP eta=5 (LGBMRegressor surrogate)",
              "PolySHAP-3": "shapiq PolySHAP order 3 paired, as shipped"}[est]
    return f"{solver} on {sets} via FixedSampler; weighting {weighting}"


def plan(n: int) -> list[tuple[str, tuple[str, ...]]]:
    """[(estimator id, weightings)] run on E at n."""
    if n <= SMALL_N_MAX:
        return [("KernelSHAP", WEIGHTINGS), ("kADDSHAP-2", ("own",)), ("kADDSHAP-3", WEIGHTINGS),
                ("kADDSHAP-3-ks", WEIGHTINGS), ("kADDSHAP-5", WEIGHTINGS), ("OddSHAP", WEIGHTINGS),
                ("OddSHAP-eta5", WEIGHTINGS), ("PolySHAP-3", WEIGHTINGS)]
    return [("KernelSHAP", WEIGHTINGS), ("kADDSHAP-3", WEIGHTINGS), ("kADDSHAP-5", WEIGHTINGS),
            ("OddSHAP", ("own",)), ("OddSHAP-eta5", ("own",)), ("PolySHAP-3", WEIGHTINGS)]


def seeds_for(est: str, n: int, instance: int) -> list[int]:
    """OddSHAP's surrogate seeds (``common.baseline_seeds``); everything else is deterministic."""
    return _common().baseline_seeds(n, instance) if est in ODD_ETA else [instance]


# ============================================================================= rows
def metrics(est, exact, v_empty: float, v_grand: float) -> dict:
    """The accuracy fields of ``common.run_call`` for an estimate computed outside it."""
    C = _common()
    exact = np.asarray(exact, dtype=np.float64)
    norm = float(np.sum(exact ** 2))
    out = dict(nmse=np.nan, sq_err=np.nan, exact_norm_sq=norm, small_norm=int(norm < C.SMALL_NORM),
               max_abs_err=np.nan, efficiency_gap=np.nan, n_zero=np.nan, status="ok")
    est = np.asarray(est, dtype=np.float64).reshape(-1)
    if est.shape != exact.shape:
        out["status"] = f"error:ValueError:estimate has shape {est.shape}"
        return out
    if not np.isfinite(est).all():
        out["status"] = "error:non_finite_estimate"
        return out
    sq = float(np.sum((est - exact) ** 2))
    out.update(sq_err=sq, max_abs_err=float(np.abs(est - exact).max()),
               efficiency_gap=float(est.sum() - (v_grand - v_empty)),
               n_zero=int(np.sum((est == 0.0) & (exact != 0.0))))
    if norm >= C.SMALL_NORM:
        out["nmse"] = sq / norm
    else:
        out["status"] = "ok:small_norm"
    return out


def blank_row() -> dict:
    return {c: np.nan for c in COLUMNS} | dict(warnings="", checks="", status="", config="", solver="",
                                               path="", threads=1)


def finish_row(row: dict) -> dict:
    v = row.get("nmse")
    row["sqrt_nmse"] = float(np.sqrt(v)) if v is not None and np.isfinite(v) else np.nan
    return {c: row.get(c, np.nan) for c in COLUMNS}


def add_check(row: dict, k: str, ok: bool, value=None) -> None:
    """Record a validation check on a row; a failure marks the status ``error:check_<k>:...``."""
    txt = f"{k}={'pass' if ok else 'FAIL'}" + (f"({value:.2e})" if isinstance(value, float) else "")
    row["checks"] = (row.get("checks") or "") + (";" if row.get("checks") else "") + txt
    if not ok and not str(row.get("status", "")).startswith(f"error:check_{k}"):
        row["status"] = f"error:check_{k}:" + str(row.get("status", ""))


def rel(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def nmse_matches(new: float, stored: float, tol: float = TOL_CHECK1) -> tuple[bool, float]:
    if not (np.isfinite(new) and np.isfinite(stored)):
        return False, float("nan")
    if max(new, stored) < ROUNDOFF:
        return True, 0.0
    d = abs(new - stored) / max(abs(stored), 1e-300)
    return d <= tol, float(d)


# ============================================================================= stored rows (check 1)
_STORED = None


def stored_rules() -> dict:
    """{(study, dataset, model, instance, method): (nmse, n_distinct)} from inputs/stored_rules.csv."""
    global _STORED
    if _STORED is None:
        import pandas as pd

        if not os.path.exists(STORED_RULES):
            raise FileNotFoundError(f"{os.path.relpath(STORED_RULES, ROOT)} missing: run prepare_inputs.py")
        d = pd.read_csv(STORED_RULES)
        _STORED = {(r.study, r.dataset, r.model, int(r.instance), r.method): (float(r.nmse), int(r.n_distinct))
                   for r in d.itertuples()}
    return _STORED


# ============================================================================= game contexts
def e3_context(dataset: str, model: str, instance: int, allow_enumerate: bool = False) -> dict:
    """E3 game from the saved 2^n table, read-only (a table that fails E3's probe check raises; it is
    never renamed or rewritten).  ``allow_enumerate`` (smoke only, instances >= 30): enumerate in
    memory when no table is stored."""
    import e3_blackbox as E3

    b = E3.load_bundle(dataset)
    n, task = b["n"], b["task"]
    f = E3.output_fn(b["models"][model], model, task)
    x, bg = E3.game_rows(dataset, instance)
    path = E3.table_path(dataset, model, instance)
    t0 = time.perf_counter()
    if os.path.exists(path):
        t = np.load(path)
        probe = E3.probe_masks(dataset, model, instance, n)
        fresh = E3.value_of(f, x, bg, E3.coalition_bits(probe, n))
        if not (t.shape == (1 << n,) and t.dtype == np.float64 and np.isfinite(t).all()
                and np.allclose(t[probe], fresh, rtol=1e-12, atol=1e-12 * max(1.0, np.abs(fresh).max()))):
            raise RuntimeError(f"stored E3 table {E3.stem(dataset, model, instance)} fails the probe check")
    elif allow_enumerate:
        t = E3.enumerate_table(f, x, bg, E3.ENUM_ROWS[model])
    else:
        raise FileNotFoundError(f"no stored E3 table for {E3.stem(dataset, model, instance)}")
    sp = E3.spectrum(t, n)
    rec = sp["record"]
    if not (rec["gt_hard_ok"] and rec["eff_hard_ok"]):
        raise ValueError("E3 ground truth checks failed")
    ob = E3.order_bound(model, n)
    base = dict(dataset=dataset, n=n, model=model, nominal_depth=ob, realised_order=ob, instance=instance,
                ground_truth="enumeration", gt_rel_diff=rec["gt_rel_diff"],
                n_active=int((x[None, :] != bg).any(0).sum()), study="e3")
    return dict(game=E3.LookupGame(t, n), table=t, exact=np.asarray(sp["phi"], dtype=np.float64),
                v_empty=float(t[0]), v_grand=float(t[-1]), n=n, base=base, inside=model in INSIDE,
                order2=model in ORDER2, study="e3", setup_seconds=time.perf_counter() - t0)


def e2_context(dataset: str, model: str, instance: int) -> dict:
    """E2 tree game (``common.make_game``) and its reference ``common.path_exact`` (with the
    TreeSHAP cross-check of ``common.ground_truth``), as ``e2_regime_map.build_context``."""
    C = _common()
    t0 = time.perf_counter()
    game, x, bg, b = C.make_game(dataset, model, instance)
    n = b["n"]
    exact, ts = C.ground_truth(b["models"][model], b["ensembles"][model], x, bg, "paths")
    v_empty, v_grand = (float(v) for v in game(np.array([np.zeros(n, bool), np.ones(n, bool)])))
    info = b["info"][model]
    xf = np.asarray(x, dtype=np.float32)
    n_active = int((xf[None, :] != np.asarray(bg, dtype=np.float32)).any(0).sum())
    base = dict(dataset=dataset, n=n, model=model, nominal_depth=C.NOMINAL_DEPTH[model],
                realised_order=info["realised_order"], instance=instance, ground_truth="paths",
                gt_rel_diff=ts, treeshap_rel_diff=ts, n_active=n_active,
                n_features_used=info["n_features_used"], study="e2")
    return dict(game=game, table=None, exact=np.asarray(exact, dtype=np.float64), v_empty=v_empty,
                v_grand=v_grand, n=n, base=base, inside=model in INSIDE, order2=model in ORDER2, study="e2",
                setup_seconds=time.perf_counter() - t0)


def synthetic_context(n: int, game, exact, inside: bool, order2: bool = False, name: str = "synthetic",
                      table=None) -> dict:
    v = game(np.array([np.zeros(n, bool), np.ones(n, bool)]))
    base = dict(dataset=name, n=n, model=name, nominal_depth=np.nan, realised_order=np.nan,
                instance=SMOKE_INSTANCE, ground_truth="synthetic", gt_rel_diff=np.nan, n_active=n,
                study="synthetic")
    return dict(game=game, table=table, exact=np.asarray(exact, dtype=np.float64), v_empty=float(v[0]),
                v_grand=float(v[1]), n=n, base=base, inside=inside, order2=order2, study="synthetic",
                setup_seconds=0.0)


def banzhaf_from_table(t, n: int) -> np.ndarray:
    """Exact g_i(1/2) = 2^{-(n-1)} sum_{S not containing i} [v(S u i) - v(S)] from a 2^n table
    (index = mask, bit i <-> player i)."""
    m = np.arange(1 << n, dtype=np.int64)
    out = np.empty(n)
    for i in range(n):
        S = m[((m >> i) & 1) == 0]
        out[i] = np.sum(t[S | (1 << i)] - t[S]) / 2.0 ** (n - 1)
    return out


# ============================================================================= one game, n <= 30
def evaluate_E(ctx: dict, E) -> tuple[np.ndarray, float, int]:
    """Values of E, evaluated once through ``common.CountedGame`` (seconds, distinct count)."""
    C = _common()
    counted = C.CountedGame(ctx["game"])
    t0 = time.perf_counter()
    vals = np.asarray(counted(E), dtype=np.float64)
    return vals, time.perf_counter() - t0, counted.n_distinct


def _base_row(ctx, unit, method, kind, config, budget_tag, budget, seed, est="", weighting="",
              eval_seconds=np.nan, set_size=np.nan) -> dict:
    row = blank_row()
    row.update(ctx["base"])
    row.update(method=method, kind=kind, config=config, budget_tag=budget_tag, budget=int(budget), seed=int(seed),
               unit=unit, estimator=est, weighting=weighting, eval_seconds=eval_seconds, set_size=set_size,
               threads=int(os.environ.get("OMP_NUM_THREADS", "1") or 1))
    return row


def _kernel_fields(row: dict, res) -> None:
    row.update(solver="kadd_kernel", path=res.path, rank=res.rank, m_kernel=res.m_kernel, gap=res.gap,
               min_pivot_rel=res.min_pivot_rel, separated=int(res.separated), rank_flag=int(not res.separated))
    row["warnings"] = ((row.get("warnings") or "") + (" | " if row.get("warnings") else "") + res.tag())[:400]


def rule_rows(ctx: dict, unit: str, E, D, vals_E, instance: int, eval_seconds: float, check_stored: bool,
              timeout: float) -> tuple[list[dict], dict]:
    """Hybrid on E (with its levels), the reference rows from the same evaluations, and H(2,2) on D."""
    C = _common()
    import shapcub
    from shapcub import rules as R
    from shapcub import theory

    n = ctx["n"]
    exact, v0, vN = ctx["exact"], ctx["v_empty"], ctx["v_grand"]
    fgE = FS.FixedGame(E, values=vals_E)
    rows, phis = [], {}
    holder = {}

    def hyb(g):
        r = shapcub.hybrid(g, n, seed=instance, levels=True, batch_size=BATCH)
        holder["r"] = r
        return r.values
    res = C.run_call(hyb, fgE, exact, v0, vN, timeout)
    row = _base_row(ctx, unit, "hybrid", "rule", f"shapcub hybrid seed={instance} (values of E served by FixedGame)",
                    "hybrid", len(E), instance, eval_seconds=eval_seconds, set_size=len(E))
    row.update(res)
    count = theory.n_evaluations("hybrid", n, seed=instance)
    add_check(row, "2", res["n_distinct"] == len(E) == count and "OutsideSetError" not in res["status"])
    if check_stored:
        st = stored_rules().get((ctx["study"], ctx["base"]["dataset"], ctx["base"]["model"], instance, "hybrid"))
        if st is None:
            add_check(row, "1", False)
        else:
            ok, d = nmse_matches(res["nmse"], st[0])
            add_check(row, "1", ok and st[1] == len(E), d)
    rows.append(row)
    r = holder.get("r")
    if r is not None:
        phis["hybrid"] = r.values
        refs = {"H22@E": next(lv.values for lv in r.levels if lv.rule == "hermite(2,2)"),
                "Simpson@E": next(lv.values for lv in r.levels if lv.rule == "simpson_oa"),
                "hybrid-effcorr@E": r.efficient_values()}
        if ctx.get("table") is not None:
            nd = r.nodes
            mid = banzhaf_from_table(ctx["table"], n)
            refs["hybrid-exactmid@E"] = R._W_HYBRID @ np.array([nd["g0"], nd["dg0"], mid, nd["g1"], nd["dg1"]])
        cfg = {"H22@E": "H(2,2) level of shapcub.hybrid(levels=True), same evaluations",
               "Simpson@E": "Simpson level (same array) of shapcub.hybrid(levels=True), same evaluations",
               "hybrid-effcorr@E": "hybrid with the additive efficiency correction (efficient_values)",
               "hybrid-exactmid@E": "hybrid with g(1/2) replaced by the exact Banzhaf value from the 2^n table"}
        for name, phi in refs.items():
            rr = _base_row(ctx, unit, name, "reference", cfg[name], "hybrid", len(E), instance,
                           eval_seconds=eval_seconds, set_size=len(E))
            rr.update(metrics(phi, exact, v0, vN), n_distinct=len(E), seconds=0.0, maxrss_mb=C.maxrss_mb())
            rows.append(rr)
            phis[name] = phi
    # H(2,2) on the D(2,2) values (template's rule)
    vals_D = fgE(D)
    fgD = FS.FixedGame(D, values=vals_D)
    res = C.run_call(C.build_rule("hermite(2,2)", n, instance), fgD, exact, v0, vN, timeout)
    row = _base_row(ctx, unit, "hermite(2,2)", "rule", "shapcub hermite(2,2) on the D(2,2) values of E",
                    "hermite(2,2)", len(D), instance, eval_seconds=eval_seconds, set_size=len(D))
    row.update(res)
    add_check(row, "2", res["n_distinct"] == len(D) and "OutsideSetError" not in res["status"])
    if check_stored:
        st = stored_rules().get((ctx["study"], ctx["base"]["dataset"], ctx["base"]["model"], instance, "hermite(2,2)"))
        if st is None:
            add_check(row, "1b", False)
        else:
            ok, d = nmse_matches(res["nmse"], st[0])
            add_check(row, "1b", ok and st[1] == len(D), d)
    rows.append(row)
    return rows, phis


def regression_rows(ctx: dict, unit: str, E, D, vals_E, instance: int, eval_seconds: float,
                    timeout: float) -> tuple[list[dict], dict]:
    """Every regression on E at n <= 30 (one game), plus the template K3 on D(2,2)."""
    C = _common()
    n = ctx["n"]
    exact, v0, vN = ctx["exact"], ctx["v_empty"], ctx["v_grand"]
    rows, phis = [], {}

    def one(est, weighting, seed, fn, where="E", Cset=E, vals=vals_E, info=None):
        fg = FS.FixedGame(Cset, values=vals)
        holder = {}

        def wrapped(g):
            out = fn(g)
            holder["phi"] = np.asarray(out, dtype=np.float64)
            return out
        res = C.run_call(wrapped, fg, exact, v0, vN, timeout)
        tag = "hybrid" if where == "E" else "hermite(2,2)"
        row = _base_row(ctx, unit, method_name(est, weighting, where), "baseline",
                        estimator_config(est, weighting, n, where), tag, len(Cset), seed, est=est,
                        weighting=weighting, eval_seconds=eval_seconds, set_size=len(Cset))
        row.update(res)
        terms = n_terms_of(est, n, len(Cset))
        row["n_terms"] = terms
        row["underdetermined"] = int(res["n_distinct"] < terms) if res["status"].startswith("ok") else np.nan
        row["solver"] = "shapiq" if info is None else "kadd_kernel"
        if info is not None and "res" in info:
            _kernel_fields(row, info["res"])
        add_check(row, "2", res["n_distinct"] == len(Cset) and "OutsideSetError" not in res["status"])
        rows.append(row)
        if "phi" in holder:
            phis[(method_name(est, weighting, where), seed)] = holder["phi"]
        return row

    for est, wts in plan(n):
        for w in wts:
            if uses_kernel(est, n):
                info = {}
                one(est, w, instance, kernel_fn(KERNEL_ORDER[est], E, kernel_weights(E, w), info), info=info)
                continue
            la = log_adj(E, est, w)
            for seed in seeds_for(est, n, instance):
                one(est, w, seed, shapiq_fn(est, n, seed, E, la))
    # template: K3 on D(2,2), kernel weighting (= own there, all layers complete)
    vals_D = FS.FixedGame(E, values=vals_E)(D)
    one("kADDSHAP-3", "kernel", instance, shapiq_fn("kADDSHAP-3", n, instance, D, np.zeros(len(D))),
        where="D22", Cset=D, vals=vals_D)
    return rows, phis


def apply_checks(ctx: dict, rows: list[dict], phis: dict, E, vals=None) -> None:
    """Checks 5, 5k, 6, 7 on the rows of one game (in place); ``vals`` are the
    game's values on the rows of ``E`` (default ``ctx['vals_E']``)."""
    vals = ctx["vals_E"] if vals is None else vals
    n = ctx["n"]
    instance = ctx["base"]["instance"]
    by = {(r["method"], r["seed"]): r for r in rows}
    # check 5: inside-class exactness
    if ctx["inside"]:
        for r in rows:
            est = r.get("estimator") or ""
            if str(r["status"]).startswith("skipped"):
                continue
            if est in ("kADDSHAP-3", "kADDSHAP-3-ks", "PolySHAP-3") or (est == "KernelSHAP" and ctx["order2"]):
                tol = TOL_KS_INSIDE if est == "KernelSHAP" else TOL_EXACT
                v = r["nmse"]
                ok = bool(np.isfinite(v) and v < tol) or str(r["status"]).startswith("ok:small_norm")
                add_check(r, "5", ok, float(v) if np.isfinite(v) else None)
                if est == "KernelSHAP" and r.get("budget_tag") == "hybrid":
                    # 5k: the same estimator (order 1 = KernelSHAP, exact constraint) by the kernel solver
                    phi = KK.solve_kadd(E, kernel_weights(E, r["weighting"]), vals, order=1).phi
                    ex = ctx["exact"]
                    nm = float(np.sum((phi - ex) ** 2) / max(np.sum(ex ** 2), 1e-300))
                    add_check(r, "5k", nm < TOL_EXACT or bool(r.get("small_norm") == 1), nm)
    if n > SMALL_N_MAX:
        return
    # check 6: KS = K2 on E (own weighting), and the identity at solver level (kernel order 1 vs 2)
    ks, k2 = phis.get(("KernelSHAP@E/own", instance)), phis.get(("kADDSHAP-2@E/own", instance))
    row = by.get(("KernelSHAP@E/own", instance))
    if row is not None:
        if ks is None or k2 is None:
            add_check(row, "6", False)
        else:
            d = rel(ks, k2)
            add_check(row, "6", d <= TOL_CHECK6_KS, d)
            w = kernel_weights(E, "own")
            p1 = KK.solve_kadd(E, w, vals, order=1).phi
            p2 = KK.solve_kadd(E, w, vals, order=2, path="full").phi     # even terms included
            d2 = rel(p1, p2)
            add_check(row, "6k", d2 <= TOL_CHECK6_KERNEL, d2)
    # check 8 for the shapiq-path K3 rows: the rank of the same problem from the K3-ks companion row
    for w in WEIGHTINGS:
        src = by.get((method_name("kADDSHAP-3-ks", w), instance))
        dst = by.get((method_name("kADDSHAP-3", w), instance))
        if src is not None and dst is not None and np.isfinite(src.get("rank", np.nan)):
            for f in ("rank", "m_kernel", "gap", "min_pivot_rel", "separated", "rank_flag"):
                dst[f] = src[f]
            dst["path"] = "rank from kADDSHAP-3-ks (same problem)"
    # check 7: K3-ks vs K3 (shapiq gelsy) per weighting
    for w in WEIGHTINGS:
        a = phis.get((method_name("kADDSHAP-3-ks", w), instance))
        b = phis.get((method_name("kADDSHAP-3", w), instance))
        row = by.get((method_name("kADDSHAP-3-ks", w), instance))
        if row is None:
            continue
        if a is None or b is None:
            add_check(row, "7", False)
        else:
            d = rel(a, b)
            add_check(row, "7", d <= TOL_CHECK7, d)


def run_small_game(ctx: dict, unit: str, instance: int, check_stored: bool = True,
                   timeout: float = TIMEOUT_SMALL) -> list[dict]:
    """All rows of one game at n <= 30."""
    n = ctx["n"]
    E, D = build_E(n, instance)
    vals_E, eval_seconds, n_eval = evaluate_E(ctx, E)
    ctx["vals_E"] = vals_E
    rows, phis = rule_rows(ctx, unit, E, D, vals_E, instance, eval_seconds, check_stored, timeout)
    rrows, rphis = regression_rows(ctx, unit, E, D, vals_E, instance, eval_seconds, timeout)
    rows += rrows
    phis.update(rphis)
    if n_eval != len(E):
        for r in rows:
            add_check(r, "2", False)
    apply_checks(ctx, rows, phis, E)
    return [finish_row(r) for r in rows]


# ============================================================================= one large unit, n >= 79
def run_large(dataset: str, instance: int, unit: str, models=None, contexts=None, fit_subset: int | None = None,
              check_stored: bool = True, timeout: float = TIMEOUT_LARGE, log=print) -> list[dict]:
    """All rows of (dataset, instance) at n >= 79: the five models share E, so one kernel
    factorisation per (order, weighting) serves them all (V of shape m x 5); the kernels are freed
    before the OddSHAP phase.  ``fit_subset`` (smoke only): the regressions use D(2,2) plus that many
    complementary pairs of the array instead of all of E (the rules still use all of E)."""
    C = _common()
    models = list(models or E2_MODELS)
    n = E2_DATASETS[dataset] if contexts is None else contexts[0]["n"]
    E, D = build_E(n, instance)
    Ef = E if fit_subset is None else paired_subset(E, D, fit_subset, seed=instance)
    ctxs, vals, evs = [], [], []
    rows: list[dict] = []
    t_phase = time.perf_counter()
    for j, model in enumerate(models):
        ctx = contexts[j] if contexts is not None else e2_context(dataset, model, instance)
        v, es, n_eval = evaluate_E(ctx, E)
        ctx["vals_E"] = v
        ctxs.append(ctx)
        vals.append(v)
        evs.append(es)
        rr, _ = rule_rows(ctx, unit, E, D, v, instance, es, check_stored, timeout)
        if n_eval != len(E):
            for r in rr:
                add_check(r, "2", False)
        rows += rr
    log(f"  games, values of E and rules: {time.perf_counter() - t_phase:.1f} s")
    V = np.column_stack(vals)
    fgE = FS.FixedGame(E, values=V[:, 0])
    keyE = {r.tobytes(): i for i, r in enumerate(np.packbits(E, axis=1))}
    idx_f = np.array([keyE[r.tobytes()] for r in np.packbits(Ef, axis=1)])
    idx_D = np.array([keyE[r.tobytes()] for r in np.packbits(D, axis=1)])
    del fgE
    Vf, VD = V[idx_f], V[idx_D]

    def reg_row(j, est, weighting, seed, where, m, phi=None, res=None, seconds=np.nan, status=None,
                warn="", n_distinct=None, extra_cfg=""):
        ctx = ctxs[j]
        tag = "hybrid" if where == "E" else "hermite(2,2)"
        row = _base_row(ctx, unit, method_name(est, weighting, where), "baseline",
                        estimator_config(est, weighting, n, where) + extra_cfg, tag, m, seed, est=est,
                        weighting=weighting, eval_seconds=evs[j], set_size=m)
        if phi is not None:
            row.update(metrics(phi, ctx["exact"], ctx["v_empty"], ctx["v_grand"]))
        else:
            row.update(metrics(np.full(n, np.nan), ctx["exact"], ctx["v_empty"], ctx["v_grand"]))
        if status is not None:
            row["status"] = status
        row.update(seconds=seconds, maxrss_mb=C.maxrss_mb(), n_distinct=m if n_distinct is None else n_distinct,
                   warnings=warn)
        terms = n_terms_of(est, n, m)
        row["n_terms"] = terms
        row["underdetermined"] = int(row["n_distinct"] < terms) if str(row["status"]).startswith("ok") else np.nan
        row["solver"] = "kadd_kernel" if res is not None or uses_kernel(est, n) else "shapiq"
        if res is not None:
            _kernel_fields(row, res)
        return row

    # ---- KernelSHAP (shapiq) per model and weighting
    t_phase = time.perf_counter()
    for w in WEIGHTINGS:
        la = log_adj(Ef, "KernelSHAP", w)
        for j, ctx in enumerate(ctxs):
            fg = FS.FixedGame(Ef, values=Vf[:, j])
            res = C.run_call(shapiq_fn("KernelSHAP", n, instance, Ef, la), fg, ctx["exact"], ctx["v_empty"],
                             ctx["v_grand"], timeout)
            row = _base_row(ctx, unit, method_name("KernelSHAP", w), "baseline",
                            estimator_config("KernelSHAP", w, n), "hybrid", len(Ef), instance, est="KernelSHAP",
                            weighting=w, eval_seconds=evs[j], set_size=len(Ef))
            row.update(res, solver="shapiq", n_terms=float(n + 1))
            row["underdetermined"] = int(res["n_distinct"] < n + 1) if res["status"].startswith("ok") else np.nan
            add_check(row, "2", res["n_distinct"] == len(Ef) and "OutsideSetError" not in res["status"])
            rows.append(row)
    log(f"  KernelSHAP: {time.perf_counter() - t_phase:.1f} s")

    # ---- kernel solver: K3 and K5 x weightings, one factorisation for the q models
    q = len(ctxs)
    for est in ("kADDSHAP-3", "kADDSHAP-5"):
        order = KERNEL_ORDER[est]
        for w in WEIGHTINGS:
            t_phase = time.perf_counter()
            if not POOL.kadd_validated():          # not run unless the shared gate passed
                for j in range(q):
                    rows.append(reg_row(j, est, w, instance, "E", len(Ef), status="skipped:kadd_kernel_not_validated",
                                        seconds=0.0, n_distinct=0))
                continue
            try:
                wts = kernel_weights(Ef, w)
                res = C.call_with_timeout(lambda: KK.solve_kadd(Ef, wts, Vf, order=order), timeout)
                sec = time.perf_counter() - t_phase
                for j in range(q):
                    rows.append(reg_row(j, est, w, instance, "E", len(Ef), phi=res.phi[:, j], res=res,
                                        seconds=sec / q, extra_cfg=f"; one factorisation shared by {q} games, "
                                                                     "seconds = share"))
                log(f"  {est}/{w}: {sec:.1f} s, rank {res.rank}/{res.m_kernel}, separated {res.separated}, "
                    f"peak RSS {res.peak_rss_mb:.0f} MB")
                del res
            except C.CallTimeout:
                for j in range(q):
                    rows.append(reg_row(j, est, w, instance, "E", len(Ef), status=f"timeout>{timeout:.0f}s",
                                        seconds=time.perf_counter() - t_phase))
            except MemoryError:
                for j in range(q):
                    rows.append(reg_row(j, est, w, instance, "E", len(Ef), status="error:MemoryError"))
            except Exception as e:  # noqa: BLE001
                st = ("error:" + type(e).__name__ + ":" + str(e).replace("\n", " ").replace(",", ";"))[:160]
                for j in range(q):
                    rows.append(reg_row(j, est, w, instance, "E", len(Ef), status=st))
            gc.collect()
    # template: K3 on D(2,2) (kernel weighting)
    t_phase = time.perf_counter()
    try:
        res = KK.solve_kadd(D, kernel_weights(D, "kernel"), VD, order=3)
        sec = time.perf_counter() - t_phase
        for j in range(q):
            rows.append(reg_row(j, "kADDSHAP-3", "kernel", instance, "D22", len(D), phi=res.phi[:, j], res=res,
                                seconds=sec / q, extra_cfg=f"; one factorisation shared by {q} games"))
        del res
    except Exception as e:  # noqa: BLE001
        st = ("error:" + type(e).__name__ + ":" + str(e).replace("\n", " ").replace(",", ";"))[:160]
        for j in range(q):
            rows.append(reg_row(j, "kADDSHAP-3", "kernel", instance, "D22", len(D), status=st))
    gc.collect()
    log(f"  template K3 on D(2,2): {time.perf_counter() - t_phase:.1f} s")

    # ---- OddSHAP (own weighting, one seed), after the kernels are freed
    for est in ("OddSHAP", "OddSHAP-eta5"):
        t_phase = time.perf_counter()
        la = log_adj(Ef, est, "own")
        for j, ctx in enumerate(ctxs):
            fg = FS.FixedGame(Ef, values=Vf[:, j])
            res = C.run_call(shapiq_fn(est, n, instance, Ef, la), fg, ctx["exact"], ctx["v_empty"], ctx["v_grand"],
                             timeout)
            row = _base_row(ctx, unit, method_name(est, "own"), "baseline", estimator_config(est, "own", n), "hybrid",
                            len(Ef), instance, est=est, weighting="own", eval_seconds=evs[j], set_size=len(Ef))
            terms = n_terms_of(est, n, len(Ef))
            row.update(res, solver="shapiq", n_terms=terms)
            row["underdetermined"] = int(res["n_distinct"] < terms) if res["status"].startswith("ok") else np.nan
            add_check(row, "2", res["n_distinct"] == len(Ef) and "OutsideSetError" not in res["status"])
            rows.append(row)
            gc.collect()
        log(f"  {est}: {time.perf_counter() - t_phase:.1f} s, maxrss {C.maxrss_mb():.0f} MB")

    # ---- PolySHAP-3: not run at n >= 79
    for j in range(q):
        for w in WEIGHTINGS:
            rows.append(reg_row(j, "PolySHAP-3", w, instance, "E", len(E), status="skipped:polyshap_projection_memory",
                                seconds=0.0, n_distinct=0))
    for j, ctx in enumerate(ctxs):
        mine = [r for r in rows if r["model"] == ctx["base"]["model"]]
        apply_checks(ctx, mine, {}, Ef, Vf[:, j])
    return [finish_row(r) for r in rows]
