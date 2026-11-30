#!/usr/bin/env python
"""E3 "black-box block": the E2 comparison (deterministic Shapley rules against sampling /
regression baselines at equal numbers of DISTINCT coalition evaluations) on models for which no
exact tree algorithm exists.  Ground truth by FULL ENUMERATION of the 2^n coalitions.

One game = (dataset, model, explained instance), v(S) = mean over 20 background rows b of
f(x_S, b_notS) (as in E2: same split, same explained rows, same background rows).  For every
game the driver

1. evaluates the model on all 2^n coalitions once (batched, float64) and caches the table on disk
   (``<cache>/<spec hash>/tables/<game>.npy``; the spec hash covers the model settings, the
   sklearn version and the SOURCE of every function that builds a model or a table; a reloaded
   table is accepted only if v(empty), v(N) and 8 fixed interior coalitions recomputed from the
   model agree to 1e-12 relative);
2. computes the exact Shapley values from the table twice, independently,
   (a) by the marginal-contribution formula  phi_i = sum_{S not containing i} |S|!(n-|S|-1)!/n! (v(S+i) - v(S)),
   (b) from the Harsanyi dividends (fast Moebius transform)  phi_i = sum_{T containing i} m(T)/|T|,
   records whether they agree to 1e-10 relative (flag gt_ok; a third value, from the Walsh-Hadamard
   transform, phi_i = -2 sum_{T containing i, |T| odd} f(T)/|T|, is recorded) and checks
   efficiency (eff_ok); (a) is the reference; the game is refused only above 1e-6 relative;
3. records the game's interaction spectrum (see ``spectrum``) in ``gameinfo/<game>.csv``;
4. runs the seven rules of the FROZEN shapcub (experiments/vendor) at their own counts and every E2
   baseline (E2 configurations, 3 seeds) at every rule budget and at the grid 5n .. 200n
   (budgets above a quarter of 2^n are dropped, rules above it are skipped and recorded), every
   method being served from the table through E2's counting wrapper (one charge per distinct
   coalition), and writes ONE checkpoint CSV atomically.

Models (trained once per dataset, fixed seeds, StandardScaler inside a scikit-learn pipeline,
training set capped at 4000 rows, regression targets standardised by a TransformedTargetRegressor
so that the explained output is in the original units):
    mlp    MLP 64-64 (classification: probability of class 1, a saturating output)
    svm    RBF SVM (SVR; classification: SVC decision function), C = 1, gamma = 'scale'
    knn    k-nearest neighbours, k = 10 (classification: probability of class 1)
    poly3  ridge (alpha = 1) on all monomials of degree <= 3 of the standardised inputs
           (classification: fitted to the 0/1 label).  Interaction order <= 3 by construction.
    poly2  the same with degree 2.
breast_cancer is restricted to its FIRST 16 columns (the 10 'mean' features and the first six
'error' features); see BREAST_CANCER_COLUMNS.

    python e3_blackbox.py --smoke                     # bike_sharing x {mlp, knn, poly3} x 2 instances
    python e3_blackbox.py --workers 7 --detach --summarize    # the full run (see run_e3.sh)
    python e3_blackbox.py --stop                      # stop the driver of --out and its workers
    python e3_blackbox.py --time-enumeration breast_cancer:svm,breast_cancer:knn

The robustness machinery is E2's (imported from e2_regime_map): atomic fsynced checkpoints
accepted only with the expected header, resume, a rebuilt pool after a worker death with
quarantine of a game that kills its worker twice, workers that stop when the driver is gone,
--detach with a supervisor and caffeinate, retry of timed-out calls at the end, run_config.json
with a code hash (common.py, e2_regime_map.py, this file and the frozen shapcub) and a refusal to
resume with other settings, DONE marker.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
VENDOR = os.path.join(HERE, "vendor")
sys.path.insert(0, HERE)

import e2_regime_map as E2  # noqa: E402  (light module: no heavy imports at load time)
from e2_regime_map import (  # noqa: E402
    DriverGone, check_driver, checkpoint_ok, child_pids, game_path, hms, kill_pool, pid_alive,
    started_path, stop_driver, write_atomic,
)

# =========================================================================== settings
DATASETS_E3 = {"bike_sharing": 12, "adult_census": 14, "real_estate": 15, "breast_cancer": 16}
BREAST_CANCER_COLUMNS = list(range(16))          # fixed rule: the first 16 columns
MODELS_E3 = ["poly2", "poly3", "mlp", "knn", "svm"]
POLY_DEGREE = {"poly2": 2, "poly3": 3}
N_TRAIN_MAX = 4000
SVM_TRAIN_MAX = 4000          # prediction is affordable at this size (see run_e3.sh for timings)
KNN_K = 10
MLP_HIDDEN = (64, 64)
MLP_MAX_ITER = 500
RIDGE_ALPHA = 1.0
MODEL_SEED = 0
GRID = (5, 10, 20, 40, 100, 200)                # baseline budgets k * n (dropped above 2^n / 4)
GT_TOL = 1e-10                                  # agreement of the two exact implementations (recorded flag gt_ok)
EFF_TOL = 1e-10                                 # efficiency of the exact values (recorded flag eff_ok)
# A game is REFUSED (build_context raises) only above these loose bounds.  The direct formula is the
# reference; the Moebius route accumulates round-off over 2^n terms (1.3e-11 relative seen on a
# saturated n = 16 knn game), so a strict-tolerance miss is recorded (gt_ok = 0) and reported in
# the summary instead of losing the game and the DONE marker.  A real implementation or table
# error is many orders of magnitude above 1e-6.
GT_TOL_HARD = 1e-6
EFF_TOL_HARD = 1e-6
# sha256 over (file name, content) of the frozen shapcub/*.py, sorted by name (first 16 hex digits);
# the driver checks it before running.  vendor/SHAPCUB_SNAPSHOT_HASH holds the same value.
VENDOR_SHA256 = "af742c1644a51ec9"
N_TABLE_PROBES = 8                              # interior coalitions recomputed when a cached table is loaded
ENUM_ROWS = {"poly3": 16384, "poly2": 65536, "knn": 8192, "svm": 32768, "mlp": 65536}   # model rows per call
SHAPLEIG_NOTE = ("ShaplEIG not run: shapiq 1.8.0 ships it only as a placeholder unless the optional extra "
                 "'shapiq[shapleig]' is installed; torch 2.15.0 is present, gpytorch, botorch and "
                 "linear_operator are missing (not installed).")
# Single-core seconds measured on this machine (one process, another job running):
# all methods on one game (by n) + one enumeration (by dataset and model; 1 s when not measured).
# Used to order the games cheapest first and to weight the ETA only.
EST_METHODS = {12: 6.0, 14: 8.0, 15: 8.5, 16: 9.0}
EST_ENUM = {("adult_census", "svm"): 18.0, ("real_estate", "svm"): 6.0, ("breast_cancer", "svm"): 5.5,
            ("breast_cancer", "poly3"): 4.0, ("adult_census", "knn"): 3.0, ("breast_cancer", "knn"): 2.6,
            ("real_estate", "knn"): 1.0, ("bike_sharing", "svm"): 7.6, ("real_estate", "poly3"): 1.8,
            ("breast_cancer", "poly2"): 0.9}

COLUMNS = [
    "dataset", "n", "model", "nominal_depth", "realised_order", "instance", "method", "kind",
    "config", "budget_tag", "budget", "n_distinct", "seed", "nmse", "sq_err", "exact_norm_sq",
    "small_norm", "max_abs_err", "efficiency_gap", "seconds", "maxrss_mb", "status",
    "ground_truth", "gt_rel_diff", "n_active", "n_terms", "underdetermined", "n_zero", "warnings",
]
ORDER_BINS = ["1", "2", "3", "4", "5", "ge6"]


def results_root() -> str:
    return os.path.join(HERE, "results", "e3")


def model_spec() -> dict:
    import sklearn

    return dict(datasets=DATASETS_E3, breast_cancer_columns=BREAST_CANCER_COLUMNS, n_train_max=N_TRAIN_MAX,
                svm_train_max=SVM_TRAIN_MAX, knn_k=KNN_K, mlp_hidden=list(MLP_HIDDEN), mlp_max_iter=MLP_MAX_ITER,
                ridge_alpha=RIDGE_ALPHA, model_seed=MODEL_SEED, sklearn=sklearn.__version__,
                y_standardised_for_regression=True, explained_output=dict(
                    classification=dict(mlp="P(y=1)", knn="P(y=1)", svm="SVC decision function",
                                        poly2="ridge on 0/1 label", poly3="ridge on 0/1 label"),
                    regression="prediction"))


def source_fingerprint() -> str:
    """Hash of the source of everything that determines a model bundle or a coalition table: the
    E3 functions that load, split, train, define the output, build the rows and enumerate, E2's
    data loader, and the E2 constants of the split and the background."""
    import inspect

    import common as C

    h = hashlib.sha1()
    for fn in (load_xy_e3, build_model, output_fn, prepare_dataset, game_rows, coalition_bits, value_of,
               enumerate_table, C.load_xy, C.crc):
        h.update(inspect.getsource(fn).encode())
    h.update(json.dumps([C.SEED_SPLIT, C.SEED_BG, C.N_BG, C.N_TEST_KEEP]).encode())
    return h.hexdigest()[:12]


def spec_hash() -> str:
    """Cache key: the model specification AND the source fingerprint (a changed function invalidates
    every cached bundle and table, also across --out directories)."""
    return hashlib.sha1(json.dumps(dict(model_spec(), source=source_fingerprint()), sort_keys=True).encode()).hexdigest()[:10]


def vendor_sha256() -> str:
    h = hashlib.sha256()
    for f in sorted(os.listdir(os.path.join(VENDOR, "shapcub"))):
        if f.endswith(".py"):
            h.update(f.encode() + b"\0")
            h.update(open(os.path.join(VENDOR, "shapcub", f), "rb").read())
    return h.hexdigest()[:16]


def cache_dir() -> str:
    """Models and coalition tables; shared by every --out (keyed by the model specification)."""
    return os.path.join(results_root(), "cache", spec_hash())


def order_bound(model: str, n: int) -> int:
    return POLY_DEGREE.get(model, n)


# =========================================================================== data and models
def load_xy_e3(dataset: str):
    import numpy as np

    import common as C

    X, y, task = C.load_xy(dataset)
    if dataset == "breast_cancer":
        X = np.ascontiguousarray(X[:, BREAST_CANCER_COLUMNS])
    if X.shape[1] != DATASETS_E3[dataset]:
        raise ValueError(f"{dataset}: expected {DATASETS_E3[dataset]} features, got {X.shape[1]}")
    return X, y, task


def feature_names(dataset: str) -> list[str]:
    import shapiq_benchmark.datasets as sd

    names = list(sd.load_dataset(dataset).feature_names)
    return [names[i] for i in BREAST_CANCER_COLUMNS] if dataset == "breast_cancer" else names


def build_model(kind: str, task: str):
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.linear_model import Ridge
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
    from sklearn.neural_network import MLPClassifier, MLPRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
    from sklearn.svm import SVC, SVR

    clf = task == "classification"
    if kind == "mlp":
        est = (MLPClassifier if clf else MLPRegressor)(hidden_layer_sizes=MLP_HIDDEN, max_iter=MLP_MAX_ITER,
                                                       random_state=MODEL_SEED)
        steps = [("scale", StandardScaler()), ("model", est)]
    elif kind == "svm":
        steps = [("scale", StandardScaler()), ("model", SVC(kernel="rbf", C=1.0, gamma="scale") if clf
                                               else SVR(kernel="rbf", C=1.0, gamma="scale", epsilon=0.1))]
    elif kind == "knn":
        steps = [("scale", StandardScaler()), ("model", (KNeighborsClassifier if clf else KNeighborsRegressor)(
            n_neighbors=KNN_K, algorithm="brute", n_jobs=1))]
    elif kind in POLY_DEGREE:
        steps = [("scale", StandardScaler()), ("poly", PolynomialFeatures(POLY_DEGREE[kind], include_bias=False)),
                 ("model", Ridge(alpha=RIDGE_ALPHA))]
    else:
        raise ValueError(kind)
    pipe = Pipeline(steps)
    if clf:
        return pipe
    return TransformedTargetRegressor(regressor=pipe, transformer=StandardScaler())


def output_fn(model, kind: str, task: str):
    """The explained output f(Z) (float64), Z of shape (rows, n)."""
    import numpy as np

    if task == "classification" and kind in ("mlp", "knn"):
        if list(model.classes_) != [0, 1] and list(model.classes_) != [0.0, 1.0]:
            raise ValueError(f"unexpected classes {model.classes_}")
        return lambda Z: np.asarray(model.predict_proba(Z)[:, 1], dtype=np.float64)
    if task == "classification" and kind == "svm":
        return lambda Z: np.asarray(model.decision_function(Z), dtype=np.float64)
    return lambda Z: np.asarray(model.predict(Z), dtype=np.float64).reshape(-1)


def score_of(model, kind, task, X, y) -> dict:
    import numpy as np

    if task == "classification":
        from sklearn.metrics import roc_auc_score

        s = output_fn(model, kind, task)(X)
        acc = float(np.mean((s > (0.5 if kind in ("mlp", "knn", "poly2", "poly3") else 0.0)) == (y > 0.5)))
        return dict(accuracy=acc, auc=float(roc_auc_score(y, s)))
    return dict(r2=float(model.score(X, y)))


def bundle_path(dataset: str) -> str:
    return os.path.join(cache_dir(), f"{dataset}.joblib")


def prepare_dataset(dataset: str) -> dict:
    """Split as in E2 (same explained rows and background pool), train the five models, cache."""
    import warnings

    import joblib
    import numpy as np

    import common as C

    path = bundle_path(dataset)
    if os.path.exists(path):
        b = joblib.load(path)
        return dict(message=f"{dataset}: cached", info=b["info"], n=b["n"], n_explained=len(b["Xte"]))
    t0 = time.time()
    X, y, task = load_xy_e3(dataset)
    rng = np.random.default_rng([C.SEED_SPLIT, C.crc(dataset)])
    perm = rng.permutation(len(X))
    ntr = min(N_TRAIN_MAX, int(0.8 * len(X)))
    tr, te = perm[:ntr], perm[ntr: ntr + C.N_TEST_KEEP]
    hold = perm[ntr:]
    Xtr, ytr = X[tr], y[tr]
    models, info = {}, {}
    for kind in MODELS_E3:
        m_tr = SVM_TRAIN_MAX if kind == "svm" else ntr
        t1 = time.time()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            m = build_model(kind, task).fit(Xtr[:m_tr], ytr[:m_tr])
        inner = m.regressor_ if hasattr(m, "regressor_") else m
        est = inner.named_steps["model"]
        rec = dict(task=task, n_train=int(min(m_tr, ntr)), fit_seconds=time.time() - t1,
                   order_bound=order_bound(kind, X.shape[1]),
                   fit_warnings="; ".join(sorted({w.category.__name__ for w in caught}))[:120])
        if hasattr(est, "support_"):
            rec["n_support"] = int(len(est.support_))
        if getattr(est, "n_iter_", None) is not None:
            rec["n_iter"] = int(np.max(est.n_iter_))
        rec.update({f"train_{k}": v for k, v in score_of(m, kind, task, Xtr, ytr).items()})
        rec.update({f"test_{k}": v for k, v in score_of(m, kind, task, X[hold], y[hold]).items()})
        models[kind] = m
        info[kind] = rec
    bundle = dict(dataset=dataset, n=X.shape[1], task=task, n_rows=len(X), train_idx=tr, test_idx=te,
                  Xtr=Xtr, ytr=ytr, Xte=X[te], yte=y[te], models=models, info=info,
                  feature_names=feature_names(dataset), spec=model_spec())
    os.makedirs(cache_dir(), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    joblib.dump(bundle, tmp)
    os.replace(tmp, path)
    return dict(message=f"{dataset}: n={X.shape[1]} rows={len(X)} train={ntr} ({time.time() - t0:.1f}s)",
                info=info, n=X.shape[1], n_explained=len(te))


_BUNDLES: dict = {}


def load_bundle(dataset: str) -> dict:
    import joblib

    if dataset not in _BUNDLES:
        _BUNDLES.clear()
        _BUNDLES[dataset] = joblib.load(bundle_path(dataset))
    return _BUNDLES[dataset]


def game_rows(dataset: str, instance: int):
    """(x, background) exactly as E2's make_game (depends on (dataset, instance) only)."""
    import numpy as np

    import common as C

    b = load_bundle(dataset)
    if instance >= len(b["Xte"]):
        raise IndexError(f"{dataset}: only {len(b['Xte'])} explained rows")
    rng = np.random.default_rng([C.SEED_BG, C.crc(dataset), instance])
    bg = b["Xtr"][rng.choice(len(b["Xtr"]), C.N_BG, replace=False)]
    return np.asarray(b["Xte"][instance], dtype=np.float64), np.asarray(bg, dtype=np.float64)


# =========================================================================== the coalition table
def coalition_bits(masks, n: int):
    import numpy as np

    return ((np.asarray(masks, dtype=np.int64)[:, None] >> np.arange(n)) & 1).astype(bool)


def value_of(f, x, bg, coal):
    """v(S) for boolean coalitions (m, n): mean over the background rows of f(x_S, b_notS)."""
    import numpy as np

    Z = np.where(coal[:, None, :], x[None, None, :], bg[None, :, :]).reshape(-1, len(x))
    return f(Z).reshape(len(coal), len(bg)).mean(1)


def enumerate_table(f, x, bg, rows_per_call: int):
    """All 2^n values, index = coalition mask (bit i <-> player i), float64."""
    import numpy as np

    n, nb = len(x), len(bg)
    N = 1 << n
    out = np.empty(N)
    step = max(1, rows_per_call // nb)
    for s in range(0, N, step):
        masks = np.arange(s, min(N, s + step))
        out[s: s + len(masks)] = value_of(f, x, bg, coalition_bits(masks, n))
    return out


def popcounts(n: int):
    import numpy as np

    m = np.arange(1 << n, dtype=np.int64)
    pc = np.zeros(1 << n, dtype=np.int64)
    for i in range(n):
        pc += (m >> i) & 1
    return m, pc


def shapley_direct(t, n: int):
    """Implementation (a): marginal contributions with the Shapley weights."""
    import numpy as np
    from math import factorial

    masks, pc = popcounts(n)
    w = np.array([factorial(s) * factorial(n - s - 1) / factorial(n) for s in range(n)])
    phi = np.empty(n)
    for i in range(n):
        S = masks[((masks >> i) & 1) == 0]
        phi[i] = np.sum(w[pc[S]] * (t[S | (1 << i)] - t[S]))
    return phi


def moebius(t, n: int):
    """Harsanyi dividends m(T) = sum_{S subset T} (-1)^{|T|-|S|} v(S) (fast subset transform)."""
    a = t.copy()
    for i in range(n):
        v = a.reshape(-1, 2, 1 << i)
        v[:, 1, :] -= v[:, 0, :]
    return a


def walsh(t, n: int):
    """Fourier coefficients f(T) = 2^-n sum_S v(S) (-1)^{|S cap T|}, so v = sum_T f(T) prod_{i in T} (1 - 2 s_i)."""
    a = t.copy()
    for i in range(n):
        v = a.reshape(-1, 2, 1 << i)
        x0, x1 = v[:, 0, :].copy(), v[:, 1, :].copy()
        v[:, 0, :] = x0 + x1
        v[:, 1, :] = x0 - x1
    return a / (1 << n)


def per_order_shapley(coef, n: int, weight):
    """phi^(k)_i = sum_{T containing i, |T| = k} weight(k) coef(T): (n + 1, n) array, row k."""
    import numpy as np

    masks, pc = popcounts(n)
    out = np.zeros((n + 1, n))
    wk = np.array([weight(k) if k else 0.0 for k in range(n + 1)])
    for i in range(n):
        sel = ((masks >> i) & 1) == 1
        out[:, i] = np.bincount(pc[sel], weights=coef[sel] * wk[pc[sel]], minlength=n + 1)
    return out


def bin_orders(vec_by_order):
    """Sum entries of orders 1..5 and >= 6 (index = order)."""
    import numpy as np

    v = np.asarray(vec_by_order, dtype=float)
    return [float(v[k]) if k < len(v) else 0.0 for k in range(1, 6)] + [float(v[6:].sum())]


def spectrum(t, n: int) -> dict:
    """Exact Shapley values (two implementations), efficiency and the interaction spectrum.

    Dividend spectrum: with dividends m(T) (Moebius transform of the table), the Shapley vector
    splits by order, phi = sum_k phi^(k), phi^(k)_i = sum_{T containing i, |T| = k} m(T) / k.
      div_share_k = ||phi^(k)||^2 / sum_j ||phi^(j)||^2       (norm share; ignores cancellation)
      div_proj_k  = <phi^(k), phi> / ||phi||^2                (signed; sums to 1 exactly)
      tail_gt_k   = ||sum_{j > k} phi^(j)||^2 / ||phi||^2     (= nmse of the order-k truncation)
      max_order   = largest k with sum_{|T| = k} m(T)^2 > 1e-24 sum_T m(T)^2 (numerical order)
    Walsh spectrum: f(T) as in ``walsh``; only odd |T| enter the Shapley value
    (phi_i = -2 sum_{T containing i, |T| odd} f(T) / |T|).
      walsh_odd_share_k (k = 1, 3, 5, >= 7) = sum_{|T| = k} f(T)^2 / sum_{|T| odd} f(T)^2
      walsh_var_share_k (k = 1..5, >= 6)    = sum_{|T| = k} f(T)^2 / sum_{|T| >= 1} f(T)^2  (variance spectrum)
    """
    import numpy as np

    phi_a = shapley_direct(t, n)
    m = moebius(t, n)
    po = per_order_shapley(m, n, lambda k: 1.0 / k)
    phi_b = po.sum(0)
    f = walsh(t, n)
    pw = per_order_shapley(f, n, lambda k: (-2.0 / k) if k % 2 else 0.0)
    phi_w = pw.sum(0)
    na = float(np.linalg.norm(phi_a))
    dv = float(t[-1] - t[0])
    rec = dict(v_empty=float(t[0]), v_grand=float(t[-1]), exact_norm_sq=na ** 2,
               gt_rel_diff=float(np.linalg.norm(phi_a - phi_b) / max(na, 1e-300)),
               gt_rel_diff_walsh=float(np.linalg.norm(phi_a - phi_w) / max(na, 1e-300)),
               efficiency_rel=float(abs(phi_a.sum() - dv) / max(np.abs(phi_a).sum(), abs(dv), 1e-300)),
               table_scale=float(np.abs(t).max()))
    # agreement: relative, or (degenerate game with ||phi|| ~ 0) absolute at the table's round-off
    # strict flags (recorded, reported) and loose bounds (a game beyond them is refused)
    gt_abs = float(np.linalg.norm(phi_a - phi_b))
    eff_abs = float(abs(phi_a.sum() - dv))
    floor_abs = 1e-12 * max(rec["table_scale"], 1e-300)
    rec["gt_ok"] = bool(rec["gt_rel_diff"] <= GT_TOL or gt_abs <= floor_abs)
    rec["eff_ok"] = bool(rec["efficiency_rel"] <= EFF_TOL or eff_abs <= floor_abs)
    rec["gt_hard_ok"] = bool(rec["gt_rel_diff"] <= GT_TOL_HARD or gt_abs <= floor_abs)
    rec["eff_hard_ok"] = bool(rec["efficiency_rel"] <= EFF_TOL_HARD or eff_abs <= floor_abs)
    nk = (po ** 2).sum(1)
    tot = max(nk.sum(), 1e-300)
    proj = po @ phi_a / max(na ** 2, 1e-300)
    for name, v in zip(ORDER_BINS, bin_orders(nk / tot)):
        rec[f"div_share_{name}"] = v
    for name, v in zip(ORDER_BINS, bin_orders(proj)):
        rec[f"div_proj_{name}"] = v
    cum = np.cumsum(po, axis=0)
    for k in (1, 2, 3, 4):
        rec[f"tail_gt{k}"] = float(np.sum((phi_a - cum[k]) ** 2) / max(na ** 2, 1e-300))
    _, pc = popcounts(n)
    m2 = np.bincount(pc, weights=m ** 2, minlength=n + 1)
    big = np.nonzero(m2[1:] > 1e-24 * max(m2[1:].sum(), 1e-300))[0]
    rec["max_order"] = int(big.max() + 1) if len(big) else 0
    f2 = np.bincount(pc, weights=f ** 2, minlength=n + 1)
    odd = max(f2[1::2].sum(), 1e-300)
    for k in (1, 3, 5):
        rec[f"walsh_odd_share_{k}"] = float(f2[k] / odd)
    rec["walsh_odd_share_ge7"] = float(f2[7::2].sum() / odd)
    for name, v in zip(ORDER_BINS, bin_orders(f2 / max(f2[1:].sum(), 1e-300))):
        rec[f"walsh_var_share_{name}"] = v
    return dict(phi=phi_a, phi_moebius=phi_b, record=rec)


class LookupGame:
    """Game served from the table: a callable on boolean coalitions (m, n) (or one (n,) row)."""

    def __init__(self, table, n: int) -> None:
        import numpy as np

        self.table, self.n, self.n_players = table, n, n
        self._w = (1 << np.arange(n)).astype(np.int64)

    def __call__(self, coalitions):
        import numpy as np

        c = np.atleast_2d(np.asarray(coalitions, dtype=bool))
        if c.shape[1] != self.n:
            raise ValueError(f"coalitions must have {self.n} columns, got {c.shape[1]}")
        return self.table[c.astype(np.int64) @ self._w]


def stem(dataset: str, model: str, instance: int) -> str:
    return f"{dataset}__{model}__i{instance:03d}"


def table_path(dataset: str, model: str, instance: int) -> str:
    return os.path.join(cache_dir(), "tables", stem(dataset, model, instance) + ".npy")


def probe_masks(dataset: str, model: str, instance: int, n: int):
    """Coalitions recomputed from the model when a cached table is loaded: the empty and the grand
    coalition plus N_TABLE_PROBES fixed pseudo-random interior ones (they detect a table written
    with another bit order, rows, or model, which v(empty) and v(N) alone cannot)."""
    import zlib

    import numpy as np

    rng = np.random.default_rng([zlib.crc32(stem(dataset, model, instance).encode()), 991])
    inner = rng.choice(np.arange(1, (1 << n) - 1), N_TABLE_PROBES, replace=False)
    return np.concatenate([[0, (1 << n) - 1], np.sort(inner)]).astype(np.int64)


def clean_orphans(root: str) -> int:
    """Remove tmp files (<name>.tmp<pid>[.npy]) left by dead processes under the cache root."""
    removed = 0
    for dirpath, _, files in os.walk(root):
        for fname in files:
            if ".tmp" not in fname:
                continue
            tail = fname.rsplit(".tmp", 1)[1].split(".")[0]
            if tail.isdigit() and not pid_alive(int(tail)):
                try:
                    os.remove(os.path.join(dirpath, fname))
                    removed += 1
                except OSError:
                    pass
    return removed


def get_table(dataset: str, model: str, instance: int):
    """(table, x, bg, seconds spent enumerating (0 when cached), cached?)."""
    import numpy as np

    b = load_bundle(dataset)
    n, task = b["n"], b["task"]
    f = output_fn(b["models"][model], model, task)
    x, bg = game_rows(dataset, instance)
    path = table_path(dataset, model, instance)
    if os.path.exists(path):
        try:
            t = np.load(path)
            probe = probe_masks(dataset, model, instance, n)
            fresh = value_of(f, x, bg, coalition_bits(probe, n))
            if (t.shape == (1 << n,) and t.dtype == np.float64 and np.isfinite(t).all()
                    and np.allclose(t[probe], fresh, rtol=1e-12, atol=1e-12 * max(1.0, np.abs(fresh).max()))):
                return t, x, bg, 0.0, True
        except Exception:  # noqa: BLE001
            pass
        os.replace(path, f"{path}.bad{int(time.time())}")
    t0 = time.perf_counter()
    t = enumerate_table(f, x, bg, ENUM_ROWS[model])
    sec = time.perf_counter() - t0
    if not np.isfinite(t).all():
        raise ValueError("non-finite model output in the coalition table")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path[:-4]}.tmp{os.getpid()}.npy"
    with open(tmp, "wb") as fh:
        np.save(fh, t)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return t, x, bg, sec, False


# =========================================================================== one game
def info_path(out_dir: str, dataset: str, model: str, instance: int) -> str:
    return os.path.join(out_dir, "gameinfo", stem(dataset, model, instance) + ".csv")


def build_context(dataset: str, model: str, instance: int) -> tuple[dict, dict]:
    import numpy as np

    import common as C

    b = load_bundle(dataset)
    n = b["n"]
    t, x, bg, enum_sec, cached = get_table(dataset, model, instance)
    t1 = time.perf_counter()
    sp = spectrum(t, n)
    gt_sec = time.perf_counter() - t1
    rec = sp["record"]
    if not rec["gt_hard_ok"]:
        raise ValueError(f"the two exact implementations disagree: rel. diff {rec['gt_rel_diff']:.2e} > {GT_TOL_HARD:g}")
    if not rec["eff_hard_ok"]:
        raise ValueError(f"exact Shapley values not efficient: {rec['efficiency_rel']:.2e} > {EFF_TOL_HARD:g}")
    exact = sp["phi"]
    n_active = int((x[None, :] != bg).any(0).sum())
    rec["bg_rows_equal_x"] = int((bg == x[None, :]).all(1).sum())   # duplicates of x in the background
    ob = order_bound(model, n)
    base = dict(dataset=dataset, n=n, model=model, nominal_depth=ob, realised_order=ob, instance=instance,
                ground_truth="enumeration", gt_rel_diff=rec["gt_rel_diff"], n_active=n_active)
    norm = float(np.sum(exact ** 2))
    blank = dict(n_distinct=0, nmse=np.nan, sq_err=np.nan, exact_norm_sq=norm, small_norm=int(norm < C.SMALL_NORM),
                 max_abs_err=np.nan, efficiency_gap=np.nan, seconds=0.0, maxrss_mb=np.nan,
                 n_terms=np.nan, underdetermined=np.nan, n_zero=np.nan, warnings="")
    ctx = dict(game=LookupGame(t, n), exact=exact, v_empty=float(t[0]), v_grand=float(t[-1]), n=n, base=base,
               blank=blank)
    ginfo = dict(dataset=dataset, n=n, model=model, instance=instance, task=b["task"], order_bound=ob,
                 n_active=n_active, enum_seconds=enum_sec, table_cached=int(cached), gt_seconds=gt_sec,
                 small_norm=int(norm < C.SMALL_NORM), **rec)
    for i, v in enumerate(exact):
        ginfo[f"phi_{i}"] = float(v)
    return ctx, ginfo


def baseline_budgets(rule_budgets: dict, n: int) -> dict[int, list[str]]:
    """Rule budgets plus the grid k * n (k in GRID) at most a quarter of 2^n, tags merged."""
    import common as C

    out = {int(b): list(t) for b, t in rule_budgets.items()}
    for k in GRID:
        b = k * n
        if b <= C.MAX_RULE_FRACTION * 2.0 ** n:
            out.setdefault(b, []).append(f"grid:{k}n")
    return out


def run_game(dataset: str, model: str, instance: int, out_dir: str, timeout: float = 300.0, n_seeds: int = 3,
             lock_dir: str | None = None, heavy_slots: int = 2, driver_pid: int | None = None) -> dict:
    """All methods on one game -> gameinfo CSV, then the checkpoint CSV.  Never raises."""
    summary = dict(dataset=dataset, model=model, instance=instance, ok=False, seconds=0.0)
    t0 = time.time()
    games_dir = os.path.join(out_dir, "games")
    path = game_path(games_dir, dataset, model, instance)
    marker = started_path(path)
    try:
        check_driver(driver_pid)
        import numpy as np
        import pandas as pd

        import common as C
        import shapcub
        import shapiq.approximator  # noqa: F401  (no timed call pays for an import)

        if not os.path.abspath(shapcub.__file__).startswith(VENDOR + os.sep) and os.environ.get("E3_ALLOW_UNFROZEN") != "1":
            raise RuntimeError(f"shapcub imported from {shapcub.__file__}, not from the frozen copy in {VENDOR}")
        if checkpoint_ok(path, COLUMNS):
            summary.update(ok=True, skipped=True)
            return summary
        os.makedirs(games_dir, exist_ok=True)
        write_atomic(marker, json.dumps(dict(pid=os.getpid(), started=time.time())))
        if os.environ.get("E2_TEST_CRASH") == os.path.basename(path)[:-4]:      # fault injection (tests only)
            os.kill(os.getpid(), signal.SIGKILL)
        ctx, ginfo = build_context(dataset, model, instance)
        n, base, blank = ctx["n"], ctx["base"], ctx["blank"]
        rows = []
        t_methods = time.perf_counter()

        # ---- rules at their own counts (E2 logic: a rule above 2^n / 4 is skipped and recorded)
        budgets: dict[int, list[str]] = {}
        for rule in C.RULES:
            check_driver(driver_pid)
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

        # ---- built-in correctness check: every rule whose exactness order covers the model's order
        # (a predicted-exact rule that errored or timed out is a FAIL too; only a recorded skip is not)
        check = ""
        if model in POLY_DEGREE:
            bad = []
            for r in rows:
                if rule_order(r["method"]) < POLY_DEGREE[model]:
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
        allb = baseline_budgets(budgets, n)
        for budget in sorted(allb):
            tag = "|".join(allb[budget])
            odd_runs: dict = {}
            for name in C.baselines_for(n):
                eta = C.oddshap_factor(name, n, budget) if name.startswith("OddSHAP") else None
                for seed in C.baseline_seeds(n, instance, n_seeds):
                    check_driver(driver_pid)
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

        check_driver(driver_pid)
        df = pd.DataFrame(rows)[COLUMNS]
        ipath = info_path(out_dir, dataset, model, instance)
        os.makedirs(os.path.dirname(ipath), exist_ok=True)
        write_atomic(ipath, pd.DataFrame([ginfo]).to_csv(index=False))
        write_atomic(path, df.to_csv(index=False))            # the checkpoint: written last
        bad = df[df.status.map(C.is_failed)]
        summary.update(ok=True, n=n, rows=len(df), failed_calls=len(bad), maxrss_mb=C.maxrss_mb(),
                       heavy_wait=heavy_wait, enum_seconds=ginfo["enum_seconds"], cached=ginfo["table_cached"],
                       methods_seconds=ginfo["methods_seconds"], check=check, budgets=sorted(allb),
                       max_order=ginfo["max_order"], tail_gt3=ginfo["tail_gt3"],
                       gt_ok=bool(ginfo["gt_ok"] and ginfo["eff_ok"]), gt_rel_diff=ginfo["gt_rel_diff"],
                       slowest=df.sort_values("seconds").iloc[-1][["method", "budget", "seconds"]].tolist())
    except KeyboardInterrupt:
        raise
    except DriverGone:
        os._exit(0)
    except BaseException as e:  # noqa: BLE001
        import traceback

        summary.update(ok=False, error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-1500:])
    try:
        os.remove(marker)
    except OSError:
        pass
    summary["seconds"] = time.time() - t0
    return summary


def rule_order(method: str) -> int:
    """Order of exactness of a rule (shapcub docstrings): hermite(a,b) a + b, the others 4."""
    if method.startswith("hermite("):
        a, b = (int(c) for c in method[8:-1].split(","))
        return a + b
    return 4 if method in ("simpson_oa", "hybrid", "ffd_rd") else -1


def retry_game(dataset: str, model: str, instance: int, out_dir: str, timeout: float, lock_dir, heavy_slots: int,
               driver_pid: int | None = None) -> dict:
    """Run again the calls of a finished game that timed out (E2 policy; table from the cache)."""
    summary = dict(dataset=dataset, model=model, instance=instance, ok=False, seconds=0.0, retry=True)
    t0 = time.time()
    try:
        check_driver(driver_pid)
        import pandas as pd

        import shapiq.approximator  # noqa: F401

        path = game_path(os.path.join(out_dir, "games"), dataset, model, instance)
        df = pd.read_csv(path, keep_default_na=True)
        df["status"] = df["status"].astype(str)
        df["warnings"] = df["warnings"].astype(object).where(df["warnings"].notna(), "").astype(str)
        need = df[df.status.str.startswith(("timeout", "skipped:timeout")) & ~df.status.str.contains(":retried")]
        ctx, _ = build_context(dataset, model, instance)
        recovered, again = 0, set()
        for idx, r in need.sort_values(["budget", "seed"]).iterrows():
            check_driver(driver_pid)
            if r.method in again:
                df.loc[idx, "status"] = "skipped:timeout_at_smaller_budget:retried"
                continue
            if r.kind == "baseline":
                res, _ = E2.call_baseline(ctx, r.method, int(r.budget), int(r.seed), timeout, lock_dir, heavy_slots)
            else:
                res = E2.call_rule(ctx, r.method, instance, timeout)
            if res["status"].startswith("timeout"):
                again.add(r.method)
            res["status"] = (res["status"] + ":retried_after_timeout" if res["status"].startswith("ok")
                             else res["status"] + ":retried")
            recovered += int(res["status"].startswith("ok"))
            for k, v in res.items():
                df.loc[idx, k] = v
        write_atomic(path, df[COLUMNS].to_csv(index=False))
        summary.update(ok=True, retried=len(need), recovered=recovered)
    except KeyboardInterrupt:
        raise
    except DriverGone:
        os._exit(0)
    except BaseException as e:  # noqa: BLE001
        import traceback

        summary.update(ok=False, error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-1500:])
    summary["seconds"] = time.time() - t0
    return summary


def prepare(dataset: str) -> dict:
    out = dict(dataset=dataset, ok=False)
    try:
        out.update(prepare_dataset(dataset))
        out["ok"] = True
    except BaseException as e:  # noqa: BLE001
        import traceback

        out["message"] = f"FAILED {type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}"
    return out


def time_enumeration(dataset: str, model: str, instance: int = 0) -> dict:
    """Enumeration + ground truth of one game, timed, nothing cached (for the run-time estimate)."""
    import numpy as np

    prepare_dataset(dataset)
    b = load_bundle(dataset)
    f = output_fn(b["models"][model], model, b["task"])
    x, bg = game_rows(dataset, instance)
    t0 = time.perf_counter()
    t = enumerate_table(f, x, bg, ENUM_ROWS[model])
    t1 = time.perf_counter()
    sp = spectrum(t, b["n"])
    t2 = time.perf_counter()
    return dict(dataset=dataset, model=model, n=b["n"], enum_seconds=t1 - t0, gt_seconds=t2 - t1,
                model_rows=int(len(t) * len(bg)), gt_rel_diff=sp["record"]["gt_rel_diff"],
                max_order=sp["record"]["max_order"], finite=bool(np.isfinite(t).all()), info=b["info"][model])


# =========================================================================== driver
def code_hash() -> str:
    h = hashlib.sha1()
    for f in ("common.py", "e2_regime_map.py", "e3_blackbox.py"):
        h.update(open(os.path.join(HERE, f), "rb").read())
    for f in sorted(os.listdir(os.path.join(VENDOR, "shapcub"))):
        if f.endswith(".py"):
            h.update(open(os.path.join(VENDOR, "shapcub", f), "rb").read())
    return h.hexdigest()[:16]


def log(msg: str) -> None:
    print(f"[e3 {time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", default="all", help=f"comma-separated subset of {list(DATASETS_E3)}, or 'all'")
    p.add_argument("--models", default="all", help=f"comma-separated subset of {MODELS_E3}, or 'all'")
    p.add_argument("--instances", type=int, default=30, help="explained rows per (dataset, model): the first K")
    p.add_argument("--workers", type=int, default=None, help="parallel games (default 7; 3 with --smoke)")
    p.add_argument("--threads", type=int, default=1, help="OMP / BLAS threads per worker")
    p.add_argument("--timeout", type=float, default=300.0, help="(soft) wall-clock seconds per method call")
    p.add_argument("--seeds", type=int, default=3, help="seeds per instance of the stochastic baselines")
    p.add_argument("--heavy-slots", type=int, default=2)
    p.add_argument("--out", default=None, help="output directory (default results/e3, or results/e3/smoke)")
    p.add_argument("--smoke", action="store_true",
                   help="bike_sharing x {mlp, knn, poly3} x 2 instances, 3 workers, then summarise "
                        "(a previous results/e3/smoke is deleted first)")
    p.add_argument("--summarize", action="store_true", help="run e3_summarize on the output when finished")
    p.add_argument("--detach", action="store_true", help="as in E2: own session, run.log, caffeinate, supervisor")
    p.add_argument("--stop", action="store_true", help="SIGTERM to the driver in <out>/driver.pid")
    p.add_argument("--allow-config-change", action="store_true")
    p.add_argument("--time-enumeration", default=None,
                   help="comma-separated dataset:model pairs: time one enumeration each (instance 0) and exit")
    return p.parse_args(argv)


def est_cost(t) -> float:
    return EST_METHODS.get(DATASETS_E3[t[0]], 10.0) + EST_ENUM.get((t[0], t[1]), 1.0)


def main(argv=None) -> int:
    args = parse_args(argv)
    out_dir = os.path.abspath(args.out) if args.out else os.path.join(results_root(), *(["smoke"] if args.smoke else []))
    if args.stop:
        return stop_driver(out_dir)
    if args.smoke and not args.out and os.environ.get("E2_REEXEC") != "1" and os.path.isdir(out_dir):
        import shutil

        shutil.rmtree(out_dir)
    E2.ensure_environment(args.threads)          # DYLD for xgboost (RegressionMSR), thread counts; may re-exec
    if args.time_enumeration:
        for pair in args.time_enumeration.split(","):
            d, m = pair.split(":")
            print(json.dumps(time_enumeration(d.strip(), m.strip()), default=float), flush=True)
        return 0
    if args.detach:
        E2.detach(os.path.join(out_dir, "run.log"))
    os.makedirs(out_dir, exist_ok=True)
    import fcntl

    lock_fd = os.open(os.path.join(out_dir, "driver.lock"), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print(f"[e3] another driver is already running on {out_dir}; not starting a second one", flush=True)
        return 2
    games_dir = os.path.join(out_dir, "games")
    os.makedirs(games_dir, exist_ok=True)
    driver_pid = os.getpid()
    write_atomic(os.path.join(out_dir, "driver.pid"), f"{driver_pid}\n")

    def clear_markers() -> list[str]:
        gone = []
        for f in os.listdir(games_dir):
            if f.endswith(".started"):
                gone.append(f[:-8])
                try:
                    os.remove(os.path.join(games_dir, f))
                except OSError:
                    pass
        return gone

    def on_stop(signum, frame):
        try:
            log(f"signal {signum}: stopping, killing the workers (checkpoints are kept; restart to resume)")
        except Exception:  # noqa: BLE001
            pass
        for pid in child_pids(driver_pid):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        clear_markers()
        os._exit(E2.STOP_EXIT)

    signal.signal(signal.SIGTERM, on_stop)
    signal.signal(signal.SIGINT, on_stop)

    import joblib
    import pandas as pd

    import e3_blackbox as worker_module
    import shapcub

    frozen = os.path.abspath(shapcub.__file__).startswith(VENDOR + os.sep)
    if not frozen and os.environ.get("E3_ALLOW_UNFROZEN") != "1":
        log(f"REFUSING TO RUN: shapcub is imported from {shapcub.__file__}, not from the frozen copy {VENDOR}/shapcub "
            f"(launch with PYTHONPATH={VENDOR}, see run_e3.sh)")
        return 4
    workers = args.workers if args.workers else (3 if args.smoke else 7)
    datasets = list(DATASETS_E3) if args.datasets == "all" else [d.strip() for d in args.datasets.split(",") if d.strip()]
    models = list(MODELS_E3) if args.models == "all" else [m.strip() for m in args.models.split(",") if m.strip()]
    instances = args.instances
    if args.smoke:
        datasets = ["bike_sharing"] if args.datasets == "all" else datasets
        models = ["mlp", "knn", "poly3"] if args.models == "all" else models
        instances = 2 if args.instances == 30 else args.instances
    for d in datasets:
        if d not in DATASETS_E3:
            raise SystemExit(f"unknown dataset {d!r}; choose from {list(DATASETS_E3)}")
    for m in models:
        if m not in MODELS_E3:
            raise SystemExit(f"unknown model {m!r}; choose from {MODELS_E3}")

    snap = open(os.path.join(VENDOR, "SHAPCUB_SNAPSHOT_HASH")).read().split()[0]
    vsha = vendor_sha256()
    if vsha != VENDOR_SHA256 and os.environ.get("E3_ALLOW_UNFROZEN") != "1":
        log(f"REFUSING TO RUN: the frozen shapcub in {VENDOR}/shapcub has content hash {vsha}, "
            f"expected {VENDOR_SHA256} (the copy recorded as snapshot {snap}); it has been modified")
        return 4
    config = dict(seeds=args.seeds, timeout=args.timeout, code=code_hash(), row_columns=COLUMNS, grid=list(GRID),
                  model_spec=spec_hash(), shapcub_snapshot=snap, shapcub_sha256=vsha, ground_truth="enumeration")
    cpath = os.path.join(out_dir, "run_config.json")
    have = [f for f in os.listdir(games_dir) if f.endswith(".csv")]
    if os.path.exists(cpath) and have:
        old = json.load(open(cpath))
        diff = {k: (old.get(k), v) for k, v in config.items() if old.get(k) != v}
        if diff:
            msg = (f"{out_dir} holds {len(have)} checkpoints written with other settings (recorded, requested): "
                   f"{ {k: v for k, v in diff.items() if k != 'row_columns'} }"
                   + ("; the row format differs" if "row_columns" in diff else ""))
            if not args.allow_config_change:
                log(f"REFUSING TO RESUME: {msg}. Use another --out, delete the checkpoints, or pass --allow-config-change.")
                return 3
            log(f"WARNING, resuming anyway (--allow-config-change): {msg}")
            config["previous"] = old.get("previous", []) + [{k: old.get(k) for k in config if k != "previous"}]
    write_atomic(cpath, json.dumps(dict(config, model_spec_full=model_spec(), shapleig=SHAPLEIG_NOTE,
                                        shapcub_file=shapcub.__file__, started=time.strftime("%Y-%m-%d %H:%M:%S")),
                                   indent=1))
    for f in os.listdir(games_dir):
        if ".tmp" in f:
            tail = f.rsplit(".tmp", 1)[1]
            if not (tail.isdigit() and pid_alive(int(tail))):
                os.remove(os.path.join(games_dir, f))
    clear_markers()
    if os.path.isdir(os.path.join(results_root(), "cache")):
        k = clean_orphans(os.path.join(results_root(), "cache"))
        if k:
            log(f"removed {k} orphaned temporary file(s) from the table / model cache")

    t_start = time.time()
    log(f"pid {driver_pid} | out {out_dir} | datasets {datasets} | models {models} | instances {instances} | seeds "
        f"{args.seeds} | workers {workers} x {args.threads} thread(s) | timeout {args.timeout:.0f}s | code {config['code']} "
        f"| models {spec_hash()} | shapcub {shapcub.__file__} ({snap})")
    log(SHAPLEIG_NOTE)

    # ---- phase 0: models
    try:
        preps = joblib.Parallel(n_jobs=min(workers, len(datasets)))(joblib.delayed(worker_module.prepare)(d) for d in datasets)
    except Exception as e:  # noqa: BLE001
        log(f"preparation pool died ({e!r}); preparing one at a time")
        kill_pool()
        preps = joblib.Parallel(n_jobs=1)(joblib.delayed(worker_module.prepare)(d) for d in datasets)
    usable, info_rows = [], []
    for p in preps:
        log(f"prepare {p['message']}")
        if not p["ok"]:
            log(f"DATASET FAILED, skipped: {p['dataset']}")
            continue
        usable.append((p["dataset"], min(instances, p["n_explained"])))
        for m, inf in p["info"].items():
            info_rows.append(dict(dataset=p["dataset"], n=p["n"], model=m, **inf))
    info_path_ = os.path.join(out_dir, "model_info.csv")
    info = pd.DataFrame(info_rows)
    if os.path.exists(info_path_):
        try:
            prev = pd.read_csv(info_path_)
            info = pd.concat([prev[~prev.dataset.isin(set(info.dataset))], info], ignore_index=True)
        except Exception:  # noqa: BLE001
            pass
    write_atomic(info_path_, info.to_csv(index=False))
    all_ok = len(usable) == len(datasets)

    # ---- phase 1: games, cheapest first
    tasks = [(d, m, i) for d, k in usable for i in range(k) for m in models]
    tasks.sort(key=lambda t: (est_cost(t), t[2], t[0], t[1]))
    name_of = lambda t: os.path.basename(game_path(games_dir, *t))  # noqa: E731

    def finished(t) -> bool:
        return checkpoint_ok(game_path(games_dir, *t), COLUMNS)

    for t in tasks:
        path = game_path(games_dir, *t)
        if os.path.exists(path) and not finished(t):
            os.replace(path, f"{path}.corrupt{int(time.time())}")
            log(f"checkpoint {os.path.basename(path)} is not a complete file of the expected format: set aside")

    done_marker = os.path.join(out_dir, "DONE")
    keep_done = False
    if os.path.exists(done_marker):
        try:
            covered = set(json.load(open(done_marker)).get("game_files", []))
            keep_done = ({name_of(t) for t in tasks} <= covered
                         and all(checkpoint_ok(os.path.join(games_dir, f), COLUMNS) for f in covered))
        except Exception:  # noqa: BLE001
            keep_done = False
        if not keep_done:
            os.remove(done_marker)

    crash_path = os.path.join(out_dir, "crash_counts.json")
    try:
        crashes = json.load(open(crash_path))
    except Exception:  # noqa: BLE001
        crashes = {}
    quarantined: set[str] = set()
    failed_once: dict[str, str] = {}
    todo0 = [t for t in tasks if not finished(t)]
    log(f"{len(tasks)} games requested, {len(tasks) - len(todo0)} already checkpointed, {len(todo0)} to run")
    lock_dir = os.path.join(out_dir, "locks")
    progress = dict(k=0, total=len(todo0), t0=time.time())

    def watchdog():
        reported = set()
        while True:
            time.sleep(60)
            try:
                for f in os.listdir(games_dir):
                    if f.endswith(".started") and f not in reported:
                        age = time.time() - os.path.getmtime(os.path.join(games_dir, f))
                        if age > E2.WATCHDOG_SECONDS:
                            reported.add(f)
                            log(f"WATCHDOG: {f[:-8]} has been running for {age / 60:.0f} minutes")
            except OSError:
                pass

    threading.Thread(target=watchdog, daemon=True).start()

    def run_pool(todo, n_workers) -> bool:
        total = sum(est_cost(t) for t in todo)
        done = 0.0
        t_pool = time.time()
        results = joblib.Parallel(n_jobs=max(2, n_workers), batch_size=1, pre_dispatch="2*n_jobs",
                                  return_as="generator_unordered")(
            joblib.delayed(worker_module.run_game)(d, m, i, out_dir, args.timeout, args.seeds, lock_dir,
                                                   args.heavy_slots, driver_pid) for d, m, i in todo)
        try:
            for s in results:
                progress["k"] += 1
                done += est_cost((s["dataset"], s["model"]))
                rate = (time.time() - t_pool) / max(done, 1e-9)
                head = f"game {progress['k']}/{progress['total']} {s['dataset']} {s['model']} i{s['instance']}"
                tail = f"elapsed {hms(time.time() - progress['t0'])} | ETA {hms((total - done) * rate)}"
                if s["ok"] and not s.get("skipped"):
                    log(f"{head} n={s['n']} done in {s['seconds']:.1f}s (enumeration {s['enum_seconds']:.1f}s"
                        f"{' cached' if s['cached'] else ''}, methods {s['methods_seconds']:.1f}s) | rows {s['rows']} "
                        f"| failed calls {s['failed_calls']} | numerical order {s['max_order']}, tail>3 {s['tail_gt3']:.1e}"
                        + (f" | poly check {s['check']}" if s["check"] else "")
                        + ("" if s.get("gt_ok", True) else f" | GT STRICT CHECK MISSED (rel {s['gt_rel_diff']:.1e}, kept)")
                        + f" | slowest {s['slowest'][0]}@{s['slowest'][1]} {s['slowest'][2]:.1f}s | RSS {s['maxrss_mb']:.0f} MB | {tail}")
                    if s["check"].startswith("FAIL"):
                        log(f"CORRECTNESS CHECK FAILED on {head}: {s['check']}")
                elif s["ok"]:
                    log(f"{head} already checkpointed")
                else:
                    failed_once[name_of((s["dataset"], s["model"], s["instance"]))] = s.get("error", "")
                    log(f"{head} FAILED after {s['seconds']:.1f}s: {s.get('error')}\n{s.get('traceback', '')}")
        except Exception as e:  # noqa: BLE001
            log(f"WORKER POOL DIED: {type(e).__name__}: {str(e)[:300]}")
            kill_pool()
            in_flight = clear_markers()
            for g in in_flight:
                crashes[g] = crashes.get(g, 0) + 1
            write_atomic(crash_path, json.dumps(crashes, indent=1))
            log(f"games in flight when the pool died (crash counts): { {g: crashes[g] for g in in_flight} }; rebuilding the pool")
            return False
        return True

    def stem_of(t) -> str:
        return name_of(t)[:-4]

    for attempt in range(E2.MAX_POOL_RESTARTS + 1):
        todo = [t for t in tasks if not finished(t) and crashes.get(stem_of(t), 0) < 2 and name_of(t) not in failed_once]
        if not todo:
            break
        if attempt == E2.MAX_POOL_RESTARTS:
            log(f"the pool died {E2.MAX_POOL_RESTARTS} times; giving up on {len(todo)} games")
            break
        log(f"{len(todo)} games on {workers} workers" + (f" (pool restart {attempt})" if attempt else ""))
        if run_pool(todo, workers):
            break

    solo = [t for t in tasks if not finished(t)]
    if solo:
        log(f"{len(solo)} unfinished games are run again one at a time")
        progress["total"] += sum(name_of(t) in failed_once for t in solo)
        failed_once.clear()
        for t in solo:
            if not run_pool([t], 1):
                quarantined.add(name_of(t))
                log(f"QUARANTINED {name_of(t)}: the worker died again with the game running alone")

    def timeout_rows(t) -> int:
        try:
            st = pd.read_csv(game_path(games_dir, *t), usecols=["status"]).status.astype(str)
            return int((st.str.startswith(("timeout", "skipped:timeout")) & ~st.str.contains(":retried")).sum())
        except Exception:  # noqa: BLE001
            return 0

    retry = [t for t in tasks if finished(t) and timeout_rows(t)]
    if retry:
        log(f"{len(retry)} games have calls that timed out: running those calls again with one worker")
        for t in retry:
            try:
                s = joblib.Parallel(n_jobs=2)(joblib.delayed(worker_module.retry_game)(
                    *t, out_dir, args.timeout, lock_dir, args.heavy_slots, driver_pid))[0]
            except Exception as e:  # noqa: BLE001
                log(f"retry of {name_of(t)} died: {e!r}")
                kill_pool()
                continue
            log(f"retry {name_of(t)}: " + (f"{s['recovered']}/{s['retried']} calls recovered in {s['seconds']:.0f}s"
                                           if s["ok"] else f"FAILED: {s.get('error')}"))

    missing = [t for t in tasks if not finished(t)]
    log(f"finished: {len(tasks) - len(missing)}/{len(tasks)} checkpoints, {len(missing)} games without a checkpoint "
        f"({len(quarantined)} quarantined), wall time {hms(time.time() - t_start)}")
    for t in missing:
        log(f"  missing: {name_of(t)} {failed_once.get(name_of(t), '')}")
    complete = all_ok and not missing
    if complete and not keep_done:
        write_atomic(done_marker, json.dumps(dict(
            finished=time.strftime("%Y-%m-%d %H:%M:%S"), games=len(tasks), datasets=datasets, models=models,
            instances=instances, seeds=args.seeds, wall_seconds=time.time() - t_start, code=config["code"],
            model_spec=spec_hash(), game_files=sorted(name_of(t) for t in tasks)), indent=1))
        log(f"DONE marker written: {done_marker}")
    elif complete:
        log(f"DONE marker kept (it covers these games and more): {done_marker}")
    else:
        log("NOT complete: no DONE marker (restart the same command to resume)")
    if args.smoke or args.summarize:
        try:
            import e3_summarize

            e3_summarize.summarize(out_dir)
        except Exception as e:  # noqa: BLE001
            import traceback

            log(f"summariser failed: {e!r}\n{traceback.format_exc()[-2000:]}")
    kill_pool()
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
