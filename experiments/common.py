"""Shared infrastructure of the paper's experiments (E2 "regime map").

Contents
--------
* datasets      : the eight tabular datasets of the PolySHAP / OddSHAP papers (shapiq_benchmark)
* models        : XGBoost regressors (depth 2, 3, 4, 6) and a random forest, trained ONCE per
                  dataset and cached to disk together with the train / explained rows
* tree parsing  : a library-independent description of every ensemble (used for the realised
                  interaction order, for float64 game values and for an independent ground truth)
* games         : v(S) = mean_b f(x_S, b_notS) over 20 background rows, evaluated in float64
* ground truth  : exact Shapley values from the leaf decomposition of the game in float64
                  (``path_exact``), validated once per dataset; interventional TreeSHAP
                  (shap.TreeExplainer) is computed for every game as a cross-check and its
                  distance to the reference is stored (see GROUND TRUTH below)
* baselines     : registry of shapiq 1.8.0 estimators + an antithetic permutation sampler;
                  KernelSHAP and kADD-SHAP keep shapiq's sampler, weights and regression matrix
                  but are solved by a stable least-squares routine (see ``stable_regression``:
                  shapiq's normal-equation solve returns solver noise at these budgets)
* counting      : a caching wrapper that charges every DISTINCT coalition exactly once
* run_call      : one (method, budget, seed) call with a (soft) wall-clock timeout -> one result
                  row, including the warnings the estimator raised

Float precision.  ``XGBRegressor.predict`` accumulates in float32, which would put a noise floor
of about 1e-13 under every "exact" normalised error.  The games therefore ask the libraries only
for the LEAF INDEX of every tree (``pred_leaf`` / ``apply``: native speed, routing identical to
the model) and add the leaf values in float64.  All feature values are rounded to float32 once,
when the data are loaded, so that the model, the game, TreeSHAP and the independent ground truth
route every row identically.

GROUND TRUTH.  shap.TreeExplainer(feature_perturbation="interventional") is not accurate enough to
be the reference: (i) on the boosters it agrees with brute-force enumeration only to 2e-9 .. 2e-8
relative (float32 arithmetic inside shap), i.e. an nmse floor near 1e-16; (ii) on the random
forest of bike_sharing it is off by 7e-5 .. 2e-3 relative (nmse 1e-8 .. 3e-6) against
brute-force enumeration of ``model.predict`` itself, an error that disappears when the forest's
float64 thresholds are rounded to float32.  ``path_exact`` agrees with brute force to 1e-15, so it
is the default reference (``ground_truth(..., which="paths")``); ``which="treeshap"`` selects
interventional TreeSHAP instead.
"""
from __future__ import annotations

import json
import os
import resource
import signal
import sys
import threading
import time
import warnings
import zlib
from math import comb, factorial

import numpy as np

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(HERE, "results", "e2")
CACHE = os.path.join(RESULTS, "cache")
DYLD_DIR = os.path.join(ROOT, ".venv", "lib", "python3.12", "site-packages", "sklearn", ".dylibs")

# name in shapiq_benchmark.datasets -> number of features (checked at load time)
DATASETS = {
    "california_housing": 8,
    "bike_sharing": 12,
    "forest_fires": 13,
    "adult_census": 14,
    "real_estate": 15,
    "breast_cancer": 30,
    "nhanesi": 79,
    "communities_and_crime": 101,
}
MODELS = ["xgb2", "xgb3", "xgb4", "xgb6", "rf"]
NOMINAL_DEPTH = {"xgb2": 2, "xgb3": 3, "xgb4": 4, "xgb6": 6, "rf": 8}

N_BG = 20            # background rows per game
N_TRAIN_MAX = 4000   # cap on the training set
N_TEST_KEEP = 100    # explained rows kept in the cache (the experiment uses the first 30)
SEED_SPLIT = 20261110
SEED_BG = 7
MODEL_SEED = 0
GAME_BATCH = 2000    # coalitions per model call (x 20 background rows x n features, float32)

MAX_RULE_EVALS = 60_000       # a rule is skipped above this many coalitions ...
MAX_RULE_FRACTION = 0.25      # ... or above this fraction of all 2^n coalitions
CHEAP_N = 30                  # n <= CHEAP_N: 3 seeds, extra baselines, extra budgets
SMALL_NORM = 1e-12            # ||exact||^2 below this: nmse is not formed
TIMEOUT = 300.0               # seconds per call
LEAN_BYTES = 256 * 2**20      # kADD-SHAP regressions above this size are solved in chunks
REFINE_STEPS = 2              # iterative-refinement steps of the chunked solve


def crc(name: str) -> int:
    """Stable (process-independent) integer hash of a string."""
    return zlib.crc32(name.encode())


# =========================================================================== datasets and models
def load_xy(name: str):
    """Features (rounded to float32, returned as float64), target, task of a benchmark dataset."""
    import shapiq_benchmark.datasets as sd

    d = sd.load_dataset(name)
    X = np.asarray(d.x, dtype=np.float32).astype(np.float64)
    y = np.asarray(d.y, dtype=np.float64).reshape(-1)
    if X.ndim != 2 or X.shape[1] != DATASETS[name]:
        raise ValueError(f"{name}: expected {DATASETS[name]} features, got shape {X.shape}")
    if not (np.isfinite(X).all() and np.isfinite(y).all()):
        raise ValueError(f"{name}: non-finite values in the data")
    return X, y, str(d.task)


def fit_model(kind: str, Xtr, ytr, n_jobs: int = 1):
    """Regressors only: classification targets are regressed on the 0/1 label, so that every
    game is additive up to the tree depth (no link function)."""
    if kind == "rf":
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(
            n_estimators=50, max_depth=8, random_state=MODEL_SEED, n_jobs=n_jobs
        ).fit(Xtr, ytr)
    import xgboost as xgb

    return xgb.XGBRegressor(
        n_estimators=100, max_depth=int(kind[3:]), learning_rate=0.1,
        random_state=MODEL_SEED, n_jobs=n_jobs,
    ).fit(Xtr, ytr)


# --------------------------------------------------------------------------- tree parsing
def parse_ensemble(model) -> dict:
    """Library-independent description of a tree ensemble.

    prediction(z) = base + scale * sum_t value_t[leaf_t(z)], where a row goes LEFT at a node
    when ``z[feature] < threshold`` (``left_rule == "lt"``, XGBoost) or ``<=`` ("le", sklearn),
    with z rounded to float32.  ``feature == -1`` marks a leaf.
    """
    trees = []
    if hasattr(model, "estimators_"):                      # sklearn forest
        for est in model.estimators_:
            t = est.tree_
            leaf = t.children_left < 0
            trees.append(dict(
                left=t.children_left.astype(np.int64), right=t.children_right.astype(np.int64),
                feature=np.where(leaf, -1, t.feature).astype(np.int64),
                threshold=np.where(leaf, np.nan, t.threshold).astype(np.float64),
                value=np.where(leaf, t.value[:, 0, 0], 0.0).astype(np.float64),
            ))
        ens = dict(kind="sklearn_forest", left_rule="le", base=0.0, scale=1.0 / len(trees))
    else:                                                   # xgboost
        booster = model.get_booster()
        learner = json.loads(bytes(booster.save_raw("json")))["learner"]
        if learner["objective"]["name"] != "reg:squarederror":
            raise ValueError("only reg:squarederror boosters are supported")
        gb = learner["gradient_booster"]
        if gb["name"] != "gbtree":
            raise ValueError("only gbtree boosters are supported")
        bs = str(learner["learner_model_param"]["base_score"]).strip("[]")
        base = float(np.float32(float(bs)))
        for t in gb["model"]["trees"]:
            left = np.asarray(t["left_children"], dtype=np.int64)
            right = np.asarray(t["right_children"], dtype=np.int64)
            cond = np.asarray(t["split_conditions"], dtype=np.float32).astype(np.float64)
            leaf = left < 0
            trees.append(dict(
                left=left, right=right,
                feature=np.where(leaf, -1, np.asarray(t["split_indices"], dtype=np.int64)),
                threshold=np.where(leaf, np.nan, cond),
                value=np.where(leaf, cond, 0.0),
            ))
        ens = dict(kind="xgboost", left_rule="lt", base=base, scale=1.0)
    width = max(len(t["value"]) for t in trees)
    table = np.zeros((len(trees), width))
    for k, t in enumerate(trees):
        table[k, : len(t["value"])] = t["value"]
    ens.update(trees=trees, leaf_table=table, n_trees=len(trees))
    return ens


def _goes_left(z, thr, rule):
    return (z < thr) if rule == "lt" else (z <= thr)


def ensemble_predict_numpy(ens: dict, Z) -> np.ndarray:
    """Pure-numpy float64 prediction by explicit traversal (slow; used for validation only)."""
    Z = np.asarray(Z, dtype=np.float32).astype(np.float64)
    out = np.full(len(Z), 0.0)
    rows = np.arange(len(Z))
    for t in ens["trees"]:
        node = np.zeros(len(Z), dtype=np.int64)
        while True:
            f = t["feature"][node]
            live = f >= 0
            if not live.any():
                break
            go_left = _goes_left(Z[rows[live], f[live]], t["threshold"][node[live]], ens["left_rule"])
            node[live] = np.where(go_left, t["left"][node[live]], t["right"][node[live]])
        out += t["value"][node]
    return ens["base"] + ens["scale"] * out


def _leaf_paths(tree):
    """Yield (leaf value, [(feature, threshold, went_left), ...]) for every leaf of a tree."""
    stack = [(0, [])]
    while stack:
        node, path = stack.pop()
        f = int(tree["feature"][node])
        if f < 0:
            yield float(tree["value"][node]), path
            continue
        thr = float(tree["threshold"][node])
        stack.append((int(tree["left"][node]), path + [(f, thr, True)]))
        stack.append((int(tree["right"][node]), path + [(f, thr, False)]))


def realised_order(ens: dict) -> dict:
    """Realised interaction order of an ensemble = the largest number of DISTINCT features on
    any root-to-leaf path over all trees (an upper bound on the order of every game built from
    the model; the nominal depth overstates it when a path re-uses a feature or stops early)."""
    best, per_tree, used, depth = 0, [], set(), 0
    for t in ens["trees"]:
        tb = 0
        for _, path in _leaf_paths(t):
            feats = {p[0] for p in path}
            used |= feats
            tb = max(tb, len(feats))
            depth = max(depth, len(path))
        per_tree.append(tb)
        best = max(best, tb)
    return dict(realised_order=int(best), max_depth=int(depth), n_features_used=len(used),
                mean_tree_order=float(np.mean(per_tree)))


# --------------------------------------------------------------------------- the model cache
def bundle_path(dataset: str) -> str:
    return os.path.join(CACHE, f"{dataset}.joblib")


def prepare_dataset(dataset: str, force: bool = False) -> str:
    """Load the data, fix the split, train the five models, parse them and cache everything.
    Idempotent; returns a one-line description."""
    import joblib

    path = bundle_path(dataset)
    if os.path.exists(path) and not force:
        return f"{dataset}: cached"
    t0 = time.time()
    X, y, task = load_xy(dataset)
    rng = np.random.default_rng([SEED_SPLIT, crc(dataset)])
    perm = rng.permutation(len(X))
    ntr = min(N_TRAIN_MAX, int(0.8 * len(X)))
    tr, te = perm[:ntr], perm[ntr: ntr + N_TEST_KEEP]
    Xtr, ytr = X[tr], y[tr]
    models, info = {}, {}
    for kind in MODELS:
        m = fit_model(kind, Xtr, ytr)
        models[kind] = m
        info[kind] = realised_order(parse_ensemble(m))
        info[kind]["nominal_depth"] = NOMINAL_DEPTH[kind]
        info[kind]["train_r2"] = float(m.score(Xtr, ytr))
        info[kind]["test_r2"] = float(m.score(X[perm[ntr:]], y[perm[ntr:]]))
    bundle = dict(dataset=dataset, n=X.shape[1], task=task, n_rows=len(X), train_idx=tr,
                  test_idx=te, Xtr=Xtr, ytr=ytr, Xte=X[te], yte=y[te], models=models, info=info)
    os.makedirs(CACHE, exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    joblib.dump(bundle, tmp)
    os.replace(tmp, path)
    orders = {k: v["realised_order"] for k, v in info.items()}
    return f"{dataset}: n={X.shape[1]} rows={len(X)} train={ntr} realised orders {orders} ({time.time() - t0:.1f}s)"


_BUNDLES: dict = {}


def load_bundle(dataset: str) -> dict:
    """Cached bundle of a dataset, with the parsed ensembles attached (one dataset in memory)."""
    import joblib

    if dataset not in _BUNDLES:
        _BUNDLES.clear()
        b = joblib.load(bundle_path(dataset))
        b["ensembles"] = {k: parse_ensemble(m) for k, m in b["models"].items()}
        _BUNDLES[dataset] = b
    return _BUNDLES[dataset]


# =========================================================================== games
class TreeGame:
    """v(S) = mean over the background rows b of f(x_S, b_notS), in float64.

    A callable on boolean arrays of shape (m, n) (a single coalition of shape (n,) is accepted).
    Coalitions are evaluated in batches of ``batch`` so that no more than
    ``batch * n_background * n * 4`` bytes of model input exist at any time.
    """

    def __init__(self, model, ens: dict, x, background, batch: int = GAME_BATCH) -> None:
        self.model, self.ens = model, ens
        self.x = np.asarray(x, dtype=np.float32).reshape(-1)
        self.bg = np.atleast_2d(np.asarray(background, dtype=np.float32))
        self.n = self.n_players = len(self.x)
        self.batch = int(batch)
        self._tidx = np.arange(ens["n_trees"])[None, :]
        self._booster = model.get_booster() if ens["kind"] == "xgboost" else None

    def _leaves(self, Z) -> np.ndarray:
        if self._booster is not None:
            import xgboost as xgb

            out = self._booster.predict(xgb.DMatrix(Z, nthread=1), pred_leaf=True)
            return np.asarray(out, dtype=np.int64).reshape(len(Z), -1)
        return self.model.apply(Z)

    def predict_rows(self, Z) -> np.ndarray:
        """Float64 model output on rows Z (float32-rounded)."""
        Z = np.ascontiguousarray(Z, dtype=np.float32)
        leaf = self._leaves(Z)
        return self.ens["base"] + self.ens["scale"] * self.ens["leaf_table"][self._tidx, leaf].sum(1)

    def __call__(self, coalitions) -> np.ndarray:
        c = np.atleast_2d(np.asarray(coalitions, dtype=bool))
        if c.shape[1] != self.n:
            raise ValueError(f"coalitions must have {self.n} columns, got {c.shape[1]}")
        out = np.empty(len(c))
        nb = len(self.bg)
        for s in range(0, len(c), self.batch):
            mk = c[s: s + self.batch]
            Z = np.where(mk[:, None, :], self.x[None, None, :], self.bg[None, :, :])
            out[s: s + self.batch] = self.predict_rows(Z.reshape(-1, self.n)).reshape(len(mk), nb).mean(1)
        return out


def make_game(dataset: str, model_kind: str, instance: int):
    """(game, x, background, bundle) of one (dataset, model, instance).  The explained row and
    the background depend on (dataset, instance) only, so they are shared by all models."""
    b = load_bundle(dataset)
    if instance >= len(b["Xte"]):
        raise IndexError(f"{dataset}: only {len(b['Xte'])} explained rows are cached")
    x = b["Xte"][instance]
    rng = np.random.default_rng([SEED_BG, crc(dataset), instance])
    bg = b["Xtr"][rng.choice(len(b["Xtr"]), N_BG, replace=False)]
    return TreeGame(b["models"][model_kind], b["ensembles"][model_kind], x, bg), x, bg, b


# =========================================================================== ground truth
def tree_exact(model, x, bg) -> np.ndarray:
    """Interventional TreeSHAP (the alternative ground truth; kept as a cross-check, see the module
    docstring)."""
    import shap

    ex = shap.TreeExplainer(model, data=np.asarray(bg, dtype=np.float64),
                            feature_perturbation="interventional")
    return np.asarray(ex.shap_values(np.asarray(x, dtype=np.float64)[None, :],
                                     check_additivity=False)[0], dtype=np.float64).reshape(-1)


def path_exact(ens: dict, x, bg, players=None) -> np.ndarray:
    """Exact Shapley values from the leaf decomposition of the game, in float64.

    For a leaf with path features P and a background row b, the leaf is reached by (x_S, b_notS)
    iff every j in P satisfies its conditions through x (when j in S) or through b (otherwise).
    With R = features where only x passes and F = features where only b passes, the indicator is
    [R subset of S][S and F disjoint], whose Shapley values are (r-1)! f!/(r+f)! on R and
    -r! (f-1)!/(r+f)! on F.

    ``players`` (optional index list) restricts the game to those features, all others staying
    at their background value: v_A(S) = v(S) for S inside A.  The result then has one entry per
    listed player (used to validate this function by brute force when n is large).
    """
    x = np.asarray(x, dtype=np.float32).astype(np.float64)
    bg = np.atleast_2d(np.asarray(bg, dtype=np.float32)).astype(np.float64)
    n, nb, rule = len(x), len(bg), ens["left_rule"]
    kmax = max(len(p) for t in ens["trees"] for _, p in _leaf_paths(t)) + 1
    wpos = np.zeros((kmax + 1, kmax + 1))
    wneg = np.zeros((kmax + 1, kmax + 1))
    for r in range(kmax + 1):
        for f in range(kmax + 1 - r):
            if r >= 1:
                wpos[r, f] = factorial(r - 1) * factorial(f) / factorial(r + f)
            if f >= 1:
                wneg[r, f] = factorial(r) * factorial(f - 1) / factorial(r + f)
    phi = np.zeros(n)
    in_play = None
    if players is not None:
        in_play = np.zeros(n, dtype=bool)
        in_play[np.asarray(players, dtype=np.int64)] = True
    for t in ens["trees"]:
        for val, path in _leaf_paths(t):
            if val == 0.0 or not path:
                continue
            feats = sorted({p[0] for p in path})
            pos = {f: k for k, f in enumerate(feats)}
            okx = np.ones(len(feats), dtype=bool)
            okb = np.ones((nb, len(feats)), dtype=bool)
            for f, thr, went_left in path:
                okx[pos[f]] &= bool(_goes_left(x[f], thr, rule)) == went_left
                okb[:, pos[f]] &= _goes_left(bg[:, f], thr, rule) == went_left
            okx_b = np.broadcast_to(okx, okb.shape)
            if in_play is not None:                     # features out of play always take b
                okx_b = np.where(in_play[feats][None, :], okx_b, okb)
            alive = ~((~okx_b) & (~okb)).any(1)
            if not alive.any():
                continue
            R = (okx_b & ~okb)[alive]
            F = ((~okx_b) & okb)[alive]
            r, f = R.sum(1), F.sum(1)
            contrib = R * wpos[r, f][:, None] - F * wneg[r, f][:, None]
            phi[feats] += val * contrib.sum(0)
    phi = ens["scale"] * phi / nb
    return phi if players is None else phi[np.asarray(players, dtype=np.int64)]


def ground_truth(model, ens: dict, x, bg, which: str = "paths"):
    """(reference Shapley values, relative distance between TreeSHAP and the leaf decomposition)."""
    if which not in ("paths", "treeshap"):
        raise ValueError(which)
    pe = path_exact(ens, x, bg)
    try:
        ts = tree_exact(model, x, bg)
    except Exception:  # noqa: BLE001
        if which == "treeshap":
            raise
        return pe, float("nan")        # TreeSHAP is only a cross-check of the default reference
    diff = rel_err(ts, pe)
    return (pe, diff) if which == "paths" else (ts, diff)


def rel_err(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def validate_dataset(dataset: str, tol: float = 1e-9) -> dict:
    """Ground-truth validation, once per dataset (instance 0, every model).

    Pass / fail checks on the reference (``path_exact``):
    (a) float64 leaf-sum prediction against ``model.predict`` and against an explicit traversal;
    (b) efficiency: the reference sums to v(N) - v(empty);
    (c) n <= 12: against brute-force enumeration of all 2^n coalitions of the game (every
        model), and for the forest also of the game built on ``model.predict`` itself;
    (d) n > 12: against exact rules of sufficient order on the shallow models (hermite(2,1) on
        depth 2 and 3, hermite(2,2) on depth 4), and, for EVERY model, brute-force enumeration
        of the sub-game on the 12 features with the largest Shapley values (the others stay at
        their background values).
    Recorded, not a pass / fail criterion: the distance of shap's interventional TreeSHAP.
    """
    import shapcub
    from shapcub.games import ImputationGame, exact_shapley_bruteforce

    b = load_bundle(dataset)
    n = b["n"]
    out = dict(dataset=dataset, n=n, tol=tol, models={}, passed=True)
    for kind in MODELS:
        game, x, bg, _ = make_game(dataset, kind, 0)
        ens, model = b["ensembles"][kind], b["models"][kind]
        Z = b["Xtr"][:500]
        p64 = game.predict_rows(Z)
        pm = np.asarray(model.predict(Z), dtype=np.float64)
        scale = max(float(np.abs(pm).max()), 1e-300)
        rec = dict(
            realised_order=b["info"][kind]["realised_order"],
            predict_vs_model=float(np.abs(p64 - pm).max() / scale),
            predict_vs_traversal=float(np.abs(p64 - ensemble_predict_numpy(ens, Z)).max() / scale),
        )
        exact, ts_diff = ground_truth(model, ens, x, bg, "paths")
        rec["exact_norm"] = float(np.linalg.norm(exact))
        rec["treeshap_vs_reference"] = ts_diff
        v = game(np.array([np.zeros(n, bool), np.ones(n, bool)]))
        rec["efficiency"] = float(abs(exact.sum() - (v[1] - v[0])) / max(abs(v[1] - v[0]), 1e-300))
        checks = [rec["predict_vs_model"] < (1e-4 if ens["kind"] == "xgboost" else 1e-10),
                  rec["predict_vs_traversal"] < 1e-12, rec["efficiency"] < tol]
        if n <= 12:
            rec["vs_bruteforce"] = rel_err(exact, exact_shapley_bruteforce(game, n))
            checks.append(rec["vs_bruteforce"] < tol)
            if kind == "rf":
                bf = exact_shapley_bruteforce(ImputationGame(model.predict, x, bg), n)
                rec["vs_bruteforce_model_predict"] = rel_err(exact, bf)
                checks.append(rec["vs_bruteforce_model_predict"] < tol)
        else:
            if kind in ("xgb2", "xgb3", "xgb4"):
                a_, b_ = (2, 2) if kind == "xgb4" else (2, 1)
                key = f"vs_hermite({a_},{b_})"
                rec[key] = rel_err(shapcub.hermite(game, n, a_, b_).values, exact)
                checks.append(rec[key] < tol)
            A = np.sort(np.argsort(-np.abs(exact))[:12])

            def sub(c, A=A, game=game):
                full = np.zeros((len(c), n), dtype=bool)
                full[:, A] = np.asarray(c, dtype=bool)
                return game(full)

            rec["subgame12_vs_bruteforce"] = rel_err(path_exact(ens, x, bg, players=A),
                                                     exact_shapley_bruteforce(sub, 12))
            checks.append(rec["subgame12_vs_bruteforce"] < tol)
        rec["passed"] = bool(all(checks))
        out["passed"] &= rec["passed"]
        out["models"][kind] = rec
    return out


# =========================================================================== counting wrapper
class CountedGame:
    """Wrap a game; cache every coalition, so that each DISTINCT coalition is evaluated (and
    charged) exactly once however often a method asks for it.  ``n_distinct`` is the budget the
    method really used."""

    def __init__(self, game) -> None:
        self.game = game
        self.n = self.n_players = game.n
        self.cache: dict[bytes, float] = {}
        self.n_calls = 0
        self.n_rows = 0

    @property
    def n_distinct(self) -> int:
        return len(self.cache)

    def __call__(self, coalitions) -> np.ndarray:
        c = np.atleast_2d(np.asarray(coalitions, dtype=bool))
        self.n_calls += 1
        self.n_rows += len(c)
        keys = [r.tobytes() for r in np.packbits(c, axis=1)]
        cache = self.cache
        new_pos: dict[bytes, int] = {}
        for i, k in enumerate(keys):
            if k not in cache and k not in new_pos:
                new_pos[k] = i
        if new_pos:
            vals = np.asarray(self.game(c[list(new_pos.values())]), dtype=np.float64)
            cache.update(zip(new_pos.keys(), vals.tolist()))
        return np.fromiter((cache[k] for k in keys), dtype=np.float64, count=len(keys))


# =========================================================================== rules
RULES = ["hermite(1,1)", "hermite(2,1)", "hermite(2,2)", "hermite(3,2)", "simpson_oa", "hybrid", "ffd_rd"]
RULE_KIND = {r: "rule" for r in RULES}
RULE_KIND["ffd_rd"] = "published"
BUDGET_RULES = ["hermite(1,1)", "hermite(2,1)", "hermite(2,2)", "ffd_rd", "hybrid"]   # always define budgets
CHEAP_BUDGET_RULES = ["hermite(3,2)", "simpson_oa"]                                   # only for n <= CHEAP_N


def rule_count(rule: str, n: int, seed: int) -> int:
    from shapcub import theory

    if rule.startswith("hermite"):
        a, b = (int(c) for c in rule[8:-1].split(","))
        return theory.n_evaluations("hermite", n, a=a, b=b)
    return theory.n_evaluations(rule, n, seed=seed)


def rule_skip_reason(count: int, n: int) -> str:
    if count > MAX_RULE_EVALS:
        return f"skipped:evaluations>{MAX_RULE_EVALS}"
    if count > MAX_RULE_FRACTION * 2.0 ** n:
        return "skipped:evaluations>quarter_of_2^n"
    return ""


def build_rule(rule: str, n: int, seed: int):
    """Callable game -> Shapley estimate for a deterministic rule (array / permutation seed)."""
    import shapcub

    bs = 20_000
    if rule.startswith("hermite"):
        a, b = (int(c) for c in rule[8:-1].split(","))
        return lambda g: shapcub.hermite(g, n, a, b, batch_size=bs).values
    if rule == "simpson_oa":
        return lambda g: shapcub.simpson_oa(g, n, seed=seed, batch_size=bs).values
    if rule == "hybrid":
        return lambda g: shapcub.hybrid(g, n, seed=seed, batch_size=bs).values
    if rule == "ffd_rd":
        return lambda g: shapcub.ffd_rd(g, n, seed=seed, batch_size=bs).values
    raise ValueError(rule)


# =========================================================================== baselines
# name -> largest n at which it is run (None = every n)
BASELINES = {
    "KernelSHAP": None,
    "LeverageSHAP": None,
    "kADDSHAP-2": None,             # paired; for n > 30 only where it differs from KernelSHAP
    "kADDSHAP-2-unpaired": None,    # shapiq's default sampling
    "kADDSHAP-3": CHEAP_N,
    "PolySHAP-3": CHEAP_N,
    "OddSHAP": None,
    "OddSHAP-eta": None,
    "OddSHAP-eta5": CHEAP_N,
    "RegressionMSR": None,
    "Permutation": None,
    "PermutationAntithetic": None,
    "SVARM": CHEAP_N,
}
ODDSHAP_DEFAULT_ETA = 10


def baselines_for(n: int) -> list[str]:
    return [b for b, cap in BASELINES.items() if cap is None or n <= cap]


def baseline_seeds(n: int, instance: int, k: int = 3) -> list[int]:
    """``k`` (default 3) seeds per instance for n <= 30, 1 seed (= instance index) above."""
    return [instance + 1000 * j for j in range(k)] if n <= CHEAP_N else [instance]


def oddshap_eta(n: int, budget: int) -> int:
    """Largest interaction factor <= 10 (the default) with ceil(budget / eta) >= n fitted odd
    terms.  With the default eta = 10 OddSHAP fits only ceil(budget / 10) terms and sets the
    Shapley value of every player left out to exactly 0 (degenerate for budget < 10 n)."""
    return int(max(1, min(ODDSHAP_DEFAULT_ETA, budget // n)))


def oddshap_factor(name: str, n: int, budget: int) -> int:
    """Interaction factor (coalitions per fitted odd term) of the three OddSHAP configurations."""
    return {"OddSHAP": ODDSHAP_DEFAULT_ETA, "OddSHAP-eta5": 5}.get(name) or oddshap_eta(n, budget)


def baseline_terms(name: str, n: int, budget: int) -> float:
    """Number of coefficients of the model a regression baseline fits (NaN: not a linear fit).
    A row is flagged ``underdetermined`` when fewer distinct coalitions than this were used."""
    if name == "KernelSHAP":
        return float(n + 1)
    if name == "LeverageSHAP":
        return float(n)
    if name.startswith("kADDSHAP-"):
        return float(n_model_terms(n, int(name[9])))
    if name == "PolySHAP-3":
        return float(n_model_terms(n, 3))
    if name.startswith("OddSHAP"):
        return float(min(2.0 ** n, -(-budget // oddshap_factor(name, n, budget))))
    return float("nan")


def baseline_skip_reason(name: str, n: int, budget: int) -> str:
    """Paired kADD-SHAP of order 2 gives the same Shapley estimates as paired KernelSHAP once
    its regression is determined: on games of order above 2 the two agree to 3 or more digits
    (measured at n = 12, 30, 101; e.g. nmse 1.315e-3 for both at n = 101 with 5254 coalitions).
    So for n > 30, where it is the most expensive regression, it is run only at the budgets
    below its number of terms; there it is a minimum-norm fit and a different, often much better
    estimator.  The unpaired configuration (shapiq's default) runs at every budget.
    On games of order 2 they differ: kADD-SHAP is exact (nmse 1e-28) while shapiq's KernelSHAP
    stays at 1e-13 .. 1e-10 because its efficiency constraint is a penalty (weights of 1e8), not
    a constraint; other baselines (LeverageSHAP, OddSHAP, the antithetic sampler, unpaired
    kADD-SHAP) are exact there, so the best baseline of those cells is not affected."""
    if name == "kADDSHAP-2" and n > CHEAP_N and budget >= n_model_terms(n, 2):
        return "skipped:equals_paired_KernelSHAP_when_determined"
    return ""


def sv_from_iv(iv, n: int) -> np.ndarray:
    return np.array([iv[(i,)] for i in range(n)], dtype=np.float64)


def antithetic_permutation(n: int, budget: int, game, seed: int) -> np.ndarray:
    """Permutation sampling with antithetic (reversed) pairs.

    Same estimator and random stream as an independent reference implementation: pairs
    are added while the number of DISTINCT coalitions (empty and grand coalition included) stays
    within ``budget``; an incomplete pair is discarded.  The port evaluates all coalitions in one
    batched game call instead of one call per coalition (the choice of pairs does not depend on
    the values).
    """
    rng = np.random.default_rng(seed)
    zero, one = np.zeros(n, dtype=bool), np.ones(n, dtype=bool)
    seen = {zero.tobytes(), one.tobytes()}
    perms = []
    for _ in range(20000):
        p = rng.permutation(n)
        need = set()
        for q in (p, p[::-1]):
            m = np.zeros(n, dtype=bool)
            for i in q[:-1]:
                m[i] = True
                k = m.tobytes()
                if k not in seen:
                    need.add(k)
        if len(seen) + len(need) > budget:
            break
        seen |= need
        perms.append(p)
    if not perms:
        v = game(np.array([zero, one]))
        return np.full(n, (v[1] - v[0]) / n)
    steps = np.arange(n + 1)[:, None]
    blocks, orders = [], []
    for p in perms:
        for q in (p, p[::-1]):
            rank = np.empty(n, dtype=np.int64)
            rank[q] = np.arange(n)
            blocks.append(rank[None, :] < steps)          # prefix coalitions, sizes 0..n
            orders.append(q)
    vals = np.asarray(game(np.concatenate(blocks)), dtype=np.float64).reshape(len(blocks), n + 1)
    phi = np.zeros(n)
    for q, v in zip(orders, vals):
        phi[q] += np.diff(v)
    return phi / (2 * len(perms))


def n_model_terms(n: int, order: int) -> int:
    """Number of coefficients of an order-``order`` regression model (empty set included)."""
    return sum(comb(n, k) for k in range(order + 1))


_STABLE: dict = {}


def stable_regression(base_name: str):
    """shapiq's KernelSHAP / kADDSHAP with a numerically stable, memory-lean solve.

    shapiq 1.8.0 solves these regressions with ``np.linalg.solve`` on the normal equations
    X'WX b = X'Wy (the empty and the grand coalition carry weights of 1e8) and only falls back to
    least squares when LAPACK raises.  At the budgets of this experiment the Gram matrix is
    singular (fewer coalitions than terms) or badly conditioned, and the as-shipped result is
    solver noise: on games where kADD-SHAP order 3 is mathematically exact it returns an nmse of
    1e-11 (n = 12) to 5e-6 (n = 30), and absurd values (nmse up to 1e5) when under-determined.
    The subclass keeps shapiq's sampler, kernel weights and regression matrix and changes only
    the solver:

    * matrix up to ``LEAN_BYTES``: least squares on sqrt(W) X by a complete orthogonal
      factorisation (LAPACK gelsy; the minimum-norm solution when under-determined), about 1e-25
      on the same games and twice as fast as shapiq's own SVD fallback;
    * larger matrices (order 2 at n >= 79; shapiq would materialise about 5 GB): the normal
      equations are accumulated over chunks of coalitions and solved by LU, followed by
      ``REFINE_STEPS`` steps of iterative refinement with the residual recomputed from the
      chunks (corrected semi-normal equations).

    After ``approximate`` the instance carries ``e2_solver`` ("lstsq" / "chunked").
    """
    if base_name in _STABLE:
        return _STABLE[base_name]
    import scipy.linalg as sl
    from shapiq import approximator as A
    from shapiq.approximator.regression import base as rb

    base_cls = getattr(A, base_name)

    class Stable(base_cls):
        e2_solver = ""

        def _chunks(self, log_kernel_weights, coef, step):
            C = self._sampler.coalitions_matrix
            log_adj = self._sampler.log_sampling_adjustment_weights
            for s in range(0, len(C), step):
                X, w = rb._get_regression_matrices(
                    log_kernel_weights=log_kernel_weights, regression_coefficient_weight=coef,
                    log_sampling_adjustment_weights=log_adj[s: s + step],
                    coalitions_matrix=C[s: s + step], max_order=self.max_order, n=self.n)
                yield s, np.asarray(X, dtype=np.float64), np.asarray(w, dtype=np.float64)

        def regression_routine(self, log_kernel_weights, game_values, index_approximation):
            C = self._sampler.coalitions_matrix
            n_int = n_model_terms(self.n, self.max_order)
            empty = float(game_values[np.sum(C, axis=1) == 0][0])
            y = np.asarray(game_values, dtype=np.float64) - empty
            coef = self._get_regression_coefficient_weights(max_order=self.max_order, index=index_approximation)
            if len(C) * n_int * 8 <= LEAN_BYTES:
                _, X, w = next(self._chunks(log_kernel_weights, coef, len(C)))
                sw = np.sqrt(w)
                X *= sw[:, None]
                vals = np.array(sl.lstsq(X, sw * y, lapack_driver="gelsy", overwrite_a=True,
                                         overwrite_b=True, check_finite=False)[0], dtype=np.float64)
                self.e2_solver = "lstsq"
            else:
                step = max(64, (LEAN_BYTES // 2) // (n_int * 8))
                G = np.zeros((n_int, n_int))
                r = np.zeros(n_int)
                for s, X, w in self._chunks(log_kernel_weights, coef, step):
                    WX = w[:, None] * X
                    G += X.T @ WX
                    r += WX.T @ y[s: s + step]
                    del X, WX
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    lu = sl.lu_factor(G, overwrite_a=True, check_finite=False)
                    vals = sl.lu_solve(lu, r, check_finite=False)
                    for _ in range(REFINE_STEPS):
                        g = np.zeros(n_int)
                        for s, X, w in self._chunks(log_kernel_weights, coef, step):
                            g += X.T @ (w * (y[s: s + step] - X @ vals))
                            del X
                        vals = vals + sl.lu_solve(lu, g, check_finite=False)
                if not np.isfinite(vals).all():
                    raise np.linalg.LinAlgError("chunked normal equations are singular")
                self.e2_solver = "chunked"
            if index_approximation in ["kADD-SHAP", "FBII"]:
                vals[0] += empty
            else:
                vals[0] = empty
            return vals

    Stable.__name__ = Stable.__qualname__ = f"Stable{base_name}"
    _STABLE[base_name] = Stable
    return Stable


def baseline_config(name: str, n: int, budget: int) -> str:
    """Human-readable configuration of a baseline (stored with every row)."""
    if name == "OddSHAP-eta":
        return f"shapiq OddSHAP eta={oddshap_eta(n, budget)} (>= n odd terms)"
    return {
        "KernelSHAP": "shapiq KernelSHAP paired; stable lstsq solve",
        "LeverageSHAP": "shapiq LeverageSHAP default",
        "kADDSHAP-2": "shapiq kADDSHAP order 2 paired; stable lstsq / refined chunked solve",
        "kADDSHAP-2-unpaired": "shapiq kADDSHAP order 2 unpaired (shapiq default); stable lstsq / refined chunked solve",
        "kADDSHAP-3": "shapiq kADDSHAP order 3 paired; stable lstsq solve",
        "PolySHAP-3": "shapiq PolySHAP order 3 paired",
        "OddSHAP": "shapiq OddSHAP eta=10 (default)",
        "OddSHAP-eta5": "shapiq OddSHAP eta=5",
        "RegressionMSR": "shapiq RegressionMSR default (xgboost proxy)",
        "Permutation": "shapiq PermutationSamplingSV",
        "PermutationAntithetic": "antithetic permutation pairs (batched)",
        "SVARM": "shapiq SVARM default",
    }[name]


def build_baseline(name: str, n: int, budget: int, seed: int):
    """Callable game -> Shapley estimate of a baseline at a budget (shapiq 1.8.0)."""
    from shapiq import approximator as A

    def run(ap):
        return lambda game: sv_from_iv(ap.approximate(budget, game), n)

    if name == "KernelSHAP":
        return run(stable_regression("KernelSHAP")(n, pairing_trick=True, random_state=seed))
    if name == "LeverageSHAP":
        return run(A.LeverageSHAP(n, random_state=seed))
    if name.startswith("kADDSHAP-"):
        return run(stable_regression("kADDSHAP")(n, max_order=int(name[9]),
                                                 pairing_trick=not name.endswith("unpaired"), random_state=seed))
    if name == "PolySHAP-3":
        return run(A.PolySHAP(n, max_order=3, pairing_trick=True, random_state=seed))
    if name.startswith("OddSHAP"):
        return run(A.OddSHAP(n, interaction_factor=oddshap_factor(name, n, budget), random_state=seed))
    if name == "RegressionMSR":
        return run(A.RegressionMSR(n, index="SV", random_state=seed))
    if name == "Permutation":
        return run(A.PermutationSamplingSV(n, random_state=seed))
    if name == "PermutationAntithetic":
        return lambda game: antithetic_permutation(n, budget, game, seed)
    if name == "SVARM":
        return run(A.SVARM(n, random_state=seed))
    raise ValueError(name)


# =========================================================================== memory gate
HEAVY_BYTES = 1.5 * 2**30     # calls estimated above this take one of the few "heavy slots"


def estimated_bytes(name: str, n: int, budget: int) -> float:
    """Rough peak size of the dense regression a baseline builds (three copies of the matrix).

    Measured at n = 101, 43 070 coalitions: shapiq's OddSHAP (4 307 odd terms) raises the
    resident memory of its process to 4.4 GB; everything else stays below about 2.9 GB
    (kADD-SHAP through the chunked solve)."""
    if name.startswith("OddSHAP"):
        return 3.0 * 8.0 * budget * (-(-budget // oddshap_factor(name, n, budget)))
    if name.startswith("kADDSHAP-") or name == "PolySHAP-3":
        size = 8.0 * budget * baseline_terms(name, n, budget)
        return 3.0 * (size if (name == "PolySHAP-3" or size <= LEAN_BYTES) else LEAN_BYTES)
    return 0.0


class HeavySlot:
    """Cross-process semaphore (``slots`` lock files, fcntl.flock): at most ``slots`` heavy calls
    run at the same time over all workers.  The waiting time is not charged to the method."""

    def __init__(self, lock_dir: str | None, slots: int = 2) -> None:
        self.lock_dir, self.slots, self.fd, self.waited = lock_dir, max(1, int(slots)), None, 0.0

    def __enter__(self):
        if not self.lock_dir:
            return self
        import fcntl

        os.makedirs(self.lock_dir, exist_ok=True)
        t0 = time.time()
        rng = np.random.default_rng(os.getpid())
        while self.fd is None:
            for k in range(self.slots):
                fd = os.open(os.path.join(self.lock_dir, f"heavy_{k}.lock"), os.O_CREAT | os.O_RDWR, 0o644)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self.fd = fd
                    break
                except OSError:
                    os.close(fd)
            else:
                time.sleep(0.2 + 0.3 * rng.random())
        self.waited = time.time() - t0
        return self

    def __exit__(self, *exc):
        if self.fd is not None:
            import fcntl

            fcntl.flock(self.fd, fcntl.LOCK_UN)
            os.close(self.fd)
            self.fd = None
        return False


# =========================================================================== one call -> one row
class CallTimeout(BaseException):
    """Raised by the alarm; a BaseException so that library code cannot swallow it."""


TIMEOUT_REPEAT = 5.0           # the alarm is raised again every 5 s until the call has left


def call_with_timeout(fn, seconds: float):
    """Run fn() under a wall-clock alarm (main thread only; otherwise no limit is enforced).

    The limit is SOFT: the alarm is delivered at the next Python bytecode, so a single long
    native call (one LAPACK factorisation, one model fit) finishes first; the overshoot is
    bounded by the longest such call (40 to 60 s in this experiment).  The timer repeats every
    ``TIMEOUT_REPEAT`` seconds, so an alarm swallowed inside a destructor or a C callback is
    raised again."""
    use_alarm = seconds and seconds > 0 and threading.current_thread() is threading.main_thread()
    if not use_alarm:
        return fn()
    state = {"armed": True}

    def on_alarm(signum, frame):
        if state["armed"]:
            raise CallTimeout()

    old = signal.signal(signal.SIGALRM, on_alarm)
    signal.setitimer(signal.ITIMER_REAL, float(seconds), TIMEOUT_REPEAT)
    try:
        try:
            return fn()
        finally:
            state["armed"] = False
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        state["armed"] = False
        signal.signal(signal.SIGALRM, old)


def maxrss_mb() -> float:
    """High-water mark of this process's resident memory (MB)."""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**20 if sys.platform == "darwin" else r / 2**10


ROW_COLUMNS = [
    "dataset", "n", "model", "nominal_depth", "realised_order", "instance", "method", "kind",
    "config", "budget_tag", "budget", "n_distinct", "seed", "nmse", "sq_err", "exact_norm_sq",
    "small_norm", "max_abs_err", "efficiency_gap", "seconds", "maxrss_mb", "status",
    "ground_truth", "treeshap_rel_diff",
    "n_active", "n_features_used", "n_terms", "underdetermined", "n_zero", "warnings",
]
FAILED_PREFIXES = ("timeout", "error", "skipped:timeout")     # rows that count as failed calls


def is_failed(status: str) -> bool:
    return str(status).startswith(FAILED_PREFIXES)


def _warning_text(caught) -> str:
    """Distinct warnings of a call (library deprecation chatter excluded), at most 240 characters."""
    seen = []
    for w in caught:
        if issubclass(w.category, (DeprecationWarning, PendingDeprecationWarning, FutureWarning)):
            continue
        t = f"{w.category.__name__}: {str(w.message)}".replace("\n", " ").replace(",", ";")[:110]
        if t not in seen:
            seen.append(t)
    return " | ".join(seen)[:240]


def run_call(fn, game, exact, v_empty: float, v_grand: float, timeout: float = TIMEOUT) -> dict:
    """Run one estimator on a fresh counting wrapper; never raises (except KeyboardInterrupt).
    Warnings raised by the estimator are recorded in the row, not suppressed."""
    counted = CountedGame(game)
    norm = float(np.sum(exact ** 2))
    out = dict(n_distinct=0, nmse=np.nan, sq_err=np.nan, exact_norm_sq=norm,
               small_norm=int(norm < SMALL_NORM), max_abs_err=np.nan, efficiency_gap=np.nan,
               seconds=np.nan, status="ok", n_zero=np.nan, warnings="")
    caught = []
    t0 = time.perf_counter()
    try:
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                est = np.asarray(call_with_timeout(lambda: fn(counted), timeout), dtype=np.float64).reshape(-1)
        finally:
            out["seconds"] = time.perf_counter() - t0
        if est.shape != exact.shape:
            raise ValueError(f"estimate has shape {est.shape}")
        if not np.isfinite(est).all():
            out["status"] = "error:non_finite_estimate"
        else:
            sq = float(np.sum((est - exact) ** 2))
            out.update(sq_err=sq, max_abs_err=float(np.abs(est - exact).max()),
                       efficiency_gap=float(est.sum() - (v_grand - v_empty)),
                       n_zero=int(np.sum((est == 0.0) & (exact != 0.0))))
            if norm >= SMALL_NORM:
                out["nmse"] = sq / norm
            else:
                out["status"] = "ok:small_norm"
    except CallTimeout:
        out["status"] = f"timeout>{timeout:.0f}s"
    except KeyboardInterrupt:
        raise
    except MemoryError:
        out["status"] = "error:MemoryError"
    except BaseException as e:  # noqa: BLE001  (SystemExit and the like must not lose the game)
        out["status"] = ("error:" + type(e).__name__ + ":" + str(e).replace("\n", " ").replace(",", ";"))[:160]
    out["n_distinct"] = counted.n_distinct
    out["maxrss_mb"] = maxrss_mb()
    try:
        out["warnings"] = _warning_text(caught)
    except Exception:  # noqa: BLE001
        pass
    return out
