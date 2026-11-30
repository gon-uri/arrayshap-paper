"""Interface between item K and item C (RBF support-vector machines, product-game closed form).

Item K imports the SVM models, the structure-aware value function and the closed-form exact
Shapley values from item C (``experiments/rev/C_kernel_large``); it does not reimplement them
.  K depends only on the small ``Backend`` interface below; ``CBackend``
maps it onto item C's code, and the tests plug in a toy
product-kernel backend (``toy_svm.py``).

Backend interface used by K::

    load(dataset)            -> dict(model=<fitted sklearn SVM or None>, task=str, params=<C's parameters>,
                                     f=<callable: output f(Z) from C's parameters>,
                                     Xtr=(N, n) training rows, Xte=(100, n) explained rows)
    params_of(model, task)   -> C's parameters of any fitted E3-style SVM (used for the E3 svm)
    value(params, x, bg)     -> callable on bool (m, n): v(S) = mean_b f(x_S, b_notS), float64
    exact(params, x, bg)     -> (n,) exact Shapley values of that game (C's Implementation A)
    paired_table()           -> path of C's paired comparison table, or ""
    ready()                  -> "" when C's inputs exist and its validation passed, else the reason

What ``CBackend`` imports from item C (re-point here if item C renames anything):
  productgame.load_params, .svm_params, .svm_output, .game_pairs, .ProductGame.from_params,
  .product_shapley (first return value);  c_lib.svm_path, .rows_path, .validation_passed;
  inputs/laptop/svm_<dataset>.joblib (dict(model, task), the sklearn model, needed for K2's
  black-box timing only);  results/paired.csv with rows rule == "hybrid", is_best == True
  (item C's analysis; ASSUMED name: C had no analysis code yet; K's C-SVM units are blocked until
  it exists).  Training rows: the E2 bundle (C trains on exactly those rows; checked here).
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
C_DIR = os.path.join(REV, "C_kernel_large")
C_MODULE = "productgame"
C_PAIRED = os.path.join(C_DIR, "results", "paired.csv")
BG_CHUNK = 20                     # background rows per call of the value function


class Blocked(RuntimeError):
    """Item C's code or files are not there yet (exit status 3 of a unit)."""


class CBackend:
    def __init__(self) -> None:
        for f in (C_MODULE + ".py", "c_lib.py"):
            if not os.path.exists(os.path.join(C_DIR, f)):
                raise Blocked(f"item C file {f} not found in C_kernel_large")
        if C_DIR not in sys.path:      # appended, so K's own modules keep precedence over C's
            sys.path.append(C_DIR)
        import importlib

        self.PG = importlib.import_module(C_MODULE)
        self.L = importlib.import_module("c_lib")
        for nm in ("load_params", "svm_params", "svm_output", "game_pairs", "ProductGame", "product_shapley"):
            if not hasattr(self.PG, nm):
                raise Blocked(f"item C's productgame has no {nm} (re-point svm_source.CBackend)")
        for nm in ("svm_path", "rows_path", "validation_passed"):
            if not hasattr(self.L, nm):
                raise Blocked(f"item C's c_lib has no {nm} (re-point svm_source.CBackend)")

    def ready(self) -> str:
        if not self.L.validation_passed():
            return "item C's validation (inputs/validation.json) has not passed"
        return ""

    def load(self, dataset: str) -> dict:
        import common as C

        sp, rp = self.L.svm_path(dataset), self.L.rows_path(dataset)
        if not (os.path.exists(sp) and os.path.exists(rp)):
            raise Blocked(f"item C inputs for {dataset} missing")
        p = self.PG.load_params(sp)
        Xtr = np.asarray(C.load_bundle(dataset)["Xtr"], dtype=np.float64)
        with np.load(rp) as z:
            Xte = np.asarray(z["X"], dtype=np.float64)
            if not (np.array_equal(z["instances"], np.arange(len(Xte)))
                    and np.array_equal(z["bg"], Xtr[z["bg_idx"]])):
                raise RuntimeError(f"item C rows of {dataset} differ from the E2 bundle")
        jl = os.path.join(C_DIR, "inputs", "laptop", f"svm_{dataset}.joblib")
        model, task = None, str(p.get("task", ""))
        if os.path.exists(jl):
            import joblib

            d = joblib.load(jl)
            model, task = d["model"], d["task"]
        return dict(model=model, task=task, params=p, Xtr=Xtr, Xte=Xte,
                    f=lambda Z, p=p: self.PG.svm_output(p, Z))

    def params_of(self, model, task):
        return self.PG.svm_params(model, task)

    def value(self, params, x, bg):
        return self.PG.ProductGame.from_params(params, x, bg)

    def exact(self, params, x, bg) -> np.ndarray:
        LU, LW, coef, _ = self.PG.game_pairs(params, x, bg)
        return np.asarray(self.PG.product_shapley(LU, LW, coef)[0], dtype=np.float64).reshape(-1)

    def paired_table(self) -> str:
        return C_PAIRED if os.path.exists(C_PAIRED) else ""


_BACKEND = None


def get_backend():
    """Item C's backend, or the one installed by ``set_backend`` (tests, smoke)."""
    global _BACKEND
    if _BACKEND is None:
        _BACKEND = CBackend()
    return _BACKEND


def set_backend(b) -> None:
    global _BACKEND
    _BACKEND = b


def c_status() -> str:
    """'' when item C's backend loads and C's validation has passed, else the reason."""
    try:
        return CBackend().ready()
    except Blocked as e:
        return str(e)
    except Exception as e:  # noqa: BLE001
        return f"item C import failed: {type(e).__name__}: {e}"


# =========================================================================== K's use of the backend
def phi_rows(backend, params, x, rows) -> np.ndarray:
    """Phi (len(rows), n): exact Shapley values of every single-row game (C's closed form)."""
    rows = np.atleast_2d(np.asarray(rows, dtype=np.float64))
    return np.stack([backend.exact(params, x, rows[b: b + 1]) for b in range(len(rows))])


class WeightedValueGame:
    """v(S) = mean over the (possibly repeated) rows ``bg`` of f(x_S, b_notS), through C's value
    function on chunks of at most ``BG_CHUNK`` distinct rows, weighted by multiplicity.  The value
    function of a chunk is built inside each call and released after it, so a draw of thousands of
    rows never holds more than one chunk's matrices."""

    def __init__(self, backend, params, x, bg, chunk: int = BG_CHUNK) -> None:
        bg = np.atleast_2d(np.asarray(bg, dtype=np.float64))
        uniq, inv = np.unique(bg, axis=0, return_inverse=True)
        w = np.bincount(inv.reshape(-1), minlength=len(uniq)).astype(np.float64)
        self.backend, self.params, self.x = backend, params, np.asarray(x, dtype=np.float64)
        self.n = self.n_players = bg.shape[1]
        self.parts = []
        for k in np.unique(w):                      # rows grouped by multiplicity
            u_k = uniq[w == k]
            for s in range(0, len(u_k), chunk):
                u = u_k[s: s + chunk]
                self.parts.append((u, float(k * len(u))))
        self.total = float(w.sum())

    def __call__(self, coalitions):
        c = np.atleast_2d(np.asarray(coalitions, dtype=bool))
        out = np.zeros(len(c))
        for u, k in self.parts:
            g = self.backend.value(self.params, self.x, u)
            out += k * np.asarray(g(c), dtype=np.float64)
            del g
        return out / self.total
