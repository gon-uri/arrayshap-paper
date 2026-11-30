"""A toy product-kernel model with the interface of ``svm_source`` (tests and --smoke only).

It stands in for item C's backend until item C's code exists; its numbers are never results.
f(z) = c + s * sum_r alpha_r * prod_j exp(-gamma (z'_j - xi_rj)^2), z' = (z - mu)/sigma, i.e. the
form of item C's ``exact`` is an independent implementation of the Owen
integral phi_i = (u_i - w_i) int_0^1 prod_{j != i} (t u_j + (1 - t) w_j) dt with Gauss-Legendre
nodes (written for the tests; item C's own implementation is what K uses for results).
"""
from __future__ import annotations

import numpy as np

TOY_DATASET = "toy_svm"


class ToyModel:
    def __init__(self, params: dict) -> None:
        self.params = params

    def predict(self, Z):
        return toy_f(self.params, np.atleast_2d(Z))


def toy_f(p: dict, Z) -> np.ndarray:
    Zs = (np.asarray(Z, dtype=np.float64) - p["mu"]) / p["sigma"]
    d2 = ((Zs[:, None, :] - p["xi"][None, :, :]) ** 2).sum(-1)
    return p["c"] + p["s"] * np.exp(-p["gamma"] * d2) @ p["alpha"]


class ToyBackend:
    """Implements svm_source's Backend protocol on a seeded random model (n = 8 by default)."""

    def __init__(self, seed: int = 0, n: int = 8, n_sv: int = 12, n_train: int = 60, n_test: int = 40) -> None:
        rng = np.random.default_rng([4242, seed])
        self.n = n
        self.p = dict(mu=rng.normal(size=n), sigma=rng.uniform(0.5, 2.0, n), xi=rng.normal(size=(n_sv, n)),
                      alpha=rng.normal(size=n_sv), gamma=1.0 / n, s=1.7, c=0.3)
        self.Xtr = rng.normal(size=(n_train, n)) * self.p["sigma"] + self.p["mu"]
        self.Xte = rng.normal(size=(n_test, n)) * self.p["sigma"] + self.p["mu"]

    def load(self, dataset: str) -> dict:
        return dict(model=ToyModel(self.p), task="regression", params=self.p, Xtr=self.Xtr, Xte=self.Xte,
                    f=lambda Z: toy_f(self.p, Z))

    def ready(self) -> str:
        return ""

    def params_of(self, model, task):
        return model.params

    def _logs(self, p, x, bg):
        xs = (np.asarray(x, dtype=np.float64) - p["mu"]) / p["sigma"]
        bs = (np.atleast_2d(np.asarray(bg, dtype=np.float64)) - p["mu"]) / p["sigma"]
        lu = -p["gamma"] * (xs[None, :] - p["xi"]) ** 2                       # (R, n)
        lw = -p["gamma"] * (bs[:, None, :] - p["xi"][None, :, :]) ** 2        # (B, R, n)
        return lu, lw

    def value(self, p, x, bg):
        lu, lw = self._logs(p, x, bg)
        B = lw.shape[0]
        L0 = lw.sum(-1).reshape(-1)                                           # (B R)
        D = (lu[None, :, :] - lw).reshape(-1, lw.shape[-1]).T                  # (n, B R)
        coef = np.tile(p["alpha"], B)

        def v(c):
            S = np.atleast_2d(np.asarray(c, dtype=bool)).astype(np.float64)
            return p["c"] + (p["s"] / B) * np.exp(L0[None, :] + S @ D) @ coef
        return v

    def exact(self, p, x, bg) -> np.ndarray:
        lu, lw = self._logs(p, x, bg)
        B, R, n = lw.shape
        q = (n + 1) // 2 + 1
        t, wt = np.polynomial.legendre.leggauss(q)
        t, wt = 0.5 * (t + 1.0), 0.5 * wt
        LU = np.broadcast_to(lu[None], lw.shape)
        phi = np.zeros(n)
        for tk, wk in zip(t, wt):
            lt = np.logaddexp(np.log(tk) + LU, np.log1p(-tk) + lw)              # (B, R, n)
            tot = lt.sum(-1, keepdims=True)
            phi += wk * (np.exp(tot - lt) * (np.exp(LU) - np.exp(lw)) * p["alpha"][None, :, None]).sum((0, 1))
        return p["s"] / B * phi

    def paired_table(self) -> str:
        return ""
