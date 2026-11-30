"""Synthetic games for the tests and validation of the shared code (no benchmark data)."""
from __future__ import annotations

import itertools
from math import factorial

import numpy as np


def rich_game(n: int, seed: int = 0):
    """A game of full interaction order (smooth + parity + products): v(S) on boolean rows."""
    rng = np.random.default_rng([11, n, seed])
    a = rng.normal(size=n)
    b = rng.normal(size=n) / np.sqrt(n)
    k = min(5, n)

    def g(c):
        c = np.asarray(c, dtype=float).reshape(-1, n)
        return (c @ a + 3.0 * np.sin(c @ b) + 2.0 * np.prod(c[:, :4], axis=1)
                + (c[:, :k].sum(1) % 2))
    g.n = g.n_players = n
    return g


def order_k_game(n: int, k: int, seed: int = 0, n_terms: int = 40):
    """Sum of random products over sets of size <= k (a game of interaction order k)."""
    rng = np.random.default_rng([13, n, k, seed])
    terms = [(tuple(rng.choice(n, size=int(rng.integers(1, k + 1)), replace=False)), rng.normal())
             for _ in range(n_terms)]

    def g(c):
        c = np.asarray(c, dtype=bool).reshape(-1, n)
        out = np.zeros(len(c))
        for T, coef in terms:
            out += coef * np.all(c[:, list(T)], axis=1)
        return out
    g.terms = terms
    g.n = g.n_players = n
    return g


def exact_shapley_terms(n: int, terms) -> np.ndarray:
    """Shapley values of sum coef * prod_{i in T} x_i: coef/|T| to each member."""
    phi = np.zeros(n)
    for T, coef in terms:
        for i in T:
            phi[i] += coef / len(T)
    return phi


def all_coalitions(n: int) -> np.ndarray:
    return np.array(list(itertools.product([False, True], repeat=n)), dtype=bool)


def brute_shapley(n: int, game) -> np.ndarray:
    C = all_coalitions(n)
    v = game(C)
    idx = {r.tobytes(): j for j, r in enumerate(np.packbits(C, axis=1))}
    s = C.sum(1)
    w = np.array([factorial(k) * factorial(n - k - 1) / factorial(n) for k in range(n)])
    phi = np.zeros(n)
    for j, row in enumerate(C):
        for i in range(n):
            if not row[i]:
                r2 = row.copy(); r2[i] = True
                phi[i] += w[s[j]] * (v[idx[np.packbits(r2).tobytes()]] - v[j])
    return phi
