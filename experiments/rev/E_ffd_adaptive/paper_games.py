"""The two simulated games of Zhou et al. (p. 530), rebuilt for validation units V1 and V2.

* V1 weighted voting game: n = 129, weights drawn from {1, ..., 500} without replacement (our own
  draw, fixed seed), quota q = sum(w) / 2, v(S) = 1{w(S) >= q}, v(empty) = 0.  Exact Shapley values
  by dynamic programming over (coalition size, weight) per player, float64 counts (no subtraction).
* V2 airport game: n = 257, w drawn from {10, ..., 100} with replacement and sorted,
  v(S) = max_{i in S} w_i, v(empty) = 0; closed-form Shapley values.

Both games also give the values of all prefixes of a set of player orders in closed form
(``prefix_values``), used by the plain Latin-square (LS) sampling comparator.
"""
from __future__ import annotations

from math import comb

import numpy as np

WVG_N, WVG_SEED = 129, 20261114
AIRPORT_N, AIRPORT_SEED = 257, 20261115
BATCH = 20_000


class WVG:
    def __init__(self, w, q: float | None = None) -> None:
        self.w = np.asarray(w, dtype=np.int64)
        self.n = self.n_players = len(self.w)
        self.q = float(self.w.sum()) / 2.0 if q is None else float(q)

    @classmethod
    def paper(cls, seed: int = WVG_SEED, n: int = WVG_N) -> "WVG":
        rng = np.random.default_rng([seed, 1])
        return cls(rng.choice(np.arange(1, 501), size=n, replace=False))

    def __call__(self, C) -> np.ndarray:
        C = np.atleast_2d(np.asarray(C, dtype=bool))
        out = np.empty(len(C))
        for s in range(0, len(C), BATCH):
            out[s:s + BATCH] = (C[s:s + BATCH].astype(np.int64) @ self.w >= self.q).astype(np.float64)
        return out

    def prefix_values(self, orders: np.ndarray) -> np.ndarray:
        """(R, n+1): v of the first j players of each order, j = 0..n."""
        cs = np.cumsum(self.w[orders], axis=1)
        out = np.zeros((len(orders), self.n + 1))
        out[:, 1:] = (cs >= self.q).astype(np.float64)
        return out

    def exact(self) -> np.ndarray:
        """phi_i = sum_s #{S in N-i, |S| = s, q - w_i <= w(S) < q} / (n C(n-1, s))."""
        n, w = self.n, self.w
        cap = int(np.ceil(self.q))                 # weights >= cap never matter (w(S) < q needed)
        sw = np.array([1.0 / (n * comb(n - 1, s)) for s in range(n)])
        phi = np.empty(n)
        for i in range(n):
            dp = np.zeros((n, cap), dtype=np.float64)     # dp[s, t] = #subsets of N-i, size s, weight t
            dp[0, 0] = 1.0
            for j in range(n):
                if j == i:
                    continue
                wj = int(w[j])
                if wj < cap:
                    dp[1:, wj:] += dp[:-1, :cap - wj].copy()
            lo = max(0, int(np.ceil(self.q - w[i])))
            hi = int(np.ceil(self.q))                     # t < q  <=>  t <= ceil(q) - 1
            phi[i] = float(np.sum(dp[:, lo:hi].sum(1) * sw))
        return phi


class Airport:
    def __init__(self, w) -> None:
        self.w = np.sort(np.asarray(w, dtype=np.float64))
        self.n = self.n_players = len(self.w)

    @classmethod
    def paper(cls, seed: int = AIRPORT_SEED, n: int = AIRPORT_N) -> "Airport":
        rng = np.random.default_rng([seed, 1])
        return cls(rng.integers(10, 101, size=n))

    def __call__(self, C) -> np.ndarray:
        C = np.atleast_2d(np.asarray(C, dtype=bool))
        out = np.empty(len(C))
        for s in range(0, len(C), BATCH):
            out[s:s + BATCH] = np.where(C[s:s + BATCH], self.w[None, :], 0.0).max(1)
        return out

    def prefix_values(self, orders: np.ndarray) -> np.ndarray:
        out = np.zeros((len(orders), self.n + 1))
        out[:, 1:] = np.maximum.accumulate(self.w[orders], axis=1)
        return out

    def exact(self) -> np.ndarray:
        """Sorted w: phi_i = sum_{k <= i} (w_k - w_{k-1}) / (n - k), 0-based, w_{-1} = 0."""
        n = self.n
        d = np.diff(np.concatenate([[0.0], self.w]))
        return np.cumsum(d / (n - np.arange(n)))


def ls_all_players(game, orders: np.ndarray) -> np.ndarray:
    """Plain LS sampling: the mean marginal contribution of every player over the orders."""
    pv = game.prefix_values(orders)
    mc = np.diff(pv, axis=1)                      # (R, n): contribution of orders[r, j]
    out = np.zeros(game.n)
    np.add.at(out, orders, mc)
    return out / len(orders)


def brute_force(game, n: int) -> np.ndarray:
    """Exact Shapley values by enumeration (tests only, n <= 14)."""
    masks = np.arange(1 << n)
    C = ((masks[:, None] >> np.arange(n)) & 1).astype(bool)
    v = game(C)
    pc = C.sum(1)
    sw = np.array([1.0 / (n * comb(n - 1, s)) for s in range(n)])
    phi = np.zeros(n)
    for i in range(n):
        S = masks[((masks >> i) & 1) == 0]
        phi[i] = np.sum(sw[pc[S]] * (v[S | (1 << i)] - v[S]))
    return phi
