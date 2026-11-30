"""Testing utilities: synthetic games with known Shapley values, table games, brute force.

All games are callables ``game(coalitions) -> values`` on boolean arrays of shape ``(m, n)``.
"""
from __future__ import annotations

from math import comb
from typing import Callable, Iterable, Sequence

import numpy as np

__all__ = [
    "DividendGame",
    "random_k_additive",
    "TableGame",
    "table_game",
    "game_table",
    "exact_shapley_from_table",
    "exact_shapley_bruteforce",
    "threshold_game",
    "ImputationGame",
    "CountingGame",
]


def _as_coalitions(coalitions, n: int) -> np.ndarray:
    c = np.atleast_2d(np.asarray(coalitions, dtype=bool))
    if c.shape[1] != n:
        raise ValueError(f"coalitions must have {n} columns, got {c.shape[1]}")
    return c


# --------------------------------------------------------------------------- dividend games
class DividendGame:
    """Game given by its Harsanyi dividends: ``v(S) = constant + sum_{T subset of S} m(T)``.

    Args:
        n: number of players.
        terms: the sets ``T`` (iterables of player indices; repeats are allowed and add up).
        coefficients: the dividends ``m(T)``.
        constant: ``v(empty)``.
    """

    def __init__(
        self,
        n: int,
        terms: Iterable[Sequence[int]],
        coefficients: Sequence[float],
        constant: float = 0.0,
    ) -> None:
        self.n = self.n_players = int(n)
        self.terms = [tuple(sorted(int(i) for i in T)) for T in terms]
        self.coefficients = np.asarray(coefficients, dtype=float).reshape(-1)
        self.constant = float(constant)
        if len(self.terms) != len(self.coefficients):
            raise ValueError("terms and coefficients differ in length")
        self._member = np.zeros((len(self.terms), self.n), dtype=np.float32)
        for r, T in enumerate(self.terms):
            if len(set(T)) != len(T) or len(T) == 0 or min(T) < 0 or max(T) >= self.n:
                raise ValueError(f"invalid term {T}")
            self._member[r, list(T)] = 1.0
        self.sizes = self._member.sum(1).astype(np.int64)

    @property
    def order(self) -> int:
        """Largest size of a term with a non-zero dividend (0 for a constant game)."""
        nz = self.sizes[self.coefficients != 0]
        return int(nz.max()) if len(nz) else 0

    def __call__(self, coalitions) -> np.ndarray:
        c = _as_coalitions(coalitions, self.n)
        out = np.full(len(c), self.constant)
        if not self.terms:
            return out
        sizes = self.sizes.astype(np.float32)
        step = max(1, 5_000_000 // len(self.terms))
        for s in range(0, len(c), step):
            hits = c[s : s + step].astype(np.float32) @ self._member.T  # exact small integers
            out[s : s + step] += (hits == sizes) @ self.coefficients
        return out

    def shapley_values(self) -> np.ndarray:
        """Exact Shapley values ``phi_i = sum_{T containing i} m(T) / |T|``."""
        if not self.terms:
            return np.zeros(self.n)
        return (self.coefficients / self.sizes) @ self._member.astype(float)

    def dividend_layer_sums(self) -> np.ndarray:
        """``M[k] = sum of the dividends of size k`` for ``k = 0..n`` (``M[0] = v(empty)``)."""
        M = np.bincount(self.sizes, weights=self.coefficients, minlength=self.n + 1).astype(float)
        M[0] = self.constant
        return M


def random_k_additive(
    n: int,
    t: int,
    seed: np.random.Generator | int | None = None,
    n_terms: int = 200,
    sizes: Sequence[int] | None = None,
    constant: bool = True,
    rng: np.random.Generator | int | None = None,
) -> DividendGame:
    """Random game whose dividends vanish above size ``t`` (a ``t``-additive game).

    ``n_terms`` sets ``T`` are drawn with sizes uniform on ``1..min(t, n)`` (or uniform on
    ``sizes``), members uniform without replacement and standard normal dividends; the first
    term always has the maximal size, so the game is of order exactly ``min(t, n)`` (or
    ``max(sizes)``).  ``v(empty)`` is a random constant unless ``constant=False``.  The exact
    Shapley values are ``game.shapley_values()``.

    ``seed`` is an integer or a ``numpy.random.Generator``.  Here ``seed=None`` draws a NEW
    random game from fresh entropy (the numpy convention for a generator of random objects);
    in the rules of :mod:`shapcub.rules`, by contrast, ``seed=None`` means "no random column
    assignment".  ``rng`` is an alias of ``seed`` kept for backward compatibility.
    """
    if rng is not None:
        if seed is not None:
            raise TypeError("pass either seed or its alias rng, not both")
        seed = rng
    rng = np.random.default_rng(seed)
    pool = np.arange(1, min(t, n) + 1) if sizes is None else np.asarray(sorted(sizes))
    if len(pool) == 0 or pool.min() < 1 or pool.max() > n:
        raise ValueError("term sizes must lie in 1..n")
    ks = rng.choice(pool, size=n_terms)
    ks[0] = pool.max()
    terms = [tuple(rng.choice(n, size=int(k), replace=False)) for k in ks]
    coef = rng.standard_normal(n_terms)
    return DividendGame(n, terms, coef, constant=float(rng.standard_normal()) if constant else 0.0)


# --------------------------------------------------------------------------- table games
class TableGame:
    """Game stored as a table of all ``2^n`` values; bit ``i`` of the index <-> player ``i``."""

    def __init__(self, table) -> None:
        self.table = np.asarray(table, dtype=float).reshape(-1)
        n = int(len(self.table)).bit_length() - 1
        if len(self.table) != 1 << n:
            raise ValueError("table length must be a power of two")
        self.n = self.n_players = n
        self._pow = 1 << np.arange(n, dtype=np.int64)

    def __call__(self, coalitions) -> np.ndarray:
        return self.table[_as_coalitions(coalitions, self.n).astype(np.int64) @ self._pow]

    def shapley_values(self) -> np.ndarray:
        return exact_shapley_from_table(self.table)


def table_game(table) -> TableGame:
    """Wrap a table of ``2^n`` values (index bit ``i`` <-> player ``i``) as a game."""
    return TableGame(table)


def _all_coalitions(n: int) -> np.ndarray:
    return ((np.arange(1 << n, dtype=np.int64)[:, None] >> np.arange(n)) & 1).astype(bool)


def game_table(game: Callable, n: int, batch_size: int = 1 << 14) -> np.ndarray:
    """Values of all ``2^n`` coalitions (index bit ``i`` <-> player ``i``)."""
    if n > 24:
        raise ValueError("game_table is limited to n <= 24")
    if isinstance(game, TableGame) and game.n == n:
        return game.table.copy()
    masks = _all_coalitions(n)
    out = [np.asarray(game(masks[s : s + batch_size]), dtype=float).reshape(-1)
           for s in range(0, len(masks), batch_size)]
    return np.concatenate(out)


def exact_shapley_from_table(table) -> np.ndarray:
    """Exact Shapley values from the table of all ``2^n`` values."""
    table = np.asarray(table, dtype=float).reshape(-1)
    n = int(len(table)).bit_length() - 1
    if len(table) != 1 << n:
        raise ValueError("table length must be a power of two")
    masks = np.arange(1 << n, dtype=np.int64)
    size = np.zeros(1 << n, dtype=np.int64)
    for i in range(n):
        size += (masks >> i) & 1
    w = np.array([1.0 / (n * comb(n - 1, k)) for k in range(n)]) if n else np.zeros(0)
    phi = np.zeros(n)
    for i in range(n):
        without = masks[((masks >> i) & 1) == 0]
        phi[i] = np.sum(w[size[without]] * (table[without | (1 << i)] - table[without]))
    return phi


def exact_shapley_bruteforce(game: Callable, n: int) -> np.ndarray:
    """Exact Shapley values by evaluating all ``2^n`` coalitions (meant for ``n <= 16``)."""
    if n > 20:
        raise ValueError("brute force is limited to n <= 20")
    return exact_shapley_from_table(game_table(game, n))


def threshold_game(n: int, quota: int, members: Sequence[int] | None = None) -> Callable:
    """``v(S) = 1`` if at least ``quota`` of ``members`` (default: all players) are in ``S``.

    A high-order game on which every rule of this package fails; useful for failure tests.
    For ``a < quota <= n - b`` the end-layer rule H(a, b) returns 0 for every player; its
    nested-level gaps are then all 0 too, and only the efficiency gap (-1) flags the failure.
    """
    idx = np.arange(n) if members is None else np.asarray(list(members))

    def game(coalitions) -> np.ndarray:
        return (_as_coalitions(coalitions, n)[:, idx].sum(1) >= quota).astype(float)

    return game


# --------------------------------------------------------------------------- model games
class ImputationGame:
    """Local explanation game ``v(S) = mean_b f(x_S, b_{-S})`` (marginal imputation).

    Args:
        predict: maps an array of shape ``(rows, n)`` to ``rows`` predictions.
        x: the explained instance, shape ``(n,)``.
        background: background rows, shape ``(n_background, n)``.
    """

    def __init__(self, predict: Callable, x, background, batch_rows: int = 200_000) -> None:
        self.predict = predict
        self.x = np.asarray(x, dtype=float).reshape(-1)
        self.background = np.atleast_2d(np.asarray(background, dtype=float))
        self.n = self.n_players = len(self.x)
        self._step = max(1, batch_rows // len(self.background))

    def __call__(self, coalitions) -> np.ndarray:
        c = _as_coalitions(coalitions, self.n)
        out = np.zeros(len(c))
        nb = len(self.background)
        for s in range(0, len(c), self._step):
            mk = c[s : s + self._step]
            Z = np.where(mk[:, None, :], self.x[None, None, :], self.background[None, :, :])
            pred = np.asarray(self.predict(Z.reshape(-1, self.n)), dtype=float)
            out[s : s + self._step] = pred.reshape(len(mk), nb).mean(1)
        return out


# --------------------------------------------------------------------------- counting wrapper
class CountingGame:
    """Wrap a game and record every coalition it is called on.

    Attributes:
        n_calls: number of calls of the wrapped game.
        n_rows: total number of coalitions passed (with repetitions).
        n_distinct: number of distinct coalitions passed.
        max_multiplicity: how often the most-requested coalition was passed (1 = no repeats).
    """

    def __init__(self, game: Callable) -> None:
        self.game = game
        self.counts: dict[bytes, int] = {}
        self.n_calls = 0
        self.n_rows = 0
        for attr in ("n", "n_players"):
            if hasattr(game, attr):
                setattr(self, attr, getattr(game, attr))

    def __call__(self, coalitions) -> np.ndarray:
        c = np.atleast_2d(np.asarray(coalitions, dtype=bool))
        self.n_calls += 1
        self.n_rows += len(c)
        packed = np.packbits(c, axis=1)
        for row in packed:
            key = row.tobytes()
            self.counts[key] = self.counts.get(key, 0) + 1
        return self.game(c)

    @property
    def n_distinct(self) -> int:
        return len(self.counts)

    @property
    def max_multiplicity(self) -> int:
        return max(self.counts.values()) if self.counts else 0
