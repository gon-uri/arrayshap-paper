"""Exact Shapley cubature rules.

A *game* is any callable taking a boolean array of shape ``(m, n)`` (rows = coalitions) and
returning ``m`` floats.  Every rule builds its whole design first, removes duplicate
coalitions, calls the game once on the distinct coalitions (or in chunks of ``batch_size``)
and combines the values linearly.

==============  ============================================  ===========================
rule            nodes of the Owen profile ``g_i`` on [0, 1]    exact for dividends of size
==============  ============================================  ===========================
``hermite``     derivatives < a at 0 and < b at 1             <= a + b
``simpson_oa``  g(0), g(1/2) from a strength-5 array, g(1)    <= 4
``hybrid``      g(0), g'(0), g(1/2) from the array, g(1),     <= 4
                g'(1)
``ffd_rd``      Zhou et al. 2025, Algorithm 1 (published)     <= 4
==============  ============================================  ===========================

Randomness.  The only random choice in this module is which array column (``simpson_oa``,
``hybrid``) or Hadamard column (``ffd_rd``) goes to which player, and it is controlled by the
keyword ``seed`` everywhere:

* ``seed=None`` (default) means NO random choice: columns are taken in their natural order and
  the rule is deterministic.  It does not mean fresh entropy (unlike ``numpy`` and ``shapiq``,
  and unlike ``shapcub.games.random_k_additive``, where ``seed=None`` draws a new game).
* an integer or a ``numpy.random.Generator`` draws the columns with
  ``default_rng(seed).permutation(...)``; see :func:`shapcub.designs.assign_columns` and
  :func:`shapcub.designs.ffd_recursive_design`.  For ``ffd_rd`` only a seeded call is
  Algorithm 1 as published.

None of the rules is exact, efficient or even close on games dominated by high-order
dividends (threshold and majority games are the standard counter-example), and all assume a
deterministic value function: see the "Fails on" paragraph of each rule and
:func:`shapcub.theory.weight_norm` for the amplification of noise in the coalition values.
"""
from __future__ import annotations

import operator
from dataclasses import dataclass, field
from math import comb, factorial
from typing import Callable

import numpy as np

from . import designs, theory

__all__ = ["CubatureResult", "hermite", "simpson_oa", "hybrid", "ffd_rd"]

Game = Callable[[np.ndarray], np.ndarray]

_W_SIMPSON = np.array([float(w) for w in theory.birkhoff_weights(theory.SIMPSON_CONDITIONS)])
_W_HYBRID = np.array([float(w) for w in theory.birkhoff_weights(theory.HYBRID_CONDITIONS)])


# --------------------------------------------------------------------------- result object
@dataclass(eq=False)
class CubatureResult:
    """Output of a cubature rule.

    Attributes:
        values: estimated Shapley values, shape ``(n,)``.
        n_evaluations: number of DISTINCT coalitions the rule needs (for a nested level: the
            number its own design needs, a subset of the coalitions actually evaluated).
        efficiency_gap: ``sum(values) - (v(N) - v(empty))``.  It is 0 (up to rounding) on the
            rule's exactness class; a large gap flags a game outside the class.  A small gap
            does not prove accuracy (it is 0 on some games where the estimate is wrong).
        rule: name of the rule, e.g. ``"hermite(2,2)"``.
        exact_order: the rule is exact when all dividends above this size vanish.
        empty_value, grand_value: ``v(empty)`` and ``v(N)``.
        params: rule parameters (``a``, ``b``, ``seed`` ...).
        levels: nested lower levels computed from a subset of the same evaluations (no extra
            game calls), or ``None``.  See :meth:`level_gaps`.
        nodes: the per-player node data that entered the quadrature (``g0``, ``dg0``, ``mid``,
            ``g1``, ``dg1``, as available).
    """

    values: np.ndarray
    n_evaluations: int
    efficiency_gap: float
    rule: str
    exact_order: int
    empty_value: float
    grand_value: float
    params: dict = field(default_factory=dict)
    levels: list["CubatureResult"] | None = None
    nodes: dict = field(default_factory=dict, repr=False)

    @property
    def n_players(self) -> int:
        return len(self.values)

    def efficient_values(self) -> np.ndarray:
        """Values after the additive efficiency correction (the gap is spread uniformly)."""
        return self.values - self.efficiency_gap / len(self.values)

    def level_gaps(self) -> list[dict]:
        """Squared relative distance ``|phi - phi_level|^2 / |phi|^2`` to each nested level.

        A heuristic error indicator: it tracks the true error within a model class but is 0 on
        some games (e.g. threshold games) where the estimate is entirely wrong.
        """
        if not self.levels:
            return []
        scale = float(np.sum(self.values**2))
        out = []
        for lev in self.levels:
            diff = float(np.sum((self.values - lev.values) ** 2))
            out.append(
                {
                    "rule": lev.rule,
                    "exact_order": lev.exact_order,
                    "n_evaluations": lev.n_evaluations,
                    "gap": diff / scale if scale > 0 else (0.0 if diff == 0 else float("inf")),
                }
            )
        return out


# --------------------------------------------------------------------------- evaluation
def _as_int(value, name: str) -> int:
    """``value`` as a Python int; floats (even integral ones) and other types are rejected."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    try:
        return operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer, got {value!r}") from None


def _call_game(game: Game, coalitions: np.ndarray, batch_size: int | None) -> np.ndarray:
    m = len(coalitions)
    if batch_size is not None:
        batch_size = _as_int(batch_size, "batch_size")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
    if batch_size is None or batch_size >= m:
        out = np.asarray(game(coalitions), dtype=float).reshape(-1)
    else:
        out = np.concatenate(
            [
                np.asarray(game(coalitions[s : s + batch_size]), dtype=float).reshape(-1)
                for s in range(0, m, batch_size)
            ]
        )
    if out.shape != (m,):
        raise ValueError(f"the game returned {out.size} values for {m} coalitions")
    return out


def _evaluate(game: Game, blocks: list[np.ndarray], batch_size: int | None):
    """Evaluate the union of ``blocks`` once; return per-block values and the distinct count."""
    sizes = [len(b) for b in blocks]
    unique, inverse = designs.unique_coalitions(np.concatenate(blocks, axis=0))
    values = _call_game(game, unique, batch_size)
    return np.split(values[inverse], np.cumsum(sizes)[:-1]), len(unique)


def _check_n(n: int) -> int:
    n = _as_int(n, "n")
    if n < 1:
        raise ValueError("n must be a positive integer")
    return n


# --------------------------------------------------------------------------- end-layer data
def _dividend_sums(n: int, kmax: int, idx: list[np.ndarray], w: list[np.ndarray]) -> np.ndarray:
    """``mu[s-1, i] = sum of dividends m(T) over |T| = s, T containing i`` for ``s = 1..kmax``.

    ``w[l]`` holds the values of a game with ``w(empty) = 0`` on the coalitions listed (as index
    rows) in ``idx[l]``, ``l = 0..kmax``.  Uses, with ``V_l`` the sum of layer ``l`` and
    ``A_l[i]`` the sum over its coalitions containing ``i``,

        ``mu_s[i] = sum_{l<=s} (-1)^(s-l) [ C(n-l, s-l) A_l[i] + C(n-l-1, s-l-1) (V_l - A_l[i]) ]``,

    which follows from Moebius inversion by counting the supersets of each coalition.
    """
    A = np.zeros((kmax + 1, n))
    V = np.zeros(kmax + 1)
    for l in range(1, min(kmax, n) + 1):
        V[l] = w[l].sum()
        A[l] = np.bincount(idx[l].ravel(), weights=np.repeat(w[l], l), minlength=n)
    mu = np.zeros((kmax, n))
    for s in range(1, min(kmax, n) + 1):
        acc = np.zeros(n)
        for l in range(1, s + 1):
            c_in = comb(n - l, s - l)
            c_out = comb(n - l - 1, s - l - 1) if s - l >= 1 and n - l >= 1 else 0
            acc += (-1) ** (s - l) * (c_in * A[l] + c_out * (V[l] - A[l]))
        mu[s - 1] = acc
    return mu


def _end_blocks(n: int, a: int, b: int):
    """Index sets and coalition blocks of the bottom (sizes 0..a) and top (n..n-b) layers."""
    bottom = [designs.combinations_array(n, l) for l in range(0, a + 1)]
    top = [designs.combinations_array(n, l) for l in range(0, b + 1)]
    blocks = [designs._rows_from_indices(ix, n) for ix in bottom]
    blocks += [designs._rows_from_indices(ix, n, complement=True) for ix in top]
    return bottom, top, blocks


def _end_data(n: int, a: int, b: int, bottom, top, vals):
    """Derivative data of the Owen profile at 0 and 1 from end-layer values.

    Returns ``(v0, vN, d0, d1)`` with ``d0[k] = g^(k)(0)`` (``k < a``) and ``d1[k] = g^(k)(1)``
    (``k < b``), each of shape ``(n,)``.  The data at 1 come from the dual game
    ``v*(S) = v(N) - v(N \\ S)``, for which ``g*(p) = g(1 - p)``.
    """
    lo, hi = vals[: a + 1], vals[a + 1 :]
    v0, vN = float(lo[0][0]), float(hi[0][0])
    mu0 = _dividend_sums(n, a, bottom, [v - v0 for v in lo])
    mu1 = _dividend_sums(n, b, top, [vN - v for v in hi])
    d0 = np.array([factorial(k) * mu0[k] for k in range(a)]).reshape(a, n)
    d1 = np.array([(-1) ** k * factorial(k) * mu1[k] for k in range(b)]).reshape(b, n)
    return v0, vN, d0, d1


def _hermite_combine(d0: np.ndarray, d1: np.ndarray, a: int, b: int) -> np.ndarray:
    alpha, beta = theory.hermite_weights(a, b)
    phi = np.zeros(d0.shape[1] if a else d1.shape[1])
    for k in range(a):
        phi += float(alpha[k]) * d0[k]
    for k in range(b):
        phi += float(beta[k]) * d1[k]
    return phi


def _hermite_levels(n, a, b, d0, d1, v0, vN, include_top: bool) -> list[CubatureResult]:
    out = []
    for aa in range(1, a + 1):
        for bb in range(1, b + 1):
            if (aa, bb) == (a, b) and not include_top:
                continue
            phi = _hermite_combine(d0[:aa], d1[:bb], aa, bb)
            out.append(
                CubatureResult(
                    values=phi,
                    n_evaluations=theory.hermite_count(n, aa, bb),
                    efficiency_gap=float(phi.sum() - (vN - v0)),
                    rule=f"hermite({aa},{bb})",
                    exact_order=aa + bb,
                    empty_value=v0,
                    grand_value=vN,
                    params={"a": aa, "b": bb},
                )
            )
    out.sort(key=lambda r: (r.n_evaluations, r.exact_order))
    return out


# --------------------------------------------------------------------------- Hermite rule
def hermite(
    game: Game, n: int, a: int, b: int, levels: bool = False, batch_size: int | None = None
) -> CubatureResult:
    """End-layer Hermite rule H(a, b).

    Evaluates all coalitions of size ``<= a`` and ``>= n - b`` (``a, b >= 1``).  The small
    coalitions give the derivatives ``g_i^(k)(0)``, ``k < a``, the large ones ``g_i^(k)(1)``,
    ``k < b``; the rule integrates the two-point Hermite interpolant.  It is exact when all
    dividends above size ``a + b`` vanish, e.g.

    * H(1,1) = [v(i) - v(empty)]/2 + [v(N) - v(N-i)]/2                       (2n + 2 values)
    * H(2,1) = 2/3 g(0) + 1/6 g'(0) + 1/3 g(1)                                (C(n,2) + 2n + 2)
    * H(2,2) = [g(0) + g(1)]/2 + [g'(0) - g'(1)]/12                           (n^2 + n + 2)

    Evaluations: ``sum_{j<=a} C(n, j) + sum_{j<=b} C(n, j)`` distinct coalitions when
    ``n > a + b`` (:func:`shapcub.theory.hermite_count`; overlapping ends are evaluated once).

    Exact on: games whose dividends vanish above size ``a + b``.

    Fails on: everything else.  For every game
    ``phi_hat_i - phi_i = sum_{T containing i} m(T) e_{a,b}(|T|)`` with the constants of
    :func:`shapcub.theory.error_constant`, which grow like ``|T|^(b-1)`` (bounded only for
    ``b = 1``); a deeper level is not guaranteed to be better on a high-order game (in the
    authors' experiments H(3,2) was worse than H(2,2) on neural networks).  Null players get 0 and symmetric players
    equal values (up to rounding), but efficiency fails off the class.  On threshold and
    majority games with quota in ``(a, n - b]`` every H(a, b) returns 0 for all players.
    Noisy value functions: the l2-norm of the weights grows like ``n^(max(a,b)-1)`` (constant
    for H(1,1), linear for depth 2, quadratic for depth 3; see
    :func:`shapcub.theory.weight_norm`), so independent noise in the coalition values is
    amplified by that factor.  Round-off grows with depth and ``n`` (about 1e-8 relative for
    ``max(a, b) >= 4`` at ``n >= 60``).

    With ``levels=True`` the result carries every nested level H(a', b'), ``a' <= a``,
    ``b' <= b``, computed from the same evaluations.

    ``a``, ``b`` and ``batch_size`` must be integers (``TypeError`` otherwise).
    """
    n = _check_n(n)
    a, b = _as_int(a, "a"), _as_int(b, "b")
    if a < 1 or b < 1:
        raise ValueError("hermite needs a >= 1 and b >= 1")
    bottom, top, blocks = _end_blocks(n, a, b)
    vals, count = _evaluate(game, blocks, batch_size)
    v0, vN, d0, d1 = _end_data(n, a, b, bottom, top, vals)
    phi = _hermite_combine(d0, d1, a, b)
    return CubatureResult(
        values=phi,
        n_evaluations=count,
        efficiency_gap=float(phi.sum() - (vN - v0)),
        rule=f"hermite({a},{b})",
        exact_order=a + b,
        empty_value=v0,
        grand_value=vN,
        params={"a": a, "b": b},
        levels=_hermite_levels(n, a, b, d0, d1, v0, vN, include_top=False) if levels else None,
        nodes={"d0": d0, "d1": d1},
    )


# --------------------------------------------------------------------------- array midpoint
def _assign_columns(array: np.ndarray | None, n: int, seed, check_array: bool):
    """Column assignment (:func:`shapcub.designs.assign_columns`) plus the strength check of a
    user-supplied array.  Returns ``(A, checked)``."""
    if array is None:
        return designs.assign_columns(n, None, seed), True
    full = designs.as_binary_array(array)
    if full.shape[1] < n:
        raise ValueError(f"array must be 2-d with at least n = {n} columns")
    checked = designs.check_strength5(full) if check_array else False
    return designs.assign_columns(n, full, seed), checked


def _banzhaf_from_array(A: np.ndarray, values: np.ndarray) -> np.ndarray:
    """``(2/N) sum_S (2 [i in S] - 1) v(S)`` over the rows of ``A``: estimates ``g_i(1/2)``.

    Accumulated in row chunks so that no float copy of the whole array is made.
    """
    N, n = A.shape
    step = max(1, 4_000_000 // max(n, 1))
    acc = np.zeros(n)
    for start in range(0, N, step):
        acc += values[start : start + step] @ A[start : start + step].astype(float)
    return 2.0 * (2.0 * acc - values.sum()) / N


def simpson_oa(
    game: Game,
    n: int,
    array: np.ndarray | None = None,
    seed=None,
    batch_size: int | None = None,
    check_array: bool = True,
) -> CubatureResult:
    """Simpson's rule with the midpoint read from one shared orthogonal array.

    ``phi_i = [g_i(0) + 4 g_i(1/2) + g_i(1)] / 6`` with ``g_i(0) = v(i) - v(empty)``,
    ``g_i(1) = v(N) - v(N - i)`` and ``g_i(1/2)`` (the Banzhaf value) estimated for all players
    from the same strength-5 array.  This is the shared-array variant of the FFD-RD rule of
    Zhou et al. (2025), which uses a strength-3 fold-over array per player; it is not a new
    method.

    Evaluations: ``N5(n) + 2n + 2`` minus the array rows that already are coalitions of size
    0, 1, n-1 or n (usually 2: the empty and the grand coalition); exact count from
    :func:`shapcub.theory.n_evaluations` (``"simpson_oa"``, same ``array`` and ``seed``).

    Exact on: games whose dividends vanish above size 4.

    Fails on: games with dividends of size >= 5.  The error has a quadrature part with the
    bounded constants ``(4 * 2^(1-k) + 1)/6 - 1/k`` (+1/120 at size 5, tending to +1/6) and an
    array-aliasing part that depends on the column assignment (``seed``).  Off the class the
    rule does NOT give null players 0, does not treat symmetric players equally and is not
    efficient; on threshold and majority games it is far off.  Noise in the coalition values is
    not amplified (weight norm 0.33 to 0.35 for every ``n >= 10``).

    Args:
        array: ``(N, >= n)`` orthogonal array of strength >= 5 with entries 0/1 or bool (an
            array in -1/+1 coding is rejected); default: the mother array of
            :func:`shapcub.designs.oa_strength5`.
        seed: assignment of array columns to players.  ``None`` (default) uses the first ``n``
            columns in order, so the rule is deterministic; an integer or a
            ``numpy.random.Generator`` uses columns ``default_rng(seed).permutation(n_columns)[:n]``
            of the WHOLE array (for the default array: of the mother array, e.g. 30 of its 32
            columns at ``n = 30``).  Off the exactness class the error depends on this
            assignment; the first ``n`` columns are a structured subset (see
            :func:`shapcub.designs.oa_strength5`).
        check_array: verify that a user-supplied ``array`` has strength 5 (exactly, when
            affordable; otherwise a warning says the strength is assumed) and raise
            ``ValueError`` if not.  With ``check_array=False`` any 0/1 array is accepted and
            the reported ``exact_order = 4`` is the caller's responsibility.
    """
    n = _check_n(n)
    A, checked = _assign_columns(array, n, seed, check_array)
    eye = np.eye(n, dtype=bool)
    blocks = [np.zeros((1, n), bool), eye, ~eye, np.ones((1, n), bool), A]
    (e, lo, hi, f, va), count = _evaluate(game, blocks, batch_size)
    v0, vN = float(e[0]), float(f[0])
    g0, g1, mid = lo - v0, vN - hi, _banzhaf_from_array(A, va)
    phi = _W_SIMPSON @ np.array([g0, mid, g1])
    return CubatureResult(
        values=phi,
        n_evaluations=count,
        efficiency_gap=float(phi.sum() - (vN - v0)),
        rule="simpson_oa",
        exact_order=4,
        empty_value=v0,
        grand_value=vN,
        params={"seed": seed, "array_rows": len(A), "array_checked": checked},
        nodes={"g0": g0, "mid": mid, "g1": g1},
    )


def hybrid(
    game: Game,
    n: int,
    array: np.ndarray | None = None,
    seed=None,
    levels: bool = False,
    batch_size: int | None = None,
    check_array: bool = True,
) -> CubatureResult:
    """Hybrid rule: end-layer derivatives plus an orthogonal-array midpoint.

    The five-condition Hermite-Birkhoff rule

        ``phi_i = 7/30 g(0) + 1/60 g'(0) + 8/15 g(1/2) + 7/30 g(1) - 1/60 g'(1)``

    with ``g, g'`` at 0 and 1 from the coalitions of size ``<= 2`` and ``>= n - 2`` and
    ``g(1/2)`` from one shared strength-5 array.

    Evaluations: ``N5(n) + n^2 + n + 2`` minus the array rows that already are coalitions of
    size ``<= 2`` or ``>= n - 2`` (usually 2); exact count from
    :func:`shapcub.theory.n_evaluations` (``"hybrid"``, same ``array`` and ``seed``).

    Exact on: games whose dividends vanish above size 4.

    Fails on: games with dividends of size >= 5.  The quadrature itself is exact up to size 6,
    so the first error is array aliasing of size-5 dividends; from size 7 on the quadrature
    constant is ``8/15 * 2^(1-k) + 7/30 - (k-1)/60 - 1/k`` (-1/840 at 7, -0.033 at 12, -0.13 at
    20, -0.60 at 50), which is UNBOUNDED: it grows linearly through the ``g'(1)`` term and
    exceeds Simpson's bounded constant in absolute value from size 19 on.  The hybrid has the
    smallest quadrature constants of the three families only for dividend sizes 5 to 18.
    Like :func:`simpson_oa` it does not give null players 0, does not preserve symmetry, is
    not efficient off the class and is far off on threshold and majority games.  Noisy value
    functions: the end-layer derivatives enter with weight 1/60, so the weight norm grows
    linearly, about ``(n - 15) / 30`` (0.34 at n = 24, 1.1 at n = 48, 2.9 at n = 101;
    :func:`shapcub.theory.weight_norm`), against about ``n / 6`` for H(2,2).

    ``array``, ``seed`` and ``check_array`` as in :func:`simpson_oa`.  With ``levels=True`` the
    result carries the rules that the same evaluations give for free: H(1,1), H(2,1), H(1,2),
    H(2,2) and the array Simpson rule.
    """
    n = _check_n(n)
    A, checked = _assign_columns(array, n, seed, check_array)
    bottom, top, blocks = _end_blocks(n, 2, 2)
    vals, count = _evaluate(game, blocks + [A], batch_size)
    v0, vN, d0, d1 = _end_data(n, 2, 2, bottom, top, vals[:-1])
    mid = _banzhaf_from_array(A, vals[-1])
    phi = _W_HYBRID @ np.array([d0[0], d0[1], mid, d1[0], d1[1]])
    params = {"seed": seed, "array_rows": len(A), "array_checked": checked}
    lower = None
    if levels:
        lower = _hermite_levels(n, 2, 2, d0, d1, v0, vN, include_top=True)
        simp = _W_SIMPSON @ np.array([d0[0], mid, d1[0]])
        lower.append(
            CubatureResult(
                values=simp,
                n_evaluations=theory.n_evaluations("simpson_oa", n, array=A),
                efficiency_gap=float(simp.sum() - (vN - v0)),
                rule="simpson_oa",
                exact_order=4,
                empty_value=v0,
                grand_value=vN,
                params=dict(params),
            )
        )
    return CubatureResult(
        values=phi,
        n_evaluations=count,
        efficiency_gap=float(phi.sum() - (vN - v0)),
        rule="hybrid",
        exact_order=4,
        empty_value=v0,
        grand_value=vN,
        params=params,
        levels=lower,
        nodes={"g0": d0[0], "dg0": d0[1], "mid": mid, "g1": d1[0], "dg1": d1[1]},
    )


# --------------------------------------------------------------------------- published baseline
def ffd_rd(game: Game, n: int, seed=None, batch_size: int | None = None) -> CubatureResult:
    """FFD-RD: the recursive-design rule of Zhou, Mee, Hamers and Zheng (JASA 2025), Algorithm 1.

    IMPORTANT: only a call with an explicit ``seed`` is Algorithm 1 as published.  The default
    ``seed=None`` skips the random column permutation of step 4 (unpermuted design): it is
    deterministic and still exact on order-4 games, but it is not the published configuration
    and uses fewer coalitions.  Pass ``seed=<int>`` whenever the result is labelled "FFD-RD".

    For each player ``i`` the design ``R*_i`` (:func:`shapcub.designs.ffd_recursive_design`) has
    ``2^(h+2)`` runs and ``phi_i = l' v(R*_i)`` with the weights of their Theorem 3.  Only
    Algorithm 1 is implemented; the paper's bias-correction step (their Algorithm 2, which
    spends further O(n^2) coalitions) is not.

    Evaluations: coalitions shared between players are evaluated once; at most ``4n^2 - 4``
    distinct coalitions, ``2n^2 - 2`` when ``n = 2^h + 1`` (their Theorem 4).  The count depends
    on the permutation: 538-544 at n = 16, 1 984 at n = 30, 26 112 at n = 101 for seeded runs;
    528, 1 968 and 26 096 (and ``2n^2 - 18`` at ``n = 2^h + 1``) for ``seed=None``.  Exact
    count from :func:`shapcub.theory.n_evaluations` (``"ffd_rd"``, same ``seed``).

    Exact on: games whose dividends vanish above size 4 (their Theorem 5).

    Fails on: games with dividends of size >= 5; the per-player strength-3 array aliases a
    player's main effect with every odd interaction of size >= 5 containing that player.  The
    estimate of player ``i`` is a combination of marginal contributions of ``i``, so null
    players get 0, but efficiency fails off the class (the authors' own example: a weighted
    voting game at n = 129 with estimates summing to about 10 against v(N) = 1).  Noise in the
    coalition values is not amplified (weight norm 0.34 to 0.41 for ``n >= 10``).

    The result's ``params["permuted"]`` records whether step 4 was applied.
    """
    n = _check_n(n)
    if n == 1:
        (e, f), count = _evaluate(game, [np.zeros((1, 1), bool), np.ones((1, 1), bool)], batch_size)
        phi = np.array([f[0] - e[0]])
        return CubatureResult(
            phi, count, 0.0, "ffd_rd", 4, float(e[0]), float(f[0]),
            {"seed": seed, "h": 0, "runs_per_player": 2, "permuted": seed is not None},
        )
    design = designs.ffd_recursive_design(n, seed)
    stacked = design.stacked()  # (n, R, n)
    R = design.n_runs
    blocks = [np.zeros((1, n), bool), np.ones((1, n), bool), stacked.reshape(-1, n)]
    (e, f, vr), count = _evaluate(game, blocks, batch_size)
    vr = vr.reshape(n, R)
    phi = vr @ design.weights
    mid = (vr[:, : R // 2].sum(1) - vr[:, R // 2 :].sum(1)) / (R // 2)
    v0, vN = float(e[0]), float(f[0])
    return CubatureResult(
        values=phi,
        n_evaluations=count,
        efficiency_gap=float(phi.sum() - (vN - v0)),
        rule="ffd_rd",
        exact_order=4,
        empty_value=v0,
        grand_value=vN,
        params={"seed": seed, "h": design.h, "runs_per_player": R, "permuted": seed is not None},
        nodes={"mid": mid},
    )
