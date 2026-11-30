"""Exact theory helpers: lower bound, quadrature weights, error constants, evaluation counts.

Everything here is exact (``int`` / ``fractions.Fraction``).  Notation follows the paper:
``g_i(p) = sum_{T containing i} m(T) p^(|T|-1)`` is the Owen profile of player ``i`` (``m`` =
Harsanyi dividends), and the Shapley value is ``int_0^1 g_i``.
"""
from __future__ import annotations

from fractions import Fraction
from math import comb, factorial
from typing import Iterable, Sequence

import numpy as np

from . import designs

__all__ = [
    "lower_bound",
    "design_is_exact",
    "birkhoff_weights",
    "hermite_weights",
    "quadrature_error_constant",
    "error_constant",
    "predicted_efficiency_gap",
    "hermite_count",
    "n_evaluations",
    "weight_norm",
    "SIMPSON_CONDITIONS",
    "HYBRID_CONDITIONS",
]

#: nodes (point, derivative order) of Simpson's rule: g(0), g(1/2), g(1)
SIMPSON_CONDITIONS = ((0, 0), (Fraction(1, 2), 0), (1, 0))
#: nodes of the hybrid Hermite-Birkhoff rule: g(0), g'(0), g(1/2), g(1), g'(1)
HYBRID_CONDITIONS = ((0, 0), (0, 1), (Fraction(1, 2), 0), (1, 0), (1, 1))


# --------------------------------------------------------------------------- lower bound
def lower_bound(n: int, t: int) -> int:
    """Rao-type lower bound ``R(n, t)`` on the number of coalition values (Theorem 2).

    Any algorithm that returns the exact Shapley values of all ``n`` players for every game
    whose dividends vanish above size ``t`` queries at least

        ``max( sum_{j <= ceil(t/2)} C(n, j),  2 sum_{j <= floor(t/2)} C(n-1, j) )``

    coalitions (``v(empty)`` counted as a query).  This is Rao's bound for binary orthogonal
    arrays of strength ``t + 1``.  ``R(n, 2) = 2n``, ``R(n, 3) = C(n, 2) + n + 1``,
    ``R(n, 4) = n^2 - n + 2``.  The bound is a worst case over the whole class, for all players
    jointly and exact output; it is not attained in general.
    """
    if n < 1 or t < 1:
        raise ValueError("need n >= 1 and t >= 1")
    first = sum(comb(n, j) for j in range(0, (t + 1) // 2 + 1))
    second = 2 * sum(comb(n - 1, j) for j in range(0, t // 2 + 1))
    return max(first, second)


def design_is_exact(design: np.ndarray, t: int, tol: float = 1e-8) -> bool:
    """Estimability check (Proposition 1), for small ``n``: does SOME linear rule on the given
    coalitions return the exact Shapley values of all players for every game whose dividends
    vanish above size ``t``?

    A rule ``phi_i = sum_S w_i(S) v(S)`` is exact on that class iff
    ``sum_{S in D, S contains T} w_i(S) = [i in T] / |T|`` for all ``|T| <= t`` (0 for the empty
    set).  The function tests by least squares whether these linear systems are consistent.
    The cost grows like ``|D| * C(n, <= t)``; intended for ``n`` up to about 12.
    """
    D = designs.unique_coalitions(np.asarray(design, dtype=bool))[0]
    m, n = D.shape
    t = min(int(t), n)
    n_cols = sum(comb(n, k) for k in range(t + 1))
    if m * n_cols > 50_000_000:
        raise ValueError("design_is_exact is meant for small problems")
    X_blocks, B_blocks = [np.ones((m, 1))], [np.zeros((n, 1))]
    for k in range(1, t + 1):
        combos = designs.combinations_array(n, k)
        X_blocks.append(D[:, combos].all(axis=2).astype(float))
        B = np.zeros((n, len(combos)))
        B[combos, np.arange(len(combos))[:, None]] = 1.0 / k
        B_blocks.append(B)
    X, B = np.hstack(X_blocks), np.hstack(B_blocks)
    W, *_ = np.linalg.lstsq(X.T, B.T, rcond=None)
    return bool(np.abs(X.T @ W - B.T).max() < tol)


# --------------------------------------------------------------------------- quadrature weights
def _solve_exact(A: list[list[Fraction]], rhs: list[Fraction]) -> list[Fraction]:
    """Gauss-Jordan elimination over the rationals; raises if the matrix is singular."""
    d = len(A)
    M = [list(row) + [rhs[r]] for r, row in enumerate(A)]
    for c in range(d):
        p = next((r for r in range(c, d) if M[r][c] != 0), None)
        if p is None:
            raise ValueError("the interpolation conditions are not poised (singular system)")
        M[c], M[p] = M[p], M[c]
        piv = M[c][c]
        M[c] = [x / piv for x in M[c]]
        for r in range(d):
            if r != c and M[r][c] != 0:
                f = M[r][c]
                M[r] = [x - f * y for x, y in zip(M[r], M[c])]
    return [M[r][d] for r in range(d)]


def _monomial_derivative(j: int, k: int, x: Fraction) -> Fraction:
    """k-th derivative of p^j at x."""
    if k > j:
        return Fraction(0)
    return Fraction(factorial(j), factorial(j - k)) * (x ** (j - k) if j > k else 1)


def birkhoff_weights(conditions: Iterable[Sequence]) -> tuple[Fraction, ...]:
    """Weights of the interpolatory quadrature rule on [0, 1] with Hermite-Birkhoff data.

    ``conditions`` is a list of ``(point, derivative_order)``.  Returns exact weights ``w`` with
    ``int_0^1 P = sum_r w_r P^(d_r)(x_r)`` for every polynomial ``P`` of degree
    ``< len(conditions)``.  Raises ``ValueError`` if the conditions are not poised.

    >>> birkhoff_weights([(0, 0), (0, 1), (Fraction(1, 2), 0), (1, 0), (1, 1)])
    (Fraction(7, 30), Fraction(1, 60), Fraction(8, 15), Fraction(7, 30), Fraction(-1, 60))
    """
    conds = [(Fraction(x), int(k)) for x, k in conditions]
    d = len(conds)
    if d == 0:
        raise ValueError("at least one condition is needed")
    # column j of the transposed system: sum_r w_r (p^j)^(k_r)(x_r) = 1 / (j + 1)
    A = [[_monomial_derivative(j, k, x) for (x, k) in conds] for j in range(d)]
    rhs = [Fraction(1, j + 1) for j in range(d)]
    return tuple(_solve_exact(A, rhs))


def hermite_weights(a: int, b: int) -> tuple[tuple[Fraction, ...], tuple[Fraction, ...]]:
    """Exact weights ``(alpha, beta)`` of the two-point Hermite rule ``Q_{a,b}``:

        ``int_0^1 f  ~  sum_{k<a} alpha_k f^(k)(0) + sum_{k<b} beta_k f^(k)(1)``,

    exact for polynomials of degree ``< a + b``.

    >>> hermite_weights(2, 2)
    ((Fraction(1, 2), Fraction(1, 12)), (Fraction(1, 2), Fraction(-1, 12)))
    """
    if a < 0 or b < 0 or a + b < 1:
        raise ValueError("need a, b >= 0 and a + b >= 1")
    w = birkhoff_weights([(0, k) for k in range(a)] + [(1, k) for k in range(b)])
    return w[:a], w[a:]


def quadrature_error_constant(conditions: Iterable[Sequence], k: int) -> Fraction:
    """``Q[p^(k-1)] - 1/k`` for the Birkhoff rule ``Q`` with the given conditions.

    This is the factor by which the quadrature mis-weights a dividend of size ``k``
    (``phi_hat - phi`` convention).  For rules whose interior node is read from an orthogonal
    array it describes the quadrature part of the error only (array aliasing comes on top).

    Closed forms: Simpson ``(4 * 2^(1-k) + 1)/6 - 1/k`` (0 up to size 4, +1/120 at 5, bounded,
    tending to +1/6); hybrid ``8/15 * 2^(1-k) + 7/30 - (k-1)/60 - 1/k`` (0 up to size 6,
    -1/840 at 7, then unbounded: about ``-(k-1)/60``, larger in absolute value than Simpson's
    from size 19 on); Hermite rules: see :func:`error_constant`.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    conds = [(Fraction(x), int(d)) for x, d in conditions]
    w = birkhoff_weights(conds)
    q = sum(wr * _monomial_derivative(k - 1, d, x) for wr, (x, d) in zip(w, conds))
    return q - Fraction(1, k)


def error_constant(a: int, b: int, k: int) -> Fraction:
    """Error constant ``e_{a,b}(k) = Q_{a,b}[p^(k-1)] - 1/k`` of the Hermite rule H(a, b).

    For every game, ``phi_hat_i - phi_i = sum_{T containing i} m(T) e_{a,b}(|T|)``; the constant
    is 0 for ``k <= a + b``.  Closed forms: ``e_{1,1}(k) = (k-2)/(2k)``,
    ``e_{2,1}(k) = (k-3)/(3k)``, ``e_{2,2}(k) = -(k-3)(k-4)/(12k)``.  For ``k > a`` only the
    data at 1 contribute, so the constants grow like ``k^(b-1)``: they are bounded for ``b = 1``
    (limit ``1/(a+1)``) and unbounded otherwise.
    """
    return quadrature_error_constant([(0, j) for j in range(a)] + [(1, j) for j in range(b)], k)


def predicted_efficiency_gap(a: int, b: int, layer_dividend_sums: Sequence[float]) -> float:
    """Efficiency gap of H(a, b) predicted from the dividends: ``sum_k k e_{a,b}(k) M_k``.

    ``layer_dividend_sums[k]`` is ``M_k``, the sum of all dividends of size ``k``.
    """
    return float(
        sum(
            k * float(error_constant(a, b, k)) * float(Mk)
            for k, Mk in enumerate(layer_dividend_sums)
            if k >= 1 and Mk != 0
        )
    )


# --------------------------------------------------------------------------- evaluation counts
def hermite_count(n: int, a: int, b: int) -> int:
    """Number of coalitions of size ``<= a`` or ``>= n - b``.

    Equals ``sum_{j<=a} C(n, j) + sum_{j<=b} C(n, j)`` when the two ends do not overlap
    (``n > a + b``): 2n + 2 for H(1,1), C(n,2) + 2n + 2 for H(2,1), n^2 + n + 2 for H(2,2).
    """
    return sum(comb(n, k) for k in designs.end_layer_sizes(n, a, b))


def _oa_rule_count(n: int, depth: int, array: np.ndarray | None, seed=None) -> int:
    A = designs.assign_columns(n, array, seed)
    rows = designs.unique_coalitions(A)[0]
    size = rows.sum(1)
    in_ends = np.isin(size, designs.end_layer_sizes(n, depth, depth))
    return int(len(rows) - in_ends.sum() + hermite_count(n, depth, depth))


def n_evaluations(rule: str, n: int, *, upper_bound: bool = False, **params) -> int:
    """Number of distinct coalitions a rule evaluates on ``n`` players.

    ``rule`` and parameters:

    * ``"hermite"``, ``a=..., b=...``: :func:`hermite_count`.
    * ``"simpson_oa"`` (optional ``array``, ``seed``): rows of the array plus the 2n + 2
      coalitions of size 0, 1, n-1, n, minus the array rows that already are such coalitions (a
      linear array always contains the empty coalition, and often the grand coalition).
    * ``"hybrid"`` (optional ``array``, ``seed``): rows of the array plus the coalitions of size
      <= 2 and >= n-2, minus overlaps.
    * ``"ffd_rd"`` (optional ``seed``): the distinct coalitions of the concatenated recursive
      design; this depends on the random permutation, hence on ``seed`` (``seed=None`` is the
      unpermuted design, which is not Algorithm 1 as published and has fewer coalitions).

    For the array rules the count is taken AFTER the column assignment of
    :func:`shapcub.designs.assign_columns` with the same ``array`` and ``seed`` as the rule
    call, so it is the number the rule will report.  It can depend on ``seed`` when the array
    has more than ``n`` columns (the selected columns may repeat rows or produce further
    end-layer coalitions); with an integer seed it is reproducible.  With ``upper_bound=True``
    the closed-form upper bounds are returned instead: ``N5(n) + 2n + 2``,
    ``N5(n) + n^2 + n + 2`` (for n > 4) and, for FFD-RD, the published ``4n^2 - 4``
    (``2n^2 - 2`` when ``n = 2^h + 1``; the rule's 2 evaluations for n = 1, where the paper's
    Theorem 4 does not apply).
    """
    rule = rule.lower().replace("-", "_")
    if rule == "hermite":
        if "a" not in params or "b" not in params:
            raise ValueError('n_evaluations("hermite", n) needs the keyword arguments a and b')
        return hermite_count(n, int(params["a"]), int(params["b"]))
    if rule in ("simpson_oa", "hybrid"):
        depth = 1 if rule == "simpson_oa" else 2
        array = params.get("array")
        if upper_bound:
            rows = designs.oa_strength5_rows(n) if array is None else len(array)
            return rows + hermite_count(n, depth, depth)
        return _oa_rule_count(n, depth, array, params.get("seed"))
    if rule == "ffd_rd":
        if n < 1:
            raise ValueError("n must be at least 1")
        if n == 1:
            return 2  # the rule evaluates the empty and the grand coalition
        if upper_bound:
            h = max(n - 2, 0).bit_length()  # smallest h with 2^h + 1 >= n
            return 2 * n * n - 2 if (1 << h) + 1 == n else 4 * n * n - 4
        return len(designs.ffd_recursive_design(n, params.get("seed")).coalitions())
    raise ValueError(f"unknown rule {rule!r}")


# --------------------------------------------------------------------------- weight norms
def _end_class_weights(n: int, alpha: Sequence[Fraction], beta: Sequence[Fraction]) -> dict:
    """Weight of ``v(S)`` in ``sum_k alpha_k g_i^(k)(0) + sum_k beta_k g_i^(k)(1)``.

    By symmetry the weight depends only on ``(|S|, [i in S])``; the result maps these pairs to
    exact weights.  Mirrors ``shapcub.rules._dividend_sums`` / ``_end_data``.
    """
    W: dict[tuple[int, bool], Fraction] = {}

    def add(key, w):
        W[key] = W.get(key, Fraction(0)) + w

    for coef, sign, top in ((alpha, 1, False), (beta, -1, True)):
        depth = min(len(coef), n)
        total = Fraction(0)
        for l in range(1, depth + 1):  # layer of the (dual) game: |S| = l
            c_in = c_out = Fraction(0)
            for s_ in range(l, depth + 1):  # contribution of mu_s, weight coef[s-1] (s-1)!
                w = coef[s_ - 1] * factorial(s_ - 1) * (sign ** (s_ - 1)) * (-1) ** (s_ - l)
                c_in += w * comb(n - l, s_ - l)
                if s_ > l and n - l >= 1:
                    c_out += w * comb(n - l - 1, s_ - l - 1)
            total += comb(n - 1, l - 1) * c_in + comb(n - 1, l) * c_out
            if top:  # the value used is v(N) - v(N minus S): coalition N minus S, sign -1
                add((n - l, False), -c_in)
                if l < n:
                    add((n - l, True), -c_out)
            else:  # the value used is v(S) - v(empty)
                add((l, True), c_in)
                if l < n:
                    add((l, False), c_out)
        add((n, True) if top else (0, False), total if top else -total)
    return W


def _class_norm_sq(n: int, W: dict) -> float:
    return float(sum((comb(n - 1, k - 1) if inside else comb(n - 1, k)) * w * w for (k, inside), w in W.items()))


def weight_norm(rule: str, n: int, *, player: int = 0, **params) -> float:
    """l2-norm of the weights with which the coalition values enter one player's estimate.

    Every rule is linear, ``phi_hat_i = sum_S w_i(S) v(S)`` over its distinct coalitions; the
    function returns ``sqrt(sum_S w_i(S)^2)``.  If every coalition value carries independent
    noise of standard deviation ``sigma`` (e.g. sampled imputation), the estimate of player
    ``i`` has standard deviation ``sigma * weight_norm``.  Exact up to float rounding.

    ``rule`` and parameters as in :func:`n_evaluations`: ``"hermite"`` (``a``, ``b``),
    ``"simpson_oa"`` / ``"hybrid"`` (optional ``array``, ``seed``), ``"ffd_rd"`` (optional
    ``seed``).  For the Hermite rules the norm is the same for all players.  Growth with ``n``:

    * H(a, b): like ``n^(max(a,b)-1)`` -- exactly 1 for H(1,1) (n > 2); about ``n / 4.4`` for
      H(2,1) and ``n / 6`` for H(2,2) (22.8 and 15.8 at n = 101); about ``n^2 / 46`` for H(3,2)
      and ``n^2 / 66`` for H(3,3) (218 and 149 at n = 101); 11 000 for H(4,1) at n = 101;
    * hybrid: linear, about ``(n - 15) / 30`` (the end-layer derivatives have weight 1/60):
      0.34 at n = 24, 2.9 at n = 101;
    * ``simpson_oa`` and ``ffd_rd``: flat, 0.33 to 0.41 for ``n >= 10``.
    """
    rule = rule.lower().replace("-", "_")
    if n < 1 or not 0 <= player < n:
        raise ValueError("need n >= 1 and 0 <= player < n")
    if rule == "hermite":
        if "a" not in params or "b" not in params:
            raise ValueError('weight_norm("hermite", n) needs the keyword arguments a and b')
        alpha, beta = hermite_weights(int(params["a"]), int(params["b"]))
        return float(np.sqrt(_class_norm_sq(n, _end_class_weights(n, alpha, beta))))
    if rule in ("simpson_oa", "hybrid"):
        w = birkhoff_weights(SIMPSON_CONDITIONS if rule == "simpson_oa" else HYBRID_CONDITIONS)
        if rule == "simpson_oa":
            alpha, mid, beta = (w[0],), float(w[1]), (w[2],)
        else:
            alpha, mid, beta = (w[0], w[1]), float(w[2]), (w[3], w[4])
        W = _end_class_weights(n, alpha, beta)
        A = designs.assign_columns(n, params.get("array"), params.get("seed"))
        rows, inverse = designs.unique_coalitions(A)
        mult = np.bincount(inverse, minlength=len(rows))
        w_rows = mid * 2.0 / len(A) * mult * (2.0 * rows[:, player] - 1.0)
        size = rows.sum(1)
        # array rows that are also end-layer coalitions: their two weights add up
        base = np.array([float(W.get((int(k), bool(m)), 0)) for k, m in zip(size, rows[:, player])])
        total = _class_norm_sq(n, W) + float(np.sum((base + w_rows) ** 2 - base**2))
        return float(np.sqrt(total))
    if rule == "ffd_rd":
        if n == 1:
            return float(np.sqrt(2.0))
        design = designs.ffd_recursive_design(n, params.get("seed"))
        _, inverse = designs.unique_coalitions(design.for_player(player))
        merged = np.bincount(inverse, weights=design.weights)
        return float(np.sqrt(np.sum(merged**2)))
    raise ValueError(f"unknown rule {rule!r}")
