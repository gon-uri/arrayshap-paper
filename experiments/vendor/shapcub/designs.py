"""Coalition designs: end layers, strength-5 orthogonal arrays, the FFD recursive design.

A *design* is a boolean array of shape ``(m, n)``; row ``r`` is the coalition
``{i : design[r, i]}``.  All constructions are deterministic; randomness only enters through
an explicit ``seed`` argument (an integer or a ``numpy.random.Generator``), and ``seed=None``
always means "no random choice" (columns in their natural order), never fresh entropy.
"""
from __future__ import annotations

import hashlib
import itertools
import warnings
from dataclasses import dataclass
from functools import lru_cache
from math import comb

import numpy as np

__all__ = [
    "combinations_array",
    "layer",
    "end_layer_sizes",
    "end_layers",
    "unique_coalitions",
    "oa_strength5",
    "oa_strength5_rows",
    "oa_strength5_mother",
    "assign_columns",
    "as_binary_array",
    "check_strength5",
    "array_strength",
    "FFDDesign",
    "ffd_recursive_design",
]

_MAX_CELLS = 2_000_000_000  # refuse to build designs with more boolean cells than this


# --------------------------------------------------------------------------- layers
def combinations_array(n: int, k: int) -> np.ndarray:
    """All ``k``-subsets of ``range(n)`` as an integer array of shape ``(C(n, k), k)``.

    Rows are in lexicographic order.  ``k`` outside ``[0, n]`` gives zero rows.
    """
    if k < 0 or k > n:
        return np.empty((0, max(k, 0)), dtype=np.intp)
    if k == 0:
        return np.empty((1, 0), dtype=np.intp)
    m = comb(n, k)
    if m * n > _MAX_CELLS:
        raise ValueError(f"layer of size {k} on {n} players has {m} coalitions: too large")
    flat = np.fromiter(
        itertools.chain.from_iterable(itertools.combinations(range(n), k)),
        dtype=np.intp,
        count=m * k,
    )
    return flat.reshape(m, k)


def _rows_from_indices(idx: np.ndarray, n: int, complement: bool = False) -> np.ndarray:
    """Boolean coalition matrix from an index array (rows = members, or non-members)."""
    m, k = idx.shape
    out = np.zeros((m, n), dtype=bool)
    if k:
        out[np.arange(m)[:, None], idx] = True
    if complement:
        np.logical_not(out, out=out)
    return out


def layer(n: int, k: int) -> np.ndarray:
    """All coalitions of size ``k`` among ``n`` players, shape ``(C(n, k), n)``.

    For ``k <= n/2`` rows are in lexicographic order of their members; for ``k > n/2`` they
    are the complements of ``layer(n, n - k)`` in that order.
    """
    if k < 0 or k > n:
        return np.zeros((0, n), dtype=bool)
    if 2 * k > n:
        return _rows_from_indices(combinations_array(n, n - k), n, complement=True)
    return _rows_from_indices(combinations_array(n, k), n)


def end_layer_sizes(n: int, a: int, b: int) -> list[int]:
    """Sorted distinct coalition sizes ``<= a`` or ``>= n - b`` (clipped to ``[0, n]``)."""
    if n < 0 or a < 0 or b < 0:
        raise ValueError("n, a, b must be non-negative")
    low = set(range(0, min(a, n) + 1))
    high = set(range(max(n - b, 0), n + 1))
    return sorted(low | high)


def end_layers(n: int, a: int, b: int) -> np.ndarray:
    """All coalitions of size ``<= a`` or ``>= n - b``, without duplicates.

    The two ends may overlap (``a >= n - b``); each coalition still appears once.  The number
    of rows is ``sum(C(n, k) for k in end_layer_sizes(n, a, b))``.
    """
    return np.vstack([layer(n, k) for k in end_layer_sizes(n, a, b)])


def unique_coalitions(coalitions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distinct rows of a coalition matrix, in order of first occurrence.

    Returns ``(unique, inverse)`` with ``unique[inverse] == coalitions`` row by row.
    """
    coalitions = np.ascontiguousarray(coalitions, dtype=bool)
    if coalitions.ndim != 2:
        raise ValueError("coalitions must be a 2-d boolean array")
    if len(coalitions) == 0:
        return coalitions.copy(), np.zeros(0, dtype=np.intp)
    packed = np.packbits(coalitions, axis=1)
    if packed.shape[1] == 0:  # zero players: every row is the empty coalition
        return coalitions[:1].copy(), np.zeros(len(coalitions), dtype=np.intp)
    keys = np.ascontiguousarray(packed).view(np.dtype((np.void, packed.shape[1]))).ravel()
    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    order = np.argsort(first, kind="stable")
    rank = np.empty(len(order), dtype=np.intp)
    rank[order] = np.arange(len(order))
    return coalitions[first[order]], rank[np.asarray(inverse).ravel()]


# --------------------------------------------------------------------------- GF(2) helpers
def _gf2_span(G: np.ndarray) -> np.ndarray:
    """All ``2^k`` GF(2)-combinations of the ``k`` rows of ``G`` (boolean ``(2^k, len)``).

    Row ``r`` is the XOR of the rows ``G[j]`` over the set bits ``j`` of ``r``.  Built by
    doubling, so the only large allocation is the boolean result itself.
    """
    G = (np.asarray(G).astype(np.int64) & 1).astype(bool)
    k, length = G.shape
    out = np.zeros((1 << k, length), dtype=bool)
    for j in range(k):
        np.logical_xor(out[: 1 << j], G[j], out=out[1 << j : 1 << (j + 1)])
    return out


def _gf2_nullspace(M: np.ndarray) -> np.ndarray:
    """Basis (rows) of ``{x : M x = 0 over GF(2)}``."""
    M = (np.array(M, dtype=np.uint8) & 1).copy()
    rows, cols = M.shape
    pivots, r = [], 0
    for c in range(cols):
        if r == rows:
            break
        hit = np.flatnonzero(M[r:, c])
        if len(hit) == 0:
            continue
        p = r + hit[0]
        if p != r:
            M[[r, p]] = M[[p, r]]
        for rr in range(rows):
            if rr != r and M[rr, c]:
                M[rr] ^= M[r]
        pivots.append(c)
        r += 1
    free = [c for c in range(cols) if c not in pivots]
    basis = np.zeros((len(free), cols), dtype=np.uint8)
    for j, f in enumerate(free):
        basis[j, f] = 1
        for rr, p in enumerate(pivots):
            basis[j, p] = M[rr, f]
    return basis


# primitive polynomials over GF(2), bit j = coefficient of x^j
_PRIMITIVE = {
    3: 0b1011,
    4: 0b10011,
    5: 0b100101,
    6: 0b1000011,
    7: 0b10000011,
    8: 0b100011101,
    9: 0b1000010001,
}


# --------------------------------------------------------------------------- strength-5 arrays
def _bch_generator(m: int) -> np.ndarray:
    """Generator matrix ``(2m + 1, 2^m)`` of the dual of the extended double-error-correcting
    BCH code of length ``2^m``: rows ``1``, ``Tr(alpha^k x)`` and ``Tr(alpha^k x^3)`` for ``x``
    in GF(2^m).

    Raises ``AssertionError`` unless any five columns are linearly independent.  For a linear
    array this is equivalent to strength 5, so the check is a proof for the array spanned by
    the returned matrix (not a sampling test).
    """
    q, poly = 1 << m, _PRIMITIVE[m]

    def mul(a: int, b: int) -> int:
        r = 0
        while b:
            if b & 1:
                r ^= a
            a <<= 1
            if a & q:
                a ^= poly
            b >>= 1
        return r

    def trace(y: int) -> int:
        s, z = 0, y
        for _ in range(m):
            s ^= z
            z = mul(z, z)
        return s

    cubes = [mul(x, mul(x, x)) for x in range(q)]
    rows = [np.ones(q, dtype=np.uint8)]
    for k in range(m):
        rows.append(np.array([trace(mul(1 << k, x)) for x in range(q)], dtype=np.uint8))
    for k in range(m):
        rows.append(np.array([trace(mul(1 << k, cubes[x])) for x in range(q)], dtype=np.uint8))
    G = np.array(rows)
    # Strength 5 <=> any 5 columns independent.  Every column has a 1 in the all-ones row, so
    # odd subsets never sum to 0; it remains to check that all pairwise sums are distinct and
    # non-zero (then no 2 or 4 columns sum to 0 either).
    cols = (G.astype(np.int64) << np.arange(2 * m + 1)[:, None]).sum(0)
    iu = np.triu_indices(q, 1)
    pair = cols[iu[0]] ^ cols[iu[1]]
    if len(np.unique(cols)) != q or (pair == 0).any() or len(np.unique(pair)) != len(pair):
        raise AssertionError(f"BCH construction for m={m} is not of strength 5")
    return G


def _bch_array(m: int) -> np.ndarray:
    """Dual of the extended double-error-correcting BCH code of length ``2^m``.

    A linear orthogonal array with ``2^(2m+1)`` rows, ``2^m`` columns and strength 5: the span
    of :func:`_bch_generator`, any five columns of which are linearly independent.
    """
    return _gf2_span(_bch_generator(m))


_NR_G4 = np.array(
    [
        [1, 0, 0, 0, 3, 1, 2, 1],
        [0, 1, 0, 0, 1, 2, 3, 1],
        [0, 0, 1, 0, 3, 3, 3, 2],
        [0, 0, 0, 1, 2, 3, 1, 1],
    ]
)


def _z4_span(G: np.ndarray) -> np.ndarray:
    """All ``4^k`` Z4-combinations of the rows of ``G`` (entries in ``{0, 1, 2, 3}``)."""
    k = G.shape[0]
    coef = (np.arange(4**k, dtype=np.int64)[:, None] >> (2 * np.arange(k))) & 3
    return ((coef @ G.astype(np.int64)) & 3).astype(np.uint8)


def _gray_map(Z: np.ndarray) -> np.ndarray:
    """Gray map 0->00, 1->01, 2->11, 3->10 applied entry-wise (columns interleaved)."""
    out = np.empty((Z.shape[0], 2 * Z.shape[1]), dtype=bool)
    out[:, 0::2] = Z >= 2
    out[:, 1::2] = (Z == 1) | (Z == 2)
    return out


def _hensel_lift(m: int) -> np.ndarray:
    """Z4 lift (Graeffe's method) of the binary primitive polynomial of degree ``m``."""
    h = np.array([(_PRIMITIVE[m] >> j) & 1 for j in range(m + 1)], dtype=np.int64)
    even, odd = h.copy(), h.copy()
    even[1::2] = 0
    odd[0::2] = 0
    d = np.convolve(even, even) - np.convolve(odd, odd)  # equals +-g(x^2)
    g = d[0::2] % 4
    if g[m] != 1:
        g = (-g) % 4
    assert g[m] == 1
    return g


def _kerdock_array(m: int) -> np.ndarray:
    """Binary Kerdock code of length ``2^(m+1)`` (``m`` odd) as the Gray image of the Z4-Kerdock code.

    ``4^(m+1)`` rows.  The Z4 code is generated by the all-ones row and the rows of
    ``[0, 1, xi, xi^2, ...]`` with ``xi`` of order ``2^m - 1`` in the Galois ring GR(4, m)
    (Hammons, Kumar, Calderbank, Sloane, Sole 1994).  Its formal dual is the Preparata code of
    minimum distance 6, so the array has strength 5.  ``m = 3`` gives the Nordstrom-Robinson code.
    """
    if m % 2 == 0:
        raise ValueError("Kerdock construction needs odd m")
    g = _hensel_lift(m)
    q = 1 << m
    cols = np.zeros((m, q), dtype=np.int64)
    v = np.zeros(m, dtype=np.int64)
    v[0] = 1
    for j in range(q - 1):
        cols[:, j + 1] = v
        top = v[m - 1]
        v = np.roll(v, 1)
        v[0] = 0
        v = (v - top * g[:m]) % 4
    if not (v[0] == 1 and not v[1:].any()):
        raise AssertionError("lifted polynomial does not have a root of order 2^m - 1")
    G = np.vstack([np.ones((1, q), dtype=np.int64), cols])
    out = _gray_map(_z4_span(G))
    _assert_weight_enumerator_strength(out, 5, f"Kerdock construction for m={m}")
    return out


def _assert_weight_enumerator_strength(A: np.ndarray, strength: int, what: str) -> None:
    """Self-check for Gray images of Z4-linear codes (and for binary linear codes).

    Such a code is distance invariant, so its distance distribution equals its weight
    distribution ``W`` and the array has strength ``t`` iff the MacWilliams transform
    ``sum_d W[d] K_k(d)`` vanishes for ``k = 1..t`` (Delsarte).  Exact integer arithmetic,
    cost ``O(N n)``.  For an array that is NOT distance invariant the test is only a
    necessary condition; use :func:`array_strength` for an unconditional check.
    """
    n = A.shape[1]
    W = np.bincount(A.sum(1), minlength=n + 1)
    for k in range(1, strength + 1):
        if sum(int(w) * _krawtchouk(n, k, d) for d, w in enumerate(W) if w):
            raise AssertionError(f"{what} is not of strength {strength} (fails at k = {k})")


def _nordstrom_robinson() -> np.ndarray:
    """The Nordstrom-Robinson code (256 x 16) as the Gray image of the Z4 octacode."""
    out = _gray_map(_z4_span(_NR_G4))
    _assert_weight_enumerator_strength(out, 5, "Nordstrom-Robinson construction")
    return out


def _qr17_array() -> np.ndarray:
    """Dual of the extended quadratic-residue code [18, 9, 6]: a linear 512 x 18 array."""
    g = np.zeros(17, dtype=np.uint8)
    g[[0, 3, 4, 5, 8]] = 1  # x^8 + x^5 + x^4 + x^3 + 1 divides x^17 + 1
    G = np.array([np.roll(g, j) for j in range(9)])
    G = np.hstack([G, G.sum(1, keepdims=True) % 2]).astype(np.uint8)
    return _gf2_span(_gf2_nullspace(G))


def _even_weight(n: int) -> np.ndarray:
    """All even-weight vectors of length ``n`` (strength ``n - 1``)."""
    half = ((np.arange(1 << (n - 1))[:, None] >> np.arange(n - 1)) & 1).astype(bool)
    return np.hstack([half, (half.sum(1) % 2 == 1)[:, None]])


def _dual_9_2_6() -> np.ndarray:
    """Dual of the [9, 2, 6] code spanned by 111111000 and 000111111: a 128 x 9 array."""
    H = np.array([[1, 1, 1, 1, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1, 1, 1, 1]], dtype=np.uint8)
    return _gf2_span(_gf2_nullspace(H))


def _full_factorial(n: int) -> np.ndarray:
    return ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(bool)


def _oa5_choice(n: int, construction: str | None) -> tuple[str, int, int]:
    """(family, parameter, number of rows) of the mother array used for ``n`` columns."""
    if n < 1:
        raise ValueError("n must be at least 1")
    if construction is None:
        if n <= 5:
            return "full", n, 1 << n
        if n <= 8:
            return "even", n, 1 << (n - 1)
        if n == 9:
            return "dual926", 9, 128
        if n <= 16:
            return "nr", 3, 256
        if n <= 18:
            return "qr17", 17, 512
        if n <= 32:
            return "bch", 5, 1 << 11
        if n <= 64:
            return "kerdock", 5, 1 << 12
        if n <= 128:
            return "bch", 7, 1 << 15
        if n <= 256:
            return "kerdock", 7, 1 << 16
        if n <= 512:
            return "bch", 9, 1 << 19
        raise ValueError("oa_strength5 supports at most 512 columns")
    if construction == "bch":
        for m in sorted(_PRIMITIVE):
            if (1 << m) >= n:
                return "bch", m, 1 << (2 * m + 1)
        raise ValueError("the BCH construction supports at most 512 columns")
    if construction == "kerdock":
        for m in (3, 5, 7):
            if (1 << (m + 1)) >= n:
                return "kerdock", m, 4 ** (m + 1)
        raise ValueError("the Kerdock construction supports at most 256 columns")
    raise ValueError(f"unknown construction {construction!r}")


@lru_cache(maxsize=4)
def _oa5_mother(family: str, param: int) -> np.ndarray:
    if family == "full":
        A = _full_factorial(param)
    elif family == "even":
        A = _even_weight(param)
    elif family == "dual926":
        A = _dual_9_2_6()
    elif family == "nr":
        A = _nordstrom_robinson()
    elif family == "qr17":
        A = _qr17_array()
    elif family == "bch":
        A = _bch_array(param)
    elif family == "kerdock":
        A = _kerdock_array(param)
    else:  # pragma: no cover
        raise ValueError(family)
    A.flags.writeable = False
    return A


def oa_strength5_rows(n: int, construction: str | None = None) -> int:
    """Number of rows ``N5(n)`` of :func:`oa_strength5` without building the array."""
    return _oa5_choice(n, construction)[2]


def oa_strength5(n: int, construction: str | None = None) -> np.ndarray:
    """Binary orthogonal array of strength 5 with ``n`` columns, as a boolean ``(N, n)`` array.

    In every 5 columns each of the 32 patterns occurs ``N / 32`` times (for ``n < 5`` the array
    is the full factorial).  The array is the first ``n`` columns of the smallest of the
    following explicitly constructed "mother" arrays, which is the default choice:

    ==========  ===================================================================  ========
    columns     construction                                                         rows N
    ==========  ===================================================================  ========
    n <= 5      full factorial                                                       2^n
    6..8        even-weight code (strength n - 1)                                    2^(n-1)
    9           dual of the [9, 2, 6] code                                           128
    10..16      Nordstrom-Robinson code (Gray image of the Z4 octacode)              256
    17..18      dual of the extended quadratic-residue code [18, 9, 6]               512
    19..32      dual of the extended BCH code [32, 21, 6]                            2 048
    33..64      Kerdock code of length 64 (Gray image of the Z4-Kerdock code)        4 096
    65..128     dual of the extended BCH code [128, 113, 6]                          32 768
    129..256    Kerdock code of length 256                                           65 536
    257..512    dual of the extended BCH code [512, 493, 6]                          524 288
    ==========  ===================================================================  ========

    ``construction="bch"`` forces the dual extended double-error-correcting BCH code with
    ``2^(2m+1)`` rows for ``n <= 2^m`` (``m >= 3``); ``construction="kerdock"`` forces the
    Kerdock code with ``4^(m+1)`` rows for ``n <= 2^(m+1)``, ``m`` in {3, 5, 7}.

    Rows may repeat when ``n`` is smaller than the mother array (an orthogonal array is a
    multiset); the rules evaluate each distinct row once.  These are not always the smallest
    arrays that exist (e.g. a 1 024-row array exists for 19 <= n <= 24).

    The first ``n`` columns are a structured subset of the mother array: for the BCH arrays
    the first ``2^k`` columns form a GF(2)-subspace of the field, so just above a power of two
    (``n = 65..80``, ``257..300``) they carry up to twice as many weight-6 dual words, each of
    which aliases the midpoint with a size-5 dividend, as ``n`` random columns do.  Use
    :func:`assign_columns` with a ``seed`` (as the rules do) to draw the columns at random from
    the whole mother array.
    """
    family, param, _ = _oa5_choice(n, construction)
    return np.array(_oa5_mother(family, param)[:, :n])


def oa_strength5_mother(n: int, construction: str | None = None) -> np.ndarray:
    """The whole mother array from which :func:`oa_strength5` takes its first ``n`` columns.

    A read-only boolean array with ``N5(n)`` rows and at least ``n`` columns (16 for
    ``10 <= n <= 16``, 18, 32, 64, 128, 256 or 512 above; exactly ``n`` for ``n <= 9``).  The
    array is cached; copy it before modifying.
    """
    family, param, _ = _oa5_choice(n, construction)
    return _oa5_mother(family, param)


def as_binary_array(array) -> np.ndarray:
    """``array`` as a 2-d boolean array; raises unless every entry is 0/1 (or ``bool``).

    A two-level array in the ``-1/+1`` coding is rejected rather than cast (``-1`` would
    silently become ``True``); convert it with ``array > 0`` first.
    """
    A = np.asarray(array)
    if A.ndim != 2 or A.shape[0] == 0:
        raise ValueError("array must be a non-empty 2-d array")
    if A.dtype == bool:
        return A
    if A.dtype == object or not np.isin(A, (0, 1)).all():
        raise ValueError(
            "array entries must be 0/1 or bool (level 1 = 'in the coalition'); "
            "an array in -1/+1 coding must be converted with `array > 0` first"
        )
    return A.astype(bool)


_STRENGTH_CACHE: dict[bytes, int | None] = {}
_CHECK_BUDGET = 2e10  # largest N^2 n (or 100 N sum_k k C(n, k)) verified without being asked


def check_strength5(array: np.ndarray, force: bool = False) -> bool:
    """Verify that a user-supplied boolean array is an orthogonal array of strength >= 5.

    Runs :func:`array_strength` (exact) when that is affordable -- up to roughly 20 000 rows
    at 50 columns, a fraction of a second -- and raises ``ValueError`` if the strength is
    below 5.  Larger arrays are not verified unless ``force=True``: a ``UserWarning`` says that
    strength 5 is assumed, and ``False`` is returned.  Results are cached by content, so
    passing the same array to many rule calls costs one check.
    """
    A = np.ascontiguousarray(array, dtype=bool)
    N, n = A.shape
    key = hashlib.blake2b(np.packbits(A).tobytes(), digest_size=16).digest() + bytes(f"{N}x{n}", "ascii")
    if key not in _STRENGTH_CACHE or (force and _STRENGTH_CACHE[key] is None):
        brute = 100.0 * N * sum(k * comb(n, k) for k in range(1, min(n, 5) + 1))
        if force or min(brute, float(N) * N * n) <= _CHECK_BUDGET:
            strength: int | None = array_strength(A, 5)
        else:
            strength = None
        if len(_STRENGTH_CACHE) >= 64:
            _STRENGTH_CACHE.clear()
        _STRENGTH_CACHE[key] = strength
    strength = _STRENGTH_CACHE[key]
    if strength is None:
        warnings.warn(
            f"the {N} x {n} array is too large to verify cheaply; strength 5 is ASSUMED. "
            "Check it once with shapcub.designs.array_strength(array, 5) and pass "
            "check_array=False to silence this warning.",
            UserWarning,
            stacklevel=3,
        )
        return False
    if strength < min(5, n):
        raise ValueError(
            f"the array has strength {strength}, but the rule needs an orthogonal array of "
            "strength 5 to be exact on order-4 games (pass check_array=False to use it anyway)"
        )
    return True


def assign_columns(n: int, array: np.ndarray | None = None, seed=None) -> np.ndarray:
    """The ``(N, n)`` boolean array whose column ``i`` is the factor assigned to player ``i``.

    This is the one place where the array rules (:func:`shapcub.rules.simpson_oa`,
    :func:`shapcub.rules.hybrid`) and the evaluation counts of :mod:`shapcub.theory` choose
    their columns:

    * ``seed=None``: the first ``n`` columns of ``array`` (default: of the mother array, i.e.
      :func:`oa_strength5`), in order.  Deterministic.
    * ``seed`` an integer or a ``numpy.random.Generator``: columns
      ``default_rng(seed).permutation(n_columns)[:n]`` of ``array`` (default: of the WHOLE
      mother array, :func:`oa_strength5_mother`).  So for ``n = 30`` a seeded run draws 30 of
      the 32 columns of the BCH array, and for ``n = 101`` it draws 101 of 128.

    ``array`` must have at least ``n`` columns and entries 0/1 (see :func:`as_binary_array`);
    its strength is not checked here (see :func:`check_strength5`).  With ``seed=None`` the
    result may be a (read-only) view of the input or of the cached mother array.
    """
    A = oa_strength5_mother(n) if array is None else as_binary_array(array)
    if A.shape[1] < n:
        raise ValueError(f"array must be 2-d with at least n = {n} columns")
    if seed is None:
        return A[:, :n]
    cols = np.random.default_rng(seed).permutation(A.shape[1])[:n]
    return A[:, cols]


# --------------------------------------------------------------------------- strength check
def _krawtchouk(n: int, k: int, d: int) -> int:
    return sum((-1) ** j * comb(d, j) * comb(n - d, k - j) for j in range(0, k + 1))


def _distance_histogram(A: np.ndarray) -> np.ndarray:
    """hist[d] = number of ordered pairs of rows at Hamming distance d (exact integers)."""
    N, n = A.shape
    Z = 2.0 * A.astype(np.float32) - 1.0
    hist = np.zeros(n + 1, dtype=np.int64)
    step = max(1, min(N, 8_000_000 // max(N, 1)))
    for s in range(0, N, step):
        G = Z[s : s + step] @ Z.T  # n - 2 d, exact in float32 for n < 2^24
        d = np.rint((n - G) / 2).astype(np.int64).ravel()
        hist += np.bincount(d, minlength=n + 1)
    return hist


def _strength_bruteforce(A: np.ndarray, max_strength: int) -> int:
    N, n = A.shape
    Z = (2 * A.astype(np.int8) - 1).astype(np.int64)
    for k in range(1, max_strength + 1):
        combos = combinations_array(n, k)
        step = max(1, 4_000_000 // (N * k))
        for s in range(0, len(combos), step):
            prod = Z[:, combos[s : s + step]].prod(axis=2)  # (N, chunk)
            if prod.sum(axis=0).any():
                return k - 1
    return max_strength


def array_strength(A: np.ndarray, max_strength: int, method: str = "auto") -> int:
    """Exact strength of a two-level array: the largest ``t <= max_strength`` such that in every
    ``t`` columns all ``2^t`` patterns occur equally often (0 if single columns are unbalanced).

    ``method="bruteforce"`` checks every column subset (all Walsh sums of weight ``<= t`` must
    vanish); ``method="distance"`` uses the equivalent MacWilliams-Delsarte identity
    ``sum_{|u|=k} (sum_x (-1)^{u.x})^2 = sum_{x,y} K_k(d(x, y))`` on the distance distribution,
    in exact integer arithmetic.  Both are exact; ``"auto"`` picks the cheaper one.  Meant for
    small arrays: the cost is ``O(N C(n, t))`` or ``O(N^2 n)``.
    """
    A = np.asarray(A, dtype=bool)
    if A.ndim != 2 or A.shape[0] == 0:
        raise ValueError("A must be a non-empty 2-d array")
    N, n = A.shape
    max_strength = min(int(max_strength), n)
    if max_strength <= 0:
        return 0
    if method == "auto":
        brute = N * sum(comb(n, k) * k for k in range(1, max_strength + 1))
        method = "bruteforce" if brute <= N * N * n else "distance"
    if method == "bruteforce":
        return _strength_bruteforce(A, max_strength)
    if method != "distance":
        raise ValueError(f"unknown method {method!r}")
    hist = [int(h) for h in _distance_histogram(A)]
    for k in range(1, max_strength + 1):
        if sum(h * _krawtchouk(n, k, d) for d, h in enumerate(hist) if h):
            return k - 1
    return max_strength


# --------------------------------------------------------------------------- FFD recursive design
@dataclass(frozen=True, eq=False)
class FFDDesign:
    """The recursive fold-over design of Zhou, Mee, Hamers and Zheng (JASA 2025), Algorithm 1.

    Attributes:
        n: number of players.
        h: ``min{h : 2^h + 1 >= n}``; the base design has ``2^h + 1`` factors and ``2^(h+2)`` runs.
        base: boolean ``(2^(h+2), n)`` array ``R*_1``: column 0 is the focal column, columns
            ``1..n-1`` are the (permuted, truncated) Hadamard columns.  Row order follows their
            equation (5): ``[1 H; 1 -H; -1 -H; -1 H]``.
        weights: the vector ``l`` of their Theorem 3, so that ``phi_i = weights @ v(R*_i)``.
        permutation: the Hadamard columns kept, in order (length ``n - 1``).
    """

    n: int
    h: int
    base: np.ndarray
    weights: np.ndarray
    permutation: np.ndarray

    @property
    def n_runs(self) -> int:
        return self.base.shape[0]

    def for_player(self, i: int) -> np.ndarray:
        """``R*_i``: the base design with its focal column moved to position ``i``."""
        if not 0 <= i < self.n:
            raise IndexError(i)
        order = np.r_[np.arange(1, i + 1), 0, np.arange(i + 1, self.n)]
        return self.base[:, order]

    def backgrounds(self) -> np.ndarray:
        """The ``2^(h+1)`` distinct rows of the non-focal columns, ``[H; -H]`` (``(2^(h+1), n-1)``)."""
        return self.base[: self.n_runs // 2, 1:]

    def background_weights(self) -> np.ndarray:
        """Weights of the marginal contributions ``v(S + i) - v(S)`` over :meth:`backgrounds`."""
        return self.weights[: self.n_runs // 2]

    def stacked(self) -> np.ndarray:
        """All ``n`` designs stacked: shape ``(n, 2^(h+2), n)``."""
        R, n = self.n_runs, self.n
        out = np.zeros((n, R, n), dtype=bool)
        focal, rest = self.base[:, 0], self.base[:, 1:]
        for i in range(n):
            out[i, :, :i] = rest[:, :i]
            out[i, :, i] = focal
            out[i, :, i + 1 :] = rest[:, i:]
        return out

    def coalitions(self) -> np.ndarray:
        """The distinct coalitions of the concatenated design ``C`` (duplicates removed)."""
        return unique_coalitions(self.stacked().reshape(-1, self.n))[0]


def _sylvester(h: int) -> np.ndarray:
    """Sylvester Hadamard matrix ``H_h`` with ``H_0 = [1]``, ``H_i = [H H; H -H]``."""
    H = np.ones((1, 1), dtype=np.int8)
    for _ in range(h):
        H = np.block([[H, H], [H, -H]])
    return H


def ffd_recursive_design(n: int, seed: np.random.Generator | int | None = None) -> FFDDesign:
    """Recursive design of Algorithm 1 in Zhou, Mee, Hamers, Zheng (JASA 2025).

    One base design ``R_1 = [1; -1] (x) [1 H_h; 1 -H_h]`` with ``2^h + 1`` factors
    (``h = min{h : 2^h + 1 >= n}``, ``H_h`` the Sylvester Hadamard matrix), ONE random
    permutation of its last ``2^h`` (non-focal) columns, truncation to ``n`` columns, and for
    player ``i`` the design ``R*_i`` obtained by moving the focal column to position ``i``
    (:meth:`FFDDesign.for_player`).  Level ``+1`` means "in the coalition".

    ``seed`` is an integer or a ``numpy.random.Generator`` and gives the published algorithm.
    With ``seed=None`` step 4 is SKIPPED (identity permutation: the first ``n - 1`` Sylvester
    columns are kept).  That design is deterministic and all the paper's theorems hold for it,
    but it is not Algorithm 1 as published: it has fewer distinct coalitions (528 against
    538-544 at n = 16, 1 968 against 1 984 at n = 30, 26 096 against 26 112 at n = 101) and its
    kept columns are a structured set of characters.  (The authors' R code uses ``h >= 2`` also
    for ``n < 4``; this only changes n = 2, 3, where every coalition is evaluated either way.)
    """
    if n < 2:
        raise ValueError("the FFD recursive design needs n >= 2")
    h = 0
    while (1 << h) + 1 < n:
        h += 1
    q = 1 << h
    H = _sylvester(h)
    if seed is None:
        perm = np.arange(q)[: n - 1]
    else:
        perm = np.random.default_rng(seed).permutation(q)[: n - 1]
    Hp = H[:, perm] > 0
    ones = np.ones((q, 1), dtype=bool)
    base = np.vstack(
        [
            np.hstack([ones, Hp]),
            np.hstack([ones, ~Hp]),
            np.hstack([~ones, ~Hp]),
            np.hstack([~ones, Hp]),
        ]
    )
    lh = np.r_[2.0 ** (h - 1) + 1.0, np.ones(q - 1)] / (3.0 * q)
    weights = np.r_[lh, lh, -lh, -lh]
    return FFDDesign(n=n, h=h, base=base, weights=weights, permutation=perm)
