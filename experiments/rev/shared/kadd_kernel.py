"""Minimum-norm kADD-SHAP (shapiq's coordinates) on an arbitrary weighted coalition set, by a
closed-form kernel and a rank-revealing (pivoted Cholesky) solve.

Problem (shapiq 1.8.0 ``kADDSHAP`` as patched in ``experiments/common.py``, gelsy path).
Rows: coalitions S with weights w(S) = exp(log_kernel(|S|) + log_adjustment(S)); response
y(S) = v(S) - v(empty); columns: every term T with |T| <= order, entry gamma_|T|(|S & T|), where
gamma_k(j) = sum_{l<=j} C(j,l) B_{k-l} (``Regression._kadd_weights``).  shapiq gives the empty and
the grand coalition the weight 1e8 and the harness returns the minimum-norm weighted
least-squares coefficients (LAPACK gelsy).  The Shapley estimates are the singleton
coefficients.

Here the two heavy rows are EXACT constraints (the limit of the 1e8 penalty), and the remaining
weighted problem is solved in kernel form: beta = beta0 + Pi X^T W^(1/2) alpha with alpha any
least-squares solution of K alpha = W^(1/2)(t - X beta0), K = W^(1/2) X Pi X^T W^(1/2).
X Pi X^T is assembled in closed form: x(S).x(S') depends only on (|S|, |S'|, |S & S'|), so one
(n+1)^3 table (exact integer arithmetic) and one coalition Gram matrix give every entry.

Two paths (recorded per call in ``KaddResult.path``):

* ``odd``  every coalition other than empty/grand has its complement in the set with the same
           weight (shapiq's paired sampler at an even sampling budget; complement-closed sets of
           item A).  Basis functions of odd size are odd under S -> N\\S, those of even size
           even, so the problem splits into an even and an odd block and the Shapley values come
           from the odd block alone: one row per complementary pair, target (v(S) - v(N\\S))/2,
           weight 2 w(S), columns = terms of odd size, constraint row N with target
           (v(N) - v(empty))/2.  m/2 rows.
* ``full`` anything else (an unpaired coalition, e.g. shapiq's paired sampler at an odd
           sampling budget, or unpaired sampling): all rows, all term sizes 0..order, two
           constraints (empty: 0, grand: v(N) - v(empty)).  m rows; the kernel is then rank
           deficient by construction when the sample is mostly paired (rank <= 1 + C(n,2) +
           m/2 at order 3), which the pivoted Cholesky handles.

Rank: LAPACK ``dpstrf`` stops when the largest remaining Schur-complement diagonal is below
``rtol * max(diag K)`` (default 1e-8, i.e. 1e-4 relative on the singular-value scale).  The
kernel squares the conditioning, and the rounding floor of the factorisation grows with the
number of rows: structurally zero directions were left at 4e-7 (n = 79, 3160 rows) and 4.2e-6
(n = 79, 19 543 rows, hybrid budget) on that scale, while the smallest genuine pivots were
>= 1.4e-3 in every validation case; a cut at 1e-13 kept a zero direction and gave errors of
1e-3 (tests/test_kadd_kernel.py).  The recorded ``gap`` is sqrt(last accepted pivot / largest
rejected Schur diagonal) (singular-value scale; ``inf`` at full rank) and ``separated`` says
whether both sides are at least a factor SEPARATION = 5 away from the cut; rows whose
factorisation is not separated must be flagged by the caller.  Least squares on a
rank-r factor uses the Woodbury identity on the smaller of r and m - r.  One step of
iterative refinement is applied by default, with K x recomputed from the table (no second
copy of K is stored).

Memory: one m_K x m_K float64 matrix (m_K = number of kernel rows: about budget/2 on the
``odd`` path) plus chunk temporaries of about 2^25 elements; at n = 101 and 43 070 coalitions
(odd path, 21 534 rows) that is 3.7 GB for K.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from math import comb

import numpy as np

from . import _paths  # noqa: F401  (puts experiments/ and the frozen library on sys.path)

DEFAULT_RTOL = 1e-8           # pivoted-Cholesky cut on the K diagonal (1e-4 on the singular-value scale)
SEPARATION = 5.0              # accepted pivots >= SEPARATION * sqrt(rtol), rejected <= sqrt(rtol) / SEPARATION
PAIR_RTOL = 1e-12             # weights of S and N\S are "equal" within this relative tolerance
CHUNK_ELEMENTS = 2 ** 24      # elements per temporary block when assembling K
MAX_ORDER = 7


# ------------------------------------------------------------------------------- coefficients
def kadd_gamma(order: int, n: int | None = None) -> np.ndarray:
    """gamma[k, j] = sum_{l=0}^{j} C(j, l) B_{k-l}, the kADD-SHAP regression coefficients of
    shapiq (``Regression._get_kadd_weights``), from scipy's float Bernoulli numbers
    ``bernoulli(n)`` as shapiq computes them (they carry float noise of up to 3e-13 at order 5,
    e.g. B_5 != 0); the kernel itself uses the exact rational table ``_gamma_exact``."""
    from scipy.special import bernoulli, binom

    B = bernoulli(max(order, 1) if n is None else max(n, order, 1))
    g = np.zeros((order + 1, order + 1))
    for k in range(order + 1):
        for j in range(k + 1):
            g[k, j] = sum(binom(j, l) * B[k - l] for l in range(j + 1))
    return g


def _gamma_exact(order: int):
    """Same table as integers over a common denominator D (exact)."""
    from fractions import Fraction

    B = [Fraction(1)]
    for mm in range(1, order + 1):          # B_m = -1/(m+1) sum_{k<m} C(m+1,k) B_k  (B_1 = -1/2)
        B.append(-sum(Fraction(comb(mm + 1, k)) * B[k] for k in range(mm)) / (mm + 1))
    g = [[sum((Fraction(comb(j, l)) * B[k - l] for l in range(j + 1)), Fraction(0))
          for j in range(k + 1)] for k in range(order + 1)]
    D = 1
    for row in g:
        for x in row:
            D = D * x.denominator // np.gcd(D, x.denominator)
    gi = [[int(x * D) for x in row] for row in g]
    return gi, D


def _binom_int(x: np.ndarray, j: int) -> np.ndarray:
    """C(x, j) for an int64 array x >= 0 (exact)."""
    out = np.ones_like(x)
    for i in range(j):
        out = out * (x - i)
    return out // int(np.prod(np.arange(1, j + 1))) if j > 1 else out


_TABLES: dict = {}


def kernel_table(n: int, term_sizes) -> np.ndarray:
    """G[s, t, c] = sum over terms T with |T| in term_sizes of gamma(|S&T|) gamma(|S'&T|) for any
    S, S' with |S| = s, |S'| = t, |S & S'| = c (0 where impossible).  Exact integer arithmetic,
    one division at the end."""
    sizes = tuple(sorted(set(int(k) for k in term_sizes)))
    key = (n, sizes)
    if key in _TABLES:
        return _TABLES[key]
    order = max(sizes)
    if order > MAX_ORDER:
        raise ValueError(f"order {order} > {MAX_ORDER} is not supported")
    gi, D = _gamma_exact(order)
    r = np.arange(n + 1, dtype=np.int64)
    s, t, c = np.meshgrid(r, r, r, indexing="ij")
    valid = (c <= np.minimum(s, t)) & (c >= np.maximum(0, s + t - n))
    s, t, c = (np.where(valid, a, 0) for a in (s, t, c))
    n10, n01 = s - c, t - c
    n00 = n - s - t + c
    n00 = np.where(valid, n00, 0)
    G = np.zeros(s.shape, dtype=np.int64)
    for k in sizes:
        for cc in range(k + 1):
            for a in range(k - cc + 1):
                for b in range(k - cc - a + 1):
                    d = k - cc - a - b
                    coef = gi[k][a + cc] * gi[k][b + cc]
                    if coef == 0:
                        continue
                    G += coef * (_binom_int(c, cc) * _binom_int(n10, a) * _binom_int(n01, b)
                                 * _binom_int(n00, d))
    out = np.where(valid, G.astype(np.float64) / float(D * D), 0.0)
    if np.abs(G).max() > 2 ** 52:
        raise OverflowError("kernel table exceeds exact float64 integers")
    _TABLES[key] = out
    return out


# ------------------------------------------------------------------------------- result
@dataclass
class KaddResult:
    phi: np.ndarray                     # (n,) or (n, q)
    path: str                           # "odd" or "full"
    order: int
    n: int
    m_coalitions: int
    m_kernel: int                       # rows of K
    rank: int
    gap: float                          # sqrt(last pivot / largest rejected Schur diag); inf at full rank
    min_pivot_rel: float                # sqrt(last accepted pivot / max diag K)
    rtol: float
    n_unpaired: int                     # coalitions (empty/grand excluded) without an equal-weight complement
    refine_steps: int
    refine_change: float                # relative change of phi in the last refinement step
    seconds: dict = field(default_factory=dict)
    peak_rss_mb: float = float("nan")

    @property
    def deficient(self) -> bool:
        return self.rank < self.m_kernel

    @property
    def separated(self) -> bool:
        """The numerical rank is unambiguous: the smallest accepted pivot (singular-value scale,
        relative) is at least SEPARATION * sqrt(rtol) and the largest rejected one at most
        sqrt(rtol) / SEPARATION.  The noise floor of the computed factorisation is 1e-7 to 1e-5 on this
        scale (measured: 4e-7 at n = 79 with 3160 rows, 4.2e-6 with 19 543 rows); genuine pivots
        of shapiq samples and of complete layers were >= 1.4e-3 in every validation case."""
        s = np.sqrt(self.rtol)
        ok_acc = self.min_pivot_rel >= SEPARATION * s
        ok_rej = self.rank == self.m_kernel or self.min_pivot_rel / self.gap <= s / SEPARATION
        return bool(ok_acc and ok_rej)

    def tag(self) -> str:
        """Compact description for the ``warnings`` / ``config`` column of a result row."""
        return (f"kadd_kernel path={self.path} order={self.order} rows={self.m_kernel} "
                f"rank={self.rank} gap={self.gap:.3g} minpiv={self.min_pivot_rel:.3g} "
                f"rtol={self.rtol:g} separated={int(self.separated)} unpaired={self.n_unpaired}")


def _maxrss_mb() -> float:
    import resource
    import sys

    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2 ** 20 if sys.platform == "darwin" else r / 2 ** 10


def estimate_peak_bytes(m_kernel: int, n: int, q: int = 1, deficiency: int = 1,
                        base_bytes: float = 1.6 * 2 ** 30) -> float:
    """K (8 m^2) + chunk temporaries (int64 index, float blocks, float32 Gram) + the Woodbury
    factors of a rank deficiency d = m - r (about 24 m d + 8 min(r, d)^2 bytes) + right-hand
    sides + ``base_bytes`` (interpreter, shapiq's approximator objects: about 1.4 GB measured at
    n = 101 order 3)."""
    chunk = 4 * 8 * CHUNK_ELEMENTS
    d = max(int(deficiency), 0)
    return (8.0 * m_kernel ** 2 + chunk + 24.0 * m_kernel * d + 8.0 * min(d, m_kernel - d) ** 2
            + 8.0 * m_kernel * (n + 6 * q) + base_bytes)


# ------------------------------------------------------------------------------- the solver
def _pairing(C: np.ndarray, inner: np.ndarray, w: np.ndarray):
    keys = np.packbits(C, axis=1)
    comp = np.packbits(~C, axis=1)
    index = {keys[i].tobytes(): i for i in inner}
    partner = np.full(len(C), -1, dtype=np.int64)
    for i in inner:
        j = index.get(comp[i].tobytes(), -1)
        if j >= 0 and abs(w[i] - w[j]) <= PAIR_RTOL * max(abs(w[i]), abs(w[j])):
            partner[i] = j
    return partner


class _Kernel:
    """Weighted, constraint-projected kernel rows: K_ij = d_i d_j (G[s_i, s_j, |S_i & S_j|]
    - U_i A^{-1} U_j^T)."""

    def __init__(self, Cr, d, G, U, AtAinv):
        self.Cf = np.ascontiguousarray(Cr, dtype=np.float32)
        self.s = Cr.sum(1).astype(np.int64)
        self.n = Cr.shape[1]
        self.d, self.Gflat, self.U, self.AtAinv = d, G.ravel(), U, AtAinv
        self.m = len(Cr)
        self.step = max(16, min(self.m, CHUNK_ELEMENTS // max(self.m, 1)))

    def block(self, i0, i1, j1):
        n1 = self.n + 1
        N11 = self.Cf[i0:i1] @ self.Cf[:j1].T
        idx = (self.s[i0:i1, None] * n1 + self.s[None, :j1]) * n1
        idx += N11.astype(np.int64)
        del N11
        blk = np.take(self.Gflat, idx)
        del idx
        blk -= (self.U[i0:i1] @ self.AtAinv) @ self.U[:j1].T
        blk *= self.d[i0:i1, None]
        blk *= self.d[None, :j1]
        return blk

    def fill_lower(self, K):
        for i0 in range(0, self.m, self.step):
            i1 = min(self.m, i0 + self.step)
            K[i0:i1, :i1] = self.block(i0, i1, i1)

    def matvec(self, x):
        out = np.empty_like(x)
        for i0 in range(0, self.m, self.step):
            i1 = min(self.m, i0 + self.step)
            out[i0:i1] = self.block(i0, i1, self.m) @ x
        return out


class _PivotedLS:
    """Least squares with K = P L L^T P^T (dpstrf, rank r) for any number of right-hand sides."""

    def __init__(self, K, rtol):
        from scipy.linalg import lapack

        m = len(K)
        self.m = m
        self.diag0 = K.diagonal().copy()
        dmax = float(self.diag0.max())
        if not np.isfinite(dmax) or dmax <= 0:
            raise FloatingPointError("kernel diagonal is not positive and finite")
        self.tol = rtol * dmax
        F = K.T                                   # F-contiguous view; upper(F) = lower(K)
        Uf, piv, r, info = lapack.dpstrf(F, tol=self.tol, lower=0, overwrite_a=1)
        if info < 0:
            raise RuntimeError(f"dpstrf info={info}")
        self.inplace = np.shares_memory(Uf, K)
        self.Uf = Uf                              # upper factor in F order: P^T K P = U^T U
        self.p = piv.astype(np.int64) - 1
        self.r = int(r)
        r = self.r
        last = float(Uf[r - 1, r - 1]) ** 2
        self.min_pivot_rel = float(np.sqrt(last / dmax))
        if r < m:
            # No copy of U11: save U12, then turn the stored factor into blockdiag(U11, I) in
            # place, so that triangular solves with zero-padded right-hand sides act as U11^{-1}.
            U12 = np.array(Uf[:r, r:], order="F")
            rem = self.diag0[self.p[r:]] - np.einsum("ij,ij->j", U12, U12)
            self.gap = float(np.sqrt(last / max(float(rem.max()), 1e-300)))
            Uf[:r, r:] = 0.0
            Uf[r:, r:] = np.eye(m - r)
            self.U11 = Uf
            self.Bt = self._trs11(U12, trans=0)             # L11^{-T} L21^T  (r x (m - r))
            del U12
            if r <= m - r:
                from scipy.linalg import cho_factor

                S = self.Bt @ self.Bt.T
                S[np.diag_indices(r)] += 1.0
                self.S = cho_factor(S, lower=True)
                self.small = "r"
            else:
                from scipy.linalg import cho_factor

                S = self.Bt.T @ self.Bt
                S[np.diag_indices(m - r)] += 1.0
                self.S = cho_factor(S, lower=True)
                self.small = "m-r"
        else:
            self.gap = float("inf")
            self.U11 = Uf

    @staticmethod
    def _trs(U, b, trans):
        from scipy.linalg import lapack

        x, info = lapack.dtrtrs(U, np.asarray(b, dtype=np.float64), lower=0, trans=trans)
        if info != 0:
            raise RuntimeError(f"dtrtrs info={info}")
        return x

    def _trs11(self, b, trans):
        """U11^{-1} b (trans=0) or U11^{-T} b (trans=1) for b with r rows."""
        if self.r == self.m:
            return self._trs(self.U11, b, trans)
        pad = np.zeros((self.m,) + b.shape[1:])
        pad[: self.r] = b
        return self._trs(self.U11, pad, trans)[: self.r]

    def _minv(self, x):
        from scipy.linalg import cho_solve

        if self.small == "r":
            return cho_solve(self.S, x)
        return x - self.Bt @ cho_solve(self.S, self.Bt.T @ x)

    def solve(self, y):
        """Some least-squares solution alpha of K alpha = y (y: m x q)."""
        yp = y[self.p]
        r, m = self.r, self.m
        if r == m:
            z = self._trs(self.U11, yp, trans=1)            # L^{-1} y
            ap = self._trs(self.U11, z, trans=0)            # L^{-T} L^{-1} y
        else:
            g = self._minv(yp[:r] + self.Bt @ yp[r:])
            zz = self._trs11(self._trs11(g, trans=1), trans=0)
            h = self._minv(zz)
            ap = np.vstack([h, self.Bt.T @ h])
        alpha = np.empty_like(ap)
        alpha[self.p] = ap
        return alpha


def solve_kadd(C, w, V, order: int = 3, path: str = "auto", rtol: float = DEFAULT_RTOL,
               refine: int = 1) -> KaddResult:
    """Minimum-norm kADD-SHAP of order ``order`` on the coalitions ``C`` (m x n, distinct rows,
    containing the empty and the grand coalition) with weights ``w`` (the weights of the empty
    and grand coalition are ignored: they are exact constraints) and game values ``V`` (m,) or
    (m, q) (q games sharing the coalitions and weights; one factorisation).

    ``path``: "auto" (odd block when every other coalition has its complement with an equal
    weight, else full), "odd" (refuses with ValueError if the set is not paired) or "full".
    """
    t0 = time.perf_counter()
    T = {}
    C = np.asarray(C, dtype=bool)
    m, n = C.shape
    if not 1 <= order <= MAX_ORDER:
        raise ValueError(f"order must be in 1..{MAX_ORDER}")
    w = np.asarray(w, dtype=np.float64).reshape(-1)
    V = np.asarray(V, dtype=np.float64)
    single = V.ndim == 1
    V = V.reshape(m, -1)
    if len(w) != m:
        raise ValueError("w must have one weight per coalition")
    sizes = C.sum(1)
    ie, ig = np.flatnonzero(sizes == 0), np.flatnonzero(sizes == n)
    if len(ie) != 1 or len(ig) != 1:
        raise ValueError("the coalition set must contain the empty and the grand coalition exactly once")
    keys = np.packbits(C, axis=1)
    if len(np.unique(keys, axis=0)) != m:
        raise ValueError("duplicate coalitions: merge them (summing weights) before calling")
    ie, ig = int(ie[0]), int(ig[0])
    inner = np.array([i for i in range(m) if i not in (ie, ig)], dtype=np.int64)
    if not (np.all(np.isfinite(w[inner])) and np.all(w[inner] > 0)):
        raise ValueError("weights must be positive and finite")
    ve, vg = V[ie], V[ig]
    partner = _pairing(C, inner, w)
    n_unpaired = int(np.sum(partner[inner] < 0))
    if path == "auto":
        path = "odd" if n_unpaired == 0 else "full"
    if path == "odd" and n_unpaired:
        raise ValueError(f"odd-block path refused: {n_unpaired} coalitions have no equal-weight "
                         "complement in the set (use path='full')")
    if path not in ("odd", "full"):
        raise ValueError(path)

    if path == "odd":
        reps = np.array([i for i in inner if partner[i] > i], dtype=np.int64)
        Cr = C[reps]
        wr = 2.0 * w[reps]
        tr = 0.5 * (V[reps] - V[partner[reps]])
        term_sizes = [k for k in range(1, order + 1) if k % 2 == 1]
        Z = [n]                                            # constraint coalitions (by size)
        cz = (0.5 * (vg - ve))[None, :]
    else:
        Cr = C[inner]
        wr = w[inner]
        tr = V[inner] - ve[None, :]
        term_sizes = list(range(order + 1))
        Z = [0, n]
        cz = np.vstack([np.zeros_like(ve), vg - ve])
    G = kernel_table(n, term_sizes)
    gam = kadd_gamma(max(order, 1))
    g10, g11 = gam[1, 0], gam[1, 1]
    sr = Cr.sum(1).astype(np.int64)
    # constraint rows a_Z: x(S).a_Z = G[s, |Z|, |S & Z|]; |S & empty| = 0, |S & N| = s
    U = np.stack([G[sr, z, sr if z == n else np.zeros_like(sr)] for z in Z], axis=1)
    AtA = np.array([[G[z1, z2, n if (z1 == n and z2 == n) else 0] for z2 in Z] for z1 in Z])
    AtAinv = np.linalg.inv(AtA)
    Asing = np.array([g11 if z == n else g10 for z in Z])          # singleton entry of a_Z
    d = np.sqrt(wr)
    T["setup"] = time.perf_counter() - t0

    t1 = time.perf_counter()
    ker = _Kernel(Cr, d, G, U, AtAinv)
    mk = len(Cr)
    K = np.empty((mk, mk), dtype=np.float64)
    ker.fill_lower(K)
    T["kernel"] = time.perf_counter() - t1

    rhs = d[:, None] * (tr - U @ (AtAinv @ cz))
    t2 = time.perf_counter()
    ls = _PivotedLS(K, rtol)
    T["factor"] = time.perf_counter() - t2

    def phi_of(alpha):
        u = d[:, None] * alpha
        xtu = (g11 - g10) * (Cr.T.astype(np.float64) @ u) + g10 * u.sum(0)[None, :]
        corr = Asing[None, :] @ (AtAinv @ (cz - U.T @ u))
        return xtu + corr                                    # broadcast over players

    t3 = time.perf_counter()
    alpha = ls.solve(rhs)
    phi = phi_of(alpha)
    change = float("nan")
    for _ in range(int(refine)):
        res = rhs - ker.matvec(alpha)
        alpha = alpha + ls.solve(res)
        new = phi_of(alpha)
        change = float(np.linalg.norm(new - phi) / max(np.linalg.norm(new), 1e-300))
        phi = new
    T["solve"] = time.perf_counter() - t3
    T["total"] = time.perf_counter() - t0
    rank, gap, minpiv = ls.r, ls.gap, ls.min_pivot_rel
    del K, ls
    return KaddResult(phi=phi[:, 0] if single else phi, path=path, order=order, n=n,
                      m_coalitions=m, m_kernel=mk, rank=rank, gap=gap, min_pivot_rel=minpiv,
                      rtol=rtol, n_unpaired=n_unpaired, refine_steps=int(refine),
                      refine_change=change, seconds=T, peak_rss_mb=_maxrss_mb())
