"""Minimum-norm PolySHAP (k-additive frontier, default order 3) without any p-sized object.

  shapiq 1.8.0's PolySHAP (``regression/polyshap.py`` l.314-357) solves

    beta = lstsq(A, b),   A = x_tilde (I - J/p),   b = y_tilde - (v(N)/p) x_tilde 1,

with ``x_tilde[S, T] = [T subset of S] d_S`` (d_S = sqrt(kernel(|S|) adjustment(S)), sampled rows
only, empty and grand coalition excluded), ``y_tilde = (v(S) - v(empty)) d_S`` and LAPACK gelsd
(minimum norm).  Here beta = A^T alpha with alpha a least-squares solution of
(A A^T) alpha = b (pseudo-inverse identity), and

    A A^T = D (N - h h^T / p) D,   N[S, S'] = h(|S & S'|),   h(k) = sum_{t=1..order} C(k, t),

so the kernel needs only the sizes and one coalition Gram matrix.  The Shapley values follow in
O(m n): with u = D alpha,

    phi_i = (v(N)/p) c + sum_{S contains i} u_S g(|S|) - c (sum_S u_S h(|S|)) / p,
    g(s) = sum_{t=1..order} C(s-1, t-1) / t,   c = g(n).

The pseudo-inverse uses the shared pivoted Cholesky (``shared/kadd_kernel._PivotedLS``) with the
cut ``rtol`` on the kernel diagonal, then one step of iterative refinement with the kernel
recomputed in row chunks (no second copy).
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass, field
from math import comb

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
if REV not in sys.path:
    sys.path.insert(0, REV)

from shared import _paths  # noqa: E402,F401  (experiments/ and the frozen library on sys.path)
from shared import kadd_kernel  # noqa: E402

DEFAULT_RTOL = kadd_kernel.DEFAULT_RTOL
CHUNK_ELEMENTS = 2 ** 24


@dataclass
class PolyResult:
    phi: np.ndarray            # (n,) or (n, q)
    m_kernel: int
    rank: int
    gap: float
    min_pivot_rel: float
    rtol: float
    refine_change: float
    seconds: dict = field(default_factory=dict)

    @property
    def separated(self) -> bool:
        s = np.sqrt(self.rtol)
        sep = kadd_kernel.SEPARATION
        ok_acc = self.min_pivot_rel >= sep * s
        ok_rej = self.rank == self.m_kernel or self.min_pivot_rel / self.gap <= s / sep
        return bool(ok_acc and ok_rej)

    def tag(self) -> str:
        return (f"polyshap_kernel rows={self.m_kernel} rank={self.rank} gap={self.gap:.3g} "
                f"minpiv={self.min_pivot_rel:.3g} rtol={self.rtol:g} separated={int(self.separated)}")


def h_table(n: int, order: int) -> np.ndarray:
    """h(k) = number of non-empty terms of size <= order inside a set of size k, k = 0..n."""
    return np.array([sum(comb(k, t) for t in range(1, order + 1)) for k in range(n + 1)], dtype=np.float64)


def g_table(n: int, order: int) -> np.ndarray:
    """g(s) = sum_{T contains i, T subset of S, |T| <= order} 1/|T| for a set S of size s containing i."""
    out = np.zeros(n + 1)
    for s in range(1, n + 1):
        out[s] = sum(comb(s - 1, t - 1) / t for t in range(1, order + 1))
    return out


def n_terms(n: int, order: int) -> int:
    return sum(comb(n, t) for t in range(1, order + 1))


class _PolyKernel:
    def __init__(self, Cr: np.ndarray, d: np.ndarray, h: np.ndarray, p: int):
        self.Cf = np.ascontiguousarray(Cr, dtype=np.float32)    # 0/1 Gram in float32 is exact (< 2^24)
        self.d, self.h, self.p = d, h, float(p)
        self.hs = h[Cr.sum(1).astype(np.int64)]
        self.m = len(Cr)
        self.step = max(16, min(self.m, CHUNK_ELEMENTS // max(self.m, 1)))

    def block(self, i0, i1, j1):
        N = self.Cf[i0:i1] @ self.Cf[:j1].T
        blk = np.take(self.h, N.astype(np.int64))
        del N
        blk -= np.outer(self.hs[i0:i1], self.hs[:j1]) / self.p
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


def solve_polyshap(Cs: np.ndarray, d: np.ndarray, y: np.ndarray, full: np.ndarray, n: int, order: int = 3,
                   rtol: float = DEFAULT_RTOL, refine: int = 1) -> PolyResult:
    """Minimum-norm PolySHAP on the sampled rows.

    ``Cs`` (m x n): the sampled coalitions WITHOUT the empty and grand coalition (shipped rows 2:),
    ``d`` (m,): sqrt(kernel * adjustment) of those rows, ``y`` (m,) or (m, q): v(S) - v(empty),
    ``full`` () or (q,): v(N) - v(empty).  Returns phi WITHOUT the empty-set entry (add nothing:
    PolySHAP's Shapley values of players do not contain v(empty))."""
    t0 = time.perf_counter()
    T = {}
    Cs = np.asarray(Cs, dtype=bool)
    m = len(Cs)
    y = np.asarray(y, dtype=np.float64)
    single = y.ndim == 1
    Y = y.reshape(m, -1)
    full = np.asarray(full, dtype=np.float64).reshape(-1)
    p = n_terms(n, order)
    h, g = h_table(n, order), g_table(n, order)
    sizes = Cs.sum(1).astype(np.int64)
    hs = h[sizes]
    # right-hand side as shipped: b = y_tilde - (full / p) x_tilde 1, with x_tilde 1 = d h(|S|)
    B = d[:, None] * Y - (full[None, :] / p) * (d * hs)[:, None]
    ker = _PolyKernel(Cs, d, h, p)
    K = np.empty((m, m), dtype=np.float64)
    ker.fill_lower(K)
    T["kernel"] = time.perf_counter() - t0
    t1 = time.perf_counter()
    ls = kadd_kernel._PivotedLS(K, rtol)
    T["factor"] = time.perf_counter() - t1
    c = g[n]
    Cf = Cs.astype(np.float64)
    gs = g[sizes]

    def phi_of(alpha):
        u = d[:, None] * alpha
        direct = Cf.T @ (gs[:, None] * u)                       # sum_{S contains i} u_S g(|S|)
        mean = (hs[:, None] * u).sum(0) / p                     # mean of X^T alpha over the p terms
        return direct + (full[None, :] / p) * c - c * mean[None, :]

    t2 = time.perf_counter()
    alpha = ls.solve(B)
    phi = phi_of(alpha)
    change = float("nan")
    for _ in range(int(refine)):
        alpha = alpha + ls.solve(B - ker.matvec(alpha))
        new = phi_of(alpha)
        change = float(np.linalg.norm(new - phi) / max(np.linalg.norm(new), 1e-300))
        phi = new
    T["solve"] = time.perf_counter() - t2
    T["total"] = time.perf_counter() - t0
    res = PolyResult(phi=phi[:, 0] if single else phi, m_kernel=m, rank=ls.r, gap=ls.gap,
                     min_pivot_rel=ls.min_pivot_rel, rtol=rtol, refine_change=change, seconds=T)
    del K, ls
    return res


def shapiq_polyshap_sample(n: int, budget: int, seed: int, order: int = 3):
    """(coalitions, sqrt weights d of rows 2:, approximator) exactly as ``common.build_baseline
    ("PolySHAP-3")`` samples them (paired, ``random_state=seed``, one ``sample(budget)``)."""
    from shapiq import approximator as A

    ap = A.PolySHAP(n, max_order=order, pairing_trick=True, random_state=seed)
    ap._sampler.sample(budget)
    C = np.asarray(ap._sampler.coalitions_matrix, dtype=bool)
    if C[0].any() or not C[1].all():
        raise RuntimeError("shapiq's sampler did not put the empty and grand coalition in rows 0 and 1")
    logk = ap._init_log_sv_kernel_weights()
    d = np.sqrt(np.exp(logk[ap._sampler.coalitions_size[2:]] + ap._sampler.log_sampling_adjustment_weights[2:]))
    return C, d, ap


def polyshap_kernel_estimate(game, n: int, budget: int, seed: int, order: int = 3, info: dict | None = None,
                             rtol: float = DEFAULT_RTOL) -> np.ndarray:
    """PolySHAP of ``order`` on shapiq's own paired sample through the kernel route; the game is
    called once on the sampled coalitions (empty and grand included).  Returns phi (n,)."""
    C, d, _ = shapiq_polyshap_sample(n, budget, seed, order)
    v = np.asarray(game(C), dtype=np.float64)
    res = solve_polyshap(C[2:], d, v[2:] - v[0], np.asarray(v[1] - v[0]), n, order, rtol=rtol)
    if not res.separated:
        import warnings

        warnings.warn(f"polyshap_kernel rank not separated: {res.tag()}", RuntimeWarning, stacklevel=2)
    if info is not None:
        info.update(solver=res.tag(), rank=res.rank, separated=res.separated, m_kernel=res.m_kernel,
                    solver_seconds=res.seconds.get("total"))
    return res.phi


def estimate_peak_bytes(m: int, n: int, deficiency: int = 0) -> float:
    """K (8 m^2) + chunk temporaries + per-row arrays + interpreter, plus the factors that
    ``kadd_kernel._PivotedLS`` keeps for a rank deficiency d = m - r (the copy of U12 and
    Bt = L11^-T L21^T, r x d each, and the small Cholesky factor of order min(r, d)).  PolySHAP's
    kernel is strongly rank deficient at the large budgets (rank near 1 + C(n,2) + pairs), so the
    deficiency term matters there."""
    d = min(max(int(deficiency), 0), m)
    r = m - d
    return (8.0 * m * m + 4 * 8 * CHUNK_ELEMENTS + 16.0 * r * d + 8.0 * min(r, d) ** 2
            + 8.0 * m * (3 * n + 10) + 1.6 * 2 ** 30)


def structural_rank_bound(n: int, budget: int) -> int:
    """Upper bound on the rank of the order-3 PolySHAP kernel on a paired sample of ``budget``
    coalitions (empty and grand excluded): 1 + C(n, 2) + number of complementary pairs
    (matched by the measured ranks """
    m = budget - 2
    return int(min(m, 1 + comb(n, 2) + m // 2))
