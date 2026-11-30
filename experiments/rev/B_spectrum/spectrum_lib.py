"""Item B: interaction spectrum and error decomposition of the hybrid rule (pure functions).

Everything here is linear algebra on one game; no file access.

Notation.  m(T) Harsanyi dividends; per-order Shapley components
    c_k,i = sum_{T contains i, |T| = k} m(T) / k,   phi = sum_k c_k.
On the order-k part of a game a rule with an exact midpoint returns (1 + r(k)) c_k; r(k) for the
hybrid, H(2,2) and Simpson are ``r_hybrid``, ``r_h22``, ``r_simpson``.
"""
from __future__ import annotations

import os
import sys
from math import comb, factorial

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(os.path.dirname(HERE))          # experiments/
VENDOR = os.path.join(EXP, "vendor")
for _p in (EXP, VENDOR):                              # the frozen library must win over any installed copy
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

W_HYBRID = np.array([7 / 30, 1 / 60, 8 / 15, 7 / 30, -1 / 60])   # (g0, g'(0), g(1/2), g(1), g'(1))
W_SIMPSON = np.array([1 / 6, 4 / 6, 1 / 6])                        # (g0, g(1/2), g(1))
MID_HYBRID = 8 / 15
MID_SIMPSON = 4 / 6


# =========================================================================== constants r(k) = k e(k)
def e_hybrid(k: int) -> float:
    """Hybrid quadrature constant per dividend of size k (0 for k <= 6, exactly; formula for k >= 3)."""
    if k <= 2:
        return 0.0
    return 7 / 30 - (k - 1) / 60 + (16 / 15) * 2.0 ** (-k) - 1 / k


def r_hybrid(k: int) -> float:
    if k <= 6:
        return 0.0
    return k * e_hybrid(k)


def r_h22(k: int) -> float:
    return 0.0 if k <= 4 else -(k - 3) * (k - 4) / 12


def r_simpson(k: int) -> float:
    return 0.0 if k <= 4 else k / 6 + (4 / 3) * k * 2.0 ** (-k) - 1


def r_vector(fn, n: int) -> np.ndarray:
    """(n + 1,) array, index = order k (index 0 = 0)."""
    return np.array([fn(k) if k >= 1 else 0.0 for k in range(n + 1)])


# =========================================================================== table-based quantities
def popcounts(n: int):
    m = np.arange(1 << n, dtype=np.int64)
    pc = np.zeros(1 << n, dtype=np.int64)
    for i in range(n):
        pc += (m >> i) & 1
    return m, pc


def moebius(t: np.ndarray, n: int) -> np.ndarray:
    a = np.array(t, dtype=np.float64, copy=True)
    for i in range(n):
        v = a.reshape(-1, 2, 1 << i)
        v[:, 1, :] -= v[:, 0, :]
    return a


def zeta(m: np.ndarray, n: int) -> np.ndarray:
    """Inverse of ``moebius``: v(S) = sum_{T subset S} m(T)."""
    a = np.array(m, dtype=np.float64, copy=True)
    for i in range(n):
        v = a.reshape(-1, 2, 1 << i)
        v[:, 1, :] += v[:, 0, :]
    return a


def per_order_components(m: np.ndarray, n: int, pc=None) -> np.ndarray:
    """c[k, i] = sum_{T contains i, |T| = k} m(T) / k, shape (n + 1, n) (row 0 = 0)."""
    if pc is None:
        _, pc = popcounts(n)
    masks = np.arange(1 << n, dtype=np.int64)
    w = np.zeros(n + 1)
    w[1:] = 1.0 / np.arange(1, n + 1)
    out = np.zeros((n + 1, n))
    for i in range(n):
        sel = ((masks >> i) & 1) == 1
        out[:, i] = np.bincount(pc[sel], weights=m[sel] * w[pc[sel]], minlength=n + 1)
    return out


def shapley_from_table(t: np.ndarray, n: int) -> np.ndarray:
    """Direct formula (marginal contributions with Shapley weights); independent of the Moebius route."""
    masks, pc = popcounts(n)
    w = np.array([factorial(s) * factorial(n - s - 1) / factorial(n) for s in range(n)])
    phi = np.empty(n)
    for i in range(n):
        S = masks[((masks >> i) & 1) == 0]
        phi[i] = np.sum(w[pc[S]] * (t[S | (1 << i)] - t[S]))
    return phi


def banzhaf_from_table(t: np.ndarray, n: int) -> np.ndarray:
    """Exact Banzhaf value = mean marginal contribution over all S not containing i."""
    out = np.empty(n)
    for i in range(n):
        v = t.reshape(-1, 2, 1 << i)
        out[i] = float(np.mean(v[:, 1, :] - v[:, 0, :]))
    return out


def banzhaf_from_components(c: np.ndarray) -> np.ndarray:
    """Bz_i = sum_k k 2^(1-k) c_k,i."""
    return banzhaf_from_components_rows(c).sum(0)


def mask_index(A: np.ndarray) -> np.ndarray:
    n = A.shape[1]
    return np.asarray(A, dtype=np.int64) @ (np.int64(1) << np.arange(n, dtype=np.int64))


def array_contrast(A: np.ndarray, values: np.ndarray) -> np.ndarray:
    """(2/N) sum_S (2 [i in S] - 1) v(S) over the array rows (= shapcub.rules._banzhaf_from_array)."""
    N = A.shape[0]
    return 2.0 * (2.0 * (values @ A.astype(float)) - values.sum()) / N


def array_part_by_order(m: np.ndarray, n: int, A: np.ndarray, c: np.ndarray, pc=None) -> np.ndarray:
    """D[k] = (array estimate of the Banzhaf value of the order-k game) - (its exact Banzhaf value),
    shape (n + 1, n).  The hybrid's array part by order is (8/15) D[k], Simpson's (2/3) D[k]."""
    if pc is None:
        _, pc = popcounts(n)
    idx = mask_index(A)
    out = np.zeros((n + 1, n))
    bz_k = banzhaf_from_components_rows(c)
    for k in range(1, n + 1):
        sel = pc == k
        if not sel.any():
            continue
        mk = np.where(sel, m, 0.0)
        vk = zeta(mk, n)
        out[k] = array_contrast(A, vk[idx]) - bz_k[k]
    return out


def banzhaf_from_components_rows(c: np.ndarray) -> np.ndarray:
    """Per-order exact Banzhaf contributions: row k = k 2^(1-k) c_k."""
    k = np.arange(c.shape[0], dtype=float)
    return (k * 2.0 ** (1 - k))[:, None] * c


# =========================================================================== leaf decomposition
def _leaf_coefficients(kmax: int):
    """CR[r, f, k] = sum_g (-1)^g C(f, g) / k with k = r + g (players in R);
    CF[r, f, k] = sum_g (-1)^g C(f-1, g-1) / k, g >= 1 (players in F)."""
    CR = np.zeros((kmax + 1, kmax + 1, kmax + 1))
    CF = np.zeros((kmax + 1, kmax + 1, kmax + 1))
    for r in range(kmax + 1):
        for f in range(kmax + 1 - r):
            for g in range(f + 1):
                k = r + g
                if k == 0:
                    continue
                if r >= 1:
                    CR[r, f, k] += (-1) ** g * comb(f, g) / k
                if g >= 1:
                    CF[r, f, k] += (-1) ** g * comb(f - 1, g - 1) / k
    return CR, CF


def leaf_components(ens: dict, x, bg) -> np.ndarray:
    """Per-order Shapley components c (n + 1, n) of the tree game v(S) = mean_b f(x_S, b_notS),
    from the closed-form dividends of every (leaf, background row) term.

    A leaf with path features P is reached by (x_S, b_notS) iff [R subset S][S and F disjoint]
    (R: only x passes, F: only b passes; a feature where neither passes kills the term), whose
    dividends are m(R union G) = (-1)^|G| w for G subset F.
    """
    import common as C

    x = np.asarray(x, dtype=np.float32).astype(np.float64)
    bg = np.atleast_2d(np.asarray(bg, dtype=np.float32)).astype(np.float64)
    n, nb, rule = len(x), len(bg), ens["left_rule"]
    paths = [(val, path) for t in ens["trees"] for val, path in C._leaf_paths(t)]
    kmax = max((len({p[0] for p in path}) for _, path in paths), default=0)
    CR, CF = _leaf_coefficients(kmax)
    c = np.zeros((kmax + 1, n))
    for val, path in paths:
        if val == 0.0 or not path:
            continue
        feats = sorted({p[0] for p in path})
        pos = {f: k for k, f in enumerate(feats)}
        okx = np.ones(len(feats), dtype=bool)
        okb = np.ones((nb, len(feats)), dtype=bool)
        for f, thr, went_left in path:
            okx[pos[f]] &= bool(C._goes_left(x[f], thr, rule)) == went_left
            okb[:, pos[f]] &= C._goes_left(bg[:, f], thr, rule) == went_left
        okx_b = np.broadcast_to(okx, okb.shape)
        alive = ~((~okx_b) & (~okb)).any(1)
        if not alive.any():
            continue
        R = (okx_b & ~okb)[alive].astype(float)
        F = ((~okx_b) & okb)[alive].astype(float)
        r = R.sum(1).astype(np.int64)
        f = F.sum(1).astype(np.int64)
        # (K, p): sum over rows of coefficient[k] * indicator
        c[:, feats] += val * (CR[r, f, :].T @ R + CF[r, f, :].T @ F)
    c *= ens["scale"] / nb
    out = np.zeros((n + 1, n))
    out[: min(kmax, n) + 1] = c[: n + 1]
    return out


def leaf_dividends_dense(ens: dict, x, bg) -> np.ndarray:
    """All 2^n dividends of a tree game from the closed form (testing only, small n)."""
    import common as C

    x = np.asarray(x, dtype=np.float32).astype(np.float64)
    bg = np.atleast_2d(np.asarray(bg, dtype=np.float32)).astype(np.float64)
    n, nb, rule = len(x), len(bg), ens["left_rule"]
    m = np.zeros(1 << n)
    for t in ens["trees"]:
        for val, path in C._leaf_paths(t):
            if val == 0.0:
                continue
            if not path:
                m[0] += val * ens["scale"] * 1.0
                continue
            feats = sorted({p[0] for p in path})
            pos = {f: k for k, f in enumerate(feats)}
            okx = np.ones(len(feats), dtype=bool)
            okb = np.ones((nb, len(feats)), dtype=bool)
            for f, thr, went_left in path:
                okx[pos[f]] &= bool(C._goes_left(x[f], thr, rule)) == went_left
                okb[:, pos[f]] &= C._goes_left(bg[:, f], thr, rule) == went_left
            fe = np.asarray(feats)
            for b in range(nb):
                if ((~okx) & (~okb[b])).any():
                    continue
                Rm = int(np.sum(1 << fe[okx & ~okb[b]]))
                Fl = fe[(~okx) & okb[b]]
                for sub in range(1 << len(Fl)):
                    G = [Fl[j] for j in range(len(Fl)) if (sub >> j) & 1]
                    mask = Rm | int(sum(1 << g for g in G))
                    m[mask] += (-1) ** len(G) * val * ens["scale"] / nb
    m[0] += ens["base"]
    return m


# =========================================================================== decomposition of one game
def spectrum_summaries(c: np.ndarray, phi: np.ndarray) -> dict:
    """Per-order N_k, share_k, proj_k (arrays, index = k) and mid56, tail5, tail7."""
    ns = max(float(phi @ phi), 1e-300)
    nk = (c ** 2).sum(1)
    tot = max(float(nk[1:].sum()), 1e-300)
    K = c.shape[0]

    def tail(lo):
        s = c[lo:].sum(0) if lo < K else np.zeros_like(phi)
        return float(s @ s / ns)

    mid = c[5:7].sum(0) if K > 5 else np.zeros_like(phi)
    return dict(N=nk / ns, share=nk / tot, proj=(c @ phi) / ns, mid56=float(mid @ mid / ns),
                tail5=tail(5), tail7=tail(7))


def dividend_mass(m: np.ndarray, n: int, pc=None) -> np.ndarray:
    if pc is None:
        _, pc = popcounts(n)
    m2 = np.bincount(pc, weights=m ** 2, minlength=n + 1)
    return m2 / max(float(m2[1:].sum()), 1e-300)


def decompose(phi: np.ndarray, c: np.ndarray, nodes: dict, bz: np.ndarray, hybrid_values: np.ndarray,
              simpson_values: np.ndarray | None = None, h22_values: np.ndarray | None = None) -> dict:
    """Error split of the hybrid (and of Simpson / H(2,2) from the same evaluations).

    Returns vectors (err, Q_nodes, Q_spec, A, ...) and the scalar summaries normalised by ||phi||^2.
    """
    n = len(phi)
    ns = float(phi @ phi)
    nsd = max(ns, 1e-300)
    g0, dg0, mid, g1, dg1 = (np.asarray(nodes[k], float) for k in ("g0", "dg0", "mid", "g1", "dg1"))
    err = np.asarray(hybrid_values, float) - phi
    Qn = W_HYBRID @ np.array([g0, dg0, bz, g1, dg1]) - phi
    rh = r_vector(r_hybrid, c.shape[0] - 1)
    Qs = rh @ c
    A = MID_HYBRID * (mid - bz)
    q, a = float(Qn @ Qn / nsd), float(A @ A / nsd)
    x = float(2 * (Qn @ A) / nsd)
    nmse = float(err @ err / nsd)
    out = dict(err=err, Q_nodes=Qn, Q_spec=Qs, A=A, nmse=nmse, q=q, a=a, x=x,
               QF=(q / (q + a)) if (q + a) > 0 else np.nan)
    out["qs"], out["as"], out["xs"] = ((q / nmse, a / nmse, x / nmse) if nmse >= 1e-16 else (np.nan,) * 3)
    # Simpson split (same nodes, same array)
    QS = W_SIMPSON @ np.array([g0, bz, g1]) - phi
    QS_spec = r_vector(r_simpson, c.shape[0] - 1) @ c
    AS = MID_SIMPSON * (mid - bz)
    out.update(S_Q_nodes=QS, S_Q_spec=QS_spec, S_A=AS, s_q=float(QS @ QS / nsd), s_a=float(AS @ AS / nsd),
               s_x=float(2 * (QS @ AS) / nsd))
    if simpson_values is not None:
        es = np.asarray(simpson_values, float) - phi
        out.update(S_err=es, s_nmse=float(es @ es / nsd))
    H_pred = r_vector(r_h22, c.shape[0] - 1) @ c
    out.update(H22_pred=H_pred, h22_pred_nmse=float(H_pred @ H_pred / nsd))
    if h22_values is not None:
        eh = np.asarray(h22_values, float) - phi
        out.update(H22_err=eh, h22_nmse=float(eh @ eh / nsd))
    out["n"] = n
    return out


def check_unit(phi: np.ndarray) -> float:
    """Unit of the absolute checks: ||phi||, or 1e-6 for near-null games."""
    return max(float(np.linalg.norm(phi)), 1e-6)
