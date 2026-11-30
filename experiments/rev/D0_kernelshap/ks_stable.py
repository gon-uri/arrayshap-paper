"""KernelSHAP-stable: shapiq's paired KernelSHAP sample and weights, solved stably.

shapiq 1.8.0 ``KernelSHAP`` (index SV) solves the normal equations X'WX phi = X'Wy with weight 1e8
on the empty and the grand coalition (``Regression.kernel_shap_iq_routine`` ->
``solve_regression(use_svd=False)`` -> ``np.linalg.solve``); the harness's ``stable_regression``
override is never reached for it.  Here the same sample and weights are used, the two heavy rows
are exact constraints, and the remaining weighted least-squares problem is solved by a complete
orthogonal factorisation (LAPACK gelsy), minimum-norm when rank deficient.

Model (shapiq's coefficient table for SV at order 1 is ``[[0, 0], [0, 1]]``): x_i(S) = [i in S],
no intercept, response y(S) = v(S) - v(empty).  Constraint: sum_i phi_i = v(N) - v(empty).
phi = (Delta / n) 1 + Q z, Q an orthonormal basis of the complement of 1.
"""
from __future__ import annotations

import hashlib
import os
import sys
from dataclasses import dataclass

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
if REV not in sys.path:
    sys.path.insert(0, REV)
from shared import _paths  # noqa: E402,F401  (experiments/ and experiments/vendor on sys.path)

NAME = "KernelSHAP-stable"
FAMILY = "KernelSHAP"
CONFIG = ("shapiq KernelSHAP paired (shapiq 1.8.0 sample and weights); empty and grand coalition as exact "
          "constraints; minimum-norm weighted least squares by complete orthogonal factorisation (LAPACK gelsy)")
RCOND = 1e-10            # cut on the singular-value scale (relative to the largest), both drivers
SEPARATION = 5.0         # kept >= SEPARATION * RCOND and dropped <= RCOND / SEPARATION
ALT_TOL = 1e-10          # gelsy against gelsd (second LAPACK driver)
PAIR_RTOL = 1e-12        # weights of S and N\S "equal"


@dataclass
class StableResult:
    phi: np.ndarray
    rank: int
    n_unknowns: int
    s_min_rel: float     # smallest kept singular value / largest
    s_drop_rel: float    # largest dropped singular value / largest (0 at full rank)
    alt_rel: float       # ||phi_gelsy - phi_gelsd|| / ||phi_gelsd||
    pen_rel: float       # distance to the penalised (1e8) gelsy solve, relative (nan if not computed)

    @property
    def separated(self) -> bool:
        return self.s_min_rel >= SEPARATION * RCOND and self.s_drop_rel <= RCOND / SEPARATION

    @property
    def cond(self) -> float:
        return 1.0 / self.s_min_rel if self.s_min_rel > 0 else float("inf")

    def tag(self) -> str:
        return (f"gelsy-constrained rank={self.rank}/{self.n_unknowns} cond={self.cond:.3g} "
                f"drop={self.s_drop_rel:.2g} sep={int(self.separated)} alt={self.alt_rel:.2g} pen={self.pen_rel:.2g}")


def sample_sha1(coalitions) -> str:
    """SHA-1 of the boolean coalition rows in order (packed bits) plus the shape."""
    c = np.ascontiguousarray(np.atleast_2d(np.asarray(coalitions, dtype=bool)))
    h = hashlib.sha1(np.packbits(c, axis=1).tobytes())
    h.update(str(c.shape).encode())
    return h.hexdigest()


def _rel(a, b) -> float:
    nb = float(np.linalg.norm(b))
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)) / (nb if nb > 0 else 1.0))


def _complement_basis(n: int) -> np.ndarray:
    """n x (n-1) orthonormal basis of {z : sum z = 0} (complete QR of the vector of ones)."""
    q = np.linalg.qr(np.ones((n, 1)), mode="complete")[0]
    return q[:, 1:]


def solve_stable(coalitions, log_weights, values, penalised_check: bool = True) -> StableResult:
    """Constrained minimum-norm weighted least squares of KernelSHAP on a given sample.

    ``coalitions`` (m, n) bool with exactly one empty and one grand coalition; ``log_weights`` (m,)
    shapiq's log(kernel) + log(adjustment) (the heavy rows' values are used only by the penalised
    check); ``values`` (m,) game values."""
    import scipy.linalg as sl

    C = np.atleast_2d(np.asarray(coalitions, dtype=bool))
    m, n = C.shape
    V = np.asarray(values, dtype=np.float64).reshape(-1)
    lw = np.asarray(log_weights, dtype=np.float64).reshape(-1)
    if V.shape != (m,) or lw.shape != (m,):
        raise ValueError("values and log_weights must have one entry per coalition")
    size = C.sum(1)
    e_idx, g_idx = np.flatnonzero(size == 0), np.flatnonzero(size == n)
    if len(e_idx) != 1 or len(g_idx) != 1:
        raise ValueError(f"need exactly one empty and one grand coalition, got {len(e_idx)} and {len(g_idx)}")
    if not np.isfinite(lw).all() or not np.isfinite(V).all():
        raise ValueError("non-finite weights or values")
    v0, delta = float(V[e_idx[0]]), float(V[g_idx[0]] - V[e_idx[0]])
    inner = (size > 0) & (size < n)
    X = C[inner].astype(np.float64)
    y = V[inner] - v0
    lwi = lw[inner]
    sw = np.sqrt(np.exp(lwi - lwi.max()))          # a common scale does not change the solution
    Q = _complement_basis(n)
    phi0 = np.full(n, delta / n)
    A = sw[:, None] * (X @ Q)
    b = sw * (y - X @ phi0)
    if A.shape[0] == 0:
        z = np.zeros(n - 1)
        rank, s_min, s_drop, z_alt = 0, 0.0, 0.0, z
    else:
        z = sl.lstsq(A, b, cond=RCOND, lapack_driver="gelsy", check_finite=False)[0]
        z_alt, _, rank, s = sl.lstsq(A, b, cond=RCOND, lapack_driver="gelsd", check_finite=False)
        s = np.asarray(s, dtype=np.float64)
        rank = int(rank)
        s_min = float(s[rank - 1] / s[0]) if rank > 0 else 0.0
        s_drop = float(s[rank] / s[0]) if rank < len(s) else 0.0
    phi = phi0 + Q @ z
    phi_alt = phi0 + Q @ z_alt
    pen = float("nan")
    if penalised_check:
        pen = _rel(phi, penalised_solve(C, lw, V))
    return StableResult(phi=phi, rank=int(rank), n_unknowns=n - 1, s_min_rel=s_min, s_drop_rel=s_drop,
                        alt_rel=_rel(phi, phi_alt), pen_rel=pen)


def penalised_solve(coalitions, log_weights, values) -> np.ndarray:
    """The harness's stable solve applied to KernelSHAP's matrix: gelsy on sqrt(W) X with shapiq's
    weights (1e8 on the empty and grand coalition kept), minimum-norm.  Differs from the
    constrained solve only by the penalty (about 1e-9 relative)."""
    import scipy.linalg as sl

    C = np.atleast_2d(np.asarray(coalitions, dtype=bool))
    V = np.asarray(values, dtype=np.float64).reshape(-1)
    v0 = float(V[C.sum(1) == 0][0])
    sw = np.sqrt(np.exp(np.asarray(log_weights, dtype=np.float64)))
    return np.asarray(sl.lstsq(sw[:, None] * C.astype(np.float64), sw * (V - v0), lapack_driver="gelsy",
                               check_finite=False)[0], dtype=np.float64)


# ------------------------------------------------------------------------------ shapiq's sample
def ks_sample(n: int, budget: int, seed: int):
    """(coalitions, log_weights) exactly as ``common.build_baseline("KernelSHAP", n, budget, seed)``
    samples them: the harness class, ``pairing_trick=True``, ``random_state=seed``, one
    ``sample(budget)``; log weights = log_kernel(|S|) + log_adjustment(S) as shapiq forms them."""
    import common as C

    ap = C.stable_regression("KernelSHAP")(n, pairing_trick=True, random_state=seed)
    ap._sampler.sample(budget)
    coal = np.array(ap._sampler.coalitions_matrix, dtype=bool)
    lw = ap._init_log_kernel_weights(1)[coal.sum(1)] + np.asarray(ap._sampler.log_sampling_adjustment_weights)
    return coal, np.asarray(lw, dtype=np.float64)


def kadd2_sample(n: int, budget: int, seed: int):
    """(coalitions, log_weights) of the harness's paired kADD-SHAP-2 for (n, budget, seed)."""
    import common as C

    ap = C.stable_regression("kADDSHAP")(n, max_order=2, pairing_trick=True, random_state=seed)
    ap._sampler.sample(budget)
    coal = np.array(ap._sampler.coalitions_matrix, dtype=bool)
    lw = ap._init_log_kernel_weights(1)[coal.sum(1)] + np.asarray(ap._sampler.log_sampling_adjustment_weights)
    return coal, np.asarray(lw, dtype=np.float64)


def complement_paired(coalitions, log_weights) -> bool:
    """True if every coalition other than empty/grand has its complement in the set with the
    same weight (to PAIR_RTOL)."""
    C = np.atleast_2d(np.asarray(coalitions, dtype=bool))
    n = C.shape[1]
    size = C.sum(1)
    keys = {r.tobytes(): i for i, r in enumerate(np.packbits(C, axis=1))}
    comp = np.packbits(~C, axis=1)
    for i in np.flatnonzero((size > 0) & (size < n)):
        j = keys.get(comp[i].tobytes())
        if j is None or abs(log_weights[i] - log_weights[j]) > PAIR_RTOL * max(1.0, abs(log_weights[i])):
            return False
    return True


def kadd2_same(n: int, budget: int, seed: int, ks_coal=None, ks_lw=None) -> int:
    """1 if paired kADD-SHAP-2 and KernelSHAP-stable must give the same Shapley values for
    (n, budget, seed): identical sample (hash), weights equal to 1e-12 relative, every coalition
    paired with its complement at equal weight."""
    if ks_coal is None:
        ks_coal, ks_lw = ks_sample(n, budget, seed)
    kc, kl = kadd2_sample(n, budget, seed)
    if sample_sha1(kc) != sample_sha1(ks_coal):
        return 0
    w1, w2 = np.exp(ks_lw), np.exp(kl)
    if np.max(np.abs(w1 - w2) / np.maximum(np.abs(w2), 1e-300)) > 1e-12:
        return 0
    return int(complement_paired(ks_coal, ks_lw))


def stable_estimate(game, n: int, budget: int, seed: int, info: dict | None = None) -> np.ndarray:
    """KernelSHAP-stable on ``game`` (called once, on shapiq's sample).  Returns phi (n,);
    ``info`` receives the sample hash, the diagnostics and the result object."""
    coal, lw = ks_sample(n, budget, seed)
    vals = np.asarray(game(coal), dtype=np.float64)
    res = solve_stable(coal, lw, vals)
    if info is not None:
        info.update(sample_sha1=sample_sha1(coal), solver=res.tag(), result=res, coalitions=coal, log_weights=lw)
    if not (res.alt_rel <= ALT_TOL):
        import warnings

        warnings.warn(f"solver_disagree: gelsy vs gelsd {res.alt_rel:.2e}", RuntimeWarning, stacklevel=2)
    if not res.separated:
        import warnings

        warnings.warn(f"rank_not_separated: {res.tag()}", RuntimeWarning, stacklevel=2)
    return res.phi


class CaptureGame:
    """Forwards to a game and records every coalition matrix it is asked for (in order)."""

    def __init__(self, game) -> None:
        self.game = game
        self.n = self.n_players = game.n
        self.calls: list[np.ndarray] = []

    def __call__(self, coalitions):
        c = np.atleast_2d(np.asarray(coalitions, dtype=bool))
        self.calls.append(c.copy())
        return self.game(c)


def plain_estimate(game, n: int, budget: int, seed: int, info: dict | None = None) -> np.ndarray:
    """The stored configuration: ``common.build_baseline("KernelSHAP", ...)`` (shapiq's own solve).
    ``info`` receives the hash of the coalitions shapiq handed to the game (one call)."""
    import common as C

    cap = CaptureGame(game)
    phi = C.build_baseline("KernelSHAP", n, budget, seed)(cap)
    if info is not None:
        info["n_game_calls"] = len(cap.calls)
        info["sample_sha1"] = sample_sha1(cap.calls[0]) if len(cap.calls) == 1 else (
            "multi:" + sample_sha1(np.vstack(cap.calls)) if cap.calls else "")
    return phi
