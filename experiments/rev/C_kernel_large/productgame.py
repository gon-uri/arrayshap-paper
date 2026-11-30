"""C1: RBF support-vector machines as weighted sums of product games.

With the fitted scaler (mu, sd), support vectors xi_r (in scaled units), dual coefficients alpha_r,
gamma, output scale s and offset c, the explained output is

    f(z) = c + s * sum_r alpha_r prod_j exp(-gamma (z'_j - xi_rj)^2),     z' = (z - mu) / sd,

and the marginal game over B background rows is a weighted sum of R * B product games

    v(S) = c + sum_p coef_p prod_{j in S} u_pj prod_{j not in S} w_pj,     p = (b, r),
    coef_p = s alpha_r / B,  log u_pj = -gamma (x'_j - xi_rj)^2,  log w_pj = -gamma (b'_j - xi_rj)^2.

Everything here is numpy (float64); no sklearn object is needed once ``svm_params`` has been
saved.  Implementations of the exact Shapley value:

* A (``product_shapley``, q = ceil(n/2) Gauss-Legendre nodes): phi_i(g) = (u_i - w_i)
  Integral_0^1 prod_{j != i} (t u_j + (1 - t) w_j) dt, integrand formed in log space
  (logaddexp), leave-one-out product as exp(total - own term).
* B: the same with q = n nodes (independent rounding).
* C (``esp_shapley_mp``, mpmath, no quadrature): phi_i = (u_i - w_i) sum_k k!(n-1-k)!/n! e_k with
  e_k the elementary-symmetric sums of the mixed products, by the O(n^2) dynamic programme.
* ``product_orders``: order-k parts phi^(k) (k = 1..4) from truncated prefix/suffix products.
"""
from __future__ import annotations

import math

import numpy as np

BATCH_BYTES = 256 * 2 ** 20      # bound on the m x P intermediate of the value function
PAIR_CHUNK = 4096                # pairs per chunk in the exact computations


# =========================================================================== parameters
def svm_params(model, task: str) -> dict:
    """Parameters of E3's svm pipeline (``E3.build_model("svm", task)``, fitted) as plain arrays."""
    if task == "classification":
        pipe, s, c0 = model, 1.0, 0.0
    else:
        pipe = model.regressor_
        tr = model.transformer_
        s, c0 = float(tr.scale_[0]), float(tr.mean_[0])
    sc, est = pipe.named_steps["scale"], pipe.named_steps["model"]
    return dict(mu=np.asarray(sc.mean_, dtype=np.float64), sd=np.asarray(sc.scale_, dtype=np.float64),
                sv=np.asarray(est.support_vectors_, dtype=np.float64),
                alpha=np.asarray(est.dual_coef_, dtype=np.float64).reshape(-1),
                gamma=float(est._gamma), s=s, c=c0 + s * float(np.asarray(est.intercept_).reshape(-1)[0]),
                task=task)


def save_params(path: str, p: dict) -> None:
    import os

    tmp = f"{path}.tmp{os.getpid()}.npz"
    np.savez(tmp, **{k: np.asarray(v) for k, v in p.items()})
    os.replace(tmp, path)


def load_params(path: str) -> dict:
    with np.load(path, allow_pickle=False) as z:
        p = {k: z[k] for k in z.files}
    for k in ("gamma", "s", "c"):
        p[k] = float(p[k])
    p["task"] = str(p["task"])
    return p


def svm_output(p: dict, Z, chunk: int = 64) -> np.ndarray:
    """f(Z) from the parameters (direct squared differences, float64)."""
    Z = np.atleast_2d(np.asarray(Z, dtype=np.float64))
    Zs = (Z - p["mu"]) / p["sd"]
    out = np.empty(len(Zs))
    for s in range(0, len(Zs), chunk):
        d2 = ((Zs[s: s + chunk, None, :] - p["sv"][None, :, :]) ** 2).sum(2)
        out[s: s + chunk] = np.exp(-p["gamma"] * d2) @ p["alpha"]
    return p["c"] + p["s"] * out


# =========================================================================== the game
def game_pairs(p: dict, x, bg):
    """(LU, LW, coef, const): log u and log w of every (b, r) pair (P x n, P = B R), the
    coefficients and the constant c of the game v(S) = c + sum_p coef_p prod_S u_p prod_notS w_p."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    bg = np.atleast_2d(np.asarray(bg, dtype=np.float64))
    xs, bs = (x - p["mu"]) / p["sd"], (bg - p["mu"]) / p["sd"]
    sv, g = p["sv"], p["gamma"]
    B, R, n = len(bs), len(sv), len(xs)
    lu = -g * (xs[None, :] - sv) ** 2                                   # (R, n)
    LW = (-g * (bs[:, None, :] - sv[None, :, :]) ** 2).reshape(B * R, n)
    LU = np.broadcast_to(lu[None], (B, R, n)).reshape(B * R, n)
    coef = np.tile(p["s"] * p["alpha"] / B, B)
    return np.ascontiguousarray(LU), np.ascontiguousarray(LW), coef, float(p["c"])


class ProductGame:
    """v(S) for boolean coalitions (m, n) (or one (n,) row): c + exp(L0 + S D) coef, batched."""

    def __init__(self, LU, LW, coef, const: float, batch_bytes: int = BATCH_BYTES) -> None:
        self.L0 = LW.sum(1)
        self.D = np.ascontiguousarray((LU - LW).T)              # (n, P)
        self.coef, self.const = np.asarray(coef, dtype=np.float64), float(const)
        self.n = self.n_players = LU.shape[1]
        self.batch = max(1, int(batch_bytes // (8 * max(1, LU.shape[0]))))

    @classmethod
    def from_params(cls, p: dict, x, bg, **kw):
        return cls(*game_pairs(p, x, bg), **kw)

    def __call__(self, coalitions) -> np.ndarray:
        c = np.atleast_2d(np.asarray(coalitions, dtype=bool))
        if c.shape[1] != self.n:
            raise ValueError(f"coalitions must have {self.n} columns, got {c.shape[1]}")
        out = np.empty(len(c))
        for s in range(0, len(c), self.batch):
            S = c[s: s + self.batch].astype(np.float64)
            out[s: s + self.batch] = np.exp(self.L0[None, :] + S @ self.D) @ self.coef
        return self.const + out


def fold(LU, LW, coef, free, present):
    """Sub-game on the players ``free``: every other player j is fixed present (``present[j]``,
    factor u_j) or absent (factor w_j); the fixed factors are folded into the coefficients."""
    free = np.asarray(free)
    n = LU.shape[1]
    fixed = np.setdiff1d(np.arange(n), free)
    pres = np.asarray(present, dtype=bool)[fixed]
    logf = LU[:, fixed[pres]].sum(1) + LW[:, fixed[~pres]].sum(1)
    return (np.ascontiguousarray(LU[:, free]), np.ascontiguousarray(LW[:, free]), coef * np.exp(logf))


# =========================================================================== exact values
def gl_nodes(q: int):
    x, w = np.polynomial.legendre.leggauss(q)
    return (x + 1.0) / 2.0, w / 2.0


def _pair_phi_chunk(LU, LW, t, wt):
    """Per-pair Shapley values of the product games in the chunk (pc x n), Implementation A/B."""
    acc = np.zeros_like(LU)
    for tk, wk in zip(t, wt):
        a = np.logaddexp(math.log(tk) + LU, math.log1p(-tk) + LW)
        acc += wk * np.exp(a.sum(1, keepdims=True) - a)
    return (np.exp(LU) - np.exp(LW)) * acc


def product_shapley(LU, LW, coef, q: int | None = None, chunk: int = PAIR_CHUNK):
    """(phi, kappa_vec): phi = sum_p coef_p phi(g_p) with q Gauss-Legendre nodes (default
    ceil(n/2), exact for the degree n - 1 integrand), and the vector sum_p |coef_p| |phi(g_p)|
    (for the cancellation factor kappa = ||kappa_vec|| / ||phi||)."""
    n = LU.shape[1]
    q = int(q or math.ceil(n / 2))
    t, wt = gl_nodes(q)
    phi, kap = np.zeros(n), np.zeros(n)
    for s in range(0, LU.shape[0], chunk):
        pp = _pair_phi_chunk(LU[s: s + chunk], LW[s: s + chunk], t, wt)
        phi += coef[s: s + chunk] @ pp
        kap += np.abs(coef[s: s + chunk]) @ np.abs(pp)
    return phi, kap


def product_shapley_pairs(LU, LW, q: int | None = None) -> np.ndarray:
    """Per-pair Shapley values (P x n) of the product games themselves (coefficient 1)."""
    n = LU.shape[1]
    t, wt = gl_nodes(int(q or math.ceil(n / 2)))
    return _pair_phi_chunk(np.atleast_2d(LU), np.atleast_2d(LW), t, wt)


def esp_shapley_mp(lu, lw, players=None, dps: int = 50):
    """Implementation C: Shapley values of ONE product game in mpmath (``dps`` digits), from
    float64 log u and log w, for the given players (default all).  Returns a float64 array."""
    import mpmath as mp

    n = len(lu)
    players = range(n) if players is None else players
    with mp.workdps(dps):
        u = [mp.exp(mp.mpf(float(a))) for a in lu]
        w = [mp.exp(mp.mpf(float(a))) for a in lw]
        wk = [mp.factorial(k) * mp.factorial(n - 1 - k) / mp.factorial(n) for k in range(n)]
        out = []
        for i in players:
            e = [mp.mpf(1)] + [mp.mpf(0)] * (n - 1)
            deg = 0
            for j in range(n):
                if j == i:
                    continue
                deg += 1
                for k in range(deg, 0, -1):
                    e[k] = e[k] * w[j] + e[k - 1] * u[j]
                e[0] = e[0] * w[j]
            out.append(float((u[i] - w[i]) * mp.fsum(a * b for a, b in zip(wk, e))))
    return np.array(out)


def product_orders(LU, LW, coef, kmax: int = 4, chunk: int = PAIR_CHUNK) -> np.ndarray:
    """phi^(k), k = 1..kmax (kmax x n): the order-k part of the Shapley value,
    phi^(k)_i = sum_{T containing i, |T| = k} m(T)/k with the Harsanyi dividends of the product games,
    m(T) = prod_T (u - w) prod_notT w.  With r = u/w - 1: phi^(k)_i = r_i exp(sum_j log w_j)
    e_{k-1}(r without i) / k, the symmetric sums from prefix and suffix products truncated at
    degree kmax - 1."""
    n = LU.shape[1]
    d = kmax                                        # coefficients 0..kmax-1
    out = np.zeros((kmax, n))
    for s in range(0, LU.shape[0], chunk):
        lu, lw, cf = LU[s: s + chunk], LW[s: s + chunk], coef[s: s + chunk]
        pc = len(lu)
        r = np.expm1(lu - lw)                       # (pc, n)
        base = cf * np.exp(lw.sum(1))               # (pc,)
        pre = np.zeros((n + 1, pc, d))
        pre[0, :, 0] = 1.0
        for j in range(n):
            pre[j + 1] = pre[j]
            pre[j + 1, :, 1:] += r[:, j, None] * pre[j, :, :-1]
        suf = np.zeros((n + 1, pc, d))
        suf[n, :, 0] = 1.0
        for j in range(n - 1, -1, -1):
            suf[j] = suf[j + 1]
            suf[j, :, 1:] += r[:, j, None] * suf[j + 1, :, :-1]
        for i in range(n):
            a, b = pre[i], suf[i + 1]
            for k in range(kmax):                    # coefficient of z^k of a * b
                ek = sum(a[:, l] * b[:, k - l] for l in range(k + 1))
                out[k, i] += np.sum(base * r[:, i] * ek) / (k + 1)
    return out


def order_descriptors(phi, orders) -> dict:
    """``tail_gt1..4`` and ``div_proj_1..4`` with E3's definitions (e3_blackbox.spectrum)."""
    phi = np.asarray(phi, dtype=np.float64)
    nn = max(float(phi @ phi), 1e-300)
    rec = {}
    cum = np.cumsum(orders, axis=0)
    for k in range(1, orders.shape[0] + 1):
        rec[f"div_proj_{k}"] = float(orders[k - 1] @ phi / nn)
        rec[f"tail_gt{k}"] = float(np.sum((phi - cum[k - 1]) ** 2) / nn)
    return rec
