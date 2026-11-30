"""Item J: predictions from closed forms.

Writes ``results/predictions.csv`` and ``results/alias_spectrum.csv`` from the frozen library's
arrays and constants and from the game generator's distributions only: no rule is applied to any
game.

Contents of predictions.csv (columns kind, rule, n, k, g, q, value, exact, note):
* ``constant``: k e(k) for hybrid, simpson_oa, hermite(2,2), k = 1..30 (exact fractions);
* ``nmse_quad_rho0.3``: 0.3^2/(1 + 0.3^2) (k e_Hy(k))^2, the hybrid's approximate nmse from the
  quadrature part alone at rho = 0.3 (* ``threshold_relerr``: relative error per player of G on the threshold residual, exact midpoint
  (hybrid_exactmid, simpson_exactmid) and H(2,2), from exact sums over dividend sizes;
* ``array_ms_flip_one_group``: (8/15)^2 4^(1-k) k sum_w a_w [k C(k,w) + (n-k) C(k,w-1)] (mean over the 5 column seeds, k = 5..12; ``array_rms_flip_one_group`` its square root;
* ``p_group_clean``, ``p_exact_s8``: Monte Carlo over random size-k groups (unflipped arrays, the
  5 column seeds): fraction of groups with a zero array part, and its 8th power (independence
  approximation for s = 8 draws), k = 5, 6;
* ``array_ms_noflip_one_group_mc``: Monte Carlo mean of the unflipped relative array part of one group;
* ``strength5_flipped``: 1 if one flipped array per n has strength 5 (library check), else 0.

alias_spectrum.csv: n, seed, N, w, a_w (exact: MacWilliams identity on the distance distribution,
as ``designs.array_strength``), nz_w (fraction of w-subsets with c_A(W) != 0: exact when
C(n, w) <= 4000, else Monte Carlo; descriptive only) and the number of subsets used.
"""
from __future__ import annotations

import argparse
import os
import sys
from fractions import Fraction
from math import comb

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
if REV not in sys.path:
    sys.path.insert(0, REV)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import shared._paths  # noqa: E402,F401  (frozen library and experiments/ on sys.path)

import games as G  # noqa: E402

RESULTS = os.path.join(HERE, "results")
PRED = os.path.join(RESULTS, "predictions.csv")
ALIAS = os.path.join(RESULTS, "alias_spectrum.csv")
SEEDS = range(5)
W_LEVELS = range(1, 14)
MC_SEED = 20261114_7


def e_rule(rule: str, k: int) -> Fraction:
    from shapcub import theory

    if rule == "hybrid":
        return theory.quadrature_error_constant(theory.HYBRID_CONDITIONS, k)
    if rule == "simpson_oa":
        return theory.quadrature_error_constant(theory.SIMPSON_CONDITIONS, k)
    if rule == "hermite(2,2)":
        return theory.error_constant(2, 2, k)
    raise ValueError(rule)


def threshold_relerr(rule: str, g: int, q: int) -> Fraction:
    """g * sum_{t=q}^{g} C(g-1, t-1) m_t e(t): relative error per player of G (phi_i = 1/g)."""
    return g * sum(Fraction(comb(g - 1, t - 1)) * G.thr_dividend(t, q) * e_rule(rule, t) for t in range(q, g + 1))


def array_for(n: int, seed: int) -> np.ndarray:
    from shapcub import designs

    return np.ascontiguousarray(designs.assign_columns(n, None, seed), dtype=bool)


def alias_a(A: np.ndarray, ws) -> dict:
    """a_w = mean over w-subsets W of c_A(W)^2, exact, from the distance distribution."""
    from shapcub import designs

    N, n = A.shape
    hist = [int(h) for h in designs._distance_histogram(A)]
    out = {}
    for w in ws:
        if w > n:
            continue
        tot = sum(h * designs._krawtchouk(n, w, d) for d, h in enumerate(hist) if h)
        out[w] = float(Fraction(tot, N * N * comb(n, w)))
    return out


def nz_fraction(A: np.ndarray, w: int, rng, max_exact: int = 4000, n_mc: int = 2000):
    """(fraction of w-subsets with c_A(W) != 0, method, subsets used)."""
    from itertools import combinations

    N, n = A.shape
    Z = np.where(A, 1, -1).astype(np.int8)
    total = comb(n, w)
    if total <= max_exact:
        Ws = np.array(list(combinations(range(n), w)), dtype=np.int64)
        how = "exact"
    else:
        Ws = np.array([np.sort(rng.choice(n, size=w, replace=False)) for _ in range(n_mc)], dtype=np.int64)
        how = "mc"
    nz = 0
    step = max(1, 2_000_000 // (N * w))
    for a in range(0, len(Ws), step):
        prod = Z[:, Ws[a:a + step]].astype(np.int32).prod(axis=2)    # (N, b)
        nz += int(np.count_nonzero(prod.sum(axis=0)))
    return nz / len(Ws), how, len(Ws)


def group_array_part(A: np.ndarray, T) -> np.ndarray:
    """Unflipped array part (mid - Bz) * 8/15 of the dividend x_T (m = 1), for every player:
    i in T: (8/15) 2 (f(T) - 2^-k); i not in T: (8/15) 2 (2 f(T+i) - f(T)), f = row fraction."""
    N, n = A.shape
    k = len(T)
    contain = A[:, list(T)].all(axis=1)
    fT = contain.sum() / N
    fTi = A[contain].sum(axis=0) / N
    out = (8.0 / 15.0) * 2.0 * (2.0 * fTi - fT)
    out[list(T)] = (8.0 / 15.0) * 2.0 * (fT - 2.0 ** (-k))
    return out


def predicted_flip_ms(a: dict, n: int, k: int) -> float:
    s = sum(a.get(w, 0.0) * (k * comb(k, w) + (n - k) * comb(k, w - 1)) for w in range(6, k + 2) if w % 2 == 0)
    return (8.0 / 15.0) ** 2 * 4.0 ** (1 - k) * k * s


def build(quick: bool = False):
    import pandas as pd

    rng = np.random.default_rng(MC_SEED)
    pred, alias = [], []
    for rule in ("hybrid", "simpson_oa", "hermite(2,2)"):
        for k in range(1, 31):
            v = k * e_rule(rule, k)
            pred.append(dict(kind="constant", rule=rule, n=np.nan, k=k, g=np.nan, q=np.nan, value=float(v),
                             exact=str(v), note="k e(k)"))
    f = 0.3 ** 2 / (1 + 0.3 ** 2)
    for k in G.ORDER_LEVELS:
        v = f * float(k * e_rule("hybrid", k)) ** 2
        pred.append(dict(kind="nmse_quad_rho0.3", rule="hybrid", n=np.nan, k=k, g=np.nan, q=np.nan, value=v,
                         exact="", note="0.09/1.09 (k e_Hy(k))^2; quadrature part only, any n"))
    for n in G.NS:
        for c in G.cells(n):
            if c.sweep != "J_threshold" or c.rho != 0.3:
                continue
            g, q = G.resolve_g(c, n), G.resolve_q(c, n)
            for rule in ("hybrid", "simpson_oa", "hermite(2,2)"):
                v = threshold_relerr(rule, g, q)
                pred.append(dict(kind="threshold_relerr", rule=rule + ("_exactmid" if rule != "hermite(2,2)" else ""),
                                 n=n, k=np.nan, g=g, q=q, value=float(v), exact=str(v) if len(str(v)) < 200 else "",
                                 note="relative error per player of G on the residual"))
    for n in G.NS:
        a_by_seed = {}
        p_clean = {5: [], 6: []}
        ms_mc = {5: [], 6: []}
        for seed in SEEDS:
            A = array_for(n, seed)
            N = A.shape[0]
            a = alias_a(A, W_LEVELS)
            a_by_seed[seed] = a
            for w in (6, 8, 10, 12):
                if quick and w > 6:
                    continue
                nzf, how, cnt = nz_fraction(A, w, rng, n_mc=2000 if N <= 4096 else 300)
                alias.append(dict(n=n, seed=seed, N=N, w=w, a_w=a.get(w, np.nan), nz_w=nzf, nz_method=how,
                                  nz_subsets=cnt))
            for w in (5, 7, 9, 11):
                alias.append(dict(n=n, seed=seed, N=N, w=w, a_w=a.get(w, np.nan), nz_w=np.nan, nz_method="",
                                  nz_subsets=0))
            n_groups = (200 if quick else (2000 if N <= 4096 else 1000))
            for k in (5, 6):
                clean, ms = 0, 0.0
                for _ in range(n_groups):
                    T = tuple(sorted(rng.choice(n, size=k, replace=False).tolist()))
                    Av = group_array_part(A, T)
                    clean += int(np.max(np.abs(Av)) < 1e-12)
                    ms += float(Av @ Av) * k
                p_clean[k].append(clean / n_groups)
                ms_mc[k].append(ms / n_groups)
        for k in range(5, 13):
            ms = float(np.mean([predicted_flip_ms(a_by_seed[s], n, k) for s in SEEDS]))
            pred.append(dict(kind="array_ms_flip_one_group", rule="hybrid", n=n, k=k, g=np.nan, q=np.nan, value=ms,
                             exact="", note="E over flips, columns (5 seeds) and random size-k groups of ||A||^2/||phi(x_T)||^2"))
            pred.append(dict(kind="array_rms_flip_one_group", rule="hybrid", n=n, k=k, g=np.nan, q=np.nan,
                             value=float(np.sqrt(ms)), exact="", note="sqrt of array_ms_flip_one_group"))
        for k in (5, 6):
            pc = float(np.mean(p_clean[k]))
            pred.append(dict(kind="p_group_clean", rule="hybrid", n=n, k=k, g=np.nan, q=np.nan, value=pc, exact="",
                             note="MC: fraction of random size-k groups with zero unflipped array part (5 seeds)"))
            pred.append(dict(kind="p_exact_s8", rule="hybrid", n=n, k=k, g=np.nan, q=np.nan,
                             value=float(np.mean([p ** 8 for p in p_clean[k]])), exact="",
                             note="independence approximation: mean over seeds of p_group_clean^8"))
            pred.append(dict(kind="array_ms_noflip_one_group_mc", rule="hybrid", n=n, k=k, g=np.nan, q=np.nan,
                             value=float(np.mean(ms_mc[k])), exact="", note="MC, unflipped arrays"))
        pred.append(dict(kind="strength5_flipped", rule="hybrid", n=n, k=np.nan, g=np.nan, q=np.nan,
                         value=float(strength5_flipped(n, rng)), exact="", note=STRENGTH_NOTE))
    return pd.DataFrame(pred), pd.DataFrame(alias)


STRENGTH_NOTE = ("n <= 33: designs.array_strength(A ^ F, 5) of one flipped seed-0 array; n >= 64: the "
                 "distance distribution of A ^ F equals that of A (XOR by a constant keeps distances), and "
                 "its Krawtchouk sums for w = 1..5 vanish, plus c_{A^F}(W) = 0 on 2000 random W, |W| <= 5")


def strength5_flipped(n: int, rng) -> bool:
    from shapcub import designs

    A = array_for(n, 0)
    F = rng.integers(0, 2, size=n).astype(bool)
    AF = A ^ F[None, :]
    if n <= 33:
        return designs.array_strength(AF, 5) >= 5
    a = alias_a(A, range(1, 6))
    if any(abs(a[w]) > 0 for w in range(1, 6)):
        return False
    Z = np.where(AF, 1, -1).astype(np.int32)
    for _ in range(2000):
        w = int(rng.integers(1, 6))
        W = rng.choice(n, size=w, replace=False)
        if Z[:, W].prod(axis=1).sum() != 0:
            return False
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    pred, alias = build()
    for df, path in ((pred, PRED), (alias, ALIAS)):
        tmp = path + ".tmp"
        df.to_csv(tmp, index=False, float_format="%.12g")
        os.replace(tmp, path)
    print(f"wrote {os.path.relpath(PRED, HERE)} ({len(pred)} rows), {os.path.relpath(ALIAS, HERE)} ({len(alias)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
