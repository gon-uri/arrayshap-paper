"""Numerical check of the closed forms of the squared weight norms of the rules.

For every rule, every n and every column seed in the lists below the script

  1. assembles the weight matrix W (players x distinct coalitions) of the rule from the frozen
     library copy (``experiments/vendor/shapcub``): end-layer class weights
     (``theory._end_class_weights``), array rows (``designs.assign_columns``), the union of
     coalitions (``designs.unique_coalitions``) and, for FFD-RD, ``designs.ffd_recursive_design``;
  2. assembles the end-layer weights a second time from the explicit table
     (Lemma 1), independently of ``theory._end_class_weights``, and compares the two;
  3. checks that W reproduces the output of the rule itself (called through
     ``common.build_rule``, as in E2 and E3) on random coalition values, and that the rule asks
     for exactly the coalitions that index W;
  4. for small n, extracts W a third time by probing the rule with unit games (one call per
     coalition), with no use of the assembled weights;
  5. compares, for every player, ||w^i||_2^2 with the closed form (exact rational arithmetic),
     and also ||w^i||_1, the inner products <w^i, w^j> and ``theory.weight_norm``.

Run from anywhere:

    python check_weights.py            # full table, about one minute, < 1 GB
    python check_weights.py --quick    # n <= 16 only, a few seconds

Outputs (next to this script): ``weights_table.md``, ``weights_table.csv`` (one row per rule, n, seed) and ``overlap_census.csv`` (which array rows
are also end-layer coalitions, for every seed used by E2 and E3).  Exit status 1 if any check
fails.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys
from fractions import Fraction
from math import comb

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXPERIMENTS = os.path.normpath(os.path.join(HERE, "..", ".."))
VENDOR = os.path.join(EXPERIMENTS, "vendor")
sys.path.insert(0, EXPERIMENTS)
sys.path.insert(0, VENDOR)

import common as C  # noqa: E402  (experiments/common.py, read-only)
import shapcub  # noqa: E402  (frozen copy)
from shapcub import designs, theory  # noqa: E402

VENDOR_SHA256 = "af742c1644a51ec9"      # content hash of the frozen copy (as in e3_blackbox.py)
N_FULL = [8, 12, 13, 14, 15, 16, 17, 20, 30, 33, 50, 64, 79, 101, 128]
N_QUICK = [8, 12, 13, 14, 15, 16]
SEEDS = [None, 0, 1, 2]                 # None = first n columns; integers as in E2 / E3 (seed = instance)
PROBE_MAX_N = 13                        # unit-game extraction of W for n up to this
CENSUS_N = [12, 13, 14, 15, 16, 30, 79, 101]   # the sizes of E2 / E3 at which the hybrid ran
CENSUS_SEEDS = range(30)
TOL_REL = 1e-10                         # closed form against assembled weights
TOL_RULE = 1e-9                         # W @ values against the rule's own output (relative)

# quadrature coefficients: (c0 bottom, c1 bottom, c0 top, c1 top, c_mid)
COEF = {
    "hermite(1,1)": (Fraction(1, 2), Fraction(0), Fraction(1, 2), Fraction(0), Fraction(0)),
    "hermite(2,1)": (Fraction(2, 3), Fraction(1, 6), Fraction(1, 3), Fraction(0), Fraction(0)),
    "hermite(2,2)": (Fraction(1, 2), Fraction(1, 12), Fraction(1, 2), Fraction(1, 12), Fraction(0)),
    "simpson_oa": (Fraction(1, 6), Fraction(0), Fraction(1, 6), Fraction(0), Fraction(2, 3)),
    "hybrid": (Fraction(7, 30), Fraction(1, 60), Fraction(7, 30), Fraction(1, 60), Fraction(8, 15)),
}
RULES = ["hermite(1,1)", "hermite(2,1)", "hermite(2,2)", "hermite(3,2)", "simpson_oa", "hybrid", "ffd_rd"]


# ----------------------------------------------------------------------------- frozen copy
def vendor_sha256() -> str:
    h = hashlib.sha256()
    d = os.path.join(VENDOR, "shapcub")
    for f in sorted(os.listdir(d)):
        if f.endswith(".py"):
            h.update(f.encode() + b"\0")
            h.update(open(os.path.join(d, f), "rb").read())
    return h.hexdigest()[:16]


# ----------------------------------------------------------------------------- closed forms
def closed_l2sq_hermite(rule: str, n: int) -> Fraction:
    """Squared weight norm of the end-layer rule (closed form)."""
    if rule == "hermite(1,1)":
        return Fraction(1)
    if rule == "hermite(2,1)":
        return Fraction(n * n - 9 * n + 28, 18)
    if rule == "hermite(2,2)":
        return Fraction(n * n - 13 * n + 48, 36)
    if rule == "hermite(3,2)":
        return Fraction(n**4 - 20 * n**3 + 193 * n**2 - 1066 * n + 2764, 1800)
    raise ValueError(rule)


def exact_hermite_check(n_lo: int = 6, n_hi: int = 59) -> int:
    """Number of (rule, n) with n_lo <= n <= n_hi at which the closed form of Proposition 1 differs,
    in exact rational arithmetic, from the norm of the library's class weights (0 = all agree)."""
    bad = 0
    for rule in ("hermite(1,1)", "hermite(2,1)", "hermite(2,2)", "hermite(3,2)"):
        a, b = (int(c) for c in rule[8:-1].split(","))
        alpha, beta = theory.hermite_weights(a, b)
        for n in range(max(n_lo, a + b + 1), n_hi + 1):
            Wc = theory._end_class_weights(n, alpha, beta)
            exact = sum((comb(n - 1, k - 1) if inside else comb(n - 1, k)) * w * w for (k, inside), w in Wc.items())
            bad += exact != closed_l2sq_hermite(rule, n)
    return bad


def closed_l2sq_midpoint(rule: str, n: int, N: int, sum_mu_sq: int, a_i: int, b_i: int) -> Fraction:
    """Squared weight norm of an array rule, general form (any array, with repeated rows and overlaps)."""
    c0, c1, _, _, cm = COEF[rule]
    alpha = c0 - (n - 1) * c1
    u = 2 * cm / N
    return 4 * alpha**2 + 4 * (n - 1) * c1**2 + u**2 * sum_mu_sq + 2 * u * (alpha * a_i + c1 * b_i)


def closed_l2sq_generic(rule: str, n: int, N: int) -> Fraction:
    """Corollary 3: array with distinct rows, containing the empty and the grand coalition once
    and no other coalition of size <= 2 or >= n - 2."""
    if rule == "simpson_oa":
        return Fraction(1, 9) + Fraction(8, 3 * N)
    if rule == "hybrid":
        return Fraction(n * n - 29 * n + 224, 900) + Fraction(16 * (31 - n), 225 * N)
    raise ValueError(rule)


def closed_gram_generic(rule: str, n: int, N: int) -> Fraction:
    """<w^i, w^j>, i != j (Proposition 5); for the array rules: generic array of strength >= 2."""
    if rule == "hermite(1,1)":
        return Fraction(1, 2)
    if rule == "hermite(2,1)":
        return Fraction(n * n - 7 * n + 18, 36)
    if rule == "hermite(2,2)":
        return Fraction(n * n - 11 * n + 34, 72)
    if rule == "simpson_oa":
        return Fraction(1, 18) + Fraction(8, 9 * N)
    if rule == "hybrid":
        return Fraction(n * n - 27 * n + 194, 1800) + Fraction(16 * (15 - n), 225 * N)
    raise ValueError(rule)


def closed_l1_generic(rule: str, n: int, N: int) -> Fraction | None:
    """||w^i||_1 (Proposition 6)."""
    if rule == "hermite(1,1)":
        return Fraction(2)
    if rule == "hermite(2,1)":
        return Fraction(2 * n - 4, 3) if n >= 5 else None
    if rule == "hermite(2,2)":
        return Fraction(2 * n - 8, 3) if n >= 7 else None
    if rule == "simpson_oa":
        return Fraction(2)
    if rule == "hybrid":
        if n <= 15:
            return Fraction(2)
        return Fraction(2 * n, 15) - Fraction(64, 15 * N) if (n - 15) * N >= 64 else None
    return None


def closed_l2sq_hybrid_replicated(n: int, N: int, r: int) -> Fraction:
    """Proposition 7: generic array; the 2n + 2 coalitions of size 0, 1, n-1, n are evaluated r
    times each and averaged, every other coalition once."""
    head = (Fraction((n - 15) ** 2, 900) + Fraction(n - 1, 1800) + Fraction(16 * (15 - n), 225 * N)
            + Fraction(512, 225 * N * N))
    return head / r + Fraction(n - 1, 1800) + Fraction(256, 225 * N) - Fraction(512, 225 * N * N)


def replication_factor(n: int, m: int) -> int:
    """The replication number fixed: at most 10% more evaluations."""
    return 1 + (m // 10) // (2 * n + 2)


def closed_l2sq_ffd(n: int) -> Fraction:
    """Proposition 4: 1/9 + 8 / (9 * 2^h), h = least integer with 2^h + 1 >= n."""
    h = 0
    while (1 << h) + 1 < n:
        h += 1
    return Fraction(1, 9) + Fraction(8, 9 * (1 << h))


# ----------------------------------------------------------------------------- weights
def keys_of(rows: np.ndarray) -> list[bytes]:
    return [r.tobytes() for r in np.packbits(np.ascontiguousarray(rows, dtype=bool), axis=1)]


def end_weights_library(n: int, rows: np.ndarray, alpha, beta) -> np.ndarray:
    """(n, len(rows)) weights of sum_k alpha_k g^(k)(0) + sum_k beta_k g^(k)(1) from the library's
    class weights (weight by (|S|, i in S))."""
    Wc = theory._end_class_weights(n, alpha, beta)
    size = rows.sum(1)
    w_in = np.array([float(Wc.get((int(k), True), 0)) for k in size])
    w_out = np.array([float(Wc.get((int(k), False), 0)) for k in size])
    return np.where(rows.T, w_in[None, :], w_out[None, :])


def end_weights_explicit(n: int, rows: np.ndarray, c0b, c1b, c0t, c1t) -> np.ndarray:
    """The table of Lemma 1, written out; n >= 5."""
    ab, at = float(c0b - (n - 1) * c1b), float(c0t - (n - 1) * c1t)
    c1b, c1t = float(c1b), float(c1t)
    size = rows.sum(1)
    W = np.zeros((n, len(rows)))
    inside = rows.T
    for k, w_in, w_out in ((0, 0.0, -ab), (1, ab, -c1b), (2, c1b, 0.0),
                           (n, at, 0.0), (n - 1, c1t, -at), (n - 2, 0.0, -c1t)):
        sel = size == k
        W[:, sel] = np.where(inside[:, sel], w_in, w_out)
    return W


def assemble(rule: str, n: int, seed):
    """Distinct coalitions E (bool, (m, n)), weight matrix W ((n, m)) and, for the array rules,
    the array A.  The order of E is the order in which the rule itself forms the union."""
    if rule.startswith("hermite"):
        a, b = (int(c) for c in rule[8:-1].split(","))
        E = designs.end_layers(n, a, b)
        alpha, beta = theory.hermite_weights(a, b)
        return E, end_weights_library(n, E, alpha, beta), None
    if rule in ("simpson_oa", "hybrid"):
        c0b, c1b, c0t, c1t, cm = COEF[rule]
        depth = 1 if rule == "simpson_oa" else 2
        D = designs.end_layers(n, depth, depth)
        A = designs.assign_columns(n, None, seed)
        E, inverse = designs.unique_coalitions(np.vstack([D, A]))
        alpha = (c0b,) if depth == 1 else (c0b, c1b)
        beta = (c0t,) if depth == 1 else (c0t, -c1t)
        W = np.zeros((n, len(E)))
        W[:, inverse[: len(D)]] = end_weights_library(n, D, alpha, beta)
        u = float(2 * cm) / len(A)
        chi = 2.0 * A.T - 1.0                                    # (n, N)
        for i in range(n):
            np.add.at(W[i], inverse[len(D):], u * chi[i])        # repeated rows add up
        return E, W, A
    if rule == "ffd_rd":
        design = designs.ffd_recursive_design(n, seed)
        stacked = design.stacked()
        R = design.n_runs
        blocks = np.vstack([np.zeros((1, n), bool), np.ones((1, n), bool), stacked.reshape(-1, n)])
        E, inverse = designs.unique_coalitions(blocks)
        inv = inverse[2:].reshape(n, R)
        W = np.zeros((n, len(E)))
        for i in range(n):
            np.add.at(W[i], inv[i], design.weights)
        return E, W, None
    raise ValueError(rule)


class TableGame:
    """Game given by values on a fixed list of coalitions; any other coalition is an error."""

    def __init__(self, E: np.ndarray, values: np.ndarray) -> None:
        self.n = self.n_players = E.shape[1]
        self.index = {k: j for j, k in enumerate(keys_of(E))}
        self.values = values
        self.asked: set[int] = set()

    def __call__(self, coalitions) -> np.ndarray:
        c = np.atleast_2d(np.asarray(coalitions, dtype=bool))
        idx = [self.index[k] for k in keys_of(c)]
        self.asked.update(idx)
        return self.values[idx]


def rule_reproduction(rule: str, n: int, seed, E: np.ndarray, W: np.ndarray, rng) -> tuple[float, bool]:
    """max relative deviation of W @ values from the rule's output, over 3 random value vectors;
    and whether the rule asked for exactly the coalitions E."""
    fn = C.build_rule(rule, n, seed)
    worst, exact_set = 0.0, True
    for _ in range(3):
        vals = rng.standard_normal(len(E))
        game = TableGame(E, vals)
        est = np.asarray(fn(game), dtype=float)
        ref = W @ vals
        scale = np.abs(W) @ np.abs(vals)                 # rounding scale of each player's sum
        worst = max(worst, float(np.max(np.abs(est - ref) / scale)))
        exact_set &= len(game.asked) == len(E)
    return worst, bool(exact_set)


def probe_weights(rule: str, n: int, seed, E: np.ndarray) -> np.ndarray:
    """W extracted from the rule alone: column k is the rule's output on the unit game of E[k]."""
    fn = C.build_rule(rule, n, seed)
    W = np.zeros((n, len(E)))
    for k in range(len(E)):
        vals = np.zeros(len(E))
        vals[k] = 1.0
        W[:, k] = fn(TableGame(E, vals))
    return W


def overlap_counts(n: int, A: np.ndarray):
    """Multiplicities and overlap counts of the array with the end layers (Theorem 2).

    Returns N, sum of squared multiplicities, a (n,), b (n,), the histogram m_k of row sizes for
    k in {0, 1, 2, n-2, n-1, n}."""
    rows, inverse = designs.unique_coalitions(A)
    mult = np.bincount(inverse, minlength=len(rows))
    size = rows.sum(1)
    a = np.zeros(n, dtype=np.int64)
    b = np.zeros(n, dtype=np.int64)
    for k in (0, n):
        a += int(mult[size == k].sum())
    for k, inside_a in ((1, True), (n - 1, False)):
        sel = size == k
        for r, m in zip(rows[sel], mult[sel]):
            hit = r if inside_a else ~r               # {i} or N minus i: player i gets alpha
            a += m * hit
            b += m * ~hit
    for k, inside_b in ((2, True), (n - 2, False)):
        sel = size == k
        for r, m in zip(rows[sel], mult[sel]):
            b += m * (r if inside_b else ~r)          # {i,j} or N minus {i,j}
    hist = {k: int(mult[size == k].sum()) for k in (0, 1, 2, n - 2, n - 1, n)}
    return len(A), int(np.sum(mult.astype(np.int64) ** 2)), a, b, hist


# ----------------------------------------------------------------------------- one case
def check_case(rule: str, n: int, seed, rng) -> dict:
    E, W, A = assemble(rule, n, seed)
    l2 = np.sum(W * W, axis=1)
    l1 = np.sum(np.abs(W), axis=1)
    out = dict(rule=rule, n=n, seed="none" if seed is None else seed, n_coalitions=len(E),
               count_library=C.rule_count(rule, n, seed), l2sq_min=float(l2.min()), l2sq_max=float(l2.max()),
               l1_min=float(l1.min()), l1_max=float(l1.max()), frob_sq=float(l2.sum()))
    ok = out["n_coalitions"] == out["count_library"]

    # (2) explicit table of Lemma 1 against the library's class weights
    if rule in COEF and n >= 5:
        c0b, c1b, c0t, c1t, cm = COEF[rule]
        D = designs.end_layers(n, 2, 2)
        alpha = (c0b, c1b) if c1b else (c0b,)
        beta = (c0t, -c1t) if c1t else (c0t,)
        d = np.abs(end_weights_explicit(n, D, c0b, c1b, c0t, c1t) - end_weights_library(n, D, alpha, beta)).max()
        out["explicit_vs_library"] = float(d)
        ok &= d < 1e-12

    # (3) the rule itself on random values
    dev, same_set = rule_reproduction(rule, n, seed, E, W, rng)
    out["rule_dev"], out["rule_same_coalitions"] = dev, same_set
    ok &= dev < TOL_RULE and same_set

    # (4) unit-game extraction for small n
    if n <= PROBE_MAX_N:
        d = float(np.abs(probe_weights(rule, n, seed, E) - W).max())
        out["probe_dev"] = d
        ok &= d < 1e-12

    # (5) closed forms
    N = len(A) if A is not None else 0
    generic = False
    if rule.startswith("hermite"):
        cf = np.full(n, float(closed_l2sq_hermite(rule, n)))
        out["closed_form"] = str(closed_l2sq_hermite(rule, n))
    elif rule == "ffd_rd":
        cf = np.full(n, float(closed_l2sq_ffd(n)))
        out["closed_form"] = str(closed_l2sq_ffd(n))
    else:
        N, smu, a, b, hist = overlap_counts(n, A)
        cf = np.array([float(closed_l2sq_midpoint(rule, n, N, smu, int(a[i]), int(b[i]))) for i in range(n)])
        extra = hist[1] + hist[n - 1]       # Simpson: only sizes 0, 1, n-1, n carry end weights
        if rule == "hybrid":
            extra += hist[2] + hist[n - 2]
        generic = smu == N and hist[0] == 1 and hist[n] == 1 and extra == 0
        out.update(array_rows=N, distinct_rows=bool(smu == N), m0=hist[0], m1=hist[1], m2=hist[2],
                   mn2=hist[n - 2], mn1=hist[n - 1], mn=hist[n], generic=generic,
                   a_min=int(a.min()), a_max=int(a.max()), b_min=int(b.min()), b_max=int(b.max()))
        if generic:
            g = closed_l2sq_generic(rule, n, N)
            out["closed_form"] = str(g)
            ok &= abs(float(g) - cf[0]) <= TOL_REL * cf[0] and np.ptp(cf) <= TOL_REL * cf[0]
            if rule == "hybrid":
                size = E.sum(1)
                extreme = np.isin(size, (0, 1, n - 1, n))
                worst = 0.0
                for r in sorted({2, 5, replication_factor(n, len(E))}):
                    num = np.sum(W * W / np.where(extreme, r, 1)[None, :], axis=1)
                    c = float(closed_l2sq_hybrid_replicated(n, N, r))
                    worst = max(worst, float(np.max(np.abs(num - c)) / c))
                out["replication_rel_dev"] = worst
                out["rep_r"] = replication_factor(n, len(E))
                out["rep_l2sq"] = float(closed_l2sq_hybrid_replicated(n, N, out["rep_r"]))
                out["rep_floor"] = float(Fraction(n - 1, 1800) + Fraction(256, 225 * N) - Fraction(512, 225 * N * N))
                ok &= worst < TOL_REL
        else:
            out["closed_form"] = "general form (overlaps)"
    rel = float(np.max(np.abs(l2 - cf) / cf))
    out["closed_min"], out["closed_max"], out["l2sq_rel_dev"] = float(cf.min()), float(cf.max()), rel
    ok &= rel < TOL_REL

    # library's own norm (player 0)
    params = {}
    if rule.startswith("hermite"):
        a_, b_ = (int(c) for c in rule[8:-1].split(","))
        lib = theory.weight_norm("hermite", n, a=a_, b=b_) ** 2
    else:
        lib = theory.weight_norm(rule, n, player=0, seed=seed) ** 2
    out["library_norm_rel_dev"] = float(abs(lib - l2[0]) / l2[0])
    ok &= out["library_norm_rel_dev"] < 1e-9

    # l1 norm and Gram matrix (closed forms only in the generic case)
    is_generic = generic or rule.startswith("hermite")
    if is_generic and rule != "hermite(3,2)":
        c = closed_l1_generic(rule, n, N)
        if c is not None:
            out["l1_rel_dev"] = float(np.max(np.abs(l1 - float(c))) / float(c))
            ok &= out["l1_rel_dev"] < TOL_REL
        G = W @ W.T
        off = G[~np.eye(n, dtype=bool)]
        g = float(closed_gram_generic(rule, n, N))
        out["gram_offdiag"] = g
        out["gram_rel_dev"] = float(np.max(np.abs(off - g)) / max(abs(g), 1e-300))
        ok &= float(np.max(np.abs(off - g))) < 1e-10 * max(1.0, float(l2.max()))
    elif rule == "ffd_rd":
        G = W @ W.T
        off = G[~np.eye(n, dtype=bool)]
        out["gram_offdiag_min"], out["gram_offdiag_max"] = float(off.min()), float(off.max())
    out["ok"] = bool(ok)
    return out


def census(ns, seeds) -> list[dict]:
    """Overlaps of the array with D(2,2) for every (n, seed) of E2 / E3, and the resulting range
    of the hybrid's and Simpson's squared weight norm over players and seeds."""
    rows = []
    for n in ns:
        for seed in seeds:
            A = designs.assign_columns(n, None, seed)
            N, smu, a, b, hist = overlap_counts(n, A)
            hy = [float(closed_l2sq_midpoint("hybrid", n, N, smu, int(a[i]), int(b[i]))) for i in range(n)]
            rows.append(dict(n=n, seed=seed, array_rows=N, distinct_rows=bool(smu == N), m0=hist[0], m1=hist[1],
                             m2=hist[2], mn2=hist[n - 2], mn1=hist[n - 1], mn=hist[n],
                             hybrid_count=theory.n_evaluations("hybrid", n, seed=seed),
                             hybrid_l2sq_min=min(hy), hybrid_l2sq_mean=float(np.mean(hy)), hybrid_l2sq_max=max(hy),
                             hybrid_generic=float(closed_l2sq_generic("hybrid", n, N))))
    return rows


def is_generic(n: int, A: np.ndarray) -> bool:
    N, smu, _, _, hist = overlap_counts(n, A)
    return bool(smu == N and hist[0] == 1 and hist[n] == 1 and hist[1] + hist[2] + hist[n - 2] + hist[n - 1] == 0)


def generic_census(n_max: int) -> list[tuple[int, str]]:
    """(n, seed) with a non-generic library array, n = 6..n_max, seeds none and 0."""
    return [(n, "none" if seed is None else str(seed)) for n in range(6, n_max + 1) for seed in (None, 0)
            if not is_generic(n, designs.assign_columns(n, None, seed))]


def thresholds() -> dict:
    """Consequences of the generic closed forms with the library's array sizes N5(n), n = 10..512."""
    ns = range(10, 513)
    hy = {n: closed_l2sq_generic("hybrid", n, designs.oa_strength5_rows(n)) for n in ns}
    si = {n: closed_l2sq_generic("simpson_oa", n, designs.oa_strength5_rows(n)) for n in ns}
    ratio = {n: closed_l2sq_hermite("hermite(2,2)", n) / hy[n] for n in ns}
    below = lambda cond: [n for n in ns if cond(n)]                                   # noqa: E731
    r_min = min((ratio[n], n) for n in ns if n >= 12)
    r_max = max((ratio[n], n) for n in ns)
    return dict(argmin=min(ns, key=lambda n: hy[n]), min_value=float(min(hy.values())),
                below_one=below(lambda n: hy[n] < 1), below_simpson=below(lambda n: hy[n] < si[n]),
                below_ffd=below(lambda n: hy[n] < closed_l2sq_ffd(n)),
                ratio_gt25=below(lambda n: ratio[n] > 25), ratio_min=(float(r_min[0]), r_min[1]),
                ratio_max=(float(r_max[0]), r_max[1]),
                ratio_small={n: float(ratio[n]) for n in (10, 11, 12)})


def span(xs: list[int]) -> str:
    """'a..b' if xs is a run of consecutive integers, else the list."""
    return f"{xs[0]}..{xs[-1]}" if xs and xs == list(range(xs[0], xs[-1] + 1)) else str(xs)


# ----------------------------------------------------------------------------- report
def fmt(x, digits=6) -> str:
    return f"{x:.{digits}g}"


def write_csv(path: str, rows: list[dict]) -> None:
    cols: list[str] = []
    for r in rows:
        cols += [c for c in r if c not in cols]
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def markdown(rows: list[dict], cens: list[dict], ns: list[int], nongeneric=None, thr=None) -> str:
    L = []
    L.append("<!-- generated by check_weights.py; do not edit by hand -->\n")
    L.append("### Table A. Squared weight norm per player: closed form against the assembled weights\n")
    L.append("Seed 0 (the column assignment of instance 0 in E2 and E3; FFD-RD: the permuted design). "
             "`min..max` is over players.  `dev` = largest relative deviation between the closed form and the "
             "assembled weights over players and over the seeds none, 0, 1, 2; `rule` = largest relative "
             "deviation between `W @ values` and the rule's own output on random values (same seeds).\n")
    L.append("| n | rule | coalitions | array rows | closed form | value (closed) | assembled min..max | dev | rule |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for n in ns:
        for rule in RULES:
            sel = [r for r in rows if r["n"] == n and r["rule"] == rule]
            if not sel:
                continue
            r0 = next((r for r in sel if r["seed"] == 0), sel[0])
            dev = max(r["l2sq_rel_dev"] for r in sel)
            rdev = max(r["rule_dev"] for r in sel)
            closed = r0["closed_form"]
            val = fmt(r0["closed_min"]) if abs(r0["closed_max"] - r0["closed_min"]) < 1e-12 * r0["closed_max"] \
                else f"{fmt(r0['closed_min'])}..{fmt(r0['closed_max'])}"
            asm = fmt(r0["l2sq_min"]) if abs(r0["l2sq_max"] - r0["l2sq_min"]) < 1e-12 * r0["l2sq_max"] \
                else f"{fmt(r0['l2sq_min'])}..{fmt(r0['l2sq_max'])}"
            L.append(f"| {n} | {rule} | {r0['n_coalitions']} | {r0.get('array_rows', '')} | {closed} | {val} | {asm} "
                     f"| {dev:.1e} | {rdev:.1e} |")
    L.append("")
    L.append("### Table B. Hybrid rule against H(2,2) and against the leading term n^2/900\n")
    L.append("Seed 0; mean over players.  `4/m` is the smallest squared weight norm of any linear rule that is "
             "exact on additive games and uses m coalitions.\n")
    L.append("| n | array rows | hybrid coalitions m | hybrid | n^2/900 | H(2,2) | H(2,2) / hybrid | Simpson | FFD-RD | 4/m |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for n in ns:
        get = lambda rule: next((r for r in rows if r["n"] == n and r["rule"] == rule  # noqa: E731
                                 and r["seed"] in (0, "none") and (r["seed"] == 0 or rule.startswith("hermite"))), None)
        hy, h22, si, ff = get("hybrid"), get("hermite(2,2)"), get("simpson_oa"), get("ffd_rd")
        if hy is None:
            continue
        m_hy = hy["frob_sq"] / n
        L.append(f"| {n} | {hy['array_rows']} | {hy['n_coalitions']} | {fmt(m_hy)} | {fmt(n * n / 900)} | "
                 f"{fmt(h22['frob_sq'] / n)} | {fmt(h22['frob_sq'] / n / m_hy, 4)} | {fmt(si['frob_sq'] / n)} | "
                 f"{fmt(ff['frob_sq'] / n)} | {fmt(4 / hy['n_coalitions'], 3)} |")
    L.append("")
    L.append("### Table C. Other checks (largest deviation over all cases)\n")
    keys = [("explicit_vs_library", "explicit table of Lemma 1 against the library's class weights (absolute)"),
            ("probe_dev", f"unit-game extraction of W from the rule, n <= {PROBE_MAX_N} (absolute)"),
            ("rule_dev", "W @ values against the rule's output, random values (relative)"),
            ("l2sq_rel_dev", "closed form of the squared l2 norm (relative)"),
            ("l1_rel_dev", "closed form of the l1 norm, generic cases (relative)"),
            ("gram_rel_dev", "closed form of <w^i, w^j>, generic cases (relative)"),
            ("replication_rel_dev", "closed form with replication, Proposition 7 (relative)"),
            ("library_norm_rel_dev", "theory.weight_norm squared against the assembled weights (relative)")]
    L.append("| check | cases | largest deviation |")
    L.append("|---|---|---|")
    for k, text in keys:
        vals = [r[k] for r in rows if k in r]
        L.append(f"| {text} | {len(vals)} | {max(vals):.1e} |")
    n_bad = exact_hermite_check()
    L.append(f"| Proposition 1 in exact rational arithmetic, H(1,1), H(2,1), H(2,2), H(3,2), n = 6..59 | 216 | "
             f"{'all equal' if n_bad == 0 else f'{n_bad} DIFFER'} |")
    L.append(f"| the rule asks for exactly the coalitions that index W | {len(rows)} | "
             f"{'all true' if all(r['rule_same_coalitions'] for r in rows) else 'FAILED'} |")
    L.append(f"| number of coalitions equals the library's count | {len(rows)} | "
             f"{'all true' if all(r['n_coalitions'] == r['count_library'] for r in rows) else 'FAILED'} |")
    L.append("")
    if cens:
        L.append("### Table D. Array rows that are also end-layer coalitions, seeds 0..29 (the seeds of E2 and E3)\n")
        L.append("`m_k` = number of array rows of size k (range over seeds).  The array is *generic* when "
                 "m_0 = m_n = 1 and m_1 = m_2 = m_{n-2} = m_{n-1} = 0 and its rows are distinct.\n")
        L.append("| n | array rows | m_0 | m_1 | m_2 | m_{n-2} | m_{n-1} | m_n | generic seeds | hybrid coalitions | "
                 "hybrid norm^2, min..max over players and seeds | generic closed form |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for n in sorted({c["n"] for c in cens}):
            s = [c for c in cens if c["n"] == n]
            rng_ = lambda k: (f"{min(c[k] for c in s)}" if min(c[k] for c in s) == max(c[k] for c in s)  # noqa: E731
                              else f"{min(c[k] for c in s)}..{max(c[k] for c in s)}")
            gen = sum(1 for c in s if c["distinct_rows"] and c["m0"] == 1 and c["mn"] == 1
                      and c["m1"] + c["m2"] + c["mn2"] + c["mn1"] == 0)
            L.append(f"| {n} | {s[0]['array_rows']} | {rng_('m0')} | {rng_('m1')} | {rng_('m2')} | {rng_('mn2')} | "
                     f"{rng_('mn1')} | {rng_('mn')} | {gen} of {len(s)} | {rng_('hybrid_count')} | "
                     f"{fmt(min(c['hybrid_l2sq_min'] for c in s))}..{fmt(max(c['hybrid_l2sq_max'] for c in s))} | "
                     f"{fmt(s[0]['hybrid_generic'])} |")
        L.append("")
    rep = [r for r in rows if r["rule"] == "hybrid" and r["seed"] == 0 and "rep_r" in r]
    if rep:
        L.append("### Table E. Hybrid rule with the 2n + 2 coalitions of size 0, 1, n-1, n evaluated r times\n")
        L.append("Generic arrays, seed 0.  r = 1 + floor(0.1 m / (2n + 2)) (at most 10% more evaluations); "
                 "`floor` is the limit r -> infinity.  Closed form of Proposition 7 against the assembled weights: "
                 f"largest relative deviation {max(r['replication_rel_dev'] for r in rows if 'replication_rel_dev' in r):.1e} "
                 "(r = 2, 5 and the tabulated r; seeds none, 0, 1, 2).\n")
        L.append("| n | coalitions m | r | evaluations with replication | norm^2, r = 1 | norm^2 with replication | floor |")
        L.append("|---|---|---|---|---|---|---|")
        for r in rep:
            n, m = r["n"], r["n_coalitions"]
            L.append(f"| {n} | {m} | {r['rep_r']} | {m + (r['rep_r'] - 1) * (2 * n + 2)} | {fmt(r['l2sq_max'])} | "
                     f"{fmt(r['rep_l2sq'])} | {fmt(r['rep_floor'])} |")
        L.append("")
    if thr is not None:
        L.append("### Table F. Consequences of the generic closed forms (library array sizes, n = 10..512)\n")
        L.append("| statement | n |")
        L.append("|---|---|")
        L.append(f"| the hybrid's norm^2 is smallest at | {thr['argmin']} (value {fmt(thr['min_value'])}) |")
        L.append(f"| hybrid norm^2 < 1 (= H(1,1)) | {span(thr['below_one'])} |")
        L.append(f"| hybrid norm^2 < Simpson with the shared array | {span(thr['below_simpson'])} |")
        L.append(f"| hybrid norm^2 < FFD-RD | {span(thr['below_ffd'])} |")
        L.append(f"| H(2,2) / hybrid > 25 | {span(thr['ratio_gt25'])} |")
        L.append(f"| largest H(2,2) / hybrid | {fmt(thr['ratio_max'][0], 5)} at n = {thr['ratio_max'][1]} |")
        L.append(f"| smallest H(2,2) / hybrid for n >= 12 | {fmt(thr['ratio_min'][0], 5)} at n = {thr['ratio_min'][1]} |")
        L.append(f"| H(2,2) / hybrid at n = 10, 11, 12 | {', '.join(fmt(v, 4) for v in thr['ratio_small'].values())} |")
        L.append("")
    if nongeneric is not None:
        L.append("### Table G. Library arrays that are not generic, n = 6..128, seeds none and 0\n")
        L.append("For every other (n, seed) in this range the array is generic and Corollary 3 applies as it stands; "
                 "for the pairs below Theorem 2 must be used with the overlap counts.\n")
        L.append(", ".join(f"(n = {n}, seed {sd})" for n, sd in nongeneric) + "\n")
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="n <= 16 only")
    ap.add_argument("--out", default=HERE, help="output directory (default: next to this script)")
    args = ap.parse_args(argv)

    frozen = os.path.abspath(shapcub.__file__).startswith(VENDOR + os.sep)
    sha = vendor_sha256()
    if not frozen or sha != VENDOR_SHA256:
        print(f"REFUSING TO RUN: shapcub is not the frozen copy (frozen path: {frozen}, content hash {sha}, "
              f"expected {VENDOR_SHA256})")
        return 4

    ns = N_QUICK if args.quick else N_FULL
    rng = np.random.default_rng(20261114)
    rows = []
    for n in ns:
        for rule in RULES:
            if rule == "hermite(3,2)" and comb(n, 3) > 200_000:
                continue
            for seed in (SEEDS if rule in ("simpson_oa", "hybrid", "ffd_rd") else [None]):
                r = check_case(rule, n, seed, rng)
                rows.append(r)
                print(f"n={n:4d} {rule:13s} seed={str(r['seed']):5s} coalitions={r['n_coalitions']:6d} "
                      f"l2sq={r['l2sq_min']:.6g}..{r['l2sq_max']:.6g} dev={r['l2sq_rel_dev']:.1e} "
                      f"rule={r['rule_dev']:.1e} {'ok' if r['ok'] else 'FAILED'}", flush=True)
    cens = census([n for n in CENSUS_N if n in ns], CENSUS_SEEDS)
    os.makedirs(args.out, exist_ok=True)
    write_csv(os.path.join(args.out, "weights_table.csv"), rows)
    write_csv(os.path.join(args.out, "overlap_census.csv"), cens)
    nongeneric = None if args.quick else generic_census(128)
    text = markdown(rows, cens, ns, nongeneric, thresholds())
    tmp = os.path.join(args.out, "weights_table.md.tmp")
    with open(tmp, "w") as f:
        f.write(text + "\n")
    os.replace(tmp, os.path.join(args.out, "weights_table.md"))
    bad = [r for r in rows if not r["ok"]]
    if exact_hermite_check():
        bad.append(dict(rule="hermite", check="exact rational comparison failed"))
    print(f"\n{len(rows)} cases, {len(bad)} failed; shapcub content hash {sha}")
    for r in bad:
        print("FAILED:", r)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
