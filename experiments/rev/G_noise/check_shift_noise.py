"""Numerical check: noise factors of the shifted (efficient) rules.

The shifted rule returns  phi' = phi - (1/n) (sum(phi) - (v(N) - v(empty)))  for every player, so
its weight matrix is  W' = (I - J/n) W + (1/n) 1 (e_N - e_empty)^T.  The script

  A. checks the explicit closed forms against the generic formula
     kappa' = (1 - 1/n)(kappa - g) + 2/n^2   in exact rational arithmetic (n = 5..512);
  B. for n = 6..12, every rule and the column assignments none, 0, 1, 2: extracts W and W' from
     the frozen library (``experiments/vendor/shapcub``) by calling the rule on unit games (one
     coalition value set to one at a time; W' from ``CubatureResult.efficient_values``), compares
     W' with the formula above, and compares the row norms and inner products of W' with the
     closed forms (where their conditions hold) and with the mean formula for an arbitrary array
     (always); plus a counterexample array (n = 8, not orthogonal);
  C. for n = 13..16, 20, 30, 79, 101: the same comparisons on the weights assembled from the
     library (check_weights.assemble), tied to the library's own shifted output on random values;
  D. tables of the factors at n = 12, 14, 16, 30, 79, 101 and the thresholds over n = 5..512
     (library array sizes), FFD-RD measured over seeds 0..29, and the floors 4/m and the floor
     for efficient rules;
  E. a simulation on two saved black-box games of E3: independent normal noise added to the whole
     table, 2,000 repetitions, every rule called on the noisy table.

Run from anywhere (about 20 seconds, one process, < 1.5 GB):

    python check_shift_noise.py            # writes check_shift_noise_output.txt next to it
    python check_shift_noise.py --quick    # parts A, B only

Exit status 1 if any check fails.
"""
from __future__ import annotations

import argparse
import io
import os
import sys
import time
from contextlib import redirect_stdout
from fractions import Fraction as Fr
from math import comb

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import check_weights as CW  # noqa: E402  (puts experiments/ and the frozen copy on the path)
import shapcub  # noqa: E402
from shapcub import designs  # noqa: E402

EXPERIMENTS = CW.EXPERIMENTS
E3_TABLES = os.path.join(EXPERIMENTS, "results", "e3", "cache", "678b605124", "tables")
SIM_GAMES = [("adult_census", "mlp", 0, 14), ("breast_cancer", "knn", 0, 16)]
SIM_REPS = 2000
SIM_SIGMA = 0.01
TOL = 1e-12
RULES = ["hermite(1,1)", "hermite(2,1)", "hermite(2,2)", "simpson_oa", "hybrid", "ffd_rd"]
ARRAY_RULES = ("simpson_oa", "hybrid")
SEEDED = ("simpson_oa", "hybrid", "ffd_rd")
FAIL: list[str] = []


def check(ok: bool, what: str) -> bool:
    if not ok:
        FAIL.append(what)
    return ok


# ============================================================================ closed forms
def coef(rule: str):
    """(omega_0, omega_1, omega_1/2) of the end-layer rule (symmetric top and bottom)."""
    c0b, c1b, _, _, cm = CW.COEF[rule]
    return c0b, c1b, cm


def kappa(rule: str, n: int, NA: int = 0) -> Fr:
    """Unshifted factor."""
    if rule.startswith("hermite"):
        return CW.closed_l2sq_hermite(rule, n)
    if rule in ARRAY_RULES:
        return CW.closed_l2sq_generic(rule, n, NA)
    if rule == "ffd_rd":
        return CW.closed_l2sq_ffd(n)
    raise ValueError(rule)


def gram(rule: str, n: int, NA: int = 0) -> Fr:
    """<w^i, w^j>, i != j."""
    return CW.closed_gram_generic(rule, n, NA)


def kappa_shift_generic(rule: str, n: int, NA: int = 0) -> Fr:
    """Theorem S2: (1 - 1/n)(kappa - g) + 2/n^2."""
    return (1 - Fr(1, n)) * (kappa(rule, n, NA) - gram(rule, n, NA)) + Fr(2, n * n)


def gram_shift_generic(rule: str, n: int, NA: int = 0) -> Fr:
    """Theorem S2: 2/n^2 - (kappa - g)/n."""
    return Fr(2, n * n) - (kappa(rule, n, NA) - gram(rule, n, NA)) / n


def kappa_shift_explicit(rule: str, n: int, NA: int = 0) -> Fr:
    """The explicit forms of Corollary S3."""
    two = Fr(2, n * n)
    if rule == "hermite(1,1)":
        return Fr(n - 1, 2 * n) + two
    if rule == "hermite(2,1)":
        return Fr((n - 1) * (n * n - 11 * n + 38), 36 * n) + two
    if rule == "hermite(2,2)":
        return Fr((n - 1) * (n * n - 15 * n + 62), 72 * n) + two
    if rule == "simpson_oa":
        return Fr(n - 1, n) * (Fr(1, 18) + Fr(16, 9 * NA)) + two
    if rule == "hybrid":
        return Fr((n - 1) * (n * n - 31 * n + 254), 1800 * n) + Fr(256 * (n - 1), 225 * n * NA) + two
    raise ValueError(rule)


def kappa_shift_hybrid_alt(n: int, NA: int) -> Fr:
    """Second form: (n-2)(n-15)^2/(1800 n) + 49/(450 n) + 2/n^2 + 256(n-1)/(225 n N_A)."""
    return (Fr((n - 2) * (n - 15) ** 2, 1800 * n) + Fr(49, 450 * n) + Fr(2, n * n)
            + Fr(256 * (n - 1), 225 * n * NA))


def colsum_sq_family(rule: str, n: int, A: np.ndarray | None) -> Fr:
    """||1^T W||^2 for rule (1) and an arbitrary array (Lemma S4), exact."""
    c0, c1, cm = coef(rule)
    eta = c0 - (n - 1) * c1
    beta = eta - (n - 1) * c1
    out = 2 * n * n * eta**2 + 2 * n * beta**2 + 4 * n * (n - 1) * c1**2
    if A is None or cm == 0:
        return out
    rows, inv = designs.unique_coalitions(A)
    mult = np.bincount(inv, minlength=len(rows)).astype(np.int64)
    size = rows.sum(1).astype(np.int64)
    m = {k: int(mult[size == k].sum()) for k in (0, 1, 2, n - 2, n - 1, n)}
    theta = 2 * cm / len(A)
    T = int(np.sum(mult**2 * (2 * size - n) ** 2))
    cross = n * n * eta * (m[0] + m[n]) + (2 - n) * beta * (m[1] + m[n - 1])
    if c1:
        cross += 2 * (4 - n) * c1 * (m[2] + m[n - 2])
    return out + 2 * theta * cross + theta**2 * T


def colsum_sq_h21(n: int) -> Fr:
    a_b = Fr(5 - n, 6)
    b_b = a_b - Fr(n - 1, 6)
    return (n * a_b) ** 2 + Fr(n, 3) ** 2 + n * b_b**2 + n * Fr(1, 9) + comb(n, 2) * Fr(1, 9)


def mean_kappa_shift_general(rule: str, n: int, A: np.ndarray | None) -> Fr:
    """Lemma S4: mean over players of ||w'^i||^2 = mean ||w^i||^2 + (2 - ||1^T W||^2)/n^2."""
    if rule == "hermite(2,1)":
        return kappa(rule, n) + (2 - colsum_sq_h21(n)) / (n * n)
    if rule.startswith("hermite"):
        return kappa(rule, n) + (2 - colsum_sq_family(rule, n, None)) / (n * n)
    N, smu, a, b, _ = CW.overlap_counts(n, A)
    mean = sum(CW.closed_l2sq_midpoint(rule, n, N, smu, int(a[i]), int(b[i])) for i in range(n)) / n
    return mean + (2 - colsum_sq_family(rule, n, A)) / (n * n)


def array_conditions(rule: str, n: int, A: np.ndarray) -> tuple[bool, bool]:
    """(condition (G) for the rule, all pairs of columns orthogonal)."""
    N, smu, _, _, h = CW.overlap_counts(n, A)
    extra = h[1] + h[n - 1] + ((h[2] + h[n - 2]) if rule == "hybrid" else 0)
    G = bool(smu == N and h[0] == 1 and h[n] == 1 and extra == 0)
    chi = 2.0 * A - 1.0
    C = chi.T @ chi
    orth = bool(np.all(C[~np.eye(n, dtype=bool)] == 0))
    return G, orth


def per_player_shift_G(rule: str, n: int, A: np.ndarray) -> np.ndarray:
    """Remark S6: per-player factor under (G) with arbitrary column correlations c_A."""
    _, _, cm = coef(rule)
    NA = len(A)
    chi = 2.0 * A - 1.0
    C = chi.T @ chi / NA
    np.fill_diagonal(C, 0.0)
    base = float(kappa_shift_generic(rule, n, NA))
    return base + 4 * float(cm) ** 2 / NA * (C.sum() / n**2 - 2.0 / n * C.sum(1))


# ============================================================================ weights
def d_vector(E: np.ndarray) -> np.ndarray:
    n = E.shape[1]
    s = E.sum(1)
    d = np.zeros(len(E))
    d[s == n] = 1.0
    d[s == 0] = -1.0
    return d


def shift_matrix(E: np.ndarray, W: np.ndarray) -> np.ndarray:
    n = W.shape[0]
    return W - W.sum(0)[None, :] / n + d_vector(E)[None, :] / n


def lib_fn(rule: str, n: int, seed, array=None):
    if rule.startswith("hermite"):
        a, b = (int(c) for c in rule[8:-1].split(","))
        return lambda g: shapcub.hermite(g, n, a, b)
    if rule == "simpson_oa":
        return lambda g: shapcub.simpson_oa(g, n, seed=seed)
    if rule == "hybrid":
        if array is not None:
            return lambda g: shapcub.hybrid(g, n, array=array, check_array=False)
        return lambda g: shapcub.hybrid(g, n, seed=seed)
    if rule == "ffd_rd":
        return lambda g: shapcub.ffd_rd(g, n, seed=seed)
    raise ValueError(rule)


def probe(fn, E: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """W and W' from the rule alone: column k is its output on the unit game of E[k]."""
    n = E.shape[1]
    W = np.zeros((n, len(E)))
    Ws = np.zeros((n, len(E)))
    for k in range(len(E)):
        vals = np.zeros(len(E))
        vals[k] = 1.0
        res = fn(CW.TableGame(E, vals))
        W[:, k] = res.values
        Ws[:, k] = res.efficient_values()
    return W, Ws


def closed_rows(rule: str, n: int, A) -> tuple[np.ndarray | None, float | None, str]:
    """Per-player closed form of ||w'^i||^2 and the off-diagonal of W'W'^T, when they apply."""
    if rule.startswith("hermite"):
        return np.full(n, float(kappa_shift_explicit(rule, n))), float(gram_shift_generic(rule, n)), "Cor. S3"
    if rule in ARRAY_RULES:
        G, orth = array_conditions(rule, n, A)
        if G and orth:
            NA = len(A)
            return (np.full(n, float(kappa_shift_explicit(rule, n, NA))), float(gram_shift_generic(rule, n, NA)),
                    "Cor. S3")
        if G:
            return per_player_shift_G(rule, n, A), None, "Rem. S6 (G, columns not orthogonal)"
        return None, None, "mean only (array not (G))"
    return None, None, "no closed form (FFD-RD)"


def compare_case(rule: str, n: int, seed, E, W, Ws, A) -> dict:
    """Closed forms against the rows of W'.  Deviations are absolute and divided by max(1, scale),
    scale = the largest squared row norm of W' (column sums of W for `eff`): absolute for the
    factors below one, relative for the large factors of H(2,1), H(2,2) at n = 79, 101."""
    l2 = np.sum(Ws * Ws, axis=1)
    G = Ws @ Ws.T
    off = G[~np.eye(n, dtype=bool)]
    out = dict(rule=rule, n=n, seed="none" if seed is None else seed, m=len(E),
               kp_min=float(l2.min()), kp_max=float(l2.max()), kp_mean=float(l2.mean()),
               k_mean=float(np.mean(np.sum(W * W, 1))))
    sc = max(1.0, float(l2.max()))
    out["eff_dev"] = float(np.abs(Ws.sum(0) - d_vector(E)).max()) / max(1.0, float(np.abs(W.sum(0)).max()))
    s = W.sum(0) - d_vector(E)
    ident = np.sum(W * W, 1) - 2.0 / n * (W @ s) + float(s @ s) / n**2
    out["identity_dev"] = float(np.abs(ident - l2).max()) / sc
    if rule != "ffd_rd":
        mg = float(mean_kappa_shift_general(rule, n, A))
        out["mean_general_dev"] = abs(mg - float(l2.mean())) / sc
    cf, gs, how = closed_rows(rule, n, A)
    out["closed"] = how
    if cf is not None:
        out["closed_dev"] = float(np.abs(cf - l2).max()) / sc
    if gs is not None:
        out["gram_dev"] = float(np.abs(off - gs).max()) / sc
        out["gram_shift"] = gs
    out["off_min"], out["off_max"] = float(off.min()), float(off.max())
    return out


def report_ok(r: dict) -> bool:
    ok = r["eff_dev"] < TOL and r["identity_dev"] < TOL
    for k in ("mean_general_dev", "closed_dev", "gram_dev", "probe_shift_dev", "probe_raw_dev", "lib_random_dev"):
        if k in r:
            ok &= r[k] < (TOL if k != "lib_random_dev" else 1e-9)
    return bool(ok)


# ============================================================================ parts
def part_A() -> None:
    print("## A. Explicit closed forms against (1 - 1/n)(kappa - g) + 2/n^2, exact arithmetic\n")
    bad = 0
    count = 0
    for n in range(5, 513):
        NA = designs.oa_strength5_rows(n)
        for rule in ("hermite(1,1)", "hermite(2,1)", "hermite(2,2)", "simpson_oa", "hybrid"):
            count += 1
            bad += kappa_shift_explicit(rule, n, NA) != kappa_shift_generic(rule, n, NA)
        count += 1
        bad += kappa_shift_hybrid_alt(n, NA) != kappa_shift_explicit("hybrid", n, NA)
        # Lemma S4 (mean formula) against Theorem S2 for the end-layer rules
        for rule in ("hermite(1,1)", "hermite(2,1)", "hermite(2,2)"):
            count += 1
            bad += mean_kappa_shift_general(rule, n, None) != kappa_shift_explicit(rule, n)
    print(f"{count} identities over n = 5..512 (library array sizes): {'all equal' if bad == 0 else f'{bad} DIFFER'}\n")
    check(bad == 0, "part A")


def part_B() -> list[dict]:
    print("## B. Weights extracted from the library's rules on unit games, n = 6..12\n")
    print("`probe` = max |W' from efficient_values - (I - J/n) W - 1 d^T / n| with W also probed; `raw` = max |probed W -"
          " assembled W|; `eff` = max |1^T W' - d|; `closed` = max |closed form - ||w'^i||^2| over players; `mean` ="
          " |Lemma S4 - mean ||w'^i||^2|; `gram` = max |closed form - <w'^i, w'^j>|.  Absolute deviations, divided by max(1, largest ||w'^i||^2) for "
          "`closed`, `mean`, `gram` and by max(1, largest |column sum of W|) for `eff` (relative only where the factor "
          "exceeds one, i.e. for H(2,1), H(2,2) at large n).\n")
    print("| n | rule | seed | m | ||w'||^2 min..max | closed form used | probe | raw | eff | closed | mean | gram | ok |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    rows = []
    for n in range(6, 13):
        for rule in RULES:
            for seed in (CW.SEEDS if rule in SEEDED else [None]):
                E, W, A = CW.assemble(rule, n, seed)
                Wp, Wsp = probe(lib_fn(rule, n, seed), E)
                Ws = shift_matrix(E, Wp)
                r = compare_case(rule, n, seed, E, Wp, Wsp, A)
                r["probe_shift_dev"] = float(np.abs(Wsp - Ws).max())
                r["probe_raw_dev"] = float(np.abs(Wp - W).max())
                r["ok"] = report_ok(r)
                check(r["ok"], f"B {rule} n={n} seed={seed}")
                rows.append(r)
                f = lambda k: f"{r[k]:.1e}" if k in r else "-"  # noqa: E731
                print(f"| {n} | {rule} | {r['seed']} | {r['m']} | {r['kp_min']:.6g}..{r['kp_max']:.6g} | {r['closed']} | "
                      f"{f('probe_shift_dev')} | {f('probe_raw_dev')} | {f('eff_dev')} | {f('closed_dev')} | "
                      f"{f('mean_general_dev')} | {f('gram_dev')} | {'ok' if r['ok'] else 'FAILED'} |", flush=True)
    # counterexample array: (G) holds, columns not orthogonal
    n = 8
    A = np.zeros((5, n), bool)
    A[1, :] = True
    for r_, S in ((2, (0, 1, 2)), (3, (0, 1, 3, 4)), (4, (2, 3, 4, 5, 6))):
        A[r_, list(S)] = True
    D = designs.end_layers(n, 2, 2)
    E, _ = designs.unique_coalitions(np.vstack([D, A]))
    Wp, Wsp = probe(lib_fn("hybrid", n, None, array=A), E)
    r = compare_case("hybrid", n, "counterexample", E, Wp, Wsp, A)
    r["probe_shift_dev"] = float(np.abs(Wsp - shift_matrix(E, Wp)).max())
    gen = float(kappa_shift_explicit("hybrid", n, 5))
    r["ok"] = report_ok(r)
    check(r["ok"], "B counterexample")
    rows.append(r)
    print(f"| 8 | hybrid, 5-row counterexample array | - | {r['m']} | {r['kp_min']:.6g}..{r['kp_max']:.6g} | "
          f"{r['closed']} | {r['probe_shift_dev']:.1e} | - | {r['eff_dev']:.1e} | {r['closed_dev']:.1e} | "
          f"{r['mean_general_dev']:.1e} | - | {'ok' if r['ok'] else 'FAILED'} |")
    print(f"\nCounterexample: Corollary S3 (orthogonal columns) would give {gen:.6f} for every player; the true "
          f"factors range over {r['kp_min']:.6f}..{r['kp_max']:.6f} (Remark S6 reproduces them).\n")
    return rows


def part_C() -> list[dict]:
    print("## C. Assembled weights at larger n (seeds none, 0, 1, 2 for the seeded rules)\n")
    print("`lib` = max relative deviation of the library's `efficient_values` from W' v on one vector of standard normal "
          "values; other columns as in B.\n")
    print("| n | rule | seed | m | ||w'||^2 min..max | closed form | lib | eff | closed | mean | gram | ok |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    rng = np.random.default_rng(20261117)
    rows = []
    for n in (13, 14, 15, 16, 20, 30, 79, 101):
        for rule in RULES:
            for seed in (CW.SEEDS if rule in SEEDED else [None]):
                E, W, A = CW.assemble(rule, n, seed)
                Ws = shift_matrix(E, W)
                r = compare_case(rule, n, seed, E, W, Ws, A)
                vals = rng.standard_normal(len(E))
                res = lib_fn(rule, n, seed)(CW.TableGame(E, vals))
                scale = np.abs(Ws) @ np.abs(vals) + np.abs(vals).max()
                r["lib_random_dev"] = float(np.max(np.abs(res.efficient_values() - Ws @ vals) / scale))
                r["ok"] = report_ok(r)
                check(r["ok"], f"C {rule} n={n} seed={seed}")
                rows.append(r)
                f = lambda k: f"{r[k]:.1e}" if k in r else "-"  # noqa: E731
                print(f"| {n} | {rule} | {r['seed']} | {r['m']} | {r['kp_min']:.6g}..{r['kp_max']:.6g} | {r['closed']} | "
                      f"{f('lib_random_dev')} | {f('eff_dev')} | {f('closed_dev')} | {f('mean_general_dev')} | "
                      f"{f('gram_dev')} | {'ok' if r['ok'] else 'FAILED'} |", flush=True)
    print()
    return rows


def ffd_measured(n: int, seeds) -> dict:
    vals, means, offs = [], [], []
    for s in seeds:
        E, W, _ = CW.assemble("ffd_rd", n, s)
        Ws = shift_matrix(E, W)
        l2 = np.sum(Ws * Ws, 1)
        vals += list(l2)
        means.append(l2.mean())
        G = Ws @ Ws.T
        offs += list(G[~np.eye(n, dtype=bool)])
    return dict(min=min(vals), max=max(vals), mean=float(np.mean(means)), mean_min=min(means), mean_max=max(means),
                off_min=min(offs), off_max=max(offs))


def ffd_reference(n: int) -> Fr:
    """Remark S5: (1 - 1/n)(q^2 + 12q - 4)/(18 q^2) + 2/n^2, the shifted FFD-RD factor if no coalition
    other than the empty and the grand coalition were read for two players."""
    h = 0
    while (1 << h) + 1 < n:
        h += 1
    q = 1 << h
    return (1 - Fr(1, n)) * Fr(q * q + 12 * q - 4, 18 * q * q) + Fr(2, n * n)


def runs(xs: list[int]) -> str:
    """'a..b, c..d' for a sorted list of integers."""
    if not xs:
        return "none"
    out, start, prev = [], xs[0], xs[0]
    for x in xs[1:] + [None]:
        if x is not None and x == prev + 1:
            prev = x
            continue
        out.append(f"{start}..{prev}" if prev > start else f"{start}")
        if x is not None:
            start = prev = x
    return ", ".join(out)


def floor_eff(n: int, m: int) -> Fr:
    """Proposition S7: mean factor of an efficient rule exact on V_1 with m coalitions."""
    return Fr(2, n * n) + Fr(4 * (n - 1) ** 2, n * n * (m - 2))


def part_D() -> None:
    print("## D. Factors at the benchmark sizes, thresholds and floors\n")
    ns = (12, 14, 16, 30, 79, 101)
    t0 = time.time()
    ffd = {n: ffd_measured(n, range(30)) for n in ns}
    print("### D1. Per-value noise factor before and after the shift (closed forms; FFD-RD measured, seeds 0..29)\n")
    print("| n | N_A | hybrid | hybrid shifted | ratio | H(2,2) | H(2,2) shifted | H(2,2)'/hybrid' | H(2,2)/hybrid' "
          "| Simpson | Simpson shifted | H(1,1) shifted | H(2,1) shifted | FFD-RD | FFD-RD shifted (mean; min..max) "
          "| FFD-RD reference (Rem. S5) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for n in ns:
        NA = designs.oa_strength5_rows(n)
        hy, hy_s = kappa("hybrid", n, NA), kappa_shift_explicit("hybrid", n, NA)
        h22, h22_s = kappa("hermite(2,2)", n), kappa_shift_explicit("hermite(2,2)", n)
        si, si_s = kappa("simpson_oa", n, NA), kappa_shift_explicit("simpson_oa", n, NA)
        f = ffd[n]
        print(f"| {n} | {NA} | {float(hy):.4f} | {float(hy_s):.4f} | {float(hy_s / hy):.3f} | {float(h22):.4g} | "
              f"{float(h22_s):.4g} | {float(h22_s / hy_s):.1f} | {float(h22 / hy_s):.1f} | {float(si):.4f} | "
              f"{float(si_s):.4f} | {float(kappa_shift_explicit('hermite(1,1)', n)):.4f} | "
              f"{float(kappa_shift_explicit('hermite(2,1)', n)):.4g} | {float(kappa('ffd_rd', n)):.4f} | "
              f"{f['mean']:.4f}; {f['min']:.4f}..{f['max']:.4f} | {float(ffd_reference(n)):.4f} |")
    print(f"\n(FFD-RD over 30 seeds: {time.time() - t0:.0f} s.)  Exact values of the hybrid's shifted factor: " +
          ", ".join(f"n = {n}: {kappa_shift_explicit('hybrid', n, designs.oa_strength5_rows(n))}" for n in ns) + ".\n")

    print("### D2. Correlation between the errors of two players (closed forms)\n")
    print("`cv` = coefficient of variation of the squared error summed over players under Gaussian noise, "
          "sqrt(2 (1/n + (1 - 1/n) rho^2)).\n")
    print("| n | hybrid rho | hybrid shifted rho | hybrid cv | hybrid shifted cv | H(2,2) rho | H(2,2) shifted rho "
          "| -1/(n-1) | FFD-RD shifted <w'^i,w'^j> min..max |")
    print("|---|---|---|---|---|---|---|---|---|")
    for n in ns:
        NA = designs.oa_strength5_rows(n)
        rho = lambda r, s: float(gram(r, n, NA) / kappa(r, n, NA)) if not s else \
            float(gram_shift_generic(r, n, NA) / kappa_shift_generic(r, n, NA))  # noqa: E731
        cv = lambda p: float(np.sqrt(2 * (1 / n + (1 - 1 / n) * p * p)))  # noqa: E731
        print(f"| {n} | {rho('hybrid', 0):.3f} | {rho('hybrid', 1):.4f} | {cv(rho('hybrid', 0)):.2f} | "
              f"{cv(rho('hybrid', 1)):.2f} | {rho('hermite(2,2)', 0):.3f} | "
              f"{rho('hermite(2,2)', 1):.4f} | {-1 / (n - 1):.4f} | {ffd[n]['off_min']:.5f}..{ffd[n]['off_max']:.5f} |")
    print()

    print("### D3. Where the shift lowers the factor, and thresholds (generic closed forms, library N_A, n = 5..512)\n")
    rng_n = range(5, 513)
    NAs = {n: designs.oa_strength5_rows(n) for n in rng_n}
    lines = []
    for rule in ("hermite(1,1)", "hermite(2,1)", "hermite(2,2)", "simpson_oa", "hybrid"):
        lo = [n for n in rng_n if kappa_shift_explicit(rule, n, NAs[n]) < kappa(rule, n, NAs[n])]
        hi = [n for n in rng_n if kappa_shift_explicit(rule, n, NAs[n]) > kappa(rule, n, NAs[n])]
        lines.append(f"| {rule} | {runs(lo) if lo else 'none'} | {runs(hi) if hi else 'none'} |")
    print("| rule | shift lowers the factor for n in | shift raises it for n in |")
    print("|---|---|---|")
    print("\n".join(lines))
    hy_s = {n: kappa_shift_explicit("hybrid", n, NAs[n]) for n in rng_n}
    hy = {n: kappa("hybrid", n, NAs[n]) for n in rng_n}
    below1 = [n for n in rng_n if hy_s[n] < 1]
    argmin = min(rng_n, key=lambda n: hy_s[n])
    si_s = {n: kappa_shift_explicit("simpson_oa", n, NAs[n]) for n in rng_n}
    below_si = [n for n in rng_n if hy_s[n] < si_s[n]]
    below_si_raw = [n for n in rng_n if hy_s[n] < kappa("simpson_oa", n, NAs[n])]
    ratio = {n: kappa_shift_explicit("hermite(2,2)", n) / hy_s[n] for n in rng_n if n >= 12}
    rmax = max(ratio, key=lambda n: ratio[n])
    rmin = min(ratio, key=lambda n: ratio[n])
    gt25 = [n for n in ratio if ratio[n] > 25]
    print()
    print("| statement | value |")
    print("|---|---|")
    print(f"| shifted hybrid factor < 1 | n in {runs(below1)} (unshifted: n in "
          f"{runs([n for n in rng_n if hy[n] < 1])}) |")
    print(f"| shifted hybrid factor smallest at | n = {argmin} ({float(hy_s[argmin]):.5f}) |")
    print(f"| shifted hybrid < shifted Simpson | n in {runs(below_si) if below_si else 'none'} |")
    print(f"| shifted hybrid < unshifted Simpson | n in {runs(below_si_raw) if below_si_raw else 'none'} |")
    print(f"| H(2,2)'/hybrid' > 25 (n >= 12) | n in {runs(gt25)} |")
    print(f"| H(2,2)'/hybrid', n >= 12 | max {float(ratio[rmax]):.1f} at n = {rmax}; min {float(ratio[rmin]):.2f} at n = {rmin}; "
          f"at n = 512: {float(ratio[512]):.2f} |")
    print(f"| shifted / unshifted hybrid at n = 512 | {float(hy_s[512] / hy[512]):.4f} (limit 1/2) |")
    print(f"| shifted hybrid < shifted H(1,1) | n in {runs([n for n in rng_n if hy_s[n] < kappa_shift_explicit('hermite(1,1)', n)])} |")
    print(f"| shifted hybrid < FFD-RD reference (Rem. S5) | n in {runs([n for n in rng_n if hy_s[n] < ffd_reference(n)])} |")
    lo_raw = [n for n in rng_n if (2 - colsum_sq_family('hybrid', n, None)
                                   - 4 * Fr(16, 15 * NAs[n]) * n * n * Fr(15 - n, 60)
                                   - (Fr(16, 15 * NAs[n])) ** 2 * n * NAs[n]) < 0]
    print(f"| hybrid: ||1^T W||^2 > 2 (Lemma S4 under (G), strength 2) | n in {runs(lo_raw)} |")
    check(lo_raw == [n for n in rng_n if hy_s[n] < hy[n]], "D3 colsum criterion")
    # robustness in N_A: both quantities are affine in 1/N_A, so N_A = 256 and N_A -> infinity bound every N_A >= 256
    def hyb_parts(n):          # (part without 1/N_A, coefficient of 1/N_A) for kappa' - kappa and for kappa' - 1
        k0 = Fr(n * n - 29 * n + 224, 900)
        k1 = Fr(16 * (31 - n), 225)
        s0 = Fr((n - 1) * (n * n - 31 * n + 254), 1800 * n) + Fr(2, n * n)
        s1 = Fr(256 * (n - 1), 225 * n)
        return (s0 - k0, s1 - k1), (s0 - 1, s1)
    # the range starts at n = 5:
    # with N_A >= 256 the shift also raises the factor at n = 5..9 (where (G) with N_A >= 256 needs n >= 9).
    # print the largest relative raise (it is at n = 13)
    ok_lower, ok_below = True, True
    for n in range(5, 513):
        (a0, a1), (b0, b1) = hyb_parts(n)
        for inv in (Fr(1, 256), Fr(0)):
            ok_lower &= ((a0 + a1 * inv) < 0) == (n >= 16)
            ok_below &= ((b0 + b1 * inv) < 0) == (n <= 58)
    print(f"| for every N_A >= 256 under (G) and strength 2, 5 <= n <= 512: the shift raises the hybrid's factor iff "
          f"n <= 15 | {'true' if ok_lower else 'FALSE'} |")
    print(f"| for every N_A >= 256 under (G) and strength 2, 5 <= n <= 512: the shifted factor is < 1 iff n <= 58 | "
          f"{'true' if ok_below else 'FALSE'} |")
    check(ok_lower and ok_below, "D3 robustness in N_A")

    def raise_ratio(n, inv):   # shifted / unshifted hybrid factor, inv = 1/N_A
        (a0, a1), _ = hyb_parts(n)
        k = Fr(n * n - 29 * n + 224, 900) + Fr(16 * (31 - n), 225) * inv
        return 1 + (a0 + a1 * inv) / k
    for label, inv in (("N_A = 256", Fr(1, 256)), ("N_A -> infinity", Fr(0))):
        rr = {n: raise_ratio(n, inv) for n in range(9, 16)}
        nmax = max(rr, key=lambda n: rr[n])
        print(f"| shifted / unshifted hybrid, 9 <= n <= 15, {label} | "
              + ", ".join(f"{n}: {float(rr[n]):.4f}" for n in rr)
              + f"; largest at n = {nmax} |")
    # the ratio is a quotient of two functions affine in 1/N_A, hence monotone in 1/N_A: the two
    # lines bound it for every N_A >= 256.
    print()

    print("### D4. Floors: 4/m (any rule exact on V_1) and F_eff(m) (efficient and exact on V_1, mean over players)\n")
    print("m = N_A + n^2 + n, the hybrid's coalitions under (G).\n")
    print("| n | m | 4/m | F_eff(m) | hybrid / (4/m) | hybrid shifted / (4/m) | hybrid shifted / F_eff | "
          "Simpson shifted / F_eff (its m) | H(2,2) shifted / F_eff (its m) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for n in ns:
        NA = NAs[n]
        m = NA + n * n + n
        m_si = NA + 2 * n
        m_h22 = 2 * (1 + n + comb(n, 2))
        fl, fe = Fr(4, m), floor_eff(n, m)
        print(f"| {n} | {m} | {float(fl):.3g} | {float(fe):.3g} | {float(hy[n] / fl):.3g} | {float(hy_s[n] / fl):.3g} | "
              f"{float(hy_s[n] / fe):.3g} | {float(kappa_shift_explicit('simpson_oa', n, NA) / floor_eff(n, m_si)):.3g} | "
              f"{float(kappa_shift_explicit('hermite(2,2)', n) / floor_eff(n, m_h22)):.3g} |")
    bad = sum(floor_eff(n, m) - Fr(4, m) != Fr(2 * (m - 2 * n) ** 2, n * n * m * (m - 2))
              for n in range(3, 60) for m in range(3, 400))
    print(f"\nF_eff(m) - 4/m = 2(m - 2n)^2 / (n^2 m (m - 2)) for 3 <= n < 60, 3 <= m < 400 (exact): "
          f"{'all equal' if bad == 0 else f'{bad} DIFFER'}.\n")
    check(bad == 0, "floor identity")


def part_E() -> None:
    print("## E. Simulation on two saved black-box games (E3 tables, instance 0, column seed 0)\n")
    print(f"Independent N(0, sigma^2) noise on all 2^n values of the table, sigma = {SIM_SIGMA}, {SIM_REPS} repetitions; "
          "every rule is called on the noisy table.  `emp` = sample variance / sigma^2; `exact` = ||w'^i||^2 from the "
          "weights; `closed` = Corollary S3.  `z` = (sample variance - exact) / (exact sqrt(2/(R-1))), largest over "
          "players.  `cov` = max |sample covariance - W'W'^T| / mean variance, over all pairs.  `sum` = sample "
          "variance of the sum of the shifted values / (2 sigma^2).\n")
    print("| game | n | rule | unshifted emp / exact (mean) | shifted emp mean | shifted exact mean | closed | "
          "emp/exact per player min..max | max abs z | cov | sum |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    rng = np.random.default_rng(20261117)
    allz = []
    for ds, model, inst, n in SIM_GAMES:
        table = np.load(os.path.join(E3_TABLES, f"{ds}__{model}__i{inst:03d}.npy"))
        check(table.shape == (1 << n,), f"table {ds} {model}")
        w = (1 << np.arange(n)).astype(np.int64)
        for rule in RULES:
            seed = inst if rule in SEEDED else None
            fn = lib_fn(rule, n, seed)
            E, W, A = CW.assemble(rule, n, seed)
            Ws = shift_matrix(E, W)
            raw, sh = np.empty((SIM_REPS, n)), np.empty((SIM_REPS, n))
            t0 = time.time()
            for r in range(SIM_REPS):
                noisy = table + SIM_SIGMA * rng.standard_normal(table.shape)
                res = fn(lambda c, t=noisy: t[np.atleast_2d(np.asarray(c, bool)).astype(np.int64) @ w])
                raw[r], sh[r] = res.values, res.efficient_values()
            s2 = SIM_SIGMA**2
            cov_sh = np.cov(sh, rowvar=False) / s2
            var_raw = np.var(raw, axis=0, ddof=1) / s2
            ex_raw = np.sum(W * W, 1)
            ex = np.sum(Ws * Ws, 1)
            emp = np.diag(cov_sh)
            z = (emp - ex) / (ex * np.sqrt(2.0 / (SIM_REPS - 1)))
            allz += list(z)
            cov_dev = float(np.abs(cov_sh - Ws @ Ws.T).max() / ex.mean())
            sum_var = float(np.var(sh.sum(1), ddof=1) / (2 * s2))
            cf, _, _ = closed_rows(rule, n, A)
            closed = f"{cf.mean():.5f}" if cf is not None else "-"
            print(f"| {ds} {model} | {n} | {rule} | {var_raw.mean() / ex_raw.mean():.3f} | {emp.mean():.5f} | "
                  f"{ex.mean():.5f} | {closed} | {(emp / ex).min():.3f}..{(emp / ex).max():.3f} | {np.abs(z).max():.2f} | "
                  f"{cov_dev:.3f} | {sum_var:.3f} |", flush=True)
            check(abs(sum_var - 1) < 0.15, f"E sum {rule} {ds}")
            del raw, sh, t0
    allz = np.array(allz)
    print(f"\n{len(allz)} per-player z-scores: mean {allz.mean():.2f}, sd {allz.std():.2f}, largest |z| "
          f"{np.abs(allz).max():.2f} (players of one rule are correlated, so the z-scores are not independent).\n")
    check(np.abs(allz).max() < 5, "E z-scores")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="parts A and B only")
    ap.add_argument("--no-write", action="store_true", help="print only")
    args = ap.parse_args(argv)
    frozen = os.path.abspath(shapcub.__file__).startswith(CW.VENDOR + os.sep)
    sha = CW.vendor_sha256()
    if not frozen or sha != CW.VENDOR_SHA256:
        print(f"REFUSING TO RUN: shapcub is not the frozen copy (content hash {sha})")
        return 4
    buf = io.StringIO()
    t0 = time.time()

    class Tee(io.TextIOBase):
        def write(self, s):
            sys.__stdout__.write(s)
            buf.write(s)
            return len(s)

        def flush(self):
            sys.__stdout__.flush()

    with redirect_stdout(Tee()):
        print("<!-- generated by check_shift_noise.py; do not edit by hand -->\n")
        print(f"Frozen shapcub, content hash {sha}.\n")
        part_A()
        part_B()
        if not args.quick:
            part_C()
            part_D()
            part_E()
        print(f"Run time {time.time() - t0:.0f} s.  Checks failed: {len(FAIL)}" + (f" ({'; '.join(FAIL)})" if FAIL else "") + ".")
    if not args.no_write and not args.quick:
        path = os.path.join(HERE, "check_shift_noise_output.txt")
        with open(path + ".tmp", "w") as f:
            f.write(buf.getvalue())
        os.replace(path + ".tmp", path)
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
