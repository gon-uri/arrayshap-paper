"""Validation checks the design promises, on smoke draws (reps >= 900)."""
from itertools import combinations

import numpy as np
import pytest

import games as G
import methods as M
from conftest import SMOKE_REP


def direct_V(game, A):
    """V_i = sum_U beta_U^2 c_A(U sd {i})^2 with c_A by explicit products over the rows."""
    Z = np.where(A, 1.0, -1.0)
    N, n = A.shape
    if game.thr_G is not None and game.lam:
        from fractions import Fraction
        from math import comb
        g, q = len(game.thr_G), game.thr_q
        beta = {}
        for u in range(5, g + 1):
            b = game.lam * float(sum(Fraction(comb(g - u, t - u)) * G.thr_dividend(t, q) * Fraction(1, 2 ** t)
                                     for t in range(max(u, q), g + 1)))
            for U in combinations(game.thr_G.tolist(), u):
                beta[U] = b
    else:
        beta = game.walsh_sparse()
    V = np.zeros(n)
    for U, b in beta.items():
        for i in range(n):
            W = sorted(set(U) ^ {i})
            c = Z[:, W].prod(axis=1).mean() if W else 1.0
            V[i] += b * b * c * c
    return V


@pytest.mark.parametrize("label", ["k6_s8_pm_rho0.3", "k7_s8_pm_rho0.3"])
def test_flip_variance_sparse(label):
    g = G.make_game("J_order", 16, label, SMOKE_REP)
    A = M.array_of(16, G.column_seed(g.rep))
    np.testing.assert_allclose(M.flip_variance(g, A), direct_V(g, A), rtol=1e-10, atol=1e-18)


def test_flip_variance_threshold():
    g = G.make_game("J_threshold", 17, "thr_g8_q3_rho0.3", SMOKE_REP)
    A = M.array_of(17, 1)
    np.testing.assert_allclose(M.flip_variance(g, A), direct_V(g, A), rtol=1e-10, atol=1e-18)


def test_flip_prediction_matches_mean_over_flips():
    """Mean over 300 random flips of the hybrid's squared error against b^2 + (256/225) V (the
    note's Proposition 3, L = 1); loose tolerance (Monte Carlo)."""
    import shapcub

    g = G.make_game("J_order", 16, "k6_s8_pm_rho0.3", SMOKE_REP + 3)
    A = M.array_of(16, 0)
    phi = g.shapley()
    rng = np.random.default_rng(1)
    se = []
    for _ in range(300):
        F = rng.integers(0, 2, 16).astype(bool)
        v = shapcub.hybrid(g, 16, array=A ^ F[None, :], seed=None).values
        se.append(np.sum((v - phi) ** 2))
    pred = np.sum(M.size_sum(g, "hybrid") ** 2) + 256 / 225 * M.flip_variance(g, A).sum()
    se = np.array(se)
    assert abs(se.mean() - pred) <= 4 * se.std() / np.sqrt(len(se)) + 1e-15


def test_core_gates_and_split():
    for sweep, label in [("J_order", "k5_s8_pm_rho0.3"), ("J_order", "k8_s8_pm_rho0.3"),
                         ("J_threshold", "thr_g12_q3_rho0.3"), ("J_signs", "k10_s8_bal_rho0.3")]:
        g = G.make_game(sweep, 17, label, SMOKE_REP)
        rows, checks, errs = M.core_game(g, None)
        failed = [c for c in checks if not c["passed"]]
        assert not failed, failed[:3]
        assert len(rows) == 22
        for r in rows:
            if np.isfinite(r.get("q", np.nan)):
                assert abs(r["q"] + r["a"] + r["x"] - r["nmse"]) <= 1e-12 * max(r["nmse"], 1e-30)
        names = {c["check"] for c in checks}
        assert {"C1_enum", "C3_Q_hybrid", "C3_H22", "C3_A_simpson_5_4", "C4_effproj", "C8_neval"} <= names


def test_bal_gap_quadrature_part_zero():
    g = G.make_game("J_signs", 32, "k10_s8_bal_rho0.3", SMOKE_REP)
    rows, _, _ = M.core_game(g, None)
    em = [r for r in rows if r["method"] == "hybrid_exactmid"][0]
    assert abs(em["efficiency_gap"]) <= 1e-10 * np.sqrt(em["exact_norm_sq"])


def test_exactness_on_v4():
    g = G.make_game("J_amplitude", 33, "k8_s8_pm_rho0", SMOKE_REP)
    rows, checks, _ = M.core_game(g, None)
    ex = [c for c in checks if c["check"] == "C2_exact"]
    assert len(ex) == 22 and all(c["passed"] for c in ex)


def test_linearity_gate_detects_violation():
    gs = {lab: G.make_game("J_amplitude", 16, lab, SMOKE_REP) for lab in
          ("k8_s8_pm_rho0", "k8_s8_pm_rho0.3", "k8_s8_pm_pure")}
    errs = {}
    for lab, g in gs.items():
        _, _, errs[lab] = M.core_game(g, None)
    ok = []
    M.linearity_checks(gs, errs, ok)
    assert ok and all(c["passed"] for c in ok)
    errs["k8_s8_pm_rho0.3"]["hybrid"] = errs["k8_s8_pm_rho0.3"]["hybrid"] * 1.001 + 1e-6
    bad = []
    M.linearity_checks(gs, errs, bad)
    assert any((not c["passed"]) and c["method"] == "hybrid" for c in bad)


def test_warn_worker_uses_current_library():
    g = G.make_game("J_order", 16, "k7_s8_pm_rho0.3", SMOKE_REP)
    w = M.WarnClient()
    try:
        assert w.hello["current_library"] and w.hello["file"].startswith("shapcub")
        assert "vendor" not in w.hello["file"]
        rows, checks, _ = M.core_game(g, w)
    finally:
        w.close()
    h = [r for r in rows if r["method"] == "hybrid"][0]
    assert h["live_raw_maxdiff"] <= 1e-12 and h["fired_values"] == 1
    assert all(c["passed"] for c in checks if c["check"].startswith("C6"))


def test_regression_on_E_exact_and_reference():
    gl = [G.make_game("J_order", 16, "k4_s8_pm_rho0.3", SMOKE_REP + 5 * j) for j in range(2)] + \
         [G.make_game("J_order", 16, "k7_s8_pm_rho0.3", SMOKE_REP)]
    exs = [M.exact_quantities(g, enumerate_small=False) for g in gl]
    rows, checks, _ = M.regression_on_E(16, 0, gl, exs)
    assert all(c["passed"] for c in checks)
    assert sum(c["check"] == "C2_exact" for c in checks) == 2
    ref = []
    M.regression_reference_checks(16, 0, gl, exs, ref)
    bad = [c for c in ref if not c["passed"]]
    assert not bad, bad


def test_baselines_rows():
    if M.lightgbm_ok():
        pytest.skip("LightGBM not importable (set DYLD_LIBRARY_PATH on macOS)")
    g = G.make_game("J_order", 16, "k8_s8_pm_rho0.3", SMOKE_REP)
    ex = M.exact_quantities(g, enumerate_small=False)
    for m in M.BASELINES:
        r = M.baseline_call(g, ex, m, 528, "hybrid")
        assert r["status"] == "ok" and r["n_distinct"] <= 528
        if m.startswith("OddSHAP"):
            assert r["solver"] == "LGBMRegressor"
        if m == "kADDSHAP-3":
            assert "kadd_kernel" in r["solver"]
    g65 = G.make_game("J_order", 65, "k8_s8_pm_rho0.3", SMOKE_REP)
    r = M.baseline_call(g65, ex, "OddSHAP-eta5", 37058, "hybrid")
    assert r["status"] == "skipped:eta5_n65_cost"
