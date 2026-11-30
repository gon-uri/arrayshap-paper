"""Closed forms of games.py against brute force (check 1), on draws outside
the experiment (reps >= 900)."""

from math import comb, factorial

import numpy as np
import pytest

import games as G
from conftest import SMOKE_REP


def brute(game):
    n = game.n
    t = G.enumerate_values(game)
    masks = np.arange(1 << n)
    pc = np.array([bin(m).count("1") for m in masks])
    w = np.array([factorial(s) * factorial(n - s - 1) / factorial(n) for s in range(n)])
    phi, bz = np.zeros(n), np.zeros(n)
    for i in range(n):
        S = masks[((masks >> i) & 1) == 0]
        d = t[S | (1 << i)] - t[S]
        phi[i] = np.sum(w[pc[S]] * d)
        bz[i] = d.mean()
    return t, phi, bz


def test_cell_counts():
    tot = 0
    for n in G.NS:
        cs = G.cells(n)
        assert len({(c.sweep, c.label) for c in cs}) == len(cs)
        tot += sum(G.REPS[c.sweep] for c in cs)
        assert sum(c.sweep == "J_order" for c in cs) == {16: 7, 17: 8}.get(n, 10)
        assert sum(c.sweep == "J_sparsity" for c in cs) == 14
        assert sum(c.sweep == "J_signs" for c in cs) == 4
        assert sum(c.sweep == "J_amplitude" for c in cs) == 9
        assert sum(c.sweep == "J_threshold" for c in cs) == 18
    assert tot == 3260


@pytest.mark.parametrize("sweep,label", [("J_order", "k5_s8_pm_rho0.3"), ("J_signs", "k6_s8_bal_rho0.3"),
                                         ("J_threshold", "thr_g8_q2_rho0.3"), ("J_threshold", "thr_gfull_qhalf_pure"),
                                         ("J_amplitude", "k8_s8_pm_pure"), ("J_sparsity", "k10_s4_pm_rho0.3")])
def test_closed_forms_vs_enumeration(sweep, label):
    n = 16
    game = G.make_game(sweep, n, label, SMOKE_REP)
    t, phi_b, bz_b = brute(game)
    phi, bz = game.shapley(), game.banzhaf()
    sc = np.linalg.norm(phi_b)
    assert np.linalg.norm(phi - phi_b) <= 1e-10 * sc
    assert np.linalg.norm(bz - bz_b) <= 1e-10 * max(np.linalg.norm(bz_b), 1e-300)
    assert abs(phi.sum() - (t[-1] - t[0])) <= 1e-10 * sc
    assert np.all(np.abs(phi[game.nulls]) <= 1e-12 * np.abs(phi).max())
    # pair index (Shapley interaction index) by brute force for two pairs
    for i, j in [(0, 1), (2, 5)]:
        masks = np.arange(1 << n)
        S = masks[(((masks >> i) & 1) == 0) & (((masks >> j) & 1) == 0)]
        pc = np.array([bin(m).count("1") for m in S])
        wv = np.array([factorial(s) * factorial(n - s - 2) / factorial(n - 1) for s in range(n - 1)])
        d = t[S | (1 << i) | (1 << j)] - t[S | (1 << i)] - t[S | (1 << j)] + t[S]
        tot = float(np.sum(wv[pc] * d))
        assert abs(game.pair_index()[i, j] - tot) <= 1e-10 * max(1.0, abs(tot))


def test_scale_and_bal():
    n = 17
    g = G.make_game("J_signs", n, "k10_s8_bal_rho0.3", SMOKE_REP)
    assert abs(g.lam * g.resid_coefs.sum()) < 1e-15        # M_k = 0 exactly
    g = G.make_game("J_order", n, "k8_s8_pm_rho0.3", SMOKE_REP)
    assert abs(g.norms["phi_lam_r"] - 0.3 * g.norms["phi_low"]) <= 1e-12 * g.norms["phi_low"]
    p = G.make_game("J_amplitude", n, "k8_s8_pm_pure", SMOKE_REP)
    assert abs(p.norms["phi_lam_r"] - 1.0) < 1e-12
    a0 = G.make_game("J_amplitude", n, "k8_s8_pm_rho0", SMOKE_REP)
    a3 = G.make_game("J_amplitude", n, "k8_s8_pm_rho3", SMOKE_REP)
    assert a0.resid_groups == a3.resid_groups == p.resid_groups      # one draw per rep across rho
    assert np.array_equal(a0.nulls, a3.nulls)
    assert a0.lam == 0.0
    c0 = G.cell_by_label(n, "J_amplitude", "k8_s8_pm_rho0")
    c3 = G.cell_by_label(n, "J_amplitude", "k8_s8_pm_rho3")
    assert np.array_equal(G.flip_masks(c0, n, 3), G.flip_masks(c3, n, 3))
    assert G.baseline_seed(c0, n, 3) == G.baseline_seed(c3, n, 3)


def test_threshold_closed_forms():
    for n, label in [(32, "thr_g12_q3_rho0.3"), (65, "thr_gfull_q2_pure")]:
        g = G.make_game("J_threshold", n, label, SMOKE_REP)
        gg, q = len(g.thr_G), g.thr_q
        phi = g.shapley()
        assert np.allclose(phi[g.thr_G], [x for x in phi[g.thr_G]])
        lam_part = g.lam / gg
        low = phi.copy()
        # threshold part of phi is lam/g on G: check through the Banzhaf identity too
        bz = g.banzhaf()
        ref = g.lam * comb(gg - 1, q - 1) / 2 ** (gg - 1)
        g2 = G.make_game("J_threshold", n, label, SMOKE_REP)
        g2.lam = 0.0
        assert np.allclose(phi[g.thr_G] - g2.shapley()[g.thr_G], lam_part, rtol=1e-12, atol=1e-14)
        assert np.allclose(bz[g.thr_G] - g2.banzhaf()[g.thr_G], ref, rtol=1e-10, atol=1e-14)
        e, f = g.grand_values()
        assert abs(phi.sum() - (f - e)) < 1e-9 * np.abs(phi).sum()
