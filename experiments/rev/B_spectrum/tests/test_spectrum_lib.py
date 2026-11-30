"""Synthetic checks (seconds; no saved results are read)."""
from __future__ import annotations

import os
import sys
from itertools import combinations

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import spectrum_lib as L  # noqa: E402

import shapcub  # noqa: E402  (frozen copy, put first on sys.path by spectrum_lib)
from shapcub import designs, rules  # noqa: E402


class Lookup:
    def __init__(self, t, n):
        self.t, self.n, self.n_players = t, n, n
        self.w = (1 << np.arange(n)).astype(np.int64)

    def __call__(self, c):
        c = np.atleast_2d(np.asarray(c, dtype=bool))
        return self.t[c.astype(np.int64) @ self.w]


def test_frozen_library_is_used():
    vendor = os.path.join(L.EXP, "vendor")
    assert os.path.abspath(shapcub.__file__).startswith(vendor + os.sep)


def test_weights_match_library():
    assert np.allclose(rules._W_HYBRID, L.W_HYBRID, rtol=0, atol=1e-15)
    assert np.allclose(rules._W_SIMPSON, L.W_SIMPSON, rtol=0, atol=1e-15)


def test_constants():
    for k in range(3, 7):
        assert abs(L.e_hybrid(k)) <= 1e-15
    assert L.r_hybrid(7) == pytest.approx(-1 / 120, abs=1e-15)
    assert L.e_hybrid(7) == pytest.approx(-1 / 840, abs=1e-15)
    assert L.r_hybrid(8) == pytest.approx(-0.033, abs=5e-4)
    assert L.r_hybrid(10) == pytest.approx(-0.156, abs=5e-4)
    assert L.r_hybrid(12) == pytest.approx(-0.40, abs=5e-3)
    assert L.r_hybrid(16) == pytest.approx(-1.27, abs=5e-3)
    assert L.r_h22(5) == pytest.approx(-1 / 6)
    assert L.r_h22(6) == pytest.approx(-1 / 2)
    assert L.r_h22(10) == pytest.approx(-3.5)
    assert L.r_simpson(5) == pytest.approx(0.042, abs=5e-4)
    assert L.r_simpson(10) == pytest.approx(0.68, abs=5e-3)
    # the general formulas vanish where the rules are exact
    for k in (3, 4):
        assert abs(k / 6 + (4 / 3) * k * 2.0 ** -k - 1) <= 1e-15
        assert -(k - 3) * (k - 4) / 12 == 0


def pure_order_table(n, k, rng):
    m = np.zeros(1 << n)
    for T in combinations(range(n), k):
        m[sum(1 << i for i in T)] = rng.normal()
    m[0] = rng.normal()
    return L.zeta(m, n), m


@pytest.mark.parametrize("n", [10, 12])
def test_pure_order_games(n):
    """Measured hybrid / Simpson quadrature error (exact midpoint) equals r(k) c_k; H(2,2) error equals
    r_22(k) c_k; err = Q + A; array part by order vanishes for k <= 4."""
    rng = np.random.default_rng(100 + n)
    for k in range(1, 11):
        t, m = pure_order_table(n, k, rng)
        phi = L.shapley_from_table(t, n)
        c = L.per_order_components(L.moebius(t, n), n)
        assert np.abs(c.sum(0) - phi).max() <= 1e-12 * np.linalg.norm(phi)
        assert np.abs(np.delete(c, k, axis=0)).max() <= 1e-12 * np.linalg.norm(phi)
        res = shapcub.hybrid(Lookup(t, n), n, seed=7, levels=True)
        lv = {r.rule: r for r in res.levels}
        bz = L.banzhaf_from_table(t, n)
        d = L.decompose(phi, c, res.nodes, bz, res.values, lv["simpson_oa"].values, lv["hermite(2,2)"].values)
        u = np.linalg.norm(phi)
        assert np.linalg.norm(d["Q_nodes"] - L.r_hybrid(k) * c[k]) <= 1e-12 * u
        assert np.linalg.norm(d["Q_nodes"] - d["Q_spec"]) <= 1e-12 * u
        assert np.linalg.norm(d["err"] - d["Q_nodes"] - d["A"]) <= 1e-12 * u
        assert np.linalg.norm(d["S_Q_nodes"] - L.r_simpson(k) * c[k]) <= 1e-12 * u
        assert np.linalg.norm(d["H22_err"] - L.r_h22(k) * c[k]) <= 1e-12 * u
        assert np.linalg.norm(d["H22_err"] - d["H22_pred"]) <= 1e-12 * u
        assert np.linalg.norm(d["S_err"] - d["S_Q_nodes"] - d["S_A"]) <= 1e-12 * u
        if k <= 4:                                  # inside the exactness class: no error at all
            assert d["nmse"] < 1e-24 and d["q"] < 1e-24 and d["a"] < 1e-24
        A = designs.assign_columns(n, None, 7)
        Dk = L.array_part_by_order(m, n, A, c)
        assert np.linalg.norm(L.MID_HYBRID * Dk.sum(0) - d["A"]) <= 1e-12 * u
        assert np.linalg.norm(Dk[:5]) <= 1e-12 * u


def test_banzhaf_and_array_on_random_game():
    n = 11
    rng = np.random.default_rng(5)
    t = rng.normal(size=1 << n)
    m = L.moebius(t, n)
    assert np.allclose(L.zeta(m, n), t, atol=1e-12)
    c = L.per_order_components(m, n)
    phi = L.shapley_from_table(t, n)
    assert np.linalg.norm(c.sum(0) - phi) <= 1e-10 * np.linalg.norm(phi)
    bz = L.banzhaf_from_table(t, n)
    assert np.linalg.norm(bz - L.banzhaf_from_components(c)) <= 1e-10 * np.linalg.norm(bz)
    A = designs.assign_columns(n, None, 3)
    vals = t[L.mask_index(A)]
    assert np.allclose(L.array_contrast(A, vals), rules._banzhaf_from_array(A, vals), atol=1e-13)
    Dk = L.array_part_by_order(m, n, A, c)
    assert np.linalg.norm(Dk.sum(0) - (L.array_contrast(A, vals) - bz)) <= 1e-10 * np.linalg.norm(phi)
    assert np.linalg.norm(Dk[:5]) <= 1e-10 * np.linalg.norm(phi)


# --------------------------------------------------------------------------- trees
def random_tree(rng, n, depth, rule_le):
    feat, thr, left, right, value = [], [], [], [], []

    def grow(d):
        idx = len(feat)
        feat.append(-1)
        thr.append(np.nan)
        left.append(-1)
        right.append(-1)
        value.append(0.0)
        if d == depth or (d >= 2 and rng.random() < 0.15):
            value[idx] = float(rng.normal()) if rng.random() > 0.1 else 0.0
            return idx
        feat[idx] = int(rng.integers(n))
        thr[idx] = float(np.float32(rng.normal()))
        left[idx] = grow(d + 1)
        right[idx] = grow(d + 1)
        return idx

    grow(0)
    return dict(left=np.array(left), right=np.array(right), feature=np.array(feat), threshold=np.array(thr),
                value=np.array(value))


def random_ensemble(rng, n, n_trees=3, depth=4, rule="le"):
    trees = [random_tree(rng, n, depth, rule == "le") for _ in range(n_trees)]
    width = max(len(t["value"]) for t in trees)
    table = np.zeros((len(trees), width))
    for k, t in enumerate(trees):
        table[k, : len(t["value"])] = t["value"]
    return dict(kind="test", left_rule=rule, base=0.3, scale=0.5, trees=trees, leaf_table=table, n_trees=len(trees))


@pytest.mark.parametrize("rule", ["le", "lt"])
def test_leaf_dividends_against_bruteforce(rule):
    import common as C
    import e3_blackbox as E3

    rng = np.random.default_rng(11 if rule == "le" else 12)
    n, nb = 8, 6
    for _ in range(3):
        ens = random_ensemble(rng, n, rule=rule)
        x = rng.normal(size=n).astype(np.float32).astype(float)
        bg = rng.normal(size=(nb, n)).astype(np.float32).astype(float)
        bg[0, :3] = x[:3]                            # ties between x and a background row
        coal = E3.coalition_bits(np.arange(1 << n), n)
        Z = np.where(coal[:, None, :], x[None, None, :], bg[None, :, :]).reshape(-1, n)
        t = C.ensemble_predict_numpy(ens, Z).reshape(1 << n, nb).mean(1)
        m = L.moebius(t, n)
        md = L.leaf_dividends_dense(ens, x, bg)
        assert np.abs(md - m).max() <= 1e-12 * max(1.0, np.abs(m).max())
        c_tab = L.per_order_components(m, n)
        c_leaf = L.leaf_components(ens, x, bg)
        phi = C.path_exact(ens, x, bg)
        assert np.abs(c_leaf - c_tab).max() <= 1e-12 * max(np.linalg.norm(phi), 1e-12)
        assert np.linalg.norm(c_leaf.sum(0) - phi) <= 1e-12 * max(np.linalg.norm(phi), 1e-12)
        assert np.linalg.norm(L.banzhaf_from_components(c_leaf) - L.banzhaf_from_table(t, n)) <= 1e-12


def test_spectrum_summaries():
    rng = np.random.default_rng(3)
    n = 9
    t = rng.normal(size=1 << n)
    c = L.per_order_components(L.moebius(t, n), n)
    phi = c.sum(0)
    s = L.spectrum_summaries(c, phi)
    assert s["proj"].sum() == pytest.approx(1.0, abs=1e-12)
    assert s["share"][1:].sum() == pytest.approx(1.0, abs=1e-12)
    t7 = c[7:].sum(0)
    assert s["tail7"] == pytest.approx(t7 @ t7 / (phi @ phi), rel=1e-12)
    assert L.check_unit(np.zeros(3)) == 1e-6
