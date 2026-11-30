"""Fast checks of shared/kadd_kernel.py (synthetic games; each test well under a minute)."""
import numpy as np
import pytest

from shared import kadd_kernel as KK
from shared import reference, testgames

TOL = 1e-6        #: relative 1e-6 on the Shapley values


def test_gamma_matches_shapiq():
    from shapiq.approximator import kADDSHAP

    for order in range(1, 6):
        ap = kADDSHAP(8, max_order=order)
        # identical to shapiq's float table when built from the same Bernoulli array (bernoulli(n))
        np.testing.assert_array_equal(KK.kadd_gamma(order, n=8), ap._get_kadd_weights(order))
        # the exact rational table used by the kernel differs from shapiq's floats by < 1e-12
        gi, D = KK._gamma_exact(order)
        np.testing.assert_allclose(np.array([[gi[k][j] / D if j <= k else 0 for j in range(order + 1)]
                                             for k in range(order + 1)]),
                                   ap._get_kadd_weights(order), rtol=0, atol=1e-12)


@pytest.mark.parametrize("n,order", [(8, 3), (9, 5), (7, 4)])
def test_kernel_table_equals_explicit_gram(n, order):
    from shapiq.approximator import kADDSHAP
    from shapiq.approximator.regression import base as rb

    rng = np.random.default_rng(0)
    C = rng.random((60, n)) < rng.random((60, 1))
    ap = kADDSHAP(n, max_order=order)
    X, _ = rb._get_regression_matrices(np.zeros(n + 1), ap._get_kadd_weights(order), np.zeros(len(C)),
                                       C, order, n)
    sizes = np.array([len(T) for T in ap.interaction_lookup])
    s = C.sum(1)
    N11 = C.astype(int) @ C.T.astype(int)
    for part in ("odd", "all"):
        cols = (sizes % 2 == 1) if part == "odd" else np.ones(len(sizes), bool)
        ks = sorted(set(sizes[cols]))
        G = KK.kernel_table(n, ks)
        K = G[s[:, None], s[None, :], N11]
        Xc = X[:, cols]
        np.testing.assert_allclose(K, Xc @ Xc.T, rtol=1e-12, atol=1e-12 * np.abs(K).max())


def test_parity_of_basis():
    """gamma_k(j) = (-1)^k gamma_k(k - j): odd terms are odd under complementation."""
    gi, _ = KK._gamma_exact(7)
    for k in range(8):
        for j in range(k + 1):
            assert gi[k][j] == (-1) ** k * gi[k][k - j]


CASES = [
    # n, budget, order, pairing   (comments: regime of the full regression)
    (12, 26, 3, True),      # under-determined, odd block full row rank
    (12, 101, 3, True),     # one unpaired coalition -> full path
    (12, 250, 3, True),     # rank deficient (rank <= 1 + C(12,2) + m/2 < m)
    (12, 251, 3, True),     # rank deficient + unpaired
    (12, 500, 3, True),     # rank deficient
    (12, 1200, 3, True),    # determined (odd block over-determined)
    (16, 600, 3, True),     # rank deficient
    (16, 601, 3, True),     # rank deficient + unpaired
    (16, 1500, 3, True),    # determined in the odd block
    (12, 200, 3, False),    # shapiq's unpaired sampling
    (12, 600, 3, False),
    (12, 400, 2, True), (12, 401, 2, True), (12, 400, 4, True), (12, 401, 5, True),
    (30, 62, 3, True), (30, 497, 3, True), (30, 932, 3, True),   # E2 budgets at n = 30
]


@pytest.mark.parametrize("n,budget,order,pairing", CASES)
def test_agrees_with_harness_gelsy(n, budget, order, pairing):
    for seed in (0, 1):
        r = reference.compare(testgames.rich_game(n, seed), n, budget, seed, order, pairing)
        assert r["harness_solver"] == "lstsq"
        assert r["rel_diff"] <= TOL, r
        if not pairing or budget % 2 == 1:
            assert r["path"] == "full"


def test_paths_agree_on_paired_set():
    n, budget = 14, 700
    g = testgames.rich_game(n)
    _, C, w, _ = reference.harness_kadd(g, n, budget, 0)
    a = KK.solve_kadd(C, w, g(C), path="odd")
    b = KK.solve_kadd(C, w, g(C), path="full")
    assert a.path == "odd" and b.path == "full" and b.deficient
    assert np.linalg.norm(a.phi - b.phi) / np.linalg.norm(a.phi) < 1e-9


def test_odd_path_refuses_unpaired():
    n = 12
    g = testgames.rich_game(n)
    _, C, w, _ = reference.harness_kadd(g, n, 101, 0)
    with pytest.raises(ValueError, match="refused"):
        KK.solve_kadd(C, w, g(C), path="odd")


def test_exact_on_order3_game_full_enumeration():
    n = 10
    g = testgames.order_k_game(n, 3)
    C = testgames.all_coalitions(n)
    w = np.ones(len(C))
    res = KK.solve_kadd(C, w, g(C))
    exact = testgames.exact_shapley_terms(n, g.terms)
    assert res.path == "odd"
    assert np.sum((res.phi - exact) ** 2) / np.sum(exact ** 2) < 1e-24


def test_efficiency_multi_rhs_and_row_order():
    n, budget = 16, 900
    g1, g2 = testgames.rich_game(n, 0), testgames.rich_game(n, 5)
    _, C, w, _ = reference.harness_kadd(g1, n, budget, 3)
    V = np.stack([g1(C), g2(C)], 1)
    r = KK.solve_kadd(C, w, V)
    e = np.flatnonzero(C.sum(1) == 0)[0]
    f = np.flatnonzero(C.sum(1) == n)[0]
    np.testing.assert_allclose(r.phi.sum(0), V[f] - V[e], rtol=0, atol=1e-10)
    single = KK.solve_kadd(C, w, V[:, 1])
    np.testing.assert_allclose(single.phi, r.phi[:, 1], rtol=1e-10, atol=1e-12)
    perm = np.random.default_rng(1).permutation(len(C))
    shuffled = KK.solve_kadd(C[perm], w[perm], V[perm, 0])
    np.testing.assert_allclose(shuffled.phi, r.phi[:, 0], rtol=1e-8, atol=1e-10)


def test_input_checks():
    n = 6
    C = testgames.all_coalitions(n)
    w = np.ones(len(C))
    v = testgames.rich_game(n)(C)
    with pytest.raises(ValueError):
        KK.solve_kadd(C[1:], w[1:], v[1:])              # no empty coalition
    with pytest.raises(ValueError):
        KK.solve_kadd(np.vstack([C, C[5:6]]), np.r_[w, 1.0], np.r_[v, v[5]])   # duplicate
    with pytest.raises(ValueError):
        KK.solve_kadd(C, np.r_[w[:-3], 0.0, 1.0, 1.0], v)   # zero weight on an inner row


@pytest.mark.parametrize("n", [30, 79])
def test_structural_dependency_of_complete_layers_is_detected(n):
    """With the layers of size 1, 2 (and complements) complete, the odd block with the efficiency
    constraint has rank m - 1 exactly ((n-4) sum_{|S|=1} x_odd(S) - sum_{|S|=2} x_odd(S) is a
    multiple of the constraint row).  With uniform weights the computed remainder at n = 79 is
    4e-7 (singular-value scale): a cut at 1e-13 on the kernel diagonal kept it and gave errors of
    1e-3; the default cut must reject it, and the odd and full paths must agree."""
    import itertools

    rows = [np.zeros(n, bool), np.ones(n, bool)]
    for k in (1, 2):
        for T in itertools.combinations(range(n), k):
            r = np.zeros(n, bool)
            r[list(T)] = True
            rows += [r, ~r]
    C = np.array(rows)
    w = np.ones(len(C))
    V = testgames.rich_game(n)(C)
    a = KK.solve_kadd(C, w, V, path="odd")
    b = KK.solve_kadd(C, w, V, path="full")
    assert a.rank == a.m_kernel - 1 and a.separated and b.separated
    assert np.linalg.norm(a.phi - b.phi) / np.linalg.norm(b.phi) < 1e-8
