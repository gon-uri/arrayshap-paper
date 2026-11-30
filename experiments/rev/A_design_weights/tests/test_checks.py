"""The validation checks that run in seconds (synthetic games only)."""
import numpy as np
import pytest

import alib as L
import validate as V
from shared import fixed_sampler as FS
from shared import kadd_kernel as KK
from shared import testgames as TG


def test_check4_full_enumeration():
    recs = V.part_fullenum()
    bad = [r for r in recs if not r["ok"]]
    assert not bad, bad


def test_check6_identities_n12():
    n = 12
    E, _ = L.build_E(n, 0)
    vals = TG.rich_game(n, 4)(E)
    for w in L.WEIGHTINGS:
        assert L.rel(V.fit("KernelSHAP", n, E, vals, w), V.fit("kADDSHAP-2", n, E, vals, w)) <= L.TOL_CHECK6_KS
        wt = L.kernel_weights(E, w)
        p1 = KK.solve_kadd(E, wt, vals, order=1).phi
        p2 = KK.solve_kadd(E, wt, vals, order=2, path="full").phi
        assert L.rel(p1, p2) <= L.TOL_CHECK6_KERNEL


@pytest.mark.parametrize("n", [12, 13])
def test_check7_kernel_solver_equals_shapiq_path(n):
    E, _ = L.build_E(n, 1)
    for g in (TG.rich_game(n, 5), TG.order_k_game(n, 6, seed=2)):
        vals = g(E)
        for w in L.WEIGHTINGS:
            a = V.fit("kADDSHAP-3", n, E, vals, w)
            res = KK.solve_kadd(E, L.kernel_weights(E, w), vals, order=3)
            assert res.path == "odd"
            assert L.rel(res.phi, a) <= L.TOL_CHECK7


def test_check7_explicit_kernel_n16():
    recs = V.part_explicit16()
    assert all(r["ok"] for r in recs), recs


def test_check5_inside_class_exactness():
    n = 12
    E, D = L.build_E(n, 2)
    g4 = TG.order_k_game(n, 4, seed=1, n_terms=60)
    ex4 = TG.exact_shapley_terms(n, g4.terms)
    vals = g4(E)
    for w in L.WEIGHTINGS:
        for est in ("kADDSHAP-3", "PolySHAP-3"):
            assert V.nmse(V.fit(est, n, E, vals, w), ex4) < L.TOL_EXACT, (est, w)
        assert V.nmse(KK.solve_kadd(E, L.kernel_weights(E, w), vals, order=3).phi, ex4) < L.TOL_EXACT
    # template: K3 on D(2,2) is exact on V_4 too (Remark rem:kadd)
    vD = g4(D)
    assert V.nmse(np.asarray(L.shapiq_fn("kADDSHAP-3", n, 0, D, np.zeros(len(D)))(FS.FixedGame(D, values=vD))),
                  ex4) < L.TOL_EXACT
    g2 = TG.order_k_game(n, 2, seed=1, n_terms=40)
    ex2 = TG.exact_shapley_terms(n, g2.terms)
    for w in L.WEIGHTINGS:
        assert V.nmse(V.fit("KernelSHAP", n, E, g2(E), w), ex2) < L.TOL_KS_INSIDE
        # check 5k: the same estimator with an exact solve is exact
        assert V.nmse(KK.solve_kadd(E, L.kernel_weights(E, w), g2(E), order=1).phi, ex2) < L.TOL_EXACT


def test_own_weighting_gives_every_array_row_the_same_kadd_weight():
    """For KernelSHAP / kADD-SHAP 'own' gives every array row (incomplete size) the same
    effective weight; complete layers keep the kernel weight."""
    n = 14
    E, _ = L.build_E(n, 0)
    w = L.kernel_weights(E, "own")
    s = E.sum(1)
    inc = ~np.isin(s, [0, 1, 2, n - 2, n - 1, n])
    np.testing.assert_allclose(w[inc], w[inc][0], rtol=1e-12)
    np.testing.assert_allclose(L.kernel_weights(E, "kernel")[~inc], w[~inc], rtol=1e-12)


def test_reference_rows_and_exact_midpoint():
    """H22@E = H(2,2) on D(2,2); Simpson@E = simpson_oa with the same array; the efficiency
    correction is efficient; the hybrid with the exact midpoint is exact up to order 6."""
    import e3_blackbox as E3
    import shapcub

    n = 12
    g = TG.order_k_game(n, 6, seed=9, n_terms=80)
    t = g(E3.coalition_bits(np.arange(1 << n), n))
    lg = E3.LookupGame(t, n)
    ctx = L.synthetic_context(n, lg, E3.shapley_direct(t, n), False, table=t)
    E, D = L.build_E(n, 30)
    vals = lg(E)
    rows, phis = L.rule_rows(ctx, "t", E, D, vals, 30, 0.0, False, 60.0)
    np.testing.assert_allclose(phis["H22@E"], shapcub.hermite(lg, n, 2, 2).values, atol=1e-12)
    np.testing.assert_allclose(phis["Simpson@E"], shapcub.simpson_oa(lg, n, seed=30).values, atol=1e-12)
    assert abs(phis["hybrid-effcorr@E"].sum() - (t[-1] - t[0])) < 1e-10
    m = {r["method"]: r for r in rows}
    assert m["hybrid-exactmid@E"]["nmse"] < 1e-20
    np.testing.assert_allclose(L.banzhaf_from_table(t, n),
                               [np.mean([t[S | (1 << i)] - t[S] for S in range(1 << n) if not S >> i & 1])
                                for i in range(n)], atol=1e-12)
