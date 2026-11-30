"""Paper games of V1/V2: exact values against brute force, and the LS comparator."""
import numpy as np

import alg2
import paper_games as PG


def test_wvg_dp_equals_brute_force():
    for seed, n in ((0, 10), (1, 11)):
        g = PG.WVG(np.random.default_rng(seed).choice(np.arange(1, 40), n, replace=False))
        assert np.allclose(g.exact(), PG.brute_force(g, n), atol=1e-14)
    g = PG.WVG([2, 2, 3, 3, 4, 6], q=10)                 # integer quota on a reachable weight
    assert np.allclose(g.exact(), PG.brute_force(g, 6), atol=1e-14)


def test_airport_closed_form_equals_brute_force_with_ties():
    g = PG.Airport([10, 30, 30, 50, 20, 20, 90, 10, 60, 70])
    assert np.allclose(g.exact(), PG.brute_force(g, 10), atol=1e-12)


def test_prefix_values_match_game():
    rng = np.random.default_rng(0)
    for g in (PG.WVG(rng.choice(np.arange(1, 60), 9, replace=False)), PG.Airport(rng.integers(10, 101, 9))):
        O = alg2.latin_orders(9, 2, rng)
        pv = g.prefix_values(O)
        for r in range(len(O)):
            for j in range(10):
                c = np.zeros(9, bool)
                c[O[r, :j]] = True
                assert pv[r, j] == g(c[None, :])[0]


def test_ls_all_players_equals_generic_estimator():
    rng = np.random.default_rng(1)
    g = PG.Airport(rng.integers(10, 101, 11))
    O = alg2.latin_orders(11, 3, rng)
    est, _, _ = alg2.ls_estimates(alg2.SharedCache(g, 11), O, range(11))
    assert np.allclose(PG.ls_all_players(g, O), [est[i] for i in range(11)], atol=1e-12)


def test_paper_draws_fixed():
    w = PG.WVG.paper()
    a = PG.Airport.paper()
    assert w.n == 129 and len(set(w.w.tolist())) == 129 and w.w.min() >= 1 and w.w.max() <= 500
    assert a.n == 257 and a.w.min() >= 10 and a.w.max() <= 100 and np.all(np.diff(a.w) >= 0)
    assert np.array_equal(PG.WVG.paper().w, w.w)
