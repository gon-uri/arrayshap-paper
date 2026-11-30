"""Unit tests of Algorithm 2, on synthetic games only."""
from collections import Counter
from itertools import permutations

import numpy as np
import pytest
from scipy import stats

import alg2
from shared import testgames as TG


# ---------------------------------------------------------------- 1. Latin squares
def test_latin_squares_are_latin():
    rng = np.random.default_rng(0)
    for n in (5, 12, 30):
        O = alg2.latin_orders(n, 3, rng)
        assert O.shape == (3 * n, n)
        for s in range(3):
            L = O[s * n:(s + 1) * n]
            assert all(sorted(r) == list(range(n)) for r in L)            # rows are permutations
            assert all(sorted(c) == list(range(n)) for c in L.T)          # each player once per column


def test_latin_rows_uniform():
    rng = np.random.default_rng(1)
    perms = {p: k for k, p in enumerate(permutations(range(5)))}
    cnt = Counter()
    for _ in range(20_000):
        O = alg2.latin_orders(5, 1, rng)
        cnt[perms[tuple(int(x) for x in O[int(rng.integers(5))])]] += 1
    obs = np.array([cnt[k] for k in range(120)])
    assert stats.chisquare(obs).pvalue > 0.001


# ---------------------------------------------------------------- 2. key positions (1-based, by hand)
HAND = {
    (12, 6): [1, 3, 5, 8, 10, 12], (12, 21): list(range(1, 13)),
    (16, 6): [1, 4, 7, 10, 13, 16], (16, 21): list(range(1, 17)),
    (30, 6): [1, 7, 13, 18, 24, 30],
    (30, 21): [1, 2, 4, 5, 7, 8, 10, 11, 13, 14, 16, 17, 18, 20, 21, 23, 24, 26, 27, 29, 30],   # 15.5 -> 16
    (79, 6): [1, 17, 32, 48, 63, 79],
    (79, 21): [1, 5, 9, 13, 17, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 63, 67, 71, 75, 79],  # 20.5 -> 20, 59.5 -> 60
    (101, 6): [1, 21, 41, 61, 81, 101], (101, 21): list(range(1, 102, 5)),
    (129, 6): [1, 27, 52, 78, 103, 129],
    (129, 21): [1, 7, 14, 20, 27, 33, 39, 46, 52, 59, 65, 71, 78, 84, 91, 97, 103, 110, 116, 123, 129],
}


@pytest.mark.parametrize("n,t", list(HAND))
def test_key_positions_by_hand(n, t):
    assert (alg2.key_positions(n, t) + 1).tolist() == HAND[(n, t)]


def test_half_to_even_ties_exact():
    assert alg2.r_seq(30, 21)[10] == 15.5 and alg2.r_seq(79, 21)[5] == 20.5 and alg2.r_seq(79, 21)[15] == 59.5
    assert alg2.r_seq(12, 11)[5] == 6.5 and (alg2.key_positions(12, 11) + 1).tolist() == [1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12]


@pytest.mark.parametrize("n", [12, 13, 14, 15, 16, 30, 79, 101, 129, 257])
def test_t1_subset_t2_and_all_players_when_t2_ge_n(n):
    p1, p2 = set(alg2.key_positions(n, 6)), set(alg2.key_positions(n, 21))
    assert p1 <= p2
    if n <= 16:
        assert p2 == set(range(n))
        assert p1 <= set(alg2.key_positions(n, 11))
    assert min(p2) == 0 and max(p2) == n - 1


def test_key_players_stable_ties():
    phi = np.array([0.5, 0.1, 0.1, 0.3, 0.1, 0.9, 0.2, 0.4, 0.6, 0.7, 0.8, 0.0])
    order = np.argsort(phi, kind="stable")
    assert order[:4].tolist() == [11, 1, 2, 4]
    assert alg2.key_players(phi, 6).tolist() == order[[0, 2, 4, 7, 9, 11]].tolist()


# ---------------------------------------------------------------- 3. LS estimator
def test_ls_exact_on_additive_game_with_nonzero_empty():
    n = 9
    a = np.random.default_rng(2).normal(size=n)
    g = lambda C: 3.7 + np.atleast_2d(C).astype(float) @ a   # noqa: E731
    sc = alg2.SharedCache(g, n)
    O = alg2.latin_orders(n, 4, np.random.default_rng(3))
    est, keys, C = alg2.ls_estimates(sc, O, [0, 3, 8])
    assert np.allclose([est[0], est[3], est[8]], a[[0, 3, 8]], atol=1e-13)


def test_ls_unbiased():
    n = 8
    g = TG.order_k_game(n, 3, seed=5, n_terms=25)
    ex = TG.exact_shapley_terms(n, g.terms)
    sc = alg2.SharedCache(g, n)
    rng = np.random.default_rng(4)
    E = np.array([[v for _, v in sorted(alg2.ls_estimates(sc, alg2.latin_orders(n, 1, rng), range(n))[0].items())]
                  for _ in range(2000)])
    se = E.std(0, ddof=1) / np.sqrt(len(E))
    assert np.all(np.abs(E.mean(0) - ex) <= 4 * se + 1e-12)


# ---------------------------------------------------------------- 4. authors' counter
def test_authors_counter_hand_example():
    O = np.array([[0, 1, 2, 3, 4], [2, 0, 4, 1, 3]])
    assert alg2.authors_count(O, [0, 1]) == 2 + 4
    assert alg2.authors_count(O, [2, 4]) == 4 + 3
    assert alg2.authors_count(O, []) == 0


# ---------------------------------------------------------------- 5. OLS test
def test_ols_against_independent_computation():
    rng = np.random.default_rng(6)
    for _ in range(20):
        x = rng.normal(size=6)
        y = 0.3 + 1.7 * x + rng.normal(scale=0.5, size=6)
        T = alg2.linearity_test(x, y)
        A = np.column_stack([np.ones(6), x])
        beta, res, *_ = np.linalg.lstsq(A, y, rcond=None)
        sse = float(np.sum((y - A @ beta) ** 2))
        cov = sse / 4 * np.linalg.inv(A.T @ A)
        p = 2 * stats.t.sf(np.abs(beta / np.sqrt(np.diag(cov))), 4)
        r2 = 1 - sse / np.sum((y - y.mean()) ** 2)
        assert np.allclose([T.intercept, T.slope], beta, rtol=1e-10, atol=1e-12)
        assert np.allclose([T.p_intercept, T.p_slope], p, rtol=1e-8, atol=1e-14)
        assert abs(T.r2 - r2) < 1e-12
        assert T.passed == bool(p[1] < 0.05 and p[0] > 0.05 and r2 > 0.75)


def test_ols_degenerate_cases():
    x = np.arange(6.0)
    assert not alg2.linearity_test(np.ones(6), x).passed           # var(x) = 0
    assert alg2.linearity_test(np.ones(6), x).note == "var_x_zero"
    assert alg2.linearity_test(x, np.ones(6)).note == "var_y_zero"
    T = alg2.linearity_test(x, 2.0 * x)                              # SSE = 0 exactly, intercept 0
    assert T.note == "sse_zero" and T.p_slope == 0 and T.p_intercept == 1.0 and T.passed
    T = alg2.linearity_test(x, 2.0 * x + 4.0)                        # SSE = 0, intercept non-zero
    assert T.note == "sse_zero" and T.p_intercept == 0.0 and not T.passed


# ---------------------------------------------------------------- 6. smoother
def test_smoother_linear_exact_and_fallbacks():
    x = np.linspace(-1, 2, 21)
    f, fit, k = alg2.fit_smoother(x, 3 * x - 1)
    assert fit == "spline" and k == 21
    assert np.allclose(f(np.array([-0.3, 0.7, 1.9])), 3 * np.array([-0.3, 0.7, 1.9]) - 1, atol=1e-8)
    f, fit, k = alg2.fit_smoother([0.0, 0.0, 1.0, 1.0, 2.0], [1.0, 3.0, 2.0, 4.0, 5.0])   # ties merged
    assert fit == "line" and k == 3
    b1, b0 = np.polyfit([0, 1, 2], [2, 3, 5], 1, w=np.sqrt([2, 2, 1]))
    assert np.allclose(f(np.array([0.5])), b0 + b1 * 0.5)
    f, fit, k = alg2.fit_smoother([1.0, 1.0 + 1e-15, 1.0], [0.0, 1.0, 2.0])
    assert fit == "none" and k == 1 and np.allclose(f(np.array([5.0, 6.0])), [5.0, 6.0])
    x = np.array([0.0, 1.0, 2.0, 2.0, 3.0, 4.0, 5.0])
    f, fit, k = alg2.fit_smoother(x, x ** 2)
    assert fit == "spline" and k == 6


def test_shrink_and_undefined():
    out, f, ok = alg2.shrink(np.array([1.0, 3.0]), 1.0, 9.0)
    assert ok and f == 2.0 and out.tolist() == [2.0, 6.0]
    out, f, ok = alg2.shrink(np.array([1.0, -1.0]), 0.0, 1.0)
    assert not ok and np.isnan(f) and out.tolist() == [1.0, -1.0]


# ---------------------------------------------------------------- 7. exactness on order-4 games
@pytest.mark.parametrize("n", [12, 16, 30])
def test_exactness_class(n):
    g = TG.order_k_game(n, 4, seed=n, n_terms=40)
    ex = TG.exact_shapley_terms(n, g.terms)
    r = alg2.ffd_rd_corr(g, n, perm_seed=0, ls_seeds=list(range(10)))
    nn = float(np.sum(ex ** 2))
    assert np.sum((r.alg1.phi - ex) ** 2) / nn < 1e-24
    assert np.sum((r.shrink - ex) ** 2) / nn < 1e-24
    passed = [s.details[alg2.MAIN]["passed"] for s in r.seeds]
    assert np.mean(passed) >= 0.7
    for s in r.seeds:
        if s.details[alg2.MAIN]["passed"]:
            assert np.sum((s.estimates[alg2.MAIN] - ex) ** 2) / nn < 1e-24


def test_variants_consistent_on_spline_branch():
    from paper_games import WVG

    n = 16
    g = WVG(np.random.default_rng(16).choice(np.arange(1, 101), n, replace=False))
    r = alg2.ffd_rd_corr(g, n, perm_seed=0, ls_seeds=list(range(6)))
    seen = set()
    for s in r.seeds:
        d = s.details
        seen.add(d[alg2.MAIN]["branch"])
        if d[alg2.MAIN]["branch"] == "spline":
            v0, vN = r.alg1.v0, r.alg1.vN
            assert abs(s.estimates[alg2.RESHRINK].sum() - (vN - v0)) < 1e-10
            assert d[alg2.MAIN]["main_count"] >= d[alg2.T2S]["main_count"]       # T2 = all players at n <= 16
            assert d[alg2.MAIN]["authors_count"] > d[alg2.MAIN]["alg1_count"]
        if not d[alg2.TEXTREG]["passed"] and not d[alg2.MAIN]["passed"]:
            assert np.array_equal(s.estimates[alg2.TEXTREG], s.estimates[alg2.MAIN])
        assert d[alg2.MAIN]["decided_differently"] == int(d[alg2.MAIN]["passed"] != d[alg2.TEXTREG]["passed"])
    assert "spline" in seen


# ---------------------------------------------------------------- 8. union count
@pytest.mark.parametrize("n", [12, 30, 79])
def test_union_count_independent(n):
    g = TG.rich_game(n)
    r = alg2.ffd_rd_corr(g, n, perm_seed=3, ls_seeds=[3, 1003])
    for s in r.seeds:
        for m, d in s.details.items():
            assert alg2.union_count_independent(r.alg1, s, alg2.stages_of(m, d)) == d["main_count"]
            assert d["main_count"] >= r.alg1.n_distinct


def test_alg1_equals_library_and_theory():
    import shapcub
    from shapcub import theory

    n = 14
    g = TG.rich_game(n)
    a1 = alg2.run_alg1(alg2.SharedCache(g, n), n, 7)
    ref = shapcub.ffd_rd(g, n, seed=7, batch_size=20_000)
    assert np.array_equal(a1.phi, ref.values)
    assert a1.n_distinct == ref.n_evaluations == theory.n_evaluations("ffd_rd", n, seed=7)


def test_metrics_equal_run_call():
    import common as C

    n = 12
    g = TG.rich_game(n)
    ex = TG.brute_shapley(n, g)
    est = ex + np.random.default_rng(0).normal(scale=0.01, size=n)
    v0, vN = float(g(np.zeros((1, n), bool))[0]), float(g(np.ones((1, n), bool))[0])
    ref = C.run_call(lambda gg: est, g, ex, v0, vN)
    mine = alg2.metrics(est, ex, v0, vN)
    for k in ("nmse", "sq_err", "exact_norm_sq", "small_norm", "max_abs_err", "efficiency_gap", "status", "n_zero"):
        assert mine[k] == ref[k], k


def test_deterministic_seeds():
    n = 15
    g = TG.rich_game(n)
    a = alg2.ffd_rd_corr(g, n, perm_seed=2, ls_seeds=[2, 1002])
    b = alg2.ffd_rd_corr(g, n, perm_seed=2, ls_seeds=[2, 1002])
    for sa, sb in zip(a.seeds, b.seeds):
        for m in sa.estimates:
            assert np.array_equal(sa.estimates[m], sb.estimates[m])
            assert sa.details[m]["main_count"] == sb.details[m]["main_count"]
