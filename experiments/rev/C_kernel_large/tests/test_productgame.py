"""Product-game formulas against brute force on small random games (no inputs needed)."""
import numpy as np
import pytest

import productgame as PG


def brute(game, n):
    import e3_blackbox as E3

    masks = np.arange(1 << n)
    t = game(E3.coalition_bits(masks, n))
    return t, E3.shapley_direct(t, n), E3.moebius(t, n)


def random_svm(n, R=7, B=3, seed=0):
    rng = np.random.default_rng(seed)
    p = dict(mu=rng.normal(size=n), sd=rng.uniform(0.5, 2, size=n), sv=rng.normal(size=(R, n)),
             alpha=rng.normal(size=R), gamma=1.0 / n * 3, s=1.7, c=0.3, task="regression")
    x = rng.normal(size=n) * 2
    bg = rng.normal(size=(B, n)) * 2
    return p, x, bg


@pytest.mark.parametrize("n", [5, 8, 11])
def test_value_function_equals_model_on_imputed_rows(n):
    p, x, bg = random_svm(n)
    g = PG.ProductGame.from_params(p, x, bg)
    rng = np.random.default_rng(1)
    S = rng.random((50, n)) < 0.5
    Z = np.where(S[:, None, :], x[None, None, :], bg[None]).reshape(-1, n)
    direct = PG.svm_output(p, Z).reshape(50, len(bg)).mean(1)
    assert np.allclose(g(S), direct, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("n", [5, 8, 11])
def test_exact_A_B_C_and_orders_equal_brute_force(n):
    p, x, bg = random_svm(n)
    LU, LW, coef, const = PG.game_pairs(p, x, bg)
    game = PG.ProductGame(LU, LW, coef, const)
    t, phi_bf, mob = brute(game, n)
    phi_a, kap = PG.product_shapley(LU, LW, coef)
    phi_b, _ = PG.product_shapley(LU, LW, coef, q=n)
    nb = np.linalg.norm(phi_bf)
    assert np.linalg.norm(phi_a - phi_bf) / nb < 1e-12
    assert np.linalg.norm(phi_b - phi_bf) / nb < 1e-12
    assert abs(phi_a.sum() - (t[-1] - t[0])) < 1e-12 * max(1, abs(t).max())
    assert np.linalg.norm(kap) >= nb * (1 - 1e-12)
    # mpmath, per pair
    pairs = PG.product_shapley_pairs(LU[:4], LW[:4])
    for k in range(4):
        c = PG.esp_shapley_mp(LU[k], LW[k])
        assert np.allclose(c, pairs[k], rtol=1e-12, atol=1e-15)
    # order parts against the Moebius transform
    import e3_blackbox as E3

    po = E3.per_order_shapley(mob, n, lambda k: 1.0 / k)
    orders = PG.product_orders(LU, LW, coef, kmax=4)
    assert np.allclose(orders, po[1:5], rtol=1e-11, atol=1e-13 * nb)
    rec = PG.order_descriptors(phi_a, orders)
    cum = np.cumsum(po, 0)
    for k in (1, 2, 3, 4):
        assert abs(rec[f"tail_gt{k}"] - np.sum((phi_bf - cum[k]) ** 2) / nb ** 2) < 1e-10


def test_fold_gives_the_sub_game():
    n = 10
    p, x, bg = random_svm(n, seed=3)
    LU, LW, coef, const = PG.game_pairs(p, x, bg)
    full = PG.ProductGame(LU, LW, coef, const)
    rng = np.random.default_rng(4)
    free = np.sort(rng.choice(n, 6, replace=False))
    present = rng.random(n) < 0.5
    sub = PG.ProductGame(*PG.fold(LU, LW, coef, free, present), const)
    S = rng.random((40, 6)) < 0.5
    Sf = np.tile(present, (40, 1))
    Sf[:, free] = S
    assert np.allclose(sub(S), full(Sf), rtol=1e-13)
