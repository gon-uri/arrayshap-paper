"""Identity (11.2) for a sampled background and the covariance (11.3),
by exact enumeration of all background samples of a small pool (no Monte Carlo error)."""
import itertools

import numpy as np

import check_weights as CW
import common as C
import e3_blackbox as E3

N = 8
P0 = 5          # pool of background rows
B = 3           # rows per sample


def _setup():
    rng = np.random.default_rng(7)
    x = rng.normal(size=N)
    pool = rng.normal(size=(P0, N))
    A = rng.normal(size=(N, N))

    def f(Z):                                    # a non-additive model with interactions of all orders
        Z = np.atleast_2d(Z)
        return np.tanh(Z @ A).sum(1) + np.prod(np.cos(Z[:, :4]), axis=1) + Z[:, 0] * Z[:, 5] * Z[:, 7]

    E, W, _ = CW.assemble("hybrid", N, 3)
    U = np.stack([E3.value_of(f, x, pool[j:j + 1], E) for j in range(P0)], axis=1)   # (m, P0) single-row games
    full = np.stack([E3.enumerate_table(f, x, pool[j:j + 1], 4096) for j in range(P0)], axis=1)
    return E, W, U, full


def test_identity_library_rule_and_exact_values():
    E, W, U, full = _setup()
    fn = C.build_rule("hybrid", N, 3)
    rows = [0, 2, 2]                              # a sample with a repeated row
    vB = U[:, rows].mean(1)
    lhs = np.asarray(fn(CW.TableGame(E, vB)))
    rhs = np.mean([np.asarray(fn(CW.TableGame(E, U[:, j]))) for j in rows], axis=0)
    assert np.max(np.abs(lhs - rhs)) <= 1e-12 * (np.abs(W) @ np.abs(vB)).max()
    # the exact Shapley value is linear too
    tB = full[:, rows].mean(1)
    assert np.allclose(E3.shapley_direct(tB, N),
                       np.mean([E3.shapley_direct(full[:, j], N) for j in rows], axis=0), rtol=0, atol=1e-12)


def _enumerated_cov(W, U, samples):
    est = np.array([W @ U[:, list(s)].mean(1) for s in samples])
    mu = est.mean(0)
    return (est - mu).T @ (est - mu) / len(est)


def test_covariance_with_replacement_is_W_Sigma1_WT_over_B():
    E, W, U, _ = _setup()
    Sigma1 = np.cov(U, bias=True)                 # population covariance over the pool, (m, m)
    samples = list(itertools.product(range(P0), repeat=B))
    cov = _enumerated_cov(W, U, samples)
    pred = W @ Sigma1 @ W.T / B
    assert np.allclose(cov, pred, rtol=1e-10, atol=1e-12 * np.abs(pred).max())
    # equivalently: the covariance of the rule on one row, divided by B
    one = np.cov(W @ U, bias=True)
    assert np.allclose(pred, one / B, rtol=1e-10, atol=1e-14)
    # the correlated covariance is not the diagonal (fresh-row) one of Lemma 0
    diag = W @ np.diag(np.diag(Sigma1)) @ W.T / B
    assert np.max(np.abs(np.diag(diag) - np.diag(pred))) > 1e-6 * np.abs(np.diag(pred)).max()


def test_covariance_without_replacement_has_finite_population_correction():
    E, W, U, _ = _setup()
    Sigma1 = np.cov(U, bias=True)
    samples = list(itertools.permutations(range(P0), B))
    cov = _enumerated_cov(W, U, samples)
    pred = W @ Sigma1 @ W.T / B * (P0 - B) / (P0 - 1)
    assert np.allclose(cov, pred, rtol=1e-10, atol=1e-12 * np.abs(pred).max())


def test_squared_error_decomposition_11_3():
    E, W, U, full = _setup()
    samples = list(itertools.product(range(P0), repeat=B))
    phiP = E3.shapley_direct(full.mean(1), N)            # exact value of the population game
    vP = U.mean(1)
    mse = np.mean([np.sum((W @ U[:, list(s)].mean(1) - phiP) ** 2) for s in samples])
    Sigma1 = np.cov(U, bias=True)
    pred = np.sum((W @ vP - phiP) ** 2) + np.trace(W @ Sigma1 @ W.T) / B
    assert abs(mse - pred) <= 1e-10 * pred
