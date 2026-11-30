"""Noise generator (V2, quick version), noisy and cached games, replication."""
import numpy as np

import noise as NZ


def _coal(m, n, seed=0):
    return np.random.default_rng(seed).random((m, n)) < 0.5


def test_hash_normal_deterministic_and_order_invariant():
    C = _coal(5000, 30)
    key = NZ.noise_key("d", "m", 3, 1, 0)
    z = NZ.hash_normal(key, C)
    perm = np.random.default_rng(1).permutation(len(C))
    assert np.array_equal(NZ.hash_normal(key, C[perm]), z[perm])
    f = NZ.NoiseField(key)
    assert np.array_equal(f(C[perm]), z[perm]) and np.array_equal(f(C), z)
    assert np.array_equal(NZ.hash_normal(key, C[:10]), z[:10])


def test_keys_separate_draws_replicates_games():
    C = _coal(3000, 20)
    base = NZ.hash_normal(NZ.noise_key("d", "m", 0, 0, 0), C)
    for other in (("d", "m", 0, 1, 0), ("d", "m", 0, 0, 1), ("d", "m", 1, 0, 0), ("d", "x", 0, 0, 0)):
        z = NZ.hash_normal(NZ.noise_key(*other), C)
        assert abs(np.corrcoef(base, z)[0, 1]) < 4 / np.sqrt(len(C))


def test_v2_quick():
    import validate

    rec = validate.v2_check(100_000, n=40)
    assert rec["passed"], rec


def test_strictly_inside_unit_interval():
    h = np.array([0, 2**64 - 1], dtype=np.uint64)
    z = NZ.z_from_hash(h)
    assert np.all(np.isfinite(z)) and z[0] < -8 and z[1] > 8


class Lin:
    def __init__(self, n, a):
        self.n, self.a, self.calls = n, a, 0

    def __call__(self, c):
        self.calls += 1
        return np.atleast_2d(np.asarray(c, float)) @ self.a


def test_noisy_game_and_replicates():
    n = 10
    a = np.arange(n, dtype=float)
    C = _coal(400, n)
    C[0], C[1] = False, True
    f = [NZ.NoiseField(NZ.noise_key("d", "m", 0, 0, q)) for q in range(3)]
    g0 = NZ.NoisyGame(Lin(n, a), 0.0, f)
    assert np.array_equal(g0(C), C @ a)
    g = NZ.NoisyGame(Lin(n, a), 0.5, f[:1])
    assert np.allclose(g(C) - C @ a, 0.5 * NZ.hash_normal(f[0].key, C))
    reps = NZ.rep_sizes(n)
    gr = NZ.NoisyGame(Lin(n, a), 0.5, f, reps)
    z = (gr(C) - C @ a) / 0.5
    sel = np.isin(C.sum(1), list(reps))
    zs = [NZ.hash_normal(x.key, C) for x in f]
    assert np.allclose(z[sel], np.mean(zs, 0)[sel])
    assert np.allclose(z[~sel], zs[0][~sel])
    assert np.allclose(NZ.z_effective(f, C, reps), z)


def test_cached_game_evaluates_each_coalition_once():
    n = 8
    base = Lin(n, np.ones(n))
    cg = NZ.CachedGame(base)
    C = _coal(100, n)
    v1 = cg(C)
    v2 = cg(np.vstack([C, C]))
    assert np.array_equal(v2, np.concatenate([v1, v1]))
    assert cg.n_evaluated == len({r.tobytes() for r in C})


def test_replication_factor_matches_the_design():
    import common as C

    for n, r in ((30, 5), (79, 25), (101, 22)):
        assert NZ.replication_factor(n, C.rule_count("hybrid", n, 0)) == r


def test_levels_grid():
    assert len(NZ.TAU) == 13 and abs(NZ.TAU[0] - 1e-5) < 1e-20 and abs(NZ.TAU[12] - 10) < 1e-12
    assert NZ.LEVELS["A"] == list(range(2, 13)) and NZ.LEVELS["B"] == list(range(9))
