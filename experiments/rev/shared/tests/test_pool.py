"""shared/pool.py: membership, families, OddSHAP surrogate assertion, equality with the harness."""
import os
import sys

import numpy as np
import pytest

from shared import _paths, pool, reference, testgames


def test_small_n_pool_is_e2_pool():
    import common as C

    for n in (8, 12, 13, 14, 15, 30):
        assert [b for b, _ in pool.rev_baselines(n)] == C.baselines_for(n)


def test_large_n_pool():
    import common as C

    for n in (79, 101):
        names = [b for b, _ in pool.rev_baselines(n, require_validated=False)]
        assert set(names) == set(C.baselines_for(n)) | {"OddSHAP-eta5", "SVARM", "kADDSHAP-3"}
        assert "PolySHAP-3" not in names
        gated = [b for b, _ in pool.rev_baselines(n)]
        assert ("kADDSHAP-3" in gated) == pool.kadd_validated()
    with pytest.raises(ValueError):
        pool.rev_baselines(50)
    with pytest.raises(ValueError):
        pool.rev_fn("PolySHAP-3", 79, 160, 0)


def test_families_match_results_lib():
    figs = os.path.join(_paths.ROOT, "paper", "common")
    sys.path.insert(0, figs)
    try:
        import results_lib
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"results_lib not importable here: {e}")
    finally:
        sys.path.remove(figs)
    for b, fam in pool.FAMILY.items():
        assert results_lib.FAM[b] == fam


def test_lightgbm_surrogate_assertion():
    from shapiq import approximator as A
    from sklearn.tree import DecisionTreeRegressor

    ap = A.OddSHAP(12, interaction_factor=5, random_state=0)
    pool.assert_lightgbm_surrogate(ap)          # needs LightGBM importable (DYLD_LIBRARY_PATH on macOS)

    class Fake:
        _surrogate_template = DecisionTreeRegressor()

    with pytest.raises(pool.SurrogateError):
        pool.assert_lightgbm_surrogate(Fake())


@pytest.mark.parametrize("name", ["OddSHAP", "OddSHAP-eta5", "SVARM", "kADDSHAP-3", "KernelSHAP"])
def test_rev_build_equals_harness_at_small_n(name):
    import common as C

    n, budget, seed = 12, 200, 31
    g = testgames.rich_game(n, 1)
    phi, info = pool.rev_build(name, g, n, budget, seed)
    ref = C.build_baseline(name, n, budget, seed)(g)
    np.testing.assert_allclose(phi, ref, rtol=1e-12, atol=1e-14)
    if name.startswith("OddSHAP"):
        assert info["surrogate"] == "LGBMRegressor"


def test_kadd_at_n79_matches_harness_gelsy_small_budget():
    """n = 79, H(1,1) budget 160 (gelsy path of the harness, 160 x 82 240 matrix)."""
    n, budget, seed = 79, 160, 30
    g = testgames.rich_game(n, seed)
    info = {}
    phi = pool.rev_fn("kADDSHAP-3", n, budget, seed, info)(g)
    ref, _, _, solver = reference.harness_kadd(g, n, budget, seed)
    assert solver == "lstsq"
    assert np.linalg.norm(phi - ref) / np.linalg.norm(ref) <= 1e-6
    assert info["path"] == "odd"


def test_counted_calls_charge_the_sample():
    import common as C

    n, budget = 79, 160
    g = testgames.rich_game(n)
    exact = np.zeros(n) + 1.0
    v = g(np.vstack([np.zeros(n, bool), np.ones(n, bool)]))
    res = C.run_call(pool.rev_fn("kADDSHAP-3", n, budget, 30), g, exact, v[0], v[1], timeout=0)
    assert res["status"] == "ok" and res["n_distinct"] == budget
