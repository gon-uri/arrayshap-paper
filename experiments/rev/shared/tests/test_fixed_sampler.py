"""shared/fixed_sampler.py: shapiq estimators on a fixed coalition set."""
import os
import re
from math import comb

import numpy as np
import pytest

from shared import _paths
from shared import fixed_sampler as FS
from shared import testgames


def _shapiq_dir():
    import shapiq

    return os.path.join(os.path.dirname(shapiq.__file__), "approximator", "regression")


def test_estimators_use_only_the_stubbed_members():
    files = [os.path.join(_shapiq_dir(), f) for f in
             ("base.py", "kadd_shap.py", "kernelshap.py", "polyshap.py", "oddshap.py")]
    files.append(os.path.join(_paths.EXPERIMENTS, "common.py"))
    used = set()
    for f in files:
        used |= set(re.findall(r"_sampler\.([A-Za-z_]\w*)", open(f).read()))
    assert used <= set(FS.SAMPLER_MEMBERS), used - set(FS.SAMPLER_MEMBERS)


def _estimators(n, seed, budget):
    import common as C
    from shapiq import approximator as A

    return {
        "KernelSHAP": lambda: C.stable_regression("KernelSHAP")(n, pairing_trick=True, random_state=seed),
        "kADDSHAP-3": lambda: C.stable_regression("kADDSHAP")(n, max_order=3, pairing_trick=True, random_state=seed),
        "kADDSHAP-2-unpaired": lambda: C.stable_regression("kADDSHAP")(n, max_order=2, pairing_trick=False,
                                                                       random_state=seed),
        "OddSHAP": lambda: A.OddSHAP(n, interaction_factor=10, random_state=seed),
        "OddSHAP-eta5": lambda: A.OddSHAP(n, interaction_factor=5, random_state=seed),
        "PolySHAP-3": lambda: A.PolySHAP(n, max_order=3, pairing_trick=True, random_state=seed),
    }


@pytest.mark.parametrize("n,budget", [(12, 300), (12, 301), (14, 600)])
def test_reproduces_shapiq_on_its_own_sample(n, budget):
    import common as C

    seed = 3
    g = testgames.rich_game(n, seed)
    for name, make in _estimators(n, seed, budget).items():
        ap = make()
        ref = C.sv_from_iv(ap.approximate(budget, g), n)
        coal, la = FS.log_adj_from_sampler(ap._sampler)
        fixed = FS.FixedSampler(coal, la)
        fg = FS.FixedGame(coal, game=g)
        ap2 = FS.install(make(), fixed)
        est = C.sv_from_iv(ap2.approximate(len(coal), fg), n)
        rel = np.linalg.norm(est - ref) / np.linalg.norm(ref)
        assert rel <= 1e-10, (name, rel)
        assert fg.n_evaluated == len(coal)          # every coalition of the set, nothing else


def test_fixed_game_refuses_outside_coalitions():
    n = 8
    C = testgames.all_coalitions(n)[:50]
    fg = FS.FixedGame(C, values=np.arange(50.0))
    assert fg(C[3:5]).tolist() == [3.0, 4.0]
    outside = testgames.all_coalitions(n)[60:61]
    with pytest.raises(FS.OutsideSetError):
        fg(outside)


def test_sampler_refuses_other_members_and_wrong_budget():
    n = 6
    C = testgames.all_coalitions(n)
    s = FS.FixedSampler(C, np.zeros(len(C)))
    assert s.empty_coalition_index == 0
    assert s.coalitions_size[1] == n                 # grand coalition moved to row 1
    with pytest.raises(AttributeError):
        s.coalitions_counter                          # noqa: B018
    with pytest.raises(ValueError):
        s.sample(len(C) - 1)


def test_weightings():
    n = 10
    rng = np.random.default_rng(0)
    layers = [r for r in testgames.all_coalitions(n) if r.sum() in (0, 1, n - 1, n)]
    mid = rng.random((300, n)) < 0.5
    mid = mid[(mid.sum(1) > 1) & (mid.sum(1) < n - 1)]
    C = np.unique(np.vstack(layers + [mid, ~mid]), axis=0)
    s = C.sum(1)
    assert np.all(FS.weighting_log_adj(C, "kernel") == 0)
    st = FS.weighting_log_adj(C, "strat")
    for k in range(2, n - 1):
        if np.any(s == k):
            assert np.isclose(np.exp(st[s == k]).sum(), comb(n, k))
    assert np.all(st[np.isin(s, [0, 1, n - 1, n])] == 0)
    q = np.zeros(n + 1); q[1:n] = 1.0
    own = FS.weighting_log_adj(C, "own", q)
    inc = ~np.isin(s, [0, 1, n - 1, n])
    qq = q.copy(); qq[[0, 1, n - 1, n]] = 0; qq /= qq.sum()
    np.testing.assert_allclose(np.exp(own[inc]), [comb(n, k) / (qq[k] * inc.sum()) for k in s[inc]])
