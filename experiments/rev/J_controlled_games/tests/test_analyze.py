"""Statistics of analyze.py: orientation, verdict rule, order-statistic interval, crossover."""
import numpy as np
import pandas as pd
import pytest

import analyze as A


@pytest.mark.parametrize("m,j,cov", [(20, 6, 0.9586), (10, 2, 0.9785), (5, 1, 0.9375)])
def test_order_statistic_interval(m, j, cov):
    x = np.arange(1.0, m + 1)
    lo, hi, c = A.os_interval(x[::-1])
    assert lo == j and hi == m + 1 - j and abs(c - cov) < 1e-3


def test_orientation_and_verdict():
    inst = pd.Index(range(20), name="instance")
    rule = pd.Series(np.full(20, 1e-6), index=inst)
    base = pd.Series(np.full(20, 1e-4) * np.linspace(1, 2, 20), index=inst)
    d = A.paired(rule, base, 1)
    assert d["median_log10_ratio"] > 0 and d["verdict"] == "better"
    d = A.paired(base, rule, 2)
    assert d["median_log10_ratio"] < 0 and d["verdict"] == "worse"
    # both below the floor: tie, ratio 0
    d = A.paired(pd.Series(np.full(20, 1e-30), index=inst), pd.Series(np.full(20, 1e-25), index=inst), 3)
    assert d["median_log10_ratio"] == 0 and d["verdict"] == "not distinguished"
    assert np.isfinite(d["ratio_floor_1e12"])


def test_crossover():
    c = pd.DataFrame(dict(k=[4, 6, 8, 10, 12], h=[1, 1, 3, 1, 3], b=[2, 2, 2, 2, 2]))
    assert A.crossover(c, "h", "b") == 12
    c.loc[3, "h"] = 3
    assert A.crossover(c, "h", "b") == 8
    c["h"] = 0
    assert A.crossover(c, "h", "b") == "none"


def test_bootstrap_uses_10000_resamples():
    """e2_summarize.boot_median binds n_boot at definition time."""
    import e2_summarize as E2

    inst = pd.Index(range(20), name="instance")
    g = np.random.default_rng(1)
    rule = pd.Series(10 ** g.normal(-4, 1, 20), index=inst)
    base = pd.Series(10 ** g.normal(-4, 1, 20), index=inst)
    d = A.paired(rule, base, 7)
    lr = np.log10(np.maximum(base.values, A.FLOOR) / np.maximum(rule.values, A.FLOOR))
    _, lo, hi = E2.boot_median(lr, np.random.default_rng([A.BOOT_SEED, 7]), A.N_BOOT)
    assert (d["ci_lo"], d["ci_hi"]) == (lo, hi)
    assert E2.boot_median.__defaults__ == (E2.N_BOOT,)      # module restored


def test_usual_median_of_nmse():
    """The usual median everywhere (the lower median is
    not used)."""
    inst = pd.Index(range(4), name="instance")
    d = A.paired(pd.Series([1e-4, 4e-4, 9e-4, 16e-4], index=inst), pd.Series([1.0, 2.0, 3.0, 4.0], index=inst), 9)
    assert abs(d["rule_median_nmse"] - 6.5e-4) < 1e-18 and d["base_median_nmse"] == 2.5
    assert A.med([3.0, 1.0, 2.0, np.nan]) == 2.0
    assert A.med([4.0, 1.0, 2.0, 3.0]) == 2.5


def test_c5_affine_floor():
    """C5_affine passes when the absolute discrepancy is below
    1e-9 den + 16 n u (||phi(rho)|| + ||phi(0)|| + t ||phi(pure)||), and only then."""
    u = np.finfo(float).eps
    games = pd.DataFrame(dict(sweep="J_amplitude", n=16, rep=0, cell=["k8_s8_pm_rho1e-12", "k8_s8_pm_rho0", "k8_s8_pm_pure"],
                              lam=[1e-12, 0.0, 1.0], phi_norm=[4.0, 4.0, 1.0]))
    rows = pd.DataFrame(dict(dataset="J_amplitude", n=16, instance=0, method="hybrid",
                             model=["k8_s8_pm_rho0", "k8_s8_pm_pure"], sq_err=[(2 * u * 4) ** 2, 0.03 ** 2]))
    den = 2 * u * 4 + 1e-12 * 0.03 + 1e-12 * 4.0
    floor = 16 * 16 * u * (4.0 + 4.0 + 1e-12)
    mk = lambda disc: pd.DataFrame(dict(game_id="g", dataset="J_amplitude", n=16, model="k8_s8_pm_rho1e-12", instance=0,
                                         check="C5_affine", method="hybrid", value=[disc / den], tol=1e-9, passed=False))
    c, det = A.regate_c5_affine(mk(0.9 * floor), rows, games)
    assert bool(c.passed.iloc[0]) and abs(det.abs_floor.iloc[0] - floor) < 1e-6 * floor
    c, _ = A.regate_c5_affine(mk(1.1 * floor + 1e-9 * den), rows, games)
    assert not bool(c.passed.iloc[0])
