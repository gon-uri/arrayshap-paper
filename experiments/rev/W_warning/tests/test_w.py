"""Tests of item W (run: .venv/bin/python -m pytest experiments/rev/W_warning/tests -q)."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import w_lib as W  # noqa: E402


def _game(model="poly2", dataset="bike_sharing", inst=0):
    return W.load_game("e3", dataset, model, inst)


def test_current_library_is_used():
    import shapcub

    assert "vendor" not in os.path.abspath(shapcub.__file__)
    assert hasattr(shapcub, "explain_game")


@pytest.mark.parametrize("model,warned", [("poly2", False), ("poly3", False), ("mlp", True), ("knn", True)])
def test_statistic_reproduces_the_library(model, warned):
    g, n, _ = _game(model)
    r = W.library_check(g, n, seed=0)
    s, _, _ = W.check_statistic(r["gap"], r["R"], r["floor_G"], r["floor_R"])
    lib = bool(r["fired"] & (W.BIT_D1 | W.BIT_D2))
    assert (float(s) > 1) == lib == warned


def test_d2_statistic_is_hybrid_minus_h22():
    from shapcub import rules

    g, n, _ = _game("mlp", inst=1)
    r = W.library_check(g, n, seed=1)
    hyb = rules.hybrid(g, n, seed=1).values
    h22 = rules.hermite(g, n, 2, 2).values
    assert np.isclose(np.abs(hyb - h22).max(), 8.0 / 15.0 * r["R"], rtol=1e-9, atol=1e-14)
    assert np.isclose(hyb.sum() - (g.table[-1] - g.table[0]), r["gap"], rtol=1e-9, atol=1e-14)


def test_gap_lower_bound_cauchy_schwarz():
    from analyze import phi_exact_table

    g, n, _ = _game("knn", inst=2)
    phi = phi_exact_table(g.table, n)
    from shapcub import rules

    raw = rules.hybrid(g, n, seed=2).values
    gap = raw.sum() - (g.table[-1] - g.table[0])
    assert np.linalg.norm(raw - phi) >= abs(gap) / np.sqrt(n) * (1 - 1e-12)


def test_lower_bound_holds_on_every_game():
    import pandas as pd

    p = os.path.join(W.RESULTS, "games.csv")
    if not os.path.exists(p):
        pytest.skip("games.csv not built")
    d = pd.read_csv(p)
    # games whose gap is above the rounding floor (below it, gap and error are both rounding and the
    # library's re-summed gap need not match the stored values' own sum)
    ok = (d.exact_norm_sq > 0) & (d.gap.abs() > d.floor_G)
    lb = W.gap_lower_bound(d.stored_gap, d.n, d.exact_norm_sq)
    assert ok.sum() > 3000
    assert (d.rel_err[ok] >= lb[ok] * (1 - 1e-6)).all()


def test_unevaluated_change_is_invisible():
    g, n, _ = _game("poly2", inst=3)
    seen = []

    def rec(c):
        m = np.atleast_2d(np.asarray(c, bool)).astype(np.int64) @ (1 << np.arange(n))
        seen.append(m)
        return g.table[m]

    r0 = W.library_check(rec, n, seed=3)
    ev = np.zeros(1 << n, bool)
    ev[np.concatenate(seen)] = True
    t2 = g.table + 5.0 * ~ev
    r1 = W.library_check(W.LookupGame(t2, n), n, seed=3)
    assert r0["fired"] == r1["fired"] and r0["gap"] == r1["gap"] and r0["R"] == r1["R"]


def test_two_by_two():
    r = W.two_by_two([True, True, False, False], [0.5, 0.001, 0.2, 0.0], 0.01)
    assert (r["err_above_warned"], r["err_above_unwarned"], r["err_below_warned"], r["err_below_unwarned"]) == (1, 1, 1, 1)
    assert r["sensitivity"] == 0.5 and r["specificity"] == 0.5
