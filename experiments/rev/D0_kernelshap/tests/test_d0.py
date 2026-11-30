"""Tests of item D0 (fast; synthetic games and the task table only, no benchmark game)."""
from __future__ import annotations

import os
import re

import numpy as np
import pytest

import d0_lib as L
import ks_stable as K
from shared import kadd_kernel, testgames

import common as C

REL = K._rel


def _stable(game, n, budget, seed):
    info = {}
    phi = K.stable_estimate(game, n, budget, seed, info)
    return phi, info


# ------------------------------------------------------------------------------ sample
@pytest.mark.parametrize("n,budget,seed", [(12, 100, 0), (12, 101, 4), (15, 496, 1030), (79, 160, 7)])
def test_same_sample_as_plain_kernelshap(n, budget, seed):
    g = testgames.rich_game(n)
    _, si = _stable(g, n, budget, seed)
    pi = {}
    K.plain_estimate(g, n, budget, seed, pi)
    assert pi["n_game_calls"] == 1
    assert si["sample_sha1"] == pi["sample_sha1"]
    # and the plain call is the harness's own baseline
    assert np.array_equal(C.build_baseline("KernelSHAP", n, budget, seed)(g), K.plain_estimate(g, n, budget, seed))


def test_hash_depends_on_seed_and_order():
    a, _ = K.ks_sample(12, 100, 0)
    b, _ = K.ks_sample(12, 100, 1)
    assert K.sample_sha1(a) != K.sample_sha1(b)
    assert K.sample_sha1(a) != K.sample_sha1(a[::-1])


# ------------------------------------------------------------------------------ the solve
@pytest.mark.parametrize("n,budget", [(12, 26), (12, 100), (12, 101), (12, 410), (16, 1600), (30, 497), (79, 160)])
def test_equals_shared_kernel_solver_order1_and_order2(n, budget):
    """Minimum-norm with exact constraints = kadd_kernel at order 1; at order 2 on the same paired
    sample the Shapley values come from the odd block, which has the singletons only."""
    g = testgames.rich_game(n, 2)
    phi, info = _stable(g, n, budget, 3)
    coal, lw = info["coalitions"], info["log_weights"]
    V = g(coal)
    k1 = kadd_kernel.solve_kadd(coal, np.exp(lw), V, order=1)
    assert REL(phi, k1.phi) < 1e-10
    if K.complement_paired(coal, lw):
        k2 = kadd_kernel.solve_kadd(coal, np.exp(lw), V, order=2)
        assert REL(phi, k2.phi) < 1e-10


def test_rank_deficient_case_is_minimum_norm():
    n, budget = 12, 26
    g = testgames.rich_game(n, 1)
    phi, info = _stable(g, n, budget, 5)          # a rank-deficient sample (rank 10 of 11)
    res = info["result"]
    assert res.rank < res.n_unknowns and res.separated
    # any other efficient least-squares solution has a larger norm: add a null direction
    coal, lw = info["coalitions"], info["log_weights"]
    inner = (coal.sum(1) > 0) & (coal.sum(1) < n)
    sw = np.sqrt(np.exp(lw[inner]))
    Q = K._complement_basis(n)
    A = sw[:, None] * (coal[inner].astype(float) @ Q)
    _, s, vt = np.linalg.svd(A)
    null = Q @ vt[-1]
    assert np.linalg.norm(A @ vt[-1]) < 1e-10
    assert np.linalg.norm(phi + 0.1 * null) > np.linalg.norm(phi)
    assert abs(phi @ null) < 1e-10


@pytest.mark.parametrize("n,budget", [(12, 100), (14, 465), (30, 932), (79, 160)])
def test_blas_independent_second_solvers(n, budget):
    """gelsy = gelsd (recorded per call) = an independent elimination solve with numpy's SVD."""
    g = testgames.rich_game(n, 3)
    phi, info = _stable(g, n, budget, 11)
    res = info["result"]
    assert res.alt_rel < 1e-10 and res.separated and res.cond < 1e4
    coal, lw = info["coalitions"], info["log_weights"]
    V = g(coal)
    size = coal.sum(1)
    inner = (size > 0) & (size < n)
    v0, delta = V[size == 0][0], V[size == n][0] - V[size == 0][0]
    X = coal[inner].astype(float)
    sw = np.sqrt(np.exp(lw[inner]))
    # phi_{n-1} = delta - sum of the others
    A = X[:, :-1] - X[:, [-1]]
    b = V[inner] - v0 - X[:, -1] * delta
    p = np.linalg.lstsq(sw[:, None] * A, sw * b, rcond=None)[0]
    elim = np.append(p, delta - p.sum())
    assert REL(phi, elim) < 1e-10


@pytest.mark.parametrize("n,budget", [(12, 100), (12, 410), (15, 496), (30, 932)])
def test_penalty_and_shapiq_levels(n, budget):
    """Against the penalised (1e8) gelsy solve: the level of the penalty; against shapiq's own
    normal-equation solve: <= 1e-5 on these well-conditioned cases (budget >= 4n)."""
    g = testgames.rich_game(n, 4)
    phi, info = _stable(g, n, budget, 2)
    assert info["result"].pen_rel < 1e-7
    assert REL(phi, K.plain_estimate(g, n, budget, 2)) < 1e-5


def test_efficiency_exact():
    n = 15
    g = testgames.rich_game(n, 5)
    phi, info = _stable(g, n, 300, 9)
    v = g(np.array([np.zeros(n, bool), np.ones(n, bool)]))
    assert abs(phi.sum() - (v[1] - v[0])) < 1e-12 * max(1.0, abs(v[1] - v[0]))


def test_exact_on_order2_game_with_paired_sample():
    """Paired KernelSHAP is exact on games of order <= 2 (the odd part is linear); the stable solve
    attains it, shapiq's penalised normal equations do not quite."""
    n = 14
    g = testgames.order_k_game(n, 2, seed=1)
    from itertools import combinations
    from math import factorial

    exact = np.zeros(n)
    for T, coef in g.terms:
        for i in T:
            exact[i] += coef / len(T)
    phi, info = _stable(g, n, 200, 0)
    assert K.complement_paired(info["coalitions"], info["log_weights"])
    assert np.sum((phi - exact) ** 2) / np.sum(exact ** 2) < 1e-24
    del combinations, factorial


@pytest.mark.parametrize("n,budget,same", [(12, 100, 1), (12, 410, 1), (12, 101, 0), (30, 932, 1), (79, 160, 0)])
def test_kadd2_equality_where_theory_says(n, budget, same):
    g = testgames.rich_game(n, 6)
    phi, info = _stable(g, n, budget, 5)
    flag = K.kadd2_same(n, budget, 5, info["coalitions"], info["log_weights"])
    assert flag == same
    k2 = C.build_baseline("kADDSHAP-2", n, budget, 5)(g)
    if flag:
        assert REL(phi, k2) < 1e-7
    else:
        assert REL(phi, k2) > 1e-6       # different sample or an unpaired coalition


def test_solver_refuses_bad_input():
    c = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 1]], bool)
    with pytest.raises(ValueError):
        K.solve_stable(c, np.zeros(3), np.zeros(3))


# ------------------------------------------------------------------------------ rows
def _fake_ctx(n, seed=0):
    g = testgames.rich_game(n, seed)
    g.n = n
    from itertools import product
    from math import factorial

    allc = np.array(list(product([0, 1], repeat=n)), bool)
    vals = g(allc)
    idx = {tuple(r): v for r, v in zip(allc.astype(int).tolist(), vals)}
    exact = np.zeros(n)
    for r in allc:
        s = r.sum()
        for i in np.flatnonzero(~r):
            r2 = r.copy()
            r2[i] = True
            exact[i] += factorial(s) * factorial(n - s - 1) / factorial(n) * (idx[tuple(r2.astype(int))] - idx[tuple(r.astype(int))])
    norm = float(np.sum(exact ** 2))
    base = dict(dataset="synthetic", n=n, model="rich", nominal_depth=n, realised_order=n, instance=30,
                ground_truth="enumeration", gt_rel_diff=0.0, n_active=n)
    blank = dict(n_distinct=0, nmse=np.nan, sq_err=np.nan, exact_norm_sq=norm, small_norm=0, max_abs_err=np.nan,
                 efficiency_gap=np.nan, seconds=0.0, maxrss_mb=np.nan, n_terms=np.nan, underdetermined=np.nan,
                 n_zero=np.nan, warnings="")
    return dict(game=g, exact=exact, v_empty=float(vals[0]), v_grand=float(vals[-1]), n=n, base=base, blank=blank)


def test_run_task_rows(tmp_path):
    import pandas as pd

    ctx = _fake_ctx(8)
    task = pd.Series(dict(bench="E3", dataset="synthetic", model="rich", instance=30, budget=40, budget_tag="grid:5n",
                          seed=30, stored_n_distinct=40, stored_exact_norm_sq=float(np.sum(ctx["exact"] ** 2)),
                          stored_seconds=0.01))
    rows = L.run_task(ctx, task, dict(part="D0", bench="E3", unit="test", tier=2, threads=1, code_hash="x"))
    assert [r["method"] for r in rows] == ["KernelSHAP", "KernelSHAP-stable"]
    assert all(r["status"] == "ok" for r in rows), [r["status"] for r in rows]
    assert rows[0]["sample_sha1"] == rows[1]["sample_sha1"] and rows[0]["n_distinct"] == 40
    assert rows[1]["exact_norm_check"] < 1e-12 and rows[1]["rel_to_plain"] < 1e-5
    assert re.search(r"alt=([0-9.e+-]+)", rows[1]["solver"])
    assert rows[1]["eval_seconds"] >= 0 and rows[1]["estimator_seconds"] >= 0
    p = tmp_path / "u.csv"
    L.write_rows(rows, str(p))
    assert list(pd.read_csv(p).columns) == L.row_columns()


def test_stored_mismatch_is_flagged():
    import pandas as pd

    ctx = _fake_ctx(8, 1)
    task = pd.Series(dict(bench="E3", dataset="synthetic", model="rich", instance=30, budget=40, budget_tag="grid:5n",
                          seed=30, stored_n_distinct=39, stored_exact_norm_sq=2.0 * float(np.sum(ctx["exact"] ** 2)),
                          stored_seconds=0.01))
    rows = L.run_task(ctx, task, dict(part="D0", bench="E3", unit="test", tier=2, threads=1, code_hash="x"))
    assert "n_distinct 40 != stored 39" in rows[0]["warnings"]
    assert "exact_norm differs" in rows[1]["warnings"]


# ------------------------------------------------------------------------------ tasks and units
def test_tasks_cover_every_stored_kernelshap_row():
    T = L.tasks()
    assert len(T) == 40425 and (T.bench == "E2").sum() == 18015 and (T.bench == "E3").sum() == 22410
    assert not T.duplicated(L.KEY).any()
    assert set(T.instance) == set(range(30))
    assert L.tasks_sha256() == __import__("json").load(open(L.TASKS_JSON))["tasks_sha256"]


def test_units_partition_the_tasks_and_respect_the_interface():
    units = L.all_units()
    T = L.tasks()
    seen = 0
    for u in units:
        assert {"unit", "mem_gb", "threads", "est_seconds", "where", "tier", "result"} <= set(u)
        assert u["where"] == "cluster" and u["tier"] == 2 and u["threads"] == 1
        assert 60 <= u["est_seconds"] <= 3600, u
        assert not os.path.isabs(u["result"]) and u["result"].startswith("experiments/rev/D0_kernelshap/results/units/")
        seen += len(L.unit_tasks(u))
    assert seen == len(T)
    assert len({u["unit"] for u in units}) == len(units)


def test_no_absolute_paths_or_user_names_in_files():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    home = os.path.expanduser("~")
    user = os.path.basename(home)
    for root, _, files in os.walk(here):
        if "results" in root.split(os.sep) or "__pycache__" in root:
            continue
        for f in files:
            if f.endswith((".py", ".md", ".json", ".sh")):
                text = open(os.path.join(root, f), encoding="utf-8").read()
                assert home not in text and ("/Us" + "ers/") not in text and ("/ho" + "me/") not in text, f
                assert re.search(rf"\b{re.escape(user)}\b", text) is None, f


# ------------------------------------------------------------------------------ analysis
def test_cell_table_orientation_and_verdict():
    import pandas as pd

    import analyze as A

    rows = []
    for inst in range(30):
        for seed in (inst, inst + 1000):
            rows.append(dict(bench="E3", dataset="d", n=12, model="m", instance=inst, budget=60,
                             budget_tag="grid:5n|hybrid", seed=seed, nmse_stored=2e-3 * (1 + inst), nmse_stable=1e-3 * (1 + inst)))
    j = pd.DataFrame(rows)
    c = A.cell_table(j, "stored", "stable", np.random.default_rng(0))
    assert len(c) == 2 and set(c.budget_tag) == {"grid:5n", "hybrid"}          # joined tags exploded
    assert np.allclose(c.median_log10_ratio, np.log10(2)) and (c.verdict == "better").all()
    assert np.allclose(c.median_sqrt_nmse_stable, np.sqrt(c.median_nmse_stable))
    assert A.verdict(-0.2, -0.1) == "worse" and A.verdict(-0.1, 0.1) == "not distinguished"
