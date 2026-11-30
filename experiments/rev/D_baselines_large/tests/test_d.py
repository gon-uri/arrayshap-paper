"""Fast checks of item D.  No D result is read or printed: games are synthetic
or instances >= 30; stored E2 rows are read only for budgets and statuses."""
from __future__ import annotations

import json
import os
import re
import warnings

import numpy as np
import pandas as pd
import pytest

import d_lib as L

TABLE_SMALL = {8: ([40], 92), 12: ([60, 120, 240, 480], 832), 13: ([65, 130, 260, 520, 1300], 940),
               14: ([70, 140, 280, 560, 1400, 2800], 1152), 15: ([75, 150, 300, 600, 1500, 3000, 6000], 1394),
               30: ([150, 300, 600, 1200, 3000, 6000, 12000], 9984)}
RULE_BUDGETS = {79: [160, 3241, 6322, 20480, 39088], 101: [204, 5254, 10304, 26112, 43070]}


# ---------------------------------------------------------------- budgets
@pytest.mark.parametrize("n", sorted(TABLE_SMALL))
def test_small_grid_matches_design_table(n):
    grid, two_max = TABLE_SMALL[n]
    got = L.small_grid(n)
    assert [b for b, t in got if t.startswith("grid:") and t != "grid:2xmax"] == grid
    assert dict((t, b) for b, t in got)["grid:2xmax"] == two_max
    assert got == sorted(got)


def test_large_budgets_match_design_table():
    assert [b for b, _ in L.large_grid(79)] == [395, 790, 1580, 3160, 7900, 15800, 31600]
    assert [b for b, _ in L.large_grid(101)] == [505, 1010, 2020, 4040, 10100, 20200, 40400]
    assert L.large_above(39088) == [(58632, "grid:1.5xhybrid"), (78176, "grid:2xhybrid")]
    assert L.large_above(43070) == [(64605, "grid:1.5xhybrid"), (86140, "grid:2xhybrid")]
    assert max(b for b, _ in L.large_below(79, 32926)) < 39088
    assert max(b for b, _ in L.large_below(101, 32970)) < 43070


def test_rule_budgets_from_e2_rows_every_large_game():
    d = L.e2_rows()
    for n in L.LARGE:
        ds = L.DATASETS_BY_N[n]
        for m in L.MODELS:
            for i in (0, 17, 29):
                rb = L.e2_rule_budgets(ds, m, i)
                assert [b for b, _ in L.rule_budget_list(n, rb)] == RULE_BUDGETS[n]
                assert rb["hybrid"] == L.HYB[n] and rb["simpson_oa"] == L.SIMPSON[n]
        # the stored baseline tags at n >= 79 are the ones rule_budget_list forms
        tags = set(d[(d.n == n) & (d.kind == "baseline")].budget_tag)
        assert tags == {t for _, t in L.rule_budget_list(n, L.e2_rule_budgets(ds, "xgb2", 0))}
    # constants equal on every game
    r = d[(d.n >= 79) & d.method.isin(["hybrid", "simpson_oa"])]
    for (n, meth), g in r.groupby(["n", "method"]):
        assert g.n_distinct.nunique() == 1
        assert int(g.n_distinct.iloc[0]) == (L.HYB if meth == "hybrid" else L.SIMPSON)[n]


def test_no_grid_point_equals_an_e2_rule_budget():
    d = L.e2_rows()
    for n in L.SMALL + L.LARGE:
        rules = set(d[(d.n == n) & (d.kind != "baseline") & d.status.str.startswith("ok")].n_distinct.astype(int))
        grid = L.small_grid(n) if n <= 30 else L.large_grid(n) + L.large_above(L.HYB[n])
        assert not ({b for b, _ in grid} & rules), n


# ---------------------------------------------------------------- units and manifest
def test_units_unique_fields_and_counts():
    units = L.all_units()
    ids = [u["unit"] for u in units]
    assert len(ids) == len(set(ids))
    for u in units:
        line = json.loads(L.manifest_line(u))
        assert set(line) == {"unit", "mem_gb", "threads", "est_seconds", "where", "tier", "result"}
        assert line["where"] in ("cluster", "laptop") and line["tier"] == L.TIER_OF_CLASS[u["cls"]]
        assert not os.path.isabs(line["result"]) and line["result"].endswith(f"{u['unit']}.csv")
        assert 0 < line["mem_gb"] <= 140 and 1 <= line["threads"] <= 32
        assert 60 <= line["est_seconds"] <= 7200
    count = pd.Series([u["cls"] for u in units]).value_counts().to_dict()
    assert count == {"d1": 300, "d2": 300, "d3s": 175, "d3la": 300, "d3lh": 300, "d3lb": 300, "d3lbk": 300,
                     "d3lb5": 600, "d2p": 300}
    assert {u["tier"] for u in units if u["cls"] == "d3lb5"} == {6}


def test_row_schema_is_e3_plus_extras():
    e3 = open(L.E3_ROWS).readline().strip().split(",")
    assert L.row_columns()[: len(e3)] == e3
    assert "gt_rel_diff" in e3 and "treeshap_rel_diff" not in e3
    assert L.row_columns()[len(e3):] == L.EXTRA_COLUMNS


def test_atomic_write_and_skip_if_present(tmp_path):
    import run_units

    p = tmp_path / "x.csv"
    L.write_atomic(str(p), "a\n1\n")
    assert p.read_text() == "a\n1\n" and not list(tmp_path.glob("*.tmp*"))
    uid = "d1__nhanesi__xgb2__i00"
    target = tmp_path / f"{uid}.csv"
    target.write_text("sentinel\n")
    assert run_units.run_unit(uid, out_dir=str(tmp_path)) == 0
    assert target.read_text() == "sentinel\n"
    assert run_units.run_unit("no_such_unit", out_dir=str(tmp_path)) == 1


# ---------------------------------------------------------------- calls on a synthetic game
def synthetic_ctx(n=12, seed=3):
    from shared import testgames

    g = testgames.rich_game(n, seed)
    exact = testgames.brute_shapley(n, g)
    v = g(np.array([np.zeros(n, bool), np.ones(n, bool)]))
    base = dict(dataset="synthetic", n=n, model="none", nominal_depth=0, realised_order=0, instance=99,
                ground_truth="brute", gt_rel_diff=0.0, n_active=n, n_features_used=n)
    blank = dict(n_distinct=0, nmse=np.nan, sq_err=np.nan, exact_norm_sq=float(np.sum(exact ** 2)), small_norm=0,
                 max_abs_err=np.nan, efficiency_gap=np.nan, seconds=0.0, maxrss_mb=np.nan, n_terms=np.nan,
                 underdetermined=np.nan, n_zero=np.nan, warnings="")
    return dict(game=g, exact=exact, v_empty=float(v[0]), v_grand=float(v[1]), n=n, base=base, blank=blank)


def test_run_calls_dedup_timeout_prune_and_cost_columns():
    ctx = synthetic_ctx()
    meta = dict(part="T", unit="t", tier=0, threads=1, code_hash="x")
    methods = ["OddSHAP", "OddSHAP-eta", "OddSHAP-eta5", "SVARM", "KernelSHAP", "Permutation"]
    rows = L.finish_rows(L.run_calls(ctx, [(60, "grid:5n"), (120, "grid:10n")], methods, [5], meta,
                                     pruned={"Permutation": "skipped:target_reached_at_smaller_budget"},
                                     timed_out={"SVARM"}, log=lambda *_: None))
    st = {(r["method"], r["budget"]): r["status"] for r in rows}
    assert st[("OddSHAP-eta5", 60)] == "ok:same_run_as_OddSHAP-eta"          # eta = 60 // 12 = 5
    assert st[("OddSHAP-eta", 120)] == "ok:same_run_as_OddSHAP"               # eta = 10
    assert st[("SVARM", 60)] == "skipped:timeout_at_smaller_budget"
    assert st[("Permutation", 120)] == "skipped:target_reached_at_smaller_budget"
    assert st[("KernelSHAP", 60)] == "ok"
    for r in rows:
        if r["status"] == "ok":
            assert r["n_distinct"] <= r["budget"]
            assert abs(r["eval_seconds"] + r["estimator_seconds"] - r["seconds"]) < 1e-9
            assert np.isclose(r["sqrt_nmse"] ** 2, r["nmse"])
        if r["method"].startswith("OddSHAP") and r["status"].startswith("ok"):
            assert r["surrogate"] == "LGBMRegressor"


@pytest.mark.parametrize("name", ["KernelSHAP", "LeverageSHAP", "kADDSHAP-2", "kADDSHAP-2-unpaired", "kADDSHAP-3",
                                  "PolySHAP-3", "OddSHAP", "OddSHAP-eta", "OddSHAP-eta5", "RegressionMSR",
                                  "Permutation", "PermutationAntithetic", "SVARM"])
def test_make_fn_equals_build_baseline(name):
    import common as C
    from shared import testgames

    n, budget, seed = 12, 100, 7
    g = testgames.rich_game(n, 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = C.build_baseline(name, n, budget, seed)(g)
        info = {}
        got = L.make_fn(name, n, budget, seed, info)(g)
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12 * max(1.0, np.abs(ref).max()))
    if name.startswith("kADDSHAP"):
        assert info["solver"] == "e2_solver=lstsq"


def test_surrogate_error_fails_the_unit(monkeypatch):
    import run_units
    from shared import pool

    def bad(ap):
        raise pool.SurrogateError("OddSHAP surrogate is DecisionTreeRegressor, not LGBMRegressor")

    monkeypatch.setattr(pool, "assert_lightgbm_surrogate", bad)
    u = dict(L.unit_by_id("d3s__bike_sharing__xgb3"), unit="t", instances=[30])
    with pytest.raises(RuntimeError, match="surrogate"):
        run_units.unit_rows(u, log=lambda *_: None, budgets_override={"d3s": [(60, "grid:5n")]}, seeds_k=1)


def test_gates_block(monkeypatch):
    import run_units
    import validate_polyshap as VP
    from shared import pool

    monkeypatch.setattr(pool, "kadd_validated", lambda: False)
    with pytest.raises(L.Blocked):
        run_units.unit_rows(L.unit_by_id("d2__nhanesi__xgb2__i00"), log=lambda *_: None)
    monkeypatch.setattr(VP, "validated", lambda: False)
    with pytest.raises(L.Blocked):
        run_units.unit_rows(L.unit_by_id("d2p__nhanesi__xgb2__i00"), log=lambda *_: None)


# ---------------------------------------------------------------- pruning
def write_fake_reference(dirpath, cls, dataset, model, nmse, status="ok", missing=()):
    for i in L.INSTANCES:
        if i in missing:
            continue
        rows = []
        for meth in (L.D1_METHODS if cls == "d1" else L.D2_METHODS):
            rows.append(dict(dataset=dataset, model=model, instance=i, method=meth, budget_tag="hybrid",
                             nmse=nmse(i), status=status if i == 0 else "ok"))
        pd.DataFrame(rows).to_csv(os.path.join(dirpath, f"{cls}__{dataset}__{model}__i{i:02d}.csv"), index=False)
    L._unit_rows.cache_clear()


def test_prune_decision_on_synthetic_reference_rows(tmp_path):
    ds, m = "nhanesi", "xgb4"
    write_fake_reference(str(tmp_path), "d1", ds, m, lambda i: 1e-7 if i < 20 else 1e-3)
    pruned, med, _ = L.prune_decision(ds, m, ["OddSHAP-eta5"], str(tmp_path))
    assert pruned == {"OddSHAP-eta5": "skipped:target_reached_at_smaller_budget"} and med["OddSHAP-eta5"] == 1e-7
    write_fake_reference(str(tmp_path), "d1", ds, m, lambda i: 1e-7 if i < 15 else 1e-3)   # median between
    pruned, med, _ = L.prune_decision(ds, m, ["OddSHAP-eta5"], str(tmp_path))
    assert pruned == {} and med["OddSHAP-eta5"] > 1e-6
    # a failed call counts as not reached
    write_fake_reference(str(tmp_path), "d1", ds, m, lambda i: 1e-7 if i < 16 else 1e-3, status="timeout>7200s")
    assert L.prune_decision(ds, m, ["SVARM"], str(tmp_path))[0] == {}
    assert L.timed_out_at_hybrid(ds, m, 0, ["SVARM"], str(tmp_path)) == {"SVARM"}
    # a missing instance blocks the unit
    for f in tmp_path.glob("*.csv"):
        f.unlink()
    write_fake_reference(str(tmp_path), "d1", ds, m, lambda i: 1e-7, missing=(7,))
    with pytest.raises(L.Blocked):
        L.prune_decision(ds, m, ["OddSHAP-eta5"], str(tmp_path))


def test_reference_rows_of_e2_pool_come_from_stored_rows():
    d = L.reference_rows("nhanesi", "xgb2", "KernelSHAP")
    assert sorted(d.instance.unique()) == L.INSTANCES and (d.budget == L.HYB[79]).all()
    d = L.reference_rows("nhanesi", "xgb2", "OddSHAP-eta")                       # ok:same_run_as_OddSHAP rows count
    assert d.status.str.startswith("ok").all()


# ---------------------------------------------------------------- PolySHAP kernel route
@pytest.mark.parametrize("n,budget", [(12, 26), (12, 250), (12, 251), (12, 500), (16, 300), (16, 601)])
def test_polyshap_kernel_equals_shipped(n, budget):
    import common as C
    import polyshap_kernel as PK
    from shared import testgames

    g = testgames.rich_game(n, 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = C.build_baseline("PolySHAP-3", n, budget, 4)(g)
    info = {}
    est = PK.polyshap_kernel_estimate(g, n, budget, 4, info=info)
    assert np.linalg.norm(est - ref) / np.linalg.norm(ref) < 1e-8
    assert info["separated"]


def test_polyshap_kernel_tables():
    import polyshap_kernel as PK

    n, k = 7, 3
    h, g = PK.h_table(n, k), PK.g_table(n, k)
    # brute force over the terms of a set of size s
    import itertools
    for s in range(n + 1):
        S = range(s)
        terms = [T for t in range(1, k + 1) for T in itertools.combinations(S, t)]
        assert h[s] == len(terms)
        if s:
            assert np.isclose(g[s], sum(1 / len(T) for T in terms if 0 in T))


def test_analysis_verdict_rule():
    import analyze

    assert analyze.verdict(0.1, 0.5) == "better"
    assert analyze.verdict(-0.5, -0.1) == "worse"
    assert analyze.verdict(-0.1, 0.5) == "not distinguished"
    assert analyze.verdict(0.0, 0.5) == "not distinguished"
    assert analyze.verdict(np.nan, 1) == "no interval"


# ---------------------------------------------------------------- portability
def test_no_absolute_paths_or_user_names_in_item_files():
    root = L.HERE
    roots = ["/" + "Users" + "/", "/" + "home" + "/"]          # split so that this file does not match itself
    pat = re.compile("(" + "|".join(map(re.escape, roots + [os.path.basename(os.path.expanduser("~"))])) + ")")
    for dirpath, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in ("results", "__pycache__", ".pytest_cache")]
        for f in files:
            if f.endswith((".py", ".md", ".sh", ".json")):
                text = open(os.path.join(dirpath, f), encoding="utf-8").read()
                assert not pat.search(text), os.path.join(dirpath, f)


def test_polyshap_declared_memory_counts_rank_deficiency():
    """The d2p declaration includes the Woodbury factors of the rank
    deficiency (rank near 1 + C(n,2) + pairs at the hybrid budget)."""
    import polyshap_kernel as PK

    assert PK.structural_rank_bound(30, 4992) == 2931          # (bound 2931, rank 2929)
    assert PK.structural_rank_bound(79, 20480) == 13321        # measured rank 13320
    gb = {u["n"]: u["mem_gb"] for u in L.all_units() if u["cls"] == "d2p"}
    assert gb[79] >= 22.0 and gb[101] >= 25.0
