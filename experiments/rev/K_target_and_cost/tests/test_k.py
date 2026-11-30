"""Fast tests of the checks of item K.  Instances >= 30, synthetic data or
the toy SVM only: nothing here touches an instance of the experiment proper."""
from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys

import numpy as np
import pytest

import k1
import k2
import klib as K
import svm_source as S
import toy_svm
from klib import C

ITEM = K.HERE


# --------------------------------------------------------------------------- exact per-row values
def test_tree_rows_match_path_exact_and_bruteforce():
    """Row-resolved leaf decomposition: mean over the paper rows = C.path_exact; every row =
    brute-force enumeration of its single-row game (n = 8, instance 30)."""
    import e3_blackbox as E3

    b = C.load_bundle("california_housing")
    for model in ("xgb3", "rf"):
        ens = b["ensembles"][model]
        game, x, bg, _ = C.make_game("california_housing", model, K.SMOKE_INSTANCE)
        rows = b["Xtr"][:40]
        Phi = K.tree_phi_rows(ens, x, np.vstack([bg, rows]))
        assert K.rel_l2(Phi[:20].mean(0), C.path_exact(ens, x, bg)) < 1e-12
        for j in (20, 33, 59):
            g1 = C.TreeGame(b["models"][model], ens, x, np.vstack([bg, rows])[j:j + 1])
            t = g1(E3.coalition_bits(np.arange(256), 8))
            assert K.rel_l2(Phi[j], E3.shapley_direct(t, 8)) < 1e-10


def test_enum_tables_and_weight_matrix():
    import e3_blackbox as E3

    rng = np.random.default_rng(0)
    n = 6
    A = rng.normal(size=(n, n))
    f = lambda Z: np.tanh(Z @ A).prod(1) + Z[:, 0] * Z[:, 3]  # noqa: E731
    x = rng.normal(size=n)
    rows = rng.normal(size=(7, n))
    for per_call in (5, 64, 1000):                     # both code paths of enum_tables
        T = K.enum_tables(f, x, rows, per_call)
        ref = np.stack([E3.value_of(f, x, r[None, :], E3.coalition_bits(np.arange(64), n)) for r in rows])
        assert np.allclose(T, ref, rtol=0, atol=1e-14)
    Phi = T @ K.shapley_matrix(n)
    for b in range(len(rows)):
        assert K.rel_l2(Phi[b], E3.shapley_direct(T[b], n)) < 1e-13
    # linearity: Shapley of the mean game = mean of per-row Shapley values
    assert K.rel_l2(E3.shapley_direct(T.mean(0), n), Phi.mean(0)) < 1e-13


# --------------------------------------------------------------------------- K1a formulas
def test_fpc_formula_exact_by_enumerating_all_subsets():
    rng = np.random.default_rng(1)
    N, n = 7, 3
    Phi = rng.normal(size=(N, n)) + 2.0
    phiN = Phi.mean(0)
    nn = phiN @ phiN
    s2 = (((Phi - phiN) ** 2).sum(1) / nn).mean()
    for B in (1, 2, 3, 5, 7):
        vals = [((Phi[list(c)].mean(0) - phiN) ** 2).sum() / nn for c in itertools.combinations(range(N), B)]
        assert np.isclose(np.mean(vals), s2 * (N - B) / (B * (N - 1)), rtol=1e-12, atol=1e-15)
    # with replacement: s2 / B
    for B in (1, 2, 3):
        vals = [((Phi[list(c)].mean(0) - phiN) ** 2).sum() / nn for c in itertools.product(range(N), repeat=B)]
        assert np.isclose(np.mean(vals), s2 / B, rtol=1e-12)


def test_k1a_instance_mc_agrees_and_thresholds():
    rng = np.random.default_rng(2)
    N, n = 600, 5
    Phi = rng.standard_t(4, size=(N, n)) + 1.0
    rec, rows = K.k1a_instance(Phi, np.arange(20), "synthetic", K.SMOKE_INSTANCE, smoke=True)
    assert [r["B"] for r in rows] == [20, 100, 500, 600]
    assert all(r["mc_agree"] == 1 for r in rows)
    s2, F = rec["s2"], rec["F"]
    assert np.isclose(F, s2 / N)
    for tau in K.TAUS:
        B = rec[f"Bstar_{tau:.0e}"]
        assert B <= N
        assert np.isclose(s2 * (N - B) / (B * (N - 1)), tau, rtol=1e-10)
        assert rec[f"tau_above_floor_{tau:.0e}"] == int(tau > F)
    d = K.derived_ratios(rec, 1e-3)
    Bm = d["B_match"]
    assert np.isclose(s2 * (N - Bm) / (Bm * (N - 1)), 1e-3, rtol=1e-10)
    assert np.isclose(d["R20"], rec["exp_nmse20"] / 1e-3)
    assert K.derived_ratios(rec, 1e-30)["hyb_below_floor"] == 1


def test_draw_seeds_deterministic_and_smoke_separate():
    a = K.mc_draws("breast_cancer", 3, 100, 455, R=3)
    b = K.mc_draws("breast_cancer", 3, 100, 455, R=200)
    assert all(np.array_equal(x, y) for x, y in zip(a, b[:3]))       # K1b uses the first K1a draw
    s = K.mc_draws("breast_cancer", 3, 100, 455, R=1, smoke=True)[0]
    assert not np.array_equal(s, a[0])
    d0 = K.k1c_draw("breast_cancer", 3, 100, 0, 455)
    assert np.array_equal(d0, K.k1c_draw("breast_cancer", 3, 100, 0, 455))
    assert not np.array_equal(d0, K.k1c_draw("breast_cancer", 3, 100, 0, 455, smoke=True))


def test_lower_median_and_sqrt():
    x = np.array([4.0, 1.0, 9.0, 16.0])
    assert K.lower_median(x) == 4.0
    assert np.sqrt(K.lower_median(x)) == K.lower_median(np.sqrt(x))
    rng = np.random.default_rng(0)
    m, lo, hi = K.boot_lower_median(rng.lognormal(size=30), rng)
    assert lo <= m <= hi


# --------------------------------------------------------------------------- estimator calls
def test_run_estimate_target_and_cost_columns():
    rng = np.random.default_rng(3)
    n = 6
    T = rng.normal(size=1 << n)
    game = K.LookupGame(T, n)
    import e3_blackbox as E3

    exact = E3.shapley_direct(T, n)
    target = exact + 0.1
    r = K.run_estimate(K.rule_fn("hermite(2,2)", n, 0), game, exact, target, 60)
    assert r["status"].startswith("ok")
    est_err = r["sq_err"]
    assert np.isclose(r["nmse"], est_err / (exact @ exact))
    assert np.isfinite(r["nmse_target"]) and r["nmse_target"] != r["nmse"]
    assert r["seconds_total"] >= r["seconds_model"] + r["seconds_cache"] - 1e-9
    assert np.isclose(r["seconds_model"] + r["seconds_cache"] + r["seconds_estimator"], r["seconds_total"])
    assert r["n_model_batches"] >= 1 and r["max_batch"] >= 1


# --------------------------------------------------------------------------- item C interface
def test_toy_backend_closed_form_vs_enumeration():
    import e3_blackbox as E3

    be = toy_svm.ToyBackend(seed=5)
    d = be.load(toy_svm.TOY_DATASET)
    x, bg = d["Xte"][31], d["Xtr"][:3]
    v = be.value(d["params"], x, bg)
    t = v(E3.coalition_bits(np.arange(256), 8))
    f = lambda Z: toy_svm.toy_f(d["params"], Z)  # noqa: E731
    assert np.allclose(t, E3.value_of(f, x, bg, E3.coalition_bits(np.arange(256), 8)), rtol=1e-12, atol=1e-12)
    assert K.rel_l2(be.exact(d["params"], x, bg), E3.shapley_direct(t, 8)) < 1e-10


def test_weighted_value_game_with_repeated_rows():
    import e3_blackbox as E3

    be = toy_svm.ToyBackend(seed=6)
    d = be.load(toy_svm.TOY_DATASET)
    x = d["Xte"][32]
    idx = np.array([0, 3, 3, 3, 7, 7, 11, 0, 25, 41, 41, 2])
    g = S.WeightedValueGame(be, d["params"], x, d["Xtr"][idx], chunk=2)
    coal = E3.coalition_bits(np.arange(256), 8)
    f = lambda Z: toy_svm.toy_f(d["params"], Z)  # noqa: E731
    assert np.allclose(g(coal), E3.value_of(f, x, d["Xtr"][idx], coal), rtol=1e-12, atol=1e-12)
    Phi = S.phi_rows(be, d["params"], x, d["Xtr"])
    w = K.counts_of(idx, len(d["Xtr"]))
    assert K.rel_l2((w @ Phi) / w.sum(), E3.shapley_direct(g(coal), 8)) < 1e-10


def test_c_units_blocked_until_item_c_is_ready():
    """Exit status 3 (blocked) while item C's files or validation are missing."""
    import run_units as RU

    S.set_backend(None)
    status = S.c_status()
    if not status:
        pytest.skip("item C is ready: the blocked path is not testable")
    uid = "k1e3svm__real_estate__b5"
    if os.path.exists(RU.result_path(uid)):
        pytest.skip("the unit's result exists (raw results unpacked); the runner skips it before any check")
    assert RU.run_unit_id(uid) == 3
    assert not os.path.exists(RU.result_path(uid))
    S.set_backend(None)


def test_svm_source_k1_unit_with_toy_backend():
    S.set_backend(toy_svm.ToyBackend(seed=7))
    try:
        src = k1.SvmSource("csvm", toy_svm.TOY_DATASET, S.get_backend())
        res = k1.blackbox_unit(src, [K.SMOKE_INSTANCE], "Permutation", dict(best="", inst={}), smoke=True,
                               policies=["P0", "P8", "P9"], k1b=True, offbudget=False)
    finally:
        S.set_backend(None)
    assert not res["refused"]
    rec = res["k1a"][0]
    assert rec["check_phi_vs_reference"] < K.TOL_PHI and rec["check_row_efficiency"] < K.TOL_ROW_EFF
    ok = [c for c in res["calls"] if str(c["status"]).startswith("ok")]
    assert {c["policy"] for c in ok} >= {"paper20", "P0", "P8", "P9"}
    for c in ok:
        assert np.isclose(c["predictions"], c["n_distinct"] * c["bg_size"])
        assert np.isfinite(c["nmse_target"])


# --------------------------------------------------------------------------- K2
def test_peak_rss_100mb_child():
    spec = dict(dataset="none", model="none", instance=0, n=8, tag="dummy", method="dummy100", kind="diagnostic",
                budget=0)
    r = k2.spawn(spec, "mem")[0]
    assert 95 <= r["peak_rss_mb"] <= 130, r
    assert r["mem_method"] in ("vmhwm_reset", "sampled_rss", "ru_maxrss_delta")


def test_k2_method_lists():
    m30 = {s["method"]: s["skip"] for s in k2.k2_unit_methods("breast_cancer", "xgb6", 0, "hybrid")}
    assert m30["kADDSHAP-3"] == "" and m30["PolySHAP-3"] == ""
    m79 = {s["method"]: s["skip"] for s in k2.k2_unit_methods("nhanesi", "rf", 0, "hermite(2,2)")}
    assert m79["PolySHAP-3"] == "skipped:infeasible_as_shipped"
    from shared import pool

    assert m79["kADDSHAP-3"] == ("" if pool.kadd_validated() else "skipped:kadd_solver_not_validated")
    rules79 = {s["method"]: s["skip"] for s in k2.k2_unit_methods("nhanesi", "svm", 0, "rules")}
    assert "hermite(3,2)" not in rules79 and "svm_closed_form" in rules79
    assert len([s for s in k2.k2_unit_methods("communities_and_crime", "svm", 0, "rules")
                if s["method"] == "batch_study"]) == 1


# --------------------------------------------------------------------------- interface and hygiene
def test_manifest_interface():
    out = subprocess.run([sys.executable, os.path.join(ITEM, "run_units.py"), "--manifest"], capture_output=True,
                         text=True, cwd=K.ROOT, check=True).stdout.splitlines()
    units = [json.loads(x) for x in out]
    assert len(units) == len({u["unit"] for u in units})
    for u in units:
        assert set(u) == {"unit", "mem_gb", "threads", "est_seconds", "where", "tier", "result"}
        assert not os.path.isabs(u["result"]) and u["result"].endswith(u["unit"] + ".json")
        assert u["threads"] == 1 and u["mem_gb"] <= 140
    k2u = [u for u in units if u["unit"].startswith("k2__")]
    assert len(k2u) == 81 and all(u["where"] == "cluster_exclusive" and u["tier"] == 4 for u in k2u)
    k1u = [u for u in units if u["unit"].startswith("k1")]
    assert all(u["tier"] == 3 for u in k1u)
    trees = [u for u in k1u if u["unit"].startswith("k1tree")]
    assert len(trees) == 40 and sum(u["where"] == "laptop" for u in trees) == 30


def test_no_absolute_paths_or_user_names():
    import getpass

    user = getpass.getuser()
    for root, _, files in os.walk(ITEM):
        if "results" in root.split(os.sep) or "__pycache__" in root:
            continue
        for f in files:
            if f.endswith((".py", ".md", ".sh")):
                txt = open(os.path.join(root, f), encoding="utf-8").read()
                for bad in ("/" + "Users/", "/" + "home/"):
                    assert bad not in txt, f
                assert user not in txt, f


def test_item_c_backend_glue_on_real_model():
    """K's glue against item C's real code (breast_cancer, n = 30): per-row Phi efficient, mean over
    the paper rows = C's exact value of the paper game, C's value game = sklearn on imputed rows.
    Instance 31 (outside the test instances)."""
    reason = ""
    try:
        be = S.CBackend()
        d = be.load("breast_cancer")
    except S.Blocked as e:
        reason = str(e)
    if reason:
        pytest.skip(f"item C not available: {reason}")
    import e3_blackbox as E3

    inst = 31
    Xtr = d["Xtr"]
    pidx = K.paper_bg_index("breast_cancer", inst, len(Xtr))
    x, bg = d["Xte"][inst], Xtr[pidx]
    rows = np.vstack([bg, Xtr[:5]])
    Phi = S.phi_rows(be, d["params"], x, rows)
    fx, fb = d["f"](x[None, :])[0], d["f"](rows)
    assert np.abs(Phi.sum(1) - (fx - fb)).max() / max(abs(fx), np.abs(fb).max()) < K.TOL_ROW_EFF
    assert K.rel_l2(Phi[:20].mean(0), be.exact(d["params"], x, bg)) < K.TOL_PHI
    if d["model"] is not None:
        f = E3.output_fn(d["model"], "svm", d["task"])
        rng = np.random.default_rng(9)
        c = rng.random((50, 30)) < 0.5
        g = be.value(d["params"], x, bg)
        assert np.allclose(g(c), E3.value_of(f, x, bg, c), rtol=1e-9, atol=1e-9 * np.abs(fb).max())


def test_analysis_functions_on_toy_output():
    """collect/analyze code paths on toy-SVM rows (instances 30-32; numbers are not results)."""
    import pandas as pd

    import importlib.util

    spec = importlib.util.spec_from_file_location("k_analyze", os.path.join(ITEM, "analyze.py"))
    A = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(A)

    S.set_backend(toy_svm.ToyBackend(seed=8, n_train=300))
    try:
        src = k1.SvmSource("csvm", toy_svm.TOY_DATASET, S.get_backend())
        res = k1.blackbox_unit(src, [30, 31, 32], "Permutation", dict(best="", inst={}), smoke=True,
                               policies=["P0", "P1", "P6", "P8"], k1b=True, offbudget=True)
    finally:
        S.set_backend(None)
    inst = pd.DataFrame(res["k1a"])
    st = A.k1a_settings(inst)
    assert len(st) == 1 and st.n_instances.iloc[0] == 3
    assert st.s2.iloc[0] == sorted(inst.s2)[1]                       # lower median of 3
    calls = pd.DataFrame(res["calls"])
    pols, ver = A.k1c_tables(calls)
    assert set(pols.policy) >= {"P0", "P1", "P6", "P8"}
    assert ver.comparator.str.startswith("best:").sum() == 1
    assert set(ver.verdict) <= {"better", "worse", "not distinguished", "n/a"}
    k1b = A.k1b_table(calls)
    assert len(k1b) >= 1
    spec = dict(dataset=toy_svm.TOY_DATASET, model="svm", instance=30, n=8, tag="rules", method="hybrid", kind="rule",
                budget=C.rule_count("hybrid", 8, 30), eval="blackbox", toy=True, toy_seed=8, unit="t")
    rows = pd.DataFrame(k2.spawn(spec, "time") + k2.spawn(spec, "mem"))
    t = A.k2_table(rows)
    assert len(t) == 1 and t.n_instances.iloc[0] == 1 and np.isfinite(t.peak_rss_mb.iloc[0])
    txt = A.summary(st, None, k1b, pols, ver, t, inst)
    assert "## Primary outcome" in txt and "## Reporting notes" in txt


def test_k2_table_ignores_batch_study_rows():
    """Batch-study rows (rep = number of repetitions) are not timing reps."""
    import importlib.util

    import pandas as pd

    spec = importlib.util.spec_from_file_location("k_analyze2", os.path.join(ITEM, "analyze.py"))
    A = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(A)
    base = dict(dataset="d", model="svm", n=8, budget_tag="rules", policy="blackbox", instance=0, status="ok",
                nmse=1e-6, n_distinct=10, peak_rss_mb=np.nan, mem_method=np.nan, pyheap_peak_mb=np.nan)
    rows = [dict(base, method="hybrid", rep=r, seconds_total=1.0 + r, seconds_model=0.5, seconds_estimator=0.5)
            for r in range(5)]
    rows.append(dict(base, method="hybrid", rep=-1, seconds_total=np.nan, seconds_model=np.nan,
                     seconds_estimator=np.nan, peak_rss_mb=50.0, mem_method="sampled_rss"))
    rows.append(dict(base, method="batch_study:10", rep=40, seconds_total=np.nan, seconds_model=1e-4,
                     seconds_estimator=np.nan, budget=10))
    t = A.k2_table(pd.DataFrame(rows))
    assert list(t.method) == ["hybrid"]
    assert t.seconds_total.iloc[0] == 3.5 and t.seconds_total_rep0_median.iloc[0] == 1.0
    assert len(A.k2_batch_table(pd.DataFrame(rows))) == 1
