"""Fast checks of item I.  No test instance of the experiment is used:
the ShaplEIG calls run on synthetic games; the input files are only checked for their budgets."""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import gp_common as G  # noqa: E402
import run_units as R  # noqa: E402


def additive_pair_table(n: int, seed: int = 0):
    """v(S) = sum_{i in S} w_i + c [0 in S and 1 in S]; Shapley values w_i + c/2 on players 0 and 1."""
    rng = np.random.default_rng(seed)
    w = rng.normal(size=n)
    c = 0.7
    m = np.arange(1 << n)
    bits = (m[:, None] >> np.arange(n)) & 1
    t = bits @ w + c * bits[:, 0] * bits[:, 1]
    phi = w.copy()
    phi[:2] += c / 2
    return t.astype(np.float64), phi


# ----------------------------------------------------------------------------- games and wiring
def test_shapley_direct_and_permuted_table():
    import e3_blackbox as E3

    t, phi = additive_pair_table(6)
    assert np.allclose(E3.shapley_direct(t, 6), phi, atol=1e-12)
    perm = np.random.default_rng(3).permutation(6)
    tp = G.permuted_table(t, 6, perm)
    assert np.allclose(E3.shapley_direct(tp, 6), phi[perm], atol=1e-12)


def test_subgame_table_fixes_absent_players():
    import e3_blackbox as E3

    t, _ = additive_pair_table(7, seed=1)
    s = G.subgame_table(t, 7, 4)
    assert len(s) == 16 and np.array_equal(s, t[:16])
    w = np.array([s[1 << i] - s[0] for i in range(4)])
    assert np.allclose(E3.shapley_direct(s, 4)[2:], w[2:])


def test_vendor_copy_is_used():
    G.check_vendor()


def test_lookupgame_player_order():
    import e3_blackbox as E3

    t, _ = additive_pair_table(5, seed=2)
    g = E3.LookupGame(t, 5)
    c = np.zeros((1, 5), dtype=bool)
    c[0, 3] = True
    assert g(c)[0] == t[1 << 3]


# ----------------------------------------------------------------------------- ShaplEIG wiring (V1, V3 on synthetic games)
def test_shapleig_full_enumeration_recovers_exact_values():
    pytest.importorskip("botorch")
    t, phi = additive_pair_table(5, seed=4)
    out, extra = G.run_shapleig(t, 5, phi, 32, seed=0)
    assert out["status"] == "ok", out["status"]
    assert out["n_distinct"] == 32 and out["estimation_budget"] == 32
    assert out["nmse"] < G.V1_TOL
    assert extra["defaults"] == dict(initial_design_size=6, max_candidates=1024, refit="every_iteration",
                                     warmstart=False)


def test_shapleig_budget_accounting_and_timing_only():
    pytest.importorskip("botorch")
    t, phi = additive_pair_table(6, seed=5)
    out, extra = G.run_shapleig(t, 6, None, 20, seed=1, timing_only=True)
    assert out["status"] == "ok:timing_only"
    assert out["n_distinct"] == 20
    for k in ("nmse", "sq_err", "max_abs_err", "efficiency_gap"):
        assert np.isnan(out[k])
    assert out["threads"] == 1 and out["torch_threads"] == 1
    assert extra["trace"][-1][0] == 20 and len(extra["trace"][0]) == 3


def test_fit_failure_counter_counts_logged_failures():
    h = G.FitFailureCounter()
    lg = logging.getLogger(G.SURROGATE_LOGGER)
    lg.addHandler(h)
    try:
        try:
            raise RuntimeError("x")
        except RuntimeError:
            lg.exception("GP hyperparameter fit failed")
        lg.warning("not a failure")
    finally:
        lg.removeHandler(h)
    assert h.count == 1


# ----------------------------------------------------------------------------- budgets
@pytest.mark.skipif(not os.path.exists(os.path.join(G.INPUTS_DIR, "e3_games.csv")), reason="inputs not prepared")
def test_budgets_reproduce_baseline_budgets():
    """The stored budgets of a game equal e3_blackbox.baseline_budgets of its rule counts."""
    import common as C
    import e3_blackbox as E3

    for ds, model, inst in [("bike_sharing", "knn", 2), ("breast_cancer", "svm", 7), ("real_estate", "poly2", 11)]:
        n = G.E3_DATASETS[ds]
        rb: dict = {}
        for rule in C.BUDGET_RULES + C.CHEAP_BUDGET_RULES:
            k = C.rule_count(rule, n, inst)
            if not C.rule_skip_reason(k, n):
                rb.setdefault(k, []).append(rule)
        expect = {b: set(tags) for b, tags in E3.baseline_budgets(rb, n).items()}
        got = {b: set(t.split("|")) for b, t in G.budgets_for("e3", ds, model, inst)}
        assert got == expect, (ds, model, inst)
        b, tag = G.hybrid_budget("e3", ds, model, inst)
        assert b == C.rule_count("hybrid", n, inst) and "hybrid" in tag.split("|")
        assert all(b2 <= 1024 + n + 1 and "hybrid" not in t2 for b2, t2 in G.tier_b_budgets("e3", ds, model, inst, n))


# ----------------------------------------------------------------------------- calibration rule
def test_pilot_rule_branches():
    d = G.pilot_decision({12: 300.0, 14: 400.0, 15: 500.0, 16: 600.0})
    assert d["seeds"] == 3 and d["instances"] == 30 and all(d["affordable_n"].values())
    d = G.pilot_decision({12: 1300.0, 14: 1300.0, 15: 1300.0, 16: 1300.0})     # 1800*1300*1.3/3600 = 845
    assert d["seeds"] == 1 and d["instances"] == 30
    d = G.pilot_decision({12: 3000.0, 14: 3500.0, 15: 4000.0, 16: 4500.0})     # 600*3750*1.3/3600 = 812
    assert d["seeds"] == 1 and d["instances"] == 10
    assert d["affordable_n"] == {12: True, 14: True, 15: False, 16: False}


def test_time_exponent():
    assert G.time_exponent(None) == 4.0
    assert abs(G.time_exponent((834 / 528) ** 3) - 3.0) < 1e-12


# ----------------------------------------------------------------------------- unit interface
def test_manifest_format():
    out = subprocess.run([sys.executable, os.path.join(HERE, "run_units.py"), "--manifest"], capture_output=True,
                         text=True, check=True)
    lines = [json.loads(s) for s in out.stdout.splitlines()]
    assert lines
    ids = [u["unit"] for u in lines]
    assert len(ids) == len(set(ids))
    for u in lines:
        assert set(u) == set(R.MANIFEST_KEYS)
        assert u["where"] in ("cluster", "laptop") and u["tier"] in (4, 6) and u["threads"] == 1
        assert 0 < u["mem_gb"] <= 140 and u["est_seconds"] > 0
        assert not os.path.isabs(u["result"]) and u["result"].startswith(os.path.join("experiments", "rev", "I_gp",
                                                                                         "results", "units"))
    assert {u["unit"] for u in lines if u["unit"].startswith("V-cluster")} >= {"V-cluster-V1-bike", "V-cluster-V4"}


def test_unit_ids_parse_and_seed():
    u = R.unit_by_id("A__adult_census__svm__i007__s2")
    assert (u["dataset"], u["model"], u["instance"], u["seed_index"]) == ("adult_census", "svm", 7, 2)
    assert u["instance"] + G.SEED_STRIDE * u["seed_index"] == 2007


def test_skip_if_result_exists(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(G, "UNITS_DIR", str(tmp_path))
    uid = "A__bike_sharing__mlp__i000__s0"
    (tmp_path / f"{uid}.csv").write_text("x\n")
    assert R.run_unit(uid) == 0
    assert "skipped" in capsys.readouterr().out
    assert (tmp_path / f"{uid}.csv").read_text() == "x\n"


def test_atomic_rows_file(tmp_path):
    p = str(tmp_path / "u.csv")
    G.write_rows_atomic(p, [dict(dataset="d", n=3, method="ShaplEIG", status="ok", extra_ignored=1)])
    d = pd.read_csv(p)
    assert list(d.columns) == G.ROW_COLUMNS and len(d) == 1
    assert [f for f in os.listdir(tmp_path) if ".tmp" in f] == []
    assert G.E3_COLUMNS == list(pd.read_csv(os.path.join(G.E3_RESULTS, "all_rows.csv"), nrows=0).columns)


# ----------------------------------------------------------------------------- analysis orientation
def test_analysis_orientation_and_verdict():
    import analyze as A

    rng = np.random.default_rng(0)
    rows = []
    for i in range(30):
        h = 10 ** rng.normal(-6, 0.3)
        for meth, kind, nm in (("hybrid", "rule", h), ("KernelSHAP", "baseline", h * 100), (G.METHOD, "baseline", h * 10)):
            rows.append(dict(dataset="ds", n=5, model="mlp", nominal_depth=5, realised_order=5, instance=i, method=meth,
                             kind=kind, budget_tag="hybrid", budget=40, n_distinct=40, seed=i, nmse=nm, seconds=1.0,
                             status="ok", warnings="", gp_fit_failed=0))
    df = pd.DataFrame(rows)
    df["valid"] = True
    for c, v in A.S.NEW_COLUMNS.items():
        df[c] = v
    paired = pd.DataFrame([dict(dataset="ds", model="mlp", rule="hybrid", is_best=True, baseline="best: KernelSHAP")])
    t = A.setting_rows(df, paired, {"ds": 5}, ["mlp"], rng)
    r = t.iloc[0]
    assert abs(r.dH_median_log10_ratio - 1.0) < 1e-9 and r.dH_verdict == "hybrid better"
    assert abs(r.dB_median_log10_ratio + 1.0) < 1e-9 and r.dB_verdict == "ShaplEIG better"
    assert A.verdict(-0.5, 0.2, "a", "b") == "not distinguished"


# ----------------------------------------------------------------------------- files of the item
def test_no_absolute_paths_or_user_names_in_item_files():
    user = os.path.basename(os.path.expanduser("~"))
    markers = ["/" + "Users/", "/" + "home/"]          # split so that this file does not match itself
    bad = []
    for dirpath, dirs, files in os.walk(HERE):
        dirs[:] = [d for d in dirs if d not in (".venv_gp", "__pycache__", ".pytest_cache")]
        for f in files:
            if f.endswith((".npy", ".pyc", ".pdf")):
                continue
            p = os.path.join(dirpath, f)
            try:
                s = open(p, encoding="utf-8").read()
            except UnicodeDecodeError:
                continue
            if any(m in s for m in markers) or (len(user) > 3 and user in s):
                bad.append(os.path.relpath(p, HERE))
    assert bad == []


@pytest.mark.skipif(not os.path.exists(os.path.join(G.INPUTS_DIR, "e3_games.csv")), reason="inputs not prepared")
def test_units_after_a_cluster_decision(tmp_path, monkeypatch):
    """Synthetic cluster decision: tier A has 600 x seeds units, n not affordable is left out, tier B
    units hold one budget > 200 or the budgets <= 200, every id parses back to the same unit."""
    dec = G.pilot_decision({12: 200.0, 14: 300.0, 15: 4000.0, 16: 600.0})
    dec.update(exponent=4.0, source="cluster")
    p = tmp_path / "decision.json"
    p.write_text(json.dumps(dec))
    monkeypatch.setattr(G, "DECISION_CLUSTER", str(p))
    units = R.all_units()
    a = [u for u in units if u["kind"] == "A"]
    assert len(a) == 3 * 5 * 30 * dec["seeds"] and not any(u["dataset"] == "real_estate" for u in a)
    assert all(u["tier"] == 4 for u in a)
    b = [u for u in units if u["kind"] == "B"]
    assert b and all(u["tier"] == 6 for u in b)
    for u in b:
        assert (u["unit"].endswith("__low") and max(u["budgets"]) <= G.LOW_BUDGET) or len(u["budgets"]) == 1
    for u in (a[0], b[0], b[-1]):
        v = R.unit_by_id(u["unit"])
        assert {k: v[k] for k in ("dataset", "model", "instance")} == {k: u[k] for k in ("dataset", "model", "instance")}
