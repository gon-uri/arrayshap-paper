"""Unit interface, gate G1 on stored (published) rows, collect/analyze on synthetic rows, hygiene."""
import json
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import alg2
import analyze
import collect
import run_units as RU

ITEM = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")


def _run(*args, env=None):
    return subprocess.run([sys.executable, os.path.join(ITEM, "run_units.py"), *args], cwd=RU.ROOT,
                          capture_output=True, text=True, env=env or ENV, timeout=120)


def test_manifest_lines():
    out = _run("--manifest")
    assert out.returncode == 0, out.stderr
    U = [json.loads(line) for line in out.stdout.splitlines() if line.startswith("{")]
    assert len(U) == 55 + 2 + 165
    assert len({u["unit"] for u in U}) == len(U)
    for u in U:
        assert {"unit", "mem_gb", "threads", "est_seconds", "where", "tier", "result"} <= set(u)
        assert not os.path.isabs(u["result"]) and u["result"].startswith("experiments/rev/E_ffd_adaptive/results/units/")
        assert u["where"] == ("cluster" if u["unit"].startswith("s2__") else "laptop")
        big = u["unit"].startswith(("s2__e2__nhanesi", "s2__e2__communities"))
        assert u["tier"] == (4 if big else 2) and u["threads"] == 1      
    assert sum(u["unit"].startswith("s2__e2__nhanesi") for u in U) == 15
    assert all(u["mem_gb"] == 15.0 for u in U if u["unit"].startswith(("s2__e2__nhanesi", "s2__e2__communities")))


def test_list_runs():
    out = _run("--list")
    assert out.returncode == 0 and len(out.stdout.splitlines()) == 222


def test_stage2_blocked_without_budgets(tmp_path):
    env = dict(ENV, E_FFD_BUDGETS_FILE=str(tmp_path / "missing.csv"))
    uid = "s2__e3__bike_sharing__poly2__b2"
    if os.path.exists(RU.result_path(uid)):
        pytest.skip("the unit's result exists (raw results unpacked); the runner skips it before any check")
    out = _run("--unit", uid, env=env)
    assert out.returncode == RU.BLOCKED_EXIT, out.stdout + out.stderr
    assert not os.path.exists(RU.result_path(uid))


def test_budgets_partial_is_blocked(tmp_path):
    u = RU.unit_by_id("s2__e2__bike_sharing__xgb6__b1")
    p = tmp_path / "b.csv"
    rows = [dict(bench="e2", dataset="bike_sharing", model="xgb6", n=12, instance=i, budget=700 + i, n_seeds=3)
            for i in range(10, 19)]
    pd.DataFrame(rows).to_csv(p, index=False)
    assert RU.budgets_for(u, str(p)) is None
    rows.append(dict(bench="e2", dataset="bike_sharing", model="xgb6", n=12, instance=19, budget=719, n_seeds=3))
    rows.append(dict(bench="e3", dataset="bike_sharing", model="xgb6", n=12, instance=10, budget=1, n_seeds=3))
    pd.DataFrame(rows).to_csv(p, index=False)
    assert RU.budgets_for(u, str(p)) == {i: 700 + i for i in range(10, 20)}


def test_stage2_seeds():
    assert RU.stage2_seeds("e2", 30, 4) == [4, 1004, 2004]
    assert RU.stage2_seeds("e2", 79, 4) == [4]
    assert RU.stage2_seeds("e3", 16, 4) == [4, 1004, 2004]


def test_schema():
    cols = RU.columns()
    assert cols[:len(RU.e3_columns())] == RU.e3_columns() and "n_features_used" in cols and "bench" in cols


# ---------------------------------------------------------------- G1 on stored rows (already published)
@pytest.mark.parametrize("bench,ds,model", [("e3", "bike_sharing", "poly2"), ("e3", "breast_cancer", "svm"),
                                            ("e2", "bike_sharing", "xgb6")])
def test_g1_reproduces_stored_ffd_rd(bench, ds, model):
    ctx = RU.context(bench, ds, model, 0)
    a1 = alg2.run_alg1(alg2.SharedCache(ctx["game"], ctx["n"]), ctx["n"], 0)
    m = alg2.metrics(a1.phi, ctx["exact"], ctx["v_empty"], ctx["v_grand"])
    st = RU.stored_ffd_row(bench, ds, model, 0)
    assert st is not None and RU.g1_check(st, a1.n_distinct, m["nmse"]) == "pass"
    with pytest.raises(RuntimeError):
        RU.g1_check(st, a1.n_distinct + 1, m["nmse"])
    with pytest.raises(RuntimeError):
        RU.g1_check(dict(st, nmse=float(st["nmse"]) * (1 + 1e-9) + 1e-30), a1.n_distinct, m["nmse"] * 1.01 + 1e-12)
    assert RU.stored_ffd_row(bench, ds, model, 30) is None


# ---------------------------------------------------------------- collect / analyze on synthetic rows
def _synthetic():
    rng = np.random.default_rng(0)
    base = dict(bench="e3", dataset="fake", n=12, model="m", realised_order=12, kind="published", status="ok")
    new, det, stored = [], [], []
    for i in range(30):
        hyb = 10 ** rng.normal(-4, 0.2)
        stored.append(dict(base, instance=i, method="hybrid", budget_tag="hybrid", budget=410, n_distinct=410,
                           seed=i, nmse=hyb, kind="rule"))
        stored.append(dict(base, instance=i, method="ffd_rd", budget_tag="ffd_rd", budget=402, n_distinct=402,
                           seed=i, nmse=hyb * 100))
        for name, f in (("KernelSHAP", 3.0), ("Permutation", 50.0)):
            for tag, bud in (("hybrid", 410), ("grid:200n", 2400)):
                stored.append(dict(base, instance=i, method=name, kind="baseline", budget_tag=tag, budget=bud,
                                   n_distinct=bud, seed=i, nmse=hyb * f))
        new.append(dict(base, instance=i, method="ffd_rd", budget_tag="ffd_rd", budget=402, n_distinct=402, seed=i,
                        nmse=hyb * 100, stage="s1"))
        new.append(dict(base, instance=i, method=alg2.SHRINK, budget_tag=alg2.SHRINK, budget=402, n_distinct=402,
                        seed=i, nmse=hyb * 90, stage="s1"))
        for j in range(3):
            s = i + 1000 * j
            for meth, f in ((alg2.MAIN, 10.0), (alg2.RESHRINK, 9.0), (alg2.TEXTREG, 10.0), (alg2.T2S, 12.0)):
                new.append(dict(base, instance=i, method=meth, budget_tag=meth, budget=700 + j, n_distinct=700 + j,
                                seed=s, nmse=hyb * f, stage="s1"))
                det.append(dict(bench="e3", dataset="fake", n=12, model="m", instance=i, seed=s, method=meth,
                                branch="spline" if j else "shrink", fit="spline" if j else "", p_slope=0.01,
                                p_intercept=0.5, r2=0.9, decided_differently=0, main_count=700 + j, alg1_count=402))
            for name, f in (("KernelSHAP", 2.0), ("LeverageSHAP", 20.0)):
                new.append(dict(base, instance=i, method=name, kind="baseline", budget_tag="ffd_rd_corr", budget=702,
                                n_distinct=702, seed=s, nmse=hyb * f, stage="s2"))
    return pd.DataFrame(new), pd.DataFrame(det), pd.DataFrame(stored)


def test_analyze_orientation_and_outputs(tmp_path):
    new, det, stored = _synthetic()
    res = analyze.analyze_frames(new, det, stored)
    c = res["comparisons"].set_index("comparison")
    assert abs(c.loc["C1b", "median_log10_ratio"] - 1.0) < 1e-9 and c.loc["C1b", "verdict"] == "better"   # hybrid better
    assert abs(c.loc["C1a", "median_log10_ratio"] - 1.0) < 1e-9 and c.loc["C1a", "verdict"] == "better"   # corr better than FFD-RD
    assert c.loc["C3b", "comparator"] == "best rev pool: KernelSHAP"
    assert abs(c.loc["C3b", "median_log10_ratio"] - np.log10(0.2)) < 1e-9 and c.loc["C3b", "verdict"] == "worse"
    assert c.loc["C3a", "tag"] == "grid:200n" and "KernelSHAP" in c.loc["C3a", "comparator"]
    assert c.loc["C1b", "rule_median_sqrt_nmse"] > 0 and c.loc["C1b", "base_median_sqrt_nmse"] > 0
    t = res["table"].iloc[0]
    assert t.cost_corr_median == 701 and t.cost_hybrid == 410 and not t.cost_not_above_hybrid
    assert abs(t.share_shrink - 1 / 3) < 1e-12
    h = analyze.headline(res)
    assert h["corr_beats_hybrid"] == 0 and h["settings_outside_class"] == 1
    analyze.write_outputs(res, {"paper_games": {}}, str(tmp_path))
    for f in ("summary.md", "comparisons.csv", "table_alg2.csv", "table_alg2.tex", "fig_alg2.pdf"):
        assert (tmp_path / f).exists()
    assert "log10(nmse of the comparator / nmse of the rule under test)" in (tmp_path / "summary.md").read_text()


def test_collect_budgets_from_units():
    rows = []
    for i in range(30):
        for j, c in enumerate((700, 760, 690)):
            rows.append(dict(bench="e3", dataset="fake", model="m", n=12, instance=i, method=alg2.MAIN,
                             n_distinct=c + i, seed=i + 1000 * j, stage="s1", status="ok", nmse=0.1))
    units = {"s1__e3__fake__m": dict(stage="s1", bench="e3", dataset="fake", model="m", rows=rows, details=[],
                                     games=[])}
    df, dd, val = collect.tables(units)
    b = collect.stage2_budgets(df, units)
    assert len(b) == 30 and b.budget.tolist() == [760 + i for i in range(30)]
    assert list(df.columns) == RU.columns()


# ---------------------------------------------------------------- hygiene
def test_no_absolute_paths_or_user_names():
    pat = re.compile("(" + "/" + "Users/|" + "/" + "home/)")
    for root, _, files in os.walk(ITEM):
        if "results" in root.split(os.sep) or "__pycache__" in root:
            continue
        for f in files:
            if f.endswith((".py", ".sh", ".md")):
                txt = open(os.path.join(root, f), encoding="utf-8").read()
                assert not pat.search(txt), f
