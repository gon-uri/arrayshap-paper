"""One game through the unit code (synthetic games; no test instance), and the analysis on fake rows."""
import json
import os

import numpy as np
import pandas as pd
import pytest

import alib as L


def _table_ctx(n, k, inside, order2=False):
    import e3_blackbox as E3

    from shared import testgames as TG

    g = TG.order_k_game(n, k, seed=4, n_terms=50)
    t = g(E3.coalition_bits(np.arange(1 << n), n))
    return L.synthetic_context(n, E3.LookupGame(t, n), E3.shapley_direct(t, n), inside, order2, table=t)


def test_small_game_rows():
    ctx = _table_ctx(12, 4, inside=True)
    rows = L.run_small_game(ctx, "t", 30, check_stored=False)
    d = pd.DataFrame(rows)
    assert list(d.columns) == L.COLUMNS
    assert (d.status.str.startswith("ok")).all(), d[~d.status.str.startswith("ok")][["method", "status"]]
    assert not d.checks.str.contains("FAIL").any()
    reg = d[d.kind == "baseline"]
    assert (reg.n_distinct == reg.set_size).all()               # every regression read all of its set
    E, _ = L.build_E(12, 30)
    assert (d[d.budget_tag == "hybrid"].budget == len(E)).all()
    expected = {L.method_name(e, w) for e, ws in L.plan(12) for w in ws} | {
        "hybrid", "H22@E", "Simpson@E", "hybrid-effcorr@E", "hybrid-exactmid@E", "hermite(2,2)",
        "kADDSHAP-3@D22/kernel"}
    assert set(d.method) == expected
    assert (d[d.estimator.isin(["OddSHAP", "OddSHAP-eta5"])].groupby("method").seed.nunique() == 3).all()
    k3 = d[d.method == "kADDSHAP-3@E/own"].iloc[0]
    assert np.isfinite(k3["rank"])                              # rank copied from the K3-ks companion
    assert "5=pass" in k3["checks"]
    assert np.isfinite(d.sqrt_nmse[d.status == "ok"]).all()


def test_failed_check_marks_status():
    row = {"status": "ok", "checks": ""}
    L.add_check(row, "7", False, 1e-3)
    assert row["status"].startswith("error:check_7:") and "7=FAIL" in row["checks"]


def test_outside_set_request_is_an_error_row():
    """Check 2: an estimator that asks for a coalition outside E gets an error row, not a value."""
    import common as C

    from shared import fixed_sampler as FS
    from shared import testgames as TG

    n = 12
    E, _ = L.build_E(n, 0)
    keys = {r.tobytes() for r in np.packbits(E, axis=1)}
    outside = next(r for r in TG.all_coalitions(n) if np.packbits(r).tobytes() not in keys)
    fg = FS.FixedGame(E, values=np.zeros(len(E)))
    res = C.run_call(lambda g: g(outside[None, :]) * np.ones(n), fg, np.ones(n), 0.0, 0.0, 10)
    assert "OutsideSetError" in res["status"]


def test_large_path_on_a_subset():
    """The n >= 79 code path (shared factorisation over games, kernels freed before OddSHAP) on
    synthetic games and a small complement-closed subset of E."""
    from shared import testgames as TG

    n = 79
    ctxs = []
    for k, inside in ((4, True), (6, False)):
        g = TG.order_k_game(n, k, seed=k, n_terms=100)
        c = L.synthetic_context(n, g, TG.exact_shapley_terms(n, g.terms), inside)
        c["base"]["model"] = f"syn{k}"
        ctxs.append(c)
    rows = L.run_large("nhanesi", 30, "t", models=["syn4", "syn6"], contexts=ctxs, fit_subset=150,
                       check_stored=False, log=lambda m: None)
    d = pd.DataFrame(rows)
    assert list(d.columns) == L.COLUMNS
    assert not d.checks.str.contains("FAIL").any()
    ok = d.status.str.startswith(("ok", "skipped:polyshap"))
    assert ok.all(), d[~ok][["method", "status"]]
    k3 = d[(d.method == "kADDSHAP-3@E/own")]
    assert len(k3) == 2 and (k3.solver == "kadd_kernel").all() and (k3.separated == 1).all()
    assert (d[(d.model == "syn4") & (d.method == "kADDSHAP-3@E/own")].nmse < 1e-16).all()
    assert set(d[d.estimator == "OddSHAP"].weighting) == {"own"}


# ----------------------------------------------------------------------------- analysis on fake rows
def _fake_rows(n_inst=30):
    rng = np.random.default_rng(0)
    rows = []
    settings = [("e3", "bike_sharing", 12, "mlp", 0.1), ("e3", "adult_census", 14, "knn", 10.0),
                ("e3", "real_estate", 15, "svm", 1.0), ("e3", "bike_sharing", 12, "poly2", None)]
    for study, ds, n, model, factor in settings:
        for i in range(n_inst):
            h = 10 ** rng.normal(-3, 0.5) if factor is not None else 1e-30
            def row(method, kind, nmse, tag="hybrid", est="", w="", seed=i):
                r = L.blank_row()
                r.update(dataset=ds, n=n, model=model, nominal_depth=n, realised_order=n, instance=i, method=method,
                         kind=kind, budget_tag=tag, budget=400, n_distinct=400, seed=seed, nmse=nmse, status="ok",
                         study=study, estimator=est, weighting=w, set_size=400, rank_flag=0, checks="")
                return L.finish_row(r)
            rows.append(row("hybrid", "rule", h))
            rows.append(row("hermite(2,2)", "rule", h * 3, tag="hermite(2,2)"))
            rows.append(row("kADDSHAP-3@D22/kernel", "baseline", h * 2, tag="hermite(2,2)", est="kADDSHAP-3", w="kernel"))
            for ref in ("H22@E", "Simpson@E", "hybrid-effcorr@E"):
                rows.append(row(ref, "reference", h * 2))
            for est in L.PRIMARY:
                for w in L.WEIGHTINGS:
                    if factor is None:
                        v = 1e-30
                    elif factor == 1.0:
                        v = h * 10 ** rng.normal(0, 1.0)
                    else:
                        v = h * factor * 10 ** rng.normal(0, 0.1)
                    rows.append(row(L.method_name(est, w), "baseline", v, est=est, w=w))
    return pd.DataFrame(rows, columns=L.COLUMNS)


def test_collect_and_analyze_on_fake_rows(tmp_path, monkeypatch):
    import analyze as A
    import collect as CO

    res = tmp_path / "results"
    (res / "units").mkdir(parents=True)
    _fake_rows().to_csv(res / "units" / "e3__fake.csv", index=False)
    cfg = CO.collect(str(res))
    assert cfg["rows"] > 0 and cfg["failed_checks"] == 0 and not (res / "DONE").exists()
    vdir = tmp_path / "validation"
    vdir.mkdir()
    (vdir / "summary.json").write_text(json.dumps({"passed": True}))
    monkeypatch.setattr(L, "VALIDATION_DIR", str(vdir))
    monkeypatch.setattr(A, "own_sample_rows", lambda dirs: pd.DataFrame())
    out = A.analyze(str(res), figure=True)
    assert not out["problems"]
    v = pd.read_csv(res / "verdicts.csv")
    own = v[v.weighting == "own"].set_index(["model", "estimator"]).verdict
    assert (own.loc["mlp"] == A.VERDICT_NOTHING).all()          # regression 10x more accurate
    assert (own.loc["knn"] == A.VERDICT_CLOSED).all()           # regression 10x less accurate
    assert own.loc["poly2"].str.contains("tie in exactness").all()
    assert (v[v.model == "mlp"].median_log10_ratio < 0).all()  # orientation: regression / hybrid
    s = pd.read_csv(res / "settings.csv").set_index("model").class_own
    assert s["mlp"] == A.VERDICT_NOTHING and s["knn"] == A.VERDICT_CLOSED
    assert (res / "summary.md").exists() and (res / "fig_design_weights.png").exists()
    assert (res / "table_design_weights.tex").exists()


def test_analysis_stops_on_failed_check(tmp_path, monkeypatch):
    import analyze as A

    res = tmp_path / "results"
    res.mkdir()
    d = _fake_rows(5)
    d.loc[0, "status"] = "error:check_1:ok"
    d.to_csv(res / "all_rows.csv", index=False)
    vdir = tmp_path / "validation"
    vdir.mkdir()
    (vdir / "summary.json").write_text(json.dumps({"passed": True}))
    monkeypatch.setattr(L, "VALIDATION_DIR", str(vdir))
    with pytest.raises(SystemExit):
        A.analyze(str(res), figure=False)


def test_own_sample_rows_from_item_d_take_only_the_hybrid_budget():
    """Item D's rows at 1.5 and 2 times the hybrid budget
    ('grid:1.5xhybrid', 'grid:2xhybrid') must not enter the coalition-set part."""
    import analyze as A

    tags = pd.Series(["hybrid", "grid:1.5xhybrid", "grid:2xhybrid", "hermite(2,2)|hybrid", "ffd_rd", "grid:hybrid_x"])
    assert A.at_hybrid_budget(tags).tolist() == [True, False, False, True, False, False]
