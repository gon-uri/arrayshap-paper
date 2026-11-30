"""run_game on a synthetic n = 12 table game: V3 identity, statuses, aggregation, rows schema,
OddSHAP de-duplication; V4 (known answer, 100 draws)."""
import numpy as np
import pytest

import engine as EN
import e3_blackbox as E3
import noise as NZ


def _ctx(n=12, seed=0):
    rng = np.random.default_rng(seed)
    t = rng.normal(size=1 << n)
    exact = E3.shapley_direct(t, n)
    base = dict(dataset="synthetic", n=n, model="table", nominal_depth=n, realised_order=n, instance=31,
                ground_truth="enumeration", gt_rel_diff=np.nan, n_active=n, n_features_used=np.nan)
    return dict(source="e3", game=E3.LookupGame(t, n), exact=exact, norm=float(exact @ exact), n=n, base=base,
                v_empty=float(t[0]), v_grand=float(t[-1]), v5=np.nan)


@pytest.fixture(scope="module")
def game_out():
    try:
        EN.check_lightgbm()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"LightGBM not loadable here ({e}); set DYLD_LIBRARY_PATH on macOS")
    return EN.run_game("A", _ctx(), [2, 10], draws=2)


def test_rows_and_statuses(game_out):
    rows = game_out["rows"]
    methods = {r["method"] for r in rows}
    assert len(methods) == 7 + 13
    assert len(rows) == len(methods) * 3
    assert all(str(r["status"]).startswith("ok") for r in rows), {r["method"]: r["status"] for r in rows}
    eta = [r for r in rows if r["method"] == "OddSHAP-eta"]
    assert all(r["status"] == "ok:same_run_as_OddSHAP" for r in eta)
    for r in rows:
        assert set(r) <= set(EN.COLUMNS)
        if r["kind"] == "baseline":
            assert r["n_draws"] == 2 and r["sampler_seeds"] == "31;1031"
            assert r["budget"] == 410 and r["budget_tag"] == "hybrid"


def test_v3_linear_identity_holds_for_every_rule(game_out):
    rules = [r for r in game_out["rows"] if r["kind"] != "baseline" and r["tau_index"] >= 0]
    assert len(rules) == 14 and all(r["v3_ok"] == 1 for r in rules)
    assert max(r["max_linear_dev"] for r in rules) < 1e-8


def test_formula_columns(game_out):
    for r in game_out["rows"]:
        if r["kind"] != "baseline":
            assert np.isfinite(r["noise_factor_exact"])
            if r["tau_index"] >= 0:
                assert abs(r["nmse_formula"] - (_nmse0(game_out, r["method"]) + r["tau"] ** 2 * r["noise_factor_exact"])) < 1e-12
    hyb = [r for r in game_out["rows"] if r["method"] == "hybrid"][0]
    assert abs(hyb["noise_factor_exact"] - 0.0275) < 0.001


def _nmse0(out, method):
    return [r for r in out["rows"] if r["method"] == method and r["tau_index"] == -1][0]["nmse"]


def test_draw_arrays(game_out):
    d = game_out["draws"]
    assert len(d["method"]) == len(d["sq_err"]) == len(d["ok"])
    assert all(d["ok"])
    assert set(d["tau_index"]) == {-1, 2, 10}
    k = [x for x in game_out["ruledev"] if x.startswith("hybrid|")]
    assert sorted(k) == ["hybrid|10", "hybrid|2"]


def test_v4_known_answer_short():
    import validate

    rec = validate.v4_check(100)
    assert rec["passed"], {k: (v["exact_ok"], v["mc_ok"], v.get("closed_ok")) for k, v in rec["rules"].items()}


def test_rule_weights_replicated_kappa_is_proposition_7():
    rw = EN.RuleWeights("hybrid", 30, 0, NZ.rep_sizes(30), 5)
    import check_weights as CW

    _, _, A = CW.assemble("hybrid", 30, 0)
    assert abs(rw.kappa - float(CW.closed_l2sq_hybrid_replicated(30, len(A), 5))) < 1e-12
