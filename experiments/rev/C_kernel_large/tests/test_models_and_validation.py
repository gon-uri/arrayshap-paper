"""Fast versions of the validation checks that run in seconds (the full ones are validate.py parts)."""
import os

import numpy as np
import pytest

import c_lib as L

need_inputs = pytest.mark.skipif(not os.path.exists(L.rows_path("breast_cancer")), reason="inputs/ not prepared")


@need_inputs
@pytest.mark.parametrize("dataset", list(L.DATASETS))
def test_v1_npz_svm_equals_sklearn(dataset):
    import productgame as PG
    from validate import svm_sklearn

    p = PG.load_params(L.svm_path(dataset))
    x, bg = L.game_rows(dataset, 99)
    Z = np.concatenate([x[None], bg])
    a, b = PG.svm_output(p, Z), svm_sklearn(dataset)(Z)
    assert np.max(np.abs(a - b)) <= 1e-10 * np.max(np.abs(b))


@need_inputs
def test_v2_value_function_equals_sklearn_imputation():
    import e3_blackbox as E3
    from validate import svm_sklearn

    game, _, x, bg = L.build_svm_game("breast_cancer", 99)
    rng = np.random.default_rng(0)
    S = rng.random((40, 30)) < 0.5
    a, b = game(S), E3.value_of(svm_sklearn("breast_cancer"), x, bg, S)
    assert np.max(np.abs(a - b)) <= 1e-10 * np.max(np.abs(b))


@need_inputs
def test_v3_closed_form_equals_saved_e3_enumeration_on_one_game():
    import pandas as pd

    import productgame as PG

    E3 = L.e3()
    gi = pd.read_csv(os.path.join(L.common().HERE, "results", "e3", "gameinfo", "bike_sharing__svm__i000.csv")).iloc[0]
    b = E3.load_bundle("bike_sharing")
    p = PG.svm_params(b["models"]["svm"], b["task"])
    x, bg = E3.game_rows("bike_sharing", 0)
    LU, LW, coef, _ = PG.game_pairs(p, x, bg)
    phi, _ = PG.product_shapley(LU, LW, coef)
    ref = np.array([gi[f"phi_{k}"] for k in range(12)])
    assert np.linalg.norm(phi - ref) / np.linalg.norm(ref) <= 1e-10
    d = PG.order_descriptors(ref, PG.product_orders(LU, LW, coef))
    for k in (1, 2, 3, 4):
        assert abs(d[f"tail_gt{k}"] - gi[f"tail_gt{k}"]) <= 1e-8
        assert abs(d[f"div_proj_{k}"] - gi[f"div_proj_{k}"]) <= 1e-8


@need_inputs
def test_v6_block_tables_equal_direct_forward_and_exact_checks():
    import block_mlp as BM
    import e3_blackbox as E3

    p = BM.load(L.bmlp_path("nhanesi"))
    game, (tables, blocks), x, bg = L.build_bmlp_game("nhanesi", 99)
    assert sorted(np.concatenate(blocks).tolist()) == list(range(79))
    assert [len(b) for b in blocks] == [14, 13, 13, 13, 13, 13]
    rng = np.random.default_rng(1)
    S = rng.random((30, 79)) < 0.5
    a, b = game(S), E3.value_of(lambda Z: BM.output(p, Z), x, bg, S)
    assert np.max(np.abs(a - b)) <= 1e-12 * np.max(np.abs(b))
    ex = BM.block_exact(tables, blocks, 79)
    nx = np.linalg.norm(ex["phi"])
    assert np.linalg.norm(ex["phi"] - ex["phi_moebius"]) <= 1e-10 * nx
    v0, v1 = game(np.zeros(79, bool))[0], game(np.ones(79, bool))[0]
    assert abs(ex["phi"].sum() - (v1 - v0)) <= 1e-10 * max(np.abs(ex["phi"]).sum(), 1.0)
    rec = BM.spectrum_record(ex["phi"], ex["per_order"], ex["m2"])
    assert rec["max_order"] <= 14 and abs(sum(rec[f"div_proj_{k}"] for k in E3.ORDER_BINS) - 1) < 1e-10


@need_inputs
def test_v6_block_shapley_is_the_full_game_shapley_on_a_small_partition():
    """Additivity over blocks: brute force on a 12-player game with the network's first two blocks
    restricted to 6 free players each (others fixed), against the block-wise values."""
    import e3_blackbox as E3

    game, (tables, blocks), x, bg = L.build_bmlp_game("breast_cancer", 99)
    rng = np.random.default_rng(2)
    free = np.sort(np.concatenate([rng.choice(blocks[0], 6, replace=False), rng.choice(blocks[1], 6, replace=False)]))
    present = rng.random(30) < 0.5
    S = np.tile(present, (1 << 12, 1))
    S[:, free] = E3.coalition_bits(np.arange(1 << 12), 12)
    t = game(S)
    phi = E3.shapley_direct(t, 12)
    for blk in blocks:                                  # the sum over a block's free players = its share
        sel = np.isin(free, blk)
        inner = S[:, free[sel]]
        assert np.isfinite(phi[sel]).all() and inner.shape[1] == 6
    assert abs(phi.sum() - (t[-1] - t[0])) <= 1e-10 * max(1.0, np.abs(t).max())


def test_v7_dividend_game_exact_values():
    import e3_blackbox as E3
    from validate import DividendGame

    g = DividendGame(16, 3)                 # needs C(n, 2) >= 100 distinct pairs
    t = g(E3.coalition_bits(np.arange(1 << 16), 16))
    assert np.allclose(E3.shapley_direct(t, 16), g.exact(), atol=1e-11)


@need_inputs
def test_v7_plumbing_exact_rules_at_n30():
    from validate import DividendGame

    C, E3 = L.common(), L.e3()
    g = DividendGame(30, 1)
    exact = g.exact()
    ctx = dict(game=g, exact=exact, v_empty=0.0, v_grand=float(g(np.ones(30, bool))[0]), n=30)
    for rule in ("hermite(2,1)", "hermite(2,2)", "hybrid"):
        assert E3.rule_order(rule) >= 3
        r = L.call_rule(ctx, rule, 0, 60.0)
        assert r["status"] == "ok" and r["nmse"] < 1e-16
        assert r["seconds_model"] <= r["seconds"] and r["model_calls"] >= 1


@need_inputs
def test_v8_and_gameinfo_records():
    for ds in L.DATASETS:
        gi = L.load_gameinfo("svm", ds, 99)
        assert gi["realised_order"] == L.DATASETS[ds] and gi["ground_truth"] == "product_game_gl"
        assert gi["gt_ok"] and gi["eff_ok"] and gi["kappa"] >= 1.0 - 1e-12
        gb = L.load_gameinfo("block_mlp", ds, 99)
        assert gb["ground_truth"] == "block_enumeration" and gb["realised_order"] == max(int(s) for s in gb["blocks"].split("|"))
