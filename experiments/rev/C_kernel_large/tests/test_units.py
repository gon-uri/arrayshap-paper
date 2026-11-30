"""Unit planning, manifest, schema, gates and refusals of item C (fast; uses inputs/ when present)."""
import json
import os

import numpy as np
import pytest

import c_lib as L

HAVE_INPUTS = os.path.exists(L.BUDGETS_PATH)
need_inputs = pytest.mark.skipif(not HAVE_INPUTS, reason="inputs/ not prepared (prepare.py)")


def test_row_schema_is_e3_all_rows_then_extras():
    path = os.path.join(L.common().HERE, "results", "e3", "all_rows.csv")
    with open(path) as f:
        header = f.readline().strip().split(",")
    cols = L.row_columns()
    assert cols[: len(header)] == header
    assert cols[len(header):] == L.EXTRA_COLUMNS


def test_unit_ids_and_counts():
    units = L.all_units()
    assert len(units) == len(set(units)) == 180 + 3 * 360
    for uid in units[:: 97]:
        assert L.unit_id(*L.parse_unit(uid)) == uid
    assert all(L.parse_unit(u)[2] in L.INSTANCES for u in units)


def test_seeds_three_at_every_n():
    assert L.seeds(7) == [7, 1007, 2007]


@need_inputs
def test_budgets_equal_stored_e2_rule_budgets():
    stored = {30: {"hermite(1,1)": 62, "hermite(2,1)": 497, "hermite(2,2)": 932, "hermite(3,2)": 4992,
                   "simpson_oa": 2108, "hybrid": 2978, "ffd_rd": 1984},
              79: {"hermite(1,1)": 160, "hermite(2,1)": 3241, "hermite(2,2)": 6322, "hybrid": 39088, "ffd_rd": 20480},
              101: {"hermite(1,1)": 204, "hermite(2,1)": 5254, "hermite(2,2)": 10304, "hybrid": 43070, "ffd_rd": 26112}}
    b = L.load_budgets()
    for n, rec in stored.items():
        for i in (0, 1, 29, 99):
            assert L.rule_budgets(n, i, b) == rec
    assert L.two_hyb(79, b) == 78210 and L.two_hyb(101, b) == 86153 and L.two_hyb(30, b) is None


@need_inputs
@pytest.mark.parametrize("dataset", list(L.DATASETS))
def test_plan_partitions_the_rev_pool(dataset):
    n = L.DATASETS[dataset]
    b = L.load_budgets()
    allb = L.baseline_budgets(n, 3, b)
    assert sorted(allb) == sorted(set(allb))
    assert {f"grid:{k}n" for k in L.GRID} <= {t for ts in allb.values() for t in ts}
    names = [x for x, _ in L.pool.rev_baselines(n, require_validated=False)]
    if n >= 79:
        assert {"OddSHAP-eta5", "SVARM", "kADDSHAP-3"} <= set(names) and "PolySHAP-3" not in names
    parts = {p: L.plan_calls("svm", dataset, 3, 1, p, b) for p in L.parts_for(n)}
    got = sorted(c for cs in parts.values() for c in cs)
    expected = []
    top_rule = max(bb for bb, tt in allb.items() if L.is_rule_budget(tt))
    for budget, tags in allb.items():
        for nm in names:
            # kADD-SHAP-3 also on grid budgets up to the largest rule budget
            if L.pool.uses_kernel_solver(nm, n) and not (L.is_rule_budget(tags) or budget <= top_rule):
                continue
            expected.append((budget, "|".join(tags), nm))
    assert got == sorted(expected)                       # every planned call in exactly one part
    for budget, tag, nm in parts["light"]:
        assert L.call_bytes(nm, n, budget) <= L.HEAVY_BYTES
        assert not L.pool.uses_kernel_solver(nm, n)
    if n >= 79:
        assert all(nm == "kADDSHAP-3" and (L.is_rule_budget(tag.split("|")) or bud <= top_rule) for bud, tag, nm in parts["kadd"])
        assert len(parts["kadd"]) == 12      # 5 rule budgets + the 7 grid budgets below the hybrid's
        assert all(L.call_bytes(nm, n, bud) > L.HEAVY_BYTES for bud, _, nm in parts["heavy"])
        assert any(t == "grid:2hyb" for _, t, _ in parts["heavy"])


@need_inputs
def test_manifest_fields_and_declarations():
    import run_units as R

    lines = R.manifest_lines()
    assert len(lines) == len(L.all_units())
    for u in lines:
        assert set(u) == {"unit", "mem_gb", "threads", "est_seconds", "where", "tier", "result"}
        part = u["unit"].rsplit("__", 1)[1]
        seed = int(u["unit"].split("__")[3][1:])
        assert u["where"] == "cluster" and not os.path.isabs(u["result"])
        assert u["tier"] == (2 if part != "heavy" else (3 if seed == 0 else 5))     
        assert u["threads"] == L.THREADS[part]
        if part == "heavy":
            assert 36 <= u["mem_gb"] <= 48
        else:
            assert 1 <= u["mem_gb"] <= 10
        assert u["mem_gb"] <= 140 and u["threads"] <= 32


def test_no_absolute_paths_or_user_names_in_item_files():
    item = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    user = os.path.basename(os.path.expanduser("~"))
    needles = ["/" + "Users" + "/", "/" + "home" + "/", user, os.path.expanduser("~")]
    for root, _, files in os.walk(item):
        if "results" in root or "laptop" in root:
            continue
        for f in files:
            if f.endswith((".py", ".md", ".json", ".csv", ".sh")):
                text = open(os.path.join(root, f)).read()
                for s in needles:
                    assert s not in text, (f, s)


@need_inputs
def test_validation_gate_blocks_test_instances(tmp_path, monkeypatch):
    import run_units as R

    monkeypatch.setattr(L, "VALIDATION_PATH", str(tmp_path / "missing.json"))
    rc = R.run_unit("svm__breast_cancer__i000__s0__light", out_path=str(tmp_path / "x.csv"))
    assert rc == R.BLOCKED and not (tmp_path / "x.csv").exists()


def test_existing_result_is_skipped(tmp_path):
    import run_units as R

    p = tmp_path / "done.csv"
    p.write_text("x\n")
    assert R.run_unit("svm__breast_cancer__i000__s0__light", out_path=str(p)) == 0
    assert p.read_text() == "x\n"


@need_inputs
def test_ground_truth_disagreement_refuses_the_game(monkeypatch):
    orig = L.load_gameinfo

    def bad(model, dataset, instance):
        g = dict(orig(model, dataset, instance))
        g["phi_0"] = g["phi_0"] + 1e-3 * np.sqrt(g["exact_norm_sq"])
        return g

    monkeypatch.setattr(L, "load_gameinfo", bad)
    with pytest.raises(L.GroundTruthRefused):
        L.build_context("block_mlp", "breast_cancer", 99)
    rows, meta = L.run_unit_rows("block_mlp", "breast_cancer", 99, 0, "light", log=lambda s: None)
    assert "refused" in meta and rows and all(r["status"].startswith("refused:ground_truth") for r in rows)


@need_inputs
@pytest.mark.parametrize("model", L.MODELS)
def test_context_reproduces_stored_exact_values(model):
    ctx = L.build_context(model, "breast_cancer", 99)
    assert ctx["gt_check"]["platform_rel_diff"] <= 1e-12
    assert ctx["gt_check"]["platform_eff_rel"] <= 1e-10
    assert ctx["base"]["model"] == model and ctx["base"]["n"] == 30


def test_timed_game_counts_model_time():
    class G:
        n = n_players = 3

        def __call__(self, c):
            return np.atleast_2d(c).sum(1).astype(float)

    tg = L.TimedGame(G())
    tg(np.ones((4, 3), bool))
    tg(np.zeros(3, bool))
    assert tg.calls == 2 and tg.seconds >= 0.0


@need_inputs
def test_cluster_code_path_needs_no_torch_mpmath_or_sklearn_models():
    """The unit path (inputs -> games -> exact check -> plan) runs with torch and mpmath unimportable
    and without the laptop's sklearn objects (the cluster has neither torch nor inputs/laptop use)."""
    import subprocess
    import sys

    item = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    code = (
        "import sys; sys.modules['torch'] = None; sys.modules['mpmath'] = None; sys.path.insert(0, %r)\n"
        "import joblib; joblib.load = None\n"
        "import c_lib as L, run_units\n"
        "for m in L.MODELS:\n"
        "    ctx = L.build_context(m, 'breast_cancer', 99); assert ctx['gt_check']['platform_rel_diff'] < 1e-12\n"
        "assert len(L.plan_calls('svm', 'nhanesi', 99, 0, 'heavy')) > 0\n"
        "print('ok')\n" % item)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-2000:]
