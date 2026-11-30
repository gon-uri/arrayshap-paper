"""collect.py and analyze.py on SYNTHETIC rows (no result of the experiment is used)."""
import os

import numpy as np
import pandas as pd

import c_lib as L


def test_verdict_rule():
    from analyze import lower_median, verdict

    assert verdict(0.1, 0.5) == "better" and verdict(-0.5, -0.1) == "worse"
    assert verdict(-0.1, 0.2) == "not distinguished" and verdict(np.nan, 1) == "n/a"
    assert lower_median(np.arange(30)) == 14 and lower_median([3, 1, 2]) == 2


def synthetic_rows(rng):
    rows = []
    for ds, model, good in (("breast_cancer", "svm", True), ("nhanesi", "block_mlp", False)):
        n = L.DATASETS[ds]
        for i in range(30):
            base = dict(dataset=ds, n=n, model=model, nominal_depth=n, realised_order=n, instance=i,
                        ground_truth="x", gt_rel_diff=0.0, n_active=n, n_features_used=n, status="ok", warnings="",
                        threads=1, seconds=1.0, seconds_model=0.5, seconds_estimator=0.5, n_terms=np.nan,
                        underdetermined=np.nan, n_zero=0)
            hy = 10 ** rng.normal(-6, 0.3)
            rows.append(dict(base, method="hybrid", kind="rule", budget_tag="hybrid", budget=2978, n_distinct=2978,
                             seed=i, nmse=hy))
            rows.append(dict(base, method="hermite(2,2)", kind="rule", budget_tag="hermite(2,2)", budget=932,
                             n_distinct=932, seed=i, nmse=10 ** rng.normal(-4, 0.3)))
            for j in range(3):
                for name, shift in (("KernelSHAP", 2.0), ("OddSHAP", 1.0)):
                    for tag, bud in (("hybrid", 2978), ("hermite(2,2)", 932), ("grid:5n", 5 * n)):
                        nm = hy * 10 ** ((shift if good else -shift) + rng.normal(0, 0.2))
                        rows.append(dict(base, method=name, kind="baseline", budget_tag=tag, budget=bud,
                                         n_distinct=bud, seed=i + 1000 * j, nmse=nm))
    df = L.rows_frame(rows)
    return df


def test_analyze_on_synthetic_rows(tmp_path):
    import analyze as A

    df = synthetic_rows(np.random.default_rng(0))
    df.to_csv(tmp_path / "all_rows.csv", index=False)
    pd.DataFrame([dict(dataset=ds, model=m, instance=i, tail_gt4=1e-3)
                  for ds, m in (("breast_cancer", "svm"), ("nhanesi", "block_mlp")) for i in range(30)]
                 ).to_csv(tmp_path / "games.csv", index=False)
    out = A.analyze(str(tmp_path))
    h = out["headline"].set_index("model")
    assert h.loc["svm", "verdict"] == "better" and h.loc["svm", "best"] == "OddSHAP"
    assert h.loc["block_mlp", "verdict"] == "worse"
    assert h.loc["block_mlp", "label"].startswith("without kADD-SHAP-3")     # n = 79 without kADD-3 rows
    assert h.loc["svm", "label"] == ""
    assert np.isclose(h.loc["svm", "hybrid_rel_err"] ** 2, h.loc["svm", "hybrid_lmedian_nmse"])
    for f in ("summary.md", "paired.csv", "cells.csv", "calls_to_target.csv", "headline.csv", "table_c.tex",
              "calls_measured.csv", "calls_ratio.csv"):
        assert (tmp_path / f).exists()
    # measured-only calls to target: calls are measured distinct budgets, never interpolated
    cm = out_calls = pd.read_csv(tmp_path / "calls_measured.csv")
    measured = set(df.n_distinct.astype(float))
    assert set(cm.calls.dropna()) <= measured
    cr = pd.read_csv(tmp_path / "calls_ratio.csv")
    assert {"ratio_best_baseline_over_hybrid", "censored"} <= set(cr.columns)
    sp = pd.read_csv(tmp_path / "spearman.csv")
    assert (sp.dataset == "all (family)").sum() == 2
    text = (tmp_path / "summary.md").read_text()
    assert "positive = the rule is more accurate" in text and "less accurate in 1" in text


def test_collect_merges_and_reports_missing(tmp_path, monkeypatch):
    import collect as Cl

    df = synthetic_rows(np.random.default_rng(1))
    units = tmp_path / "units"
    units.mkdir()
    uid = L.all_units()[0]
    df.iloc[:5].to_csv(units / f"{uid}.csv", index=False)
    rep = Cl.collect(str(units), str(tmp_path / "res"))
    assert rep["present"] == 1 and rep["missing"] == len(L.all_units()) - 1 and rep["rows"] == 5
    assert os.path.exists(tmp_path / "res" / "all_rows.csv")
