"""Decision rules and the unit interface (seconds; no results of item B are read)."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ITEM = os.path.dirname(HERE)
sys.path.insert(0, ITEM)
import analyze as A  # noqa: E402
import collect as CO  # noqa: E402
import run_units as R  # noqa: E402

ROOT = R.ROOT


def settings(qs: dict, hyb=None, best=None):
    rows = []
    for cls, vals in qs.items():
        for j, v in enumerate(vals):
            rows.append(dict(cls=cls, dataset=f"d{j}", qs_med=v, QF_med=v,
                             log_nmse_hyb_med=(hyb or {}).get(cls, -4.0), log_nmse_best_med=(best or {}).get(cls, -3.0)))
    return pd.DataFrame(rows)


BASE = {"E3 svm": [0.1, 0.2, 0.1, 0.15], "E2 rf (n<=15)": [0.05] * 4, "E2 rf (n>=30)": [0.3, 0.2, 0.1],
        "E2 xgb6 (n<=15)": [0.0] * 4, "E2 xgb6 (n>=30)": [0.0] * 3}


def test_p1_supported():
    s = settings({**BASE, "E3 mlp": [0.5, 0.6, 0.7, 0.4], "E3 knn": [0.35, 0.9, 0.5, 0.5]})
    r = A.p1_rule(s)
    assert r["verdict"] == "supported" and r["n_target"] == 8 and r["n_comparison"] == 11


def test_p1_xgb6_is_not_in_the_comparison():
    s = settings({**BASE, "E2 xgb6 (n<=15)": [0.99] * 4, "E3 mlp": [0.5] * 4, "E3 knn": [0.4] * 4})
    assert A.p1_rule(s)["verdict"] == "supported"


def test_p1_partly_and_not():
    s = settings({**BASE, "E3 mlp": [0.5, 0.6, 0.7, 0.25], "E3 knn": [0.25, 0.9, 0.5, 0.5]})
    assert A.p1_rule(s)["verdict"] == "partly supported"
    s = settings({**BASE, "E3 mlp": [0.01] * 4, "E3 knn": [0.9] * 4})
    assert A.p1_rule(s)["verdict"] == "not supported"


def test_p1_undefined_settings_are_counted():
    s = settings({**BASE, "E3 mlp": [0.5, np.nan, 0.7, 0.4], "E3 knn": [0.35, 0.9, 0.5, 0.5]})
    r = A.p1_rule(s)
    assert r["n_undefined"] == 1 and r["n_target"] == 7 and r["verdict"] == "supported"


def test_p2_attribution():
    q = {**BASE, "E3 mlp": [0.5] * 4, "E3 knn": [0.5] * 4}
    cls_t, cls_c = A.TARGET, A.COMPARISON
    # hybrid worse by 2 decades on mlp/knn, baselines equal: margin gap 2, all on the hybrid side
    s = settings(q, hyb={**{c: -2.0 for c in cls_t}, **{c: -4.0 for c in cls_c}}, best={c: -1.0 for c in cls_t + cls_c})
    r = A.p2_rule(s)
    assert r["G_h"] == pytest.approx(2.0) and r["G_b"] == pytest.approx(0.0) and r["label"] == "hybrid side"
    s = settings(q, hyb={c: -4.0 for c in cls_t + cls_c}, best={**{c: -5.0 for c in cls_t}, **{c: -2.0 for c in cls_c}})
    assert A.p2_rule(s)["label"] == "baseline side"
    s = settings(q, hyb={**{c: -3.0 for c in cls_t}, **{c: -4.0 for c in cls_c}}, best={**{c: -3.0 for c in cls_t}, **{c: -2.0 for c in cls_c}})
    assert A.p2_rule(s)["label"] == "both sides"
    s = settings(q, hyb={c: -4.0 for c in cls_t + cls_c}, best={c: -2.0 for c in cls_t + cls_c})
    assert A.p2_rule(s)["label"].startswith("the margin is not smaller")


def test_verdict_and_classes():
    assert A.verdict(0.1, 0.5) == "better"
    assert A.verdict(-0.5, -0.1) == "worse"
    assert A.verdict(-0.1, 0.5) == "not distinguished"
    assert A.class_of("e2_small", "rf", 15) == "E2 rf (n<=15)"
    assert A.class_of("e2_large", "xgb6", 79) == "E2 xgb6 (n>=30)"
    assert A.class_of("e3", "poly3", 16).startswith("in-class")


def test_units_registry_and_manifest():
    units = R.all_units()
    assert len(units) == 39 and len({u["id"] for u in units}) == 39
    assert sum(u["block"] == "e3" for u in units) == 4
    assert sum(u["block"] == "e2_small" for u in units) == 20
    assert sum(u["block"] == "e2_large" for u in units) == 15
    off = {(u["block"], m, u["dataset"]) for u in units for m in u["models"] if m not in R.IN_CLASS}
    assert len(off) == 3 * 4 + 2 * 7                         # 26 off-class settings
    out = subprocess.run([sys.executable, os.path.join(ITEM, "run_units.py"), "--manifest"], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout.strip().splitlines()
    assert len(out) == 39
    for line in out:
        d = json.loads(line)
        assert set(d) == {"unit", "mem_gb", "threads", "est_seconds", "where", "tier", "result"}
        assert d["where"] == "laptop" and d["threads"] == 1
        assert not os.path.isabs(d["result"]) and d["result"].endswith(d["unit"] + ".json")


def test_no_absolute_paths_or_user_names_in_code():
    home = os.path.expanduser("~")
    for f in os.listdir(ITEM):
        if f.endswith((".py", ".sh")):
            txt = open(os.path.join(ITEM, f)).read()
            assert home not in txt and "/Users/" not in txt and "/home/" not in txt, f


def test_collect_refuses_incomplete(tmp_path):
    s = CO.collect(str(tmp_path))
    assert not s["complete"] and len(s["missing"]) == 39
    assert not os.path.exists(tmp_path / "DONE")


def test_stored_rows_lookup():
    """The stored E3 rule rows the checks V1 / V7 compare with are found (inputs, not results of B)."""
    st = R.load_stored("e3", "bike_sharing")
    for m in R.E3_MODELS:
        for i in (0, 29):
            for meth in ("hybrid", "hermite(2,2)", "simpson_oa"):
                assert (m, i, meth) in st


def synthetic_inputs(rng):
    """Fake decomposition / spectrum rows for every setting of the item (shape test of the analysis)."""
    dec, spec, best, bpi = [], [], [], []
    for u in R.all_units():
        for m in u["models"]:
            src = "e3" if u["block"] == "e3" else "e2"
            nh = 10 ** rng.uniform(-6, -2, 30)
            nb = nh * 10 ** rng.uniform(0, 2, 30)
            for i in range(30):
                q, a = nh[i] * 0.3, nh[i] * 0.8
                dec.append(dict(block=u["block"], dataset=u["dataset"], n=u["n"], model=m, instance=i, small_norm=0,
                                nmse=nh[i], sqrt_nmse=np.sqrt(nh[i]), q=q, a=a, x=nh[i] - q - a, qs=0.3, **{"as": 0.8},
                                xs=-0.1, QF=q / (q + a), a_5=1e-6, a_6=1e-6, a_ge7=1e-7, mid56=0.01, tail5=0.02,
                                tail7=0.01, s_nmse=nh[i], s_q=q, s_a=a, s_x=0.0, h22_nmse=nh[i], h22_pred_nmse=nh[i]))
                bpi.append(dict(dataset=u["dataset"], model=m, instance=i, nmse_best=nb[i]))
                if i < 2:
                    for k in range(1, u["n"] + 1):
                        spec.append(dict(block=u["block"], dataset=u["dataset"], n=u["n"], model=m, instance=i, k=k,
                                         N_k=10 ** -k, share_k=0.1, proj_k=0.1, M_k=0.1, a_k=0.0))
            lr = A.lg(nb) - A.lg(nh)
            best.append(dict(src=src, dataset=u["dataset"], model=m, best="X", median_log10_ratio=float(np.median(lr)),
                             ci_lo=0.1, ci_hi=0.5, base_median_nmse=float(np.median(nb)), **{"ratio_floor_1e-12": 0.2}))
    return pd.DataFrame(dec), pd.DataFrame(spec), pd.DataFrame(best), pd.DataFrame(bpi)


def test_analysis_pipeline_on_synthetic_inputs(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    dec, spec, best, bpi = synthetic_inputs(rng)
    st, gates = A.per_setting(dec, best, bpi)
    assert gates == [] and len(st) == 4 * 5 + 35
    assert (st.cls.isin(A.OFF_CLASSES)).sum() == 26
    ct = A.class_table(st)
    assert set(ct.cls) == set(A.OFF_CLASSES)
    cor = A.correlations(st)
    assert len(cor) == 5 and (cor.n_settings == 26).all()
    assert A.p1_rule(st)["n_target"] == 8 and A.p1_rule(st)["n_comparison"] == 11
    monkeypatch.setattr(A, "RESULTS", str(tmp_path))
    A.write_tex(ct, str(tmp_path / "t.tex"))
    made = A.figures(spec, st)
    assert all(os.path.exists(p) for p in made)
    bad = best.copy()
    bad.loc[0, "median_log10_ratio"] += 0.01
    assert A.per_setting(dec, bad, bpi)[1]
