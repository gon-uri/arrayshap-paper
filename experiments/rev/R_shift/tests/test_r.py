"""Tests of item R (from the project root; on macOS xgboost needs DYLD_LIBRARY_PATH set to the scikit-learn
.dylibs folder of the project's .venv, passed through /usr/bin/env, and OMP_NUM_THREADS=1):

    /usr/bin/env DYLD_LIBRARY_PATH=.venv/lib/python3.12/site-packages/sklearn/.dylibs OMP_NUM_THREADS=1 \
        .venv/bin/python -m pytest -q experiments/rev/R_shift/tests
"""
from __future__ import annotations

import getpass
import os
import re
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ITEM = os.path.dirname(HERE)
sys.path.insert(0, ITEM)
import r_lib as R  # noqa: E402


def test_projection_identity_random():
    rng = np.random.default_rng(1)
    for n in (3, 12, 16, 101):
        for _ in range(50):
            phi = rng.normal(size=n) * rng.exponential()
            v0 = float(rng.normal())
            vN = v0 + float(phi.sum())
            est = phi + rng.normal(size=n) * rng.exponential() + rng.normal() * rng.exponential()
            r = R.error_record(est, phi, v0, vN)
            assert r["sq_err_sh"] <= r["sq_err"] * (1 + 1e-12) + 1e-30
            assert r["identity_abs"] < 1e-12 * max(1.0, r["sq_err"] / r["exact_norm_sq"])
            sh, gap = R.shift(est, v0, vN)
            assert abs(sh.sum() - (vN - v0)) < 1e-9 * (1 + np.abs(est).sum())
            assert np.isclose(r["nmse_sh"], float(R.nmse_sh_from_stored(r["sq_err"], gap, n, r["exact_norm_sq"])),
                              rtol=1e-9, atol=1e-15)


def test_shift_leaves_exact_values_and_moves_null_feature():
    phi = np.array([1.0, -0.5, 0.0, 2.0])
    v0, vN = 0.3, 0.3 + phi.sum()
    sh, gap = R.shift(phi, v0, vN)
    assert abs(gap) < 1e-15 and np.allclose(sh, phi)
    est = phi + np.array([0.1, 0.1, 0.0, 0.1])          # null feature (index 2) estimated exactly ...
    sh, gap = R.shift(est, v0, vN)
    assert np.isclose(sh[2], -gap / 4) and abs(sh[2]) > 0    # ... and moved away from 0 by the shift


def test_null_feature_detection_on_table():
    n = 4
    masks = np.arange(1 << n)
    bits = ((masks[:, None] >> np.arange(n)) & 1).astype(float)
    t = 2.0 * bits[:, 0] + bits[:, 1] * bits[:, 3] - 0.5 * bits[:, 3]
    assert R.null_features_table(t, n) == [2]


@pytest.mark.parametrize("key,instances", [("e3__bike_sharing__knn", [0, 1]), ("e2_small__forest_fires__rf", [0])])
def test_raw_reproduces_stored(key, instances):
    s = next(x for x in R.S2.settings() if x["key"] == key)
    out = R.process_setting(s, instances=instances, baselines=False, log=lambda *_: None)
    rows = out["rules"]
    assert len(rows) >= 6 * len(instances)
    for r in rows:
        assert r["gate_ok"] == 1, (r["method"], r["nmse"], r["stored_nmse"])
        assert r["identity_abs"] < 1e-12
        assert r["nmse_sh"] <= r["nmse"] * (1 + 1e-12)
        assert abs(r["nmse_sh"] - r["nmse_sh_identity_stored"]) < 1e-9 * r["nmse"] + 1e-15


def test_no_absolute_paths_or_names():
    user = getpass.getuser()
    roots = ["/" + "Users/", "/" + "home/", "/" + "private/", "/" + "tmp/" + "claude", "C:" + "\\" + "Users"]
    pat = re.compile("|".join(re.escape(r) for r in roots) + (f"|{re.escape(user)}" if user else ""))
    bad = []
    for root, dirs, files in os.walk(ITEM):
        dirs[:] = [d for d in dirs if d not in ("__pycache__", ".pytest_cache")]
        for f in files:
            if f.endswith((".py", ".md", ".tex", ".csv", ".txt", ".log", ".sh", ".json")):
                p = os.path.join(root, f)
                with open(p, errors="ignore") as fh:
                    if pat.search(fh.read()):
                        bad.append(os.path.relpath(p, ITEM))
    assert not bad, bad
