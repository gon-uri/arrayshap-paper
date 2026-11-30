"""Lock file, version comparison and V0 sample: fast checks (seconds).

The V0 sample check reads the stored all_rows.csv files (about 10 s); it checks only that each
sampled call matches exactly one stored row and covers the promised methods; it compares nothing.
"""
from __future__ import annotations

import importlib.metadata as md
import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
CLUSTER = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(CLUSTER)))
sys.path.insert(0, CLUSTER)


def lock_pins():
    pins = {}
    for line in open(os.path.join(CLUSTER, "requirements.lock")):
        line = line.strip()
        if line and not line.startswith("#"):
            k, v = line.split("==")
            pins[k] = v
    return pins


def test_lock_cpu_only_and_pinned():
    pins = lock_pins()
    assert "torch" not in pins and not any(k.startswith("nvidia") for k in pins)
    assert "xgboost" not in pins and pins["xgboost-cpu"] == "3.4.1"
    assert pins["lightgbm"] == "4.7.0" and pins["shapiq"] == "1.8.0"
    for k in ("numpy", "scipy", "pandas", "scikit-learn", "joblib", "threadpoolctl"):
        assert k in pins


def test_running_interpreter_matches_lock():
    """In the laptop's .venv and in the cluster's env/: every locked package at the locked version."""
    for k, v in lock_pins().items():
        names = [k, "xgboost"] if k == "xgboost-cpu" else [k]
        found = None
        for n in names:
            try:
                found = md.version(n)
                break
            except md.PackageNotFoundError:
                continue
        assert found == v, (k, found, v)


def test_compare_versions(tmp_path):
    import compare_versions as CV

    lap = tmp_path / "lap.json"
    lap.write_text(json.dumps(dict(python="3.12.15", packages={"numpy": "2.5.4", "xgboost": "3.4.1"})))
    fr = tmp_path / "fr.txt"
    fr.write_text("numpy==2.5.4\nxgboost-cpu==3.4.1\n")
    assert CV.compare({"numpy": "2.5.4", "xgboost": "3.4.1"}, CV.read_freeze(str(fr))) == [
        ("numpy", "2.5.4", "2.5.4", "same"), ("xgboost", "3.4.1", "3.4.1", "same")]
    fr.write_text("numpy==2.5.3\nxgboost-cpu==3.4.1\nextra==1\n")
    rows = CV.compare({"numpy": "2.5.4", "xgboost": "3.4.1"}, CV.read_freeze(str(fr)))
    assert [r[3] for r in rows] == ["DIFFERENT", "DIFFERENT", "same"]


def test_no_user_specific_paths():
    """No absolute home paths or login names in the cluster folder's code and scripts."""
    login = os.environ.get("USER", "")
    for dirpath, _, files in os.walk(CLUSTER):
        if any(part in dirpath for part in ("results", "logs", "state", "__pycache__", ".pytest_cache")):
            continue
        for f in files:
            if f.endswith((".py", ".sh", ".md", ".lock", ".json")):
                text = open(os.path.join(dirpath, f), encoding="utf-8").read()
                assert ("/Use" + "rs/") not in text and ("/ho" + "me/") not in text, f
                if login and len(login) > 3:
                    assert login not in text, f


def test_v0_sample_matches_stored_rows():
    pytest.importorskip("pandas")
    sys.path[:0] = [os.path.join(ROOT, "experiments", "vendor"), os.path.join(ROOT, "experiments")]
    import validate_v0 as V

    rows = V.stored_rows(V.SAMPLE + V.CALIBRATION)
    assert len(rows) == len(V.SAMPLE) + len(V.CALIBRATION)
    methods = {s[4] for s in V.SAMPLE}
    assert {"KernelSHAP", "kADDSHAP-3", "OddSHAP"} <= methods
    assert methods & {"Permutation", "PermutationAntithetic"}
    assert methods & {"hybrid", "ffd_rd", "hermite(2,2)"}
    assert all(s[3] in (0, 1, 2) for s in V.SAMPLE)
    assert any(int(rows[s]["n"]) == 79 for s in V.SAMPLE)
    assert sum(s[0] == "e2" for s in V.SAMPLE) == 6 and sum(s[0] == "e3" for s in V.SAMPLE) == 6
    assert all(s[3] >= 30 for s in V.SMOKE)


def test_scripts_parse():
    for f in ("setup_env.sh", "job_pool.sh", "job_v0.sh"):
        assert subprocess.run(["bash", "-n", os.path.join(CLUSTER, f)]).returncode == 0, f
