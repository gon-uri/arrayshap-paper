"""Fast tests of item Y (seconds; no model call, no fresh input, nothing written outside a temp folder).

Run from the project root:
    PYTHONPATH=experiments/vendor:experiments .venv/bin/python -m pytest -q experiments/rev/Y_fresh_media/tests
"""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tarfile

import numpy as np
import pandas as pd
import pytest

YDIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, YDIR)
import y_common as Y  # noqa: E402

F = Y.F


def ymod(name: str):
    key = f"y_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, os.path.join(YDIR, f"{name}.py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules[key] = m
        spec.loader.exec_module(m)
    return sys.modules[key]


def tree_digest(folder: str) -> dict:
    out = {}
    for d, _, files in os.walk(folder):
        for f in files:
            p = os.path.join(d, f)
            out[os.path.relpath(p, folder)] = (os.path.getsize(p), os.path.getmtime(p))
    return out


# ------------------------------------------------------------------ design constants
def test_image_instance_numbering_is_a_bijection():
    got = sorted(Y.image_instance_number(c, p) for c in range(10) for p in Y.IMAGE_POSITIONS)
    assert got == Y.IMAGE_INSTANCES == list(range(30, 90))
    assert all(Y.class_of_image_instance(Y.image_instance_number(c, p)) == c for c in range(10) for p in Y.IMAGE_POSITIONS)
    with pytest.raises(ValueError):
        Y.image_instance_number(0, 3)                       # position 3 is F's


def test_fresh_text_table():
    t = pd.DataFrame(Y.FRESH_TEXT, columns=["instance", "row", "label", "rank", "sha12"])
    assert list(t.instance) == Y.TEXT_INSTANCES
    assert (t.groupby("label").size() == 15).all()
    for lab, g in t.groupby("label"):
        assert sorted(g["rank"]) == list(range(16, 31)), lab
    assert t.row.is_unique and t.sha12.is_unique
    f = pd.read_csv(Y.F_TEXT_CSV)
    assert not set(t.row) & set(f.row)


# ------------------------------------------------------------------ unit registry
def test_unit_registry_and_paths():
    RU = ymod("run_units")
    u = RU.all_units()
    kinds = pd.Series([x["unit"].split("__")[0] for x in u]).value_counts().to_dict()
    assert kinds["enum"] == 30 + 60 * 4 and kinds["methods"] == 90 and kinds["live"] == 90
    names = [x["unit"] for x in u]
    assert len(names) == len(set(names))
    for x in u:
        p = os.path.join(F.ROOT, x["result"])
        assert os.path.abspath(p).startswith(YDIR + os.sep), x
        assert RU.parse(x["unit"])["uid"] == x["unit"]
    for bad in ("enum__f1_text__g05__c0", "methods__f1_image__g90", "enum__f1_image__g30__c4", "g0__other"):
        with pytest.raises(KeyError):
            RU.parse(bad)


def test_existing_result_is_skipped(tmp_path):
    RU = ymod("run_units")
    uid = "methods__f1_text__g30"
    p = RU.result_path(uid, str(tmp_path))
    os.makedirs(os.path.dirname(p))
    with open(p, "w") as fh:
        fh.write("{}")
    assert RU.run_unit(uid, str(tmp_path)) == 0              # skipped before any gate or work


def test_dry_run_runs_nothing(capsys):
    RU = ymod("run_units")
    before = tree_digest(Y.RESULTS) if os.path.isdir(Y.RESULTS) else {}
    assert RU.main(["--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "nothing was run" in out
    assert (tree_digest(Y.RESULTS) if os.path.isdir(Y.RESULTS) else {}) == before


# ------------------------------------------------------------------ image selection on a fake archive
def _fake_archive(path, n_classes=10, per_class=10, salt=b""):
    rows = []
    with tarfile.open(path, "w:gz") as tf:
        for ci in range(n_classes):
            c = f"n0{ci:07d}"
            for k in range(per_class):
                name = f"ILSVRC2012_val_{1000 * ci + k:08d}.JPEG"
                data = salt + f"fake image {ci} {k}".encode()
                info = tarfile.TarInfo(f"imagenette2-320/val/{c}/{name}")
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
                if k < 3:
                    rows.append(dict(instance=3 * ci + k, class_folder=c, file=name, relpath=f"{c}/{name}",
                                     bytes=len(data), sha256=hashlib.sha256(data).hexdigest(), files_in_class=per_class))
            info = tarfile.TarInfo(f"imagenette2-320/train/{c}/x.JPEG")   # not validation: ignored
            info.size = 1
            tf.addfile(info, io.BytesIO(b"x"))
    return pd.DataFrame(rows)


def _paths(tmp):
    return dict(out_dir=str(tmp / "data"), positions_csv=str(tmp / "sel" / "pos.csv"),
                image_csv=str(tmp / "y_image_instances.csv"), archive_json=str(tmp / "sel" / "arch.json"),
                log=str(tmp / "sel" / "log.txt"))


def test_select_image_on_a_fake_archive_leaves_F_untouched(tmp_path):
    SY = ymod("select_y")
    f_before = tree_digest(F.RESULTS)
    f_hashes = {p: Y.sha256_file(os.path.join(F.RESULTS, p)) for p in ("f1_image_instances.csv", "imagenette_archive.json")}
    tgz = tmp_path / "a.tgz"
    ref = _fake_archive(str(tgz))
    ref_csv = tmp_path / "ref.csv"
    ref.to_csv(ref_csv, index=False)
    P = _paths(tmp_path)
    rc = SY.select_image(str(tgz), ref_csv=str(ref_csv), expected_sha=Y.sha256_file(str(tgz)), **P)
    assert rc == 0
    y = pd.read_csv(P["image_csv"])
    assert list(y.instance) == Y.IMAGE_INSTANCES
    assert set(y.position) == set(Y.IMAGE_POSITIONS)
    assert all(y.file.str.endswith(".JPEG"))
    for r in y.itertuples():                                 # instance rule and content
        assert r.instance == Y.image_instance_number(r.class_pos, r.position)
        assert r.file == f"ILSVRC2012_val_{1000 * r.class_pos + r.position - 1:08d}.JPEG"
        assert Y.sha256_file(os.path.join(P["out_dir"], r.relpath)) == r.sha256
    assert json.load(open(P["archive_json"]))["archive_matches"] is True
    log = open(P["log"]).read()
    assert "SELECTION y_image" in log and y.sha256.iloc[0] in log
    # item F's results are byte-identical and no file was added to them
    assert tree_digest(F.RESULTS) == f_before
    assert {p: Y.sha256_file(os.path.join(F.RESULTS, p)) for p in f_hashes} == f_hashes


def test_select_image_archive_changed_but_first_three_match_is_a_deviation(tmp_path):
    SY = ymod("select_y")
    tgz = tmp_path / "a.tgz"
    ref = _fake_archive(str(tgz))
    ref_csv = tmp_path / "ref.csv"
    ref.to_csv(ref_csv, index=False)
    P = _paths(tmp_path)
    assert SY.select_image(str(tgz), ref_csv=str(ref_csv), expected_sha="0" * 64, **P) == 0
    a = json.load(open(P["archive_json"]))
    assert a["archive_matches"] is False and "deviation" in a


def test_select_image_stops_when_first_three_differ(tmp_path):
    SY = ymod("select_y")
    tgz = tmp_path / "a.tgz"
    ref = _fake_archive(str(tgz), salt=b"other ")
    ref.loc[5, "sha256"] = "f" * 64                         # one of F's files differs
    ref_csv = tmp_path / "ref.csv"
    ref.to_csv(ref_csv, index=False)
    P = _paths(tmp_path)
    assert SY.select_image(str(tgz), ref_csv=str(ref_csv), expected_sha="0" * 64, **P) == SY.STOP
    assert not os.path.exists(P["image_csv"]) and not os.path.exists(P["out_dir"])
    assert "stopped" in json.load(open(P["archive_json"]))["status"]


# ------------------------------------------------------------------ analysis helpers
def test_shift_identity_matches_direct():
    sys.path.insert(0, Y.RSHIFT)
    import r_lib as R
    rng = np.random.default_rng(0)
    n = 14
    phi = rng.normal(size=n)
    v0, vN = 0.3, 0.3 + phi.sum()
    for _ in range(20):
        est = phi + rng.normal(scale=0.1, size=n) + rng.normal(scale=0.2)
        r = R.error_record(est, phi, v0, vN)
        ident = max(r["nmse"] - r["gap"] ** 2 / n / float(phi @ phi), 0.0)
        assert abs(ident - r["nmse_sh"]) <= 1e-12 * max(r["nmse_sh"], 1e-300) + 1e-15
        assert r["nmse_sh"] <= r["nmse"] + 1e-15                 # the projection never increases the error


def test_verdict_and_sentences():
    A = ymod("analyze")
    assert A.verdict(0.1, 0.5) == "better" and A.verdict(-0.5, -0.1) == "worse"
    assert A.verdict(-0.1, 0.2) == "not distinguished" and A.verdict(np.nan, 1) == "n/a"
    r = pd.Series(dict(frac_won=0.9, games=60, median_log10_best_over_hybrid=0.3, ci_lo=0.2, ci_hi=0.4,
                       best_baseline="RegressionMSR", verdict="better"))
    s = A.outcome_sentence("f1_image", r, False)
    assert s.startswith("On 60 further photographs") and "again more accurate than RegressionMSR" and "54 of 60" in s
    r2 = r.copy()
    r2["verdict"], r2["ci_lo"] = "not distinguished", -0.1
    assert "were not distinguished" in A.outcome_sentence("f1_image", r2, False)
    assert A.outcome_sentence("f1_image", r2, True).startswith("INCOMPLETE")
    for fam in ("f1_image", "f1_text"):
        for v in ("better", "not distinguished", "worse"):
            assert A.CONSEQUENCE[(fam, v)]


def test_class_bootstrap_and_fresh_vs_first():
    A = ymod("analyze")
    rng = np.random.default_rng(1)
    pg = pd.DataFrame(dict(family="f1_image", instance=Y.IMAGE_INSTANCES,
                           log10_best_over_hybrid=0.3 + 0.1 * rng.normal(size=60)))
    cb = A.class_bootstrap(pg)
    assert cb["classes"] == 10 and cb["verdict"] == "better" and cb["ci_lo"] < cb["median"] < cb["ci_hi"]
    pg0 = pd.DataFrame(dict(family="f1_image", instance=range(30), log10_best_over_hybrid=0.35 + 0.1 * rng.normal(size=30)))
    gf = pd.DataFrame(dict(family="f1_image", instance=Y.IMAGE_INSTANCES, walsh_odd_share_5=0.01,
                           walsh_odd_share_ge7=1e-4 * rng.uniform(size=60), tail_gt4=100.0))
    g0 = pd.DataFrame(dict(family="f1_image", instance=range(30), walsh_odd_share_5=0.014,
                           walsh_odd_share_ge7=2e-3 + 1e-3 * rng.uniform(size=30), tail_gt4=1e4))
    s = A.fresh_vs_first("f1_image", pg, pg0, gf, g0)
    assert s["milder"] is True and s["games_fresh"] == 60 and s["games_first"] == 30
    assert s["diff_lo"] <= s["diff"] <= s["diff_hi"]


def test_F_shift_outputs_exist_for_G1():
    AS = Y.analyze_shift()
    for v in ("P", "raw"):
        p = os.path.join(Y.FDIR, "results_shift", f"f1_{v}", "primary.csv")
        if not os.path.exists(p):                # a raw-result file (scripts/fetch_raw_results.sh)
            raise FileNotFoundError(p)
    assert "primary.csv" in AS.GATE_FILES
    assert callable(AS.rows_variant) and callable(AS.run_variant) and callable(AS.extras)


# ------------------------------------------------------------------ scripts and hygiene
def test_scripts_parse():
    for f in ("slurm/job_y_gpu.sh", "slurm/y_env.sh", "laptop_y.sh"):
        r = subprocess.run(["bash", "-n", os.path.join(YDIR, f)], capture_output=True, text=True)
        assert r.returncode == 0, (f, r.stderr)
    for f in ("y_common.py", "select_y.py", "run_units.py", "collect.py", "analyze.py", "smoke_y.py",
              "slurm/gpu_runner_y.py", "slurm/env_check_y.py"):
        compile(open(os.path.join(YDIR, f)).read(), f, "exec")
    job = open(os.path.join(YDIR, "slurm", "job_y_gpu.sh")).read()
    assert "--partition=gpu_rtx_2000" in job and "--time=12:00:00" in job


def test_gpu_plan():
    GR = ymod_path("slurm/gpu_runner_y.py", "y_gpu_runner")
    p = GR.plan()
    assert p[:2] == ["select__image", "g0__image"] and len(p) == 2 + 60 * 4
    assert p[2] == "enum__f1_image__g30__c0" and p[-1] == "enum__f1_image__g89__c3"


def ymod_path(rel: str, key: str):
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, os.path.join(YDIR, rel))
        m = importlib.util.module_from_spec(spec)
        sys.modules[key] = m
        spec.loader.exec_module(m)
    return sys.modules[key]


def test_no_personal_paths_in_code():
    home = os.path.expanduser("~")
    user = os.path.basename(home)
    bad = []
    for d, dirs, files in os.walk(YDIR):
        dirs[:] = [x for x in dirs if x not in ("results", "data", "__pycache__", "inputs")]
        for f in files:
            if f.endswith((".py", ".sh", ".md", ".txt", ".json")):
                s = open(os.path.join(d, f), errors="ignore").read()
                if home in s or (len(user) > 3 and user in s):
                    bad.append(f)
    assert not bad, bad
