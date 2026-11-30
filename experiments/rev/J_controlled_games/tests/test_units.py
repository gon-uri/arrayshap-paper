"""Unit interface."""
import json
import os
import subprocess
import sys

import games as G
import run_units as R

J = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_manifest_fields_and_paths():
    out = subprocess.run([sys.executable, os.path.join(J, "run_units.py"), "--manifest"], cwd=R.ROOT,
                         capture_output=True, text=True, check=True).stdout.strip().splitlines()
    ids = set()
    for line in out:
        u = json.loads(line)
        assert {"unit", "mem_gb", "threads", "est_seconds", "where", "tier", "result"} <= set(u)
        assert u["where"] == "cluster" and u["tier"] == 3 and u["threads"] == 1
        assert not os.path.isabs(u["result"]) and u["result"].startswith("experiments/rev/J_controlled_games/results/units/")
        assert 0 < u["mem_gb"] <= 140 and u["est_seconds"] > 0
        ids.add(u["unit"])
    assert len(ids) == len(out) == len(R.units())


def test_units_cover_every_game_once():
    U = R.units()
    for n in G.NS:
        core = [g for uid, u in U.items() if u["kind"] == "core" and u["n"] == n for g in u["games"]]
        assert sorted(core) == sorted(G.all_games(n))
        k3 = [g for uid, u in U.items() if u["kind"] == "k3e" and u["n"] == n for g in u["games"]]
        assert sorted(k3) == sorted(G.all_games(n))
        for m in ("kADDSHAP-3", "OddSHAP", "OddSHAP-eta5", "PermutationAntithetic"):
            b = [g for uid, u in U.items() if u["kind"] == "base" and u["n"] == n and u["method"] == m
                 for g in u["games"]]
            want = [g for sw in R.BASE_SWEEPS for g in R.base_games(n, sw)]
            assert sorted(b) == sorted(want)
    assert sum(len(u["games"]) for u in U.values() if u["kind"] == "core") == 3260
    assert G.SMOKE_REP0 > max(G.REPS.values())


def test_no_absolute_paths_or_user_names():
    import getpass

    user = getpass.getuser()
    for root, _, files in os.walk(J):
        if "results" in root.split(os.sep) or "__pycache__" in root:
            continue
        for f in files:
            if f.endswith((".py", ".md")):
                txt = open(os.path.join(root, f), encoding="utf-8").read()
                for pat in ("/" + "Users" + "/", "/" + "home" + "/"):
                    assert pat not in txt, f
                assert user not in txt, f


def test_run_unit_skip_and_atomic(tmp_path, monkeypatch):
    spec = {"t-core": dict(kind="core", n=16, games=[("J_order", "k5_s8_pm_rho0.3", G.SMOKE_REP0)], mem_gb=1,
                           est_seconds=1)}
    monkeypatch.setattr(R, "units", lambda: spec)
    monkeypatch.setattr(R, "UNITS_DIR", str(tmp_path))
    assert R.run_unit("t-core") == 0
    p = tmp_path / "t-core.json"
    d = json.loads(p.read_text())
    assert len(d["rows"]) == 22 and d["meta"]["unit"] == "t-core"
    assert not any(x.name.startswith("t-core.json.tmp") for x in tmp_path.iterdir())
    m = p.stat().st_mtime_ns
    assert R.run_unit("t-core") == 0                 # skipped
    assert p.stat().st_mtime_ns == m


def test_deterministic_rows(tmp_path, monkeypatch):
    out = [R.run_core([("J_sparsity", "k6_s2_pm_rho0.3", G.SMOKE_REP0)], 17, warn=False)["rows"] for _ in range(2)]
    a = [(r["method"], r["nmse"]) for r in out[0]]
    b = [(r["method"], r["nmse"]) for r in out[1]]
    assert a == b
