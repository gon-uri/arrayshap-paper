"""Unit list, manifest, pool membership and tiers, paths."""
import json
import os
import re
import subprocess
import sys

import noise as NZ

G = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_unit_counts():
    us = NZ.units()
    assert len(us) == 239
    by = {}
    for u in us:
        by[u["block"]] = by.get(u["block"], 0) + 1
    assert by == {"A": 60, "B": 90, "C": 29, "R": 60}
    assert len({u["id"] for u in us}) == 239
    for u in us:
        assert (u["where"], u["tier"]) == {"A": ("laptop", 3), "C": ("laptop", 3), "B": ("cluster", 3),
                                           "R": ("cluster", 6)}[u["block"]]
    games = sum(len(u["instances"]) for u in us if u["block"] == "A")
    assert games == 600
    assert sum(len(u["instances"]) for u in us if u["block"] == "B") == 270
    assert sum(len(u["instances"]) for u in us if u["block"] == "R") == 180


def test_manifest_lines():
    out = subprocess.run([sys.executable, os.path.join(G, "run_units.py"), "--manifest"], capture_output=True,
                         text=True, check=True).stdout.strip().splitlines()
    assert len(out) == 239
    for line in out:
        u = json.loads(line)
        assert set(u) == {"unit", "mem_gb", "threads", "est_seconds", "where", "tier", "result"}
        assert not os.path.isabs(u["result"]) and u["result"].startswith("experiments/rev/G_noise/results/units/")
        assert u["threads"] == 1 and u["mem_gb"] <= 8


def test_no_absolute_paths_or_user_names():
    import getpass

    home = os.path.expanduser("~")
    words = [w for w in {home, getpass.getuser()} if len(w) > 2]
    bad = []
    for root, dirs, files in os.walk(G):
        dirs[:] = [d for d in dirs if d not in ("results", "__pycache__", "inputs")]
        for f in files:
            if f.endswith((".py", ".md", ".sh")):
                txt = open(os.path.join(root, f)).read()
                if re.search(r"/Users/[A-Za-z]|/home/[a-z]", txt) or any(w in txt for w in words):
                    bad.append(f)
    assert not bad, bad


def test_method_specs_pools_and_tiers():
    import engine as EN

    a = EN.method_specs("A", 12, 0)
    names = [s["name"] for s in a if s["kind"] == "baseline"]
    assert len(names) == 13 and all(s["tier"] == "light" and s["R"] == 20 for s in a if s["kind"] == "baseline")
    b30 = {s["name"]: s for s in EN.method_specs("B", 30, 0)}
    assert {k for k, s in b30.items() if s["tier"] == "heavy"} == {"kADDSHAP-3", "PolySHAP-3"}
    assert all(s["R"] == 1 for s in b30.values() if s["tier"] == "heavy")
    b79 = {s["name"]: s for s in EN.method_specs("B", 79, 0)}
    base79 = {k for k, s in b79.items() if s["kind"] == "baseline"}
    assert "SVARM" in base79 and not base79 & {"OddSHAP-eta5", "kADDSHAP-3", "PolySHAP-3"}
    assert b79["kADDSHAP-2"]["skip"].startswith("skipped:equals")
    assert b79["simpson_oa"]["skip"] and b79["hermite(3,2)"]["skip"]
    assert {k for k, s in b79.items() if s["tier"] == "heavy"} == {"OddSHAP", "OddSHAP-eta", "kADDSHAP-2-unpaired",
                                                                  "SVARM"}
    r = EN.method_specs("R", 101, 0)
    assert r[0]["name"] == "hybrid_rep" and r[0]["replication"] == 22
    assert r[0]["budget"] == 43070 + 21 * 204 and all(s["budget"] == r[0]["budget"] for s in r)
    assert EN.pool_label(79).startswith("E2 pool plus SVARM")


def test_columns_extend_e3_schema():
    import engine as EN

    path = os.path.join(NZ.EXPERIMENTS, "results", "e3", "all_rows.csv")
    if os.path.exists(path):
        header = open(path).readline().strip().split(",")
        assert EN.COLUMNS[: len(header)] == header
    assert len(set(EN.COLUMNS)) == len(EN.COLUMNS)
