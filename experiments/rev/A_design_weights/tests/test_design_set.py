"""Structure of E and the unit interface."""
import json
import os
import re
import subprocess
import sys
from math import comb

import numpy as np
import pytest

import alib as L


@pytest.mark.parametrize("n", [12, 13, 14, 15, 16, 30, 79, 101])
@pytest.mark.parametrize("seed", [0, 7])
def test_E_is_the_hybrids_set(n, seed):
    from shapcub import theory

    E, D = L.build_E(n, seed)
    assert len(E) == theory.n_evaluations("hybrid", n, seed=seed)
    assert len(np.unique(np.packbits(E, axis=1), axis=0)) == len(E)
    assert L.complement_closed(E)
    s = np.bincount(E.sum(1), minlength=n + 1)
    for k in (0, 1, 2, n - 2, n - 1, n):
        assert s[k] == comb(n, k)                     # complete end layers
    assert len(D) == n * n + n + 2
    keys = {r.tobytes() for r in np.packbits(E, axis=1)}
    assert all(r.tobytes() in keys for r in np.packbits(D, axis=1))


def test_hybrid_asks_only_for_E():
    """The rule run on a FixedGame of E never leaves E and uses all of it (check 2)."""
    import shapcub

    from shared import fixed_sampler as FS
    from shared import testgames as TG

    n = 14
    E, _ = L.build_E(n, 3)
    g = TG.rich_game(n, 0)
    fg = FS.FixedGame(E, game=g)
    r = shapcub.hybrid(fg, n, seed=3)
    np.testing.assert_allclose(r.values, shapcub.hybrid(g, n, seed=3).values, rtol=0, atol=0)
    assert fg.n_evaluated == len(E)


def test_unit_registry_and_manifest():
    import run_units as RU

    units = RU.all_units()
    ids = [u["id"] for u in units]
    assert len(ids) == len(set(ids))
    groups = {}
    for u in units:
        groups[u["group"]] = groups.get(u["group"], 0) + 1
    assert groups == {"e3": 20, "e2s": 20, "e2m": 15, "e2l": 60, "validate": len(RU.VALIDATION_UNITS)}
    for u in units:
        m = RU.manifest_line(u)
        assert set(m) == {"unit", "mem_gb", "threads", "est_seconds", "where", "tier", "result"}
        assert m["where"] == "cluster" and m["tier"] == 2 and m["threads"] == 1
        assert not os.path.isabs(m["result"]) and m["result"].startswith("experiments/rev/A_design_weights/")
        assert 60 <= m["est_seconds"] <= 7200          # pool window: 1 min to 2 h
    assert RU.MEM_GB["e2l"] == 11   # 7.8 GB measured
    # instances: every (setting, instance) exactly once
    seen = set()
    for u in units:
        for m in u["models"]:
            for i in u["instances"]:
                key = (u["group"][:2], u["dataset"], m, i)
                assert key not in seen
                seen.add(key)
    assert len(seen) == (20 + 35) * 30


def test_manifest_cli_is_json_lines():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = subprocess.run([sys.executable, os.path.join(here, "run_units.py"), "--manifest"], capture_output=True,
                         text=True, check=True).stdout.strip().splitlines()
    assert len(out) == 115 + 2
    assert all(json.loads(x)["unit"] for x in out)


def test_no_absolute_paths_or_user_names():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    home = os.path.expanduser("~")
    user = os.path.basename(home)
    pat = re.compile("(" + "|".join(["/" + "Users/", "/" + "home/", "C:" + "\\\\"]) + ")")
    for root, _, files in os.walk(here):
        if "results" in root.split(os.sep) or "__pycache__" in root or "validation" in root.split(os.sep):
            continue
        for f in files:
            if f.endswith((".py", ".md", ".sh")):
                txt = open(os.path.join(root, f), encoding="utf-8").read()
                assert not pat.search(txt), f
                assert user not in txt, f
