"""Tests of item P (run: .venv/bin/python -m pytest experiments/rev/P_pairs_tabular/tests -q)."""
from __future__ import annotations

import csv
import itertools
import os
import re
import sys
from math import factorial

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ITEM = os.path.dirname(HERE)
sys.path.insert(0, ITEM)
import p_lib as P  # noqa: E402

F_DIR = os.path.join(P.REV, "F_media")


def brute_pairs(t, n):
    """SII of a pair from its definition: sum over S in N minus {i, j} of |S|!(n-|S|-2)!/(n-1)! times
    v(S+ij) - v(S+i) - v(S+j) + v(S)."""
    out = np.zeros((n, n))
    for i, j in itertools.combinations(range(n), 2):
        others = [k for k in range(n) if k not in (i, j)]
        tot = 0.0
        for r in range(len(others) + 1):
            w = factorial(r) * factorial(n - r - 2) / factorial(n - 1)
            for S in itertools.combinations(others, r):
                m = sum(1 << k for k in S)
                tot += w * (t[m | (1 << i) | (1 << j)] - t[m | (1 << i)] - t[m | (1 << j)] + t[m])
        out[i, j] = out[j, i] = tot
    return out


def brute_values(t, n):
    phi = np.zeros(n)
    for i in range(n):
        others = [k for k in range(n) if k != i]
        for r in range(n):
            w = factorial(r) * factorial(n - r - 1) / factorial(n)
            for S in itertools.combinations(others, r):
                m = sum(1 << k for k in S)
                phi[i] += w * (t[m | (1 << i)] - t[m])
    return phi


def test_exact_pairs_against_brute_force():
    n = 7
    t = np.random.default_rng(1).normal(size=1 << n)
    assert np.max(np.abs(P.exact_pairs(t, n) - brute_pairs(t, n))) < 1e-12
    assert np.max(np.abs(P.exact_values(t, n) - brute_values(t, n))) < 1e-12


def test_library_pairs_exact_on_order_three():
    """A random game of interaction order 3 (n = 12): the three library pair quantities are exact."""
    n = 12
    rng = np.random.default_rng(2)
    masks = np.arange(1 << n)
    pc = P.popcount(n)
    m = np.where(pc <= 3, rng.normal(size=1 << n), 0.0)
    t = m.copy()                                  # zeta transform: v(S) = sum_{T in S} m(T)
    for i in range(n):
        v = t.reshape(-1, 2, 1 << i)
        v[:, 1, :] += v[:, 0, :]
    assert masks.shape == t.shape
    ex = P.exact_pairs(t, n)
    lib = P.library_pairs(t, n, 0)
    for q in P.LIB_QUANTITIES:
        assert np.max(np.abs(lib[q] - ex)) < 1e-10, q


def _f_table(game: int):
    path = os.path.join(F_DIR, "results", "units", "enum", f"f1_text__g{game:02d}__c0.npz")
    if not os.path.exists(path):
        pytest.skip("F text table not present")
    with np.load(path, allow_pickle=False) as z:
        t = np.asarray(z["values"], dtype=np.float64)
    return t


def test_f_text_game_reproduced():
    """F1-text game 0 through this item's code path reproduces F's pairs.csv rows (all 10)."""
    t = _f_table(0)
    n = 14
    g = P.run_game(t, n, 0)
    rows = {}
    with open(os.path.join(F_DIR, "results", "pairs.csv")) as fh:
        for r in csv.DictReader(fh):
            if r["family"] == "f1_text" and r["instance"] == "0":
                rows[(r["estimator"], int(r["seed"]))] = r
    assert len(rows) == 10
    mine = {}
    for r in g["estimates"]:
        name = "hybrid pair_index" if r["estimator"] == "pair_index" else r["estimator"]
        mine[(name, r["seed"])] = r
    for key, r in rows.items():
        m = mine[key]
        assert abs(m["pair_nmse"] - float(r["pair_nmse"])) <= 1e-9 * float(r["pair_nmse"]), key
        assert m["rank_exact_top_pair"] == int(r["rank_exact_top_pair"]), key
        assert m["top5_overlap"] == int(r["top5_overlap"]), key


def test_no_absolute_paths_in_item_files():
    home = os.path.expanduser("~")
    user = os.path.basename(home)
    parts = ["/" + "Users" + "/", "/" + "home" + "/", re.escape(home), re.escape(P.ROOT)]
    if len(user) >= 3:
        parts.append(re.escape(user))
    pat = re.compile("|".join(parts))
    for dirpath, dirnames, files in os.walk(ITEM):
        dirnames[:] = [d for d in dirnames if d not in ("__pycache__", ".pytest_cache")]
        for f in files:
            if f.endswith((".py", ".md", ".tex", ".csv", ".json", ".sh")):
                with open(os.path.join(dirpath, f), errors="replace") as fh:
                    assert not pat.search(fh.read()), os.path.join(dirpath, f)
