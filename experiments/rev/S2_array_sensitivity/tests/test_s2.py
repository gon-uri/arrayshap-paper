"""Tests of item S2 (run from the project root: .venv/bin/python -m pytest experiments/rev/S2_array_sensitivity/tests)."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ITEM = os.path.dirname(HERE)
sys.path.insert(0, ITEM)
import s2_lib as S  # noqa: E402


# --------------------------------------------------------------------------- seeds and draws
def test_draws_reproducible_and_distinct():
    for n in (12, 16, 30, 101):
        a1, f1 = S.draw_spec(n, 7, 3)
        a2, f2 = S.draw_spec(n, 7, 3)
        assert a1 == a2 and np.array_equal(f1, f2)
        b, g = S.draw_spec(n, 8, 3)
        c, h = S.draw_spec(n, 7, 4)
        assert (a1, tuple(f1)) != (b, tuple(g)) and (a1, tuple(f1)) != (c, tuple(h))
        assert f1.dtype == bool and f1.shape == (n,)
    # draw 0 is the benchmark's array: assign_columns(n, None, seed=instance), no flip
    from shapcub import designs

    for n, i in ((12, 0), (16, 5), (30, 29)):
        cs, f = S.draw_spec(n, 0, i)
        assert cs == i and not f.any()
        assert np.array_equal(S.make_array(n, cs, f), np.asarray(designs.assign_columns(n, None, i), dtype=bool))
    d1, d2 = S.diag_flips(15, 2), S.diag_flips(15, 2)
    assert np.array_equal(d1, d2) and d1.shape == (S.L_DIAG, 15)


def test_columns_only_arm_is_paired():
    """Arm "cols" uses the column seed of arm "flip" in the same draw and no flip."""
    for n in (12, 30, 101):
        for d, i in ((1, 0), (17, 29)):
            cf, ff = S.draw_spec(n, d, i, "flip")
            cc, fc = S.draw_spec(n, d, i, "cols")
            assert cf == cc and not fc.any() and fc.shape == (n,)
        assert S.draw_spec(n, 0, 3, "cols")[0] == 3
    with pytest.raises(ValueError):
        S.draw_spec(12, 1, 0, "other")


def test_random_arrays_distinct():
    """With the column choice redrawn, the 200 arrays of an instance do not repeat."""
    for n in (12, 16):
        for arm in S.ARMS:
            keys = {S.array_key(S.make_array(n, *S.draw_spec(n, d, 0, arm))) for d in range(1, 201)}
            assert len(keys) == 200
    A = S.make_array(12, *S.draw_spec(12, 3, 1))
    assert S.array_key(A) == S.array_key(A[::-1]) != S.array_key(A[:, ::-1])


def test_strength_spot_check():
    from shapcub import designs

    for n in (30, 79):
        assert S.strength_spot_check(S.make_array(n, *S.draw_spec(n, 1, 0)), 1)
    A = np.asarray(designs.assign_columns(12, None, 0), dtype=bool)
    B = np.column_stack([A[:, :11], A[:, 0] ^ A[:, 1] ^ A[:, 2] ^ A[:, 3]])      # strength 4
    assert not S.strength_spot_check(B, 1, n_sets=2000)


def test_flip_is_row_xor():
    n = 13
    cs, f = S.draw_spec(n, 3, 1)
    A = S.make_array(n, cs, f)
    from shapcub import designs

    A0 = np.asarray(designs.assign_columns(n, None, cs), dtype=bool)
    fm = int(sum(1 << j for j in range(n) if f[j]))
    from spectrum_lib import mask_index

    assert np.array_equal(mask_index(A), mask_index(A0) ^ fm)          # row S becomes S xor F
    assert int(S.flip_hex(f), 16) == fm


# --------------------------------------------------------------------------- strength
@pytest.mark.parametrize("n,draws", [(12, (1, 2, 3, 4, 5)), (16, (1, 2)), (30, (1, 2))])
def test_flip_keeps_strength(n, draws):
    from shapcub import designs

    for d in draws:
        cs, f = S.draw_spec(n, d, 0)
        A = S.make_array(n, cs, f)
        assert f.any()
        assert designs.array_strength(A, 5) == 5
        assert designs.check_strength5(A) is True
        c = S.char_sums(A) if n <= 16 else None
        if c is not None:                                   # c_{A^F}(U) = eps_U c_A(U): |c| unchanged
            c0 = S.char_sums(S.make_array(n, cs, np.zeros(n, dtype=bool)))
            assert np.allclose(np.abs(c), np.abs(c0), atol=1e-15)


def test_flip_of_a_weak_array_is_still_weak():
    """The check is not vacuous: a strength-3 array stays strength 3 under flips."""
    from shapcub import designs

    A = np.asarray(designs.assign_columns(12, None, 0), dtype=bool)
    B = A[:, :11].copy()
    B = np.column_stack([B, B[:, 0] ^ B[:, 1] ^ B[:, 2] ^ B[:, 3]])   # a word of weight 5: strength 4
    s0 = designs.array_strength(B, 5)
    f = np.zeros(12, dtype=bool)
    f[[0, 5, 11]] = True
    assert designs.array_strength(B ^ f[None, :], 5) == s0 < 5


# --------------------------------------------------------------------------- reproduction of stored rows
def test_draw0_reproduces_stored_e3():
    st = S.load_stored_hybrid("e3", "bike_sharing")
    for i in (0, 1):
        g = S.process_T("e3", "bike_sharing", "svm", i, [0, 1], st[("bike_sharing", "svm", i)], diag=False)
        assert g["gate"]["ok"], g["gate"]
        assert max(r["lib_minus_direct"] for r in g["rows"]) <= S.TOL_DIRECT


def test_draw0_reproduces_stored_e2_large():
    st = S.load_stored_hybrid("e2", "communities_and_crime")
    g = S.process_M("communities_and_crime", "xgb6", 0, [0], st[("communities_and_crime", "xgb6", 0)], diag=False)
    assert g["gate"]["ok"], g["gate"]
    assert g["rows"][0]["leaf_check"] <= 1e-10


def test_gate_rejects_wrong_value():
    st = dict(nmse=1e-6, budget=100)
    assert not S.gate_ok(1.01e-6, st, 100)[0]
    assert not S.gate_ok(1e-6, st, 101)[0]
    assert S.gate_ok(1e-6 * (1 + 1e-12), st, 100)[0]
    assert S.gate_ok(1e-30, dict(nmse=1e-31, budget=5), 5)[0]


def test_abar_matches_enumeration_small():
    """a-bar of s2_lib equals the mean of a over all 2^n flips (n = 12, one E3 game)."""
    import spectrum_lib as L
    import e3_blackbox as E3

    t = np.load(E3.table_path("bike_sharing", "mlp", 0))
    n = 12
    phi = E3.shapley_direct(t, n)
    nsd = float(phi @ phi)
    masks, _ = L.popcounts(n)
    b2 = (S.wht(t, n) / (1 << n)) ** 2
    A = S.make_array(n, *S.draw_spec(n, 1, 0))
    abar = S.abar_unnormalised(b2, A, masks) / nsd
    bz = L.banzhaf_from_table(t, n)
    rows = L.mask_index(A)
    tot = 0.0
    for fm in range(1 << n):
        idx = rows ^ fm
        vals = t[idx]
        mid = np.array([2.0 * (2.0 * vals[((idx >> i) & 1) == 1].sum() - vals.sum()) / len(idx) for i in range(n)])
        Ar = L.MID_HYBRID * (mid - bz)
        tot += float(Ar @ Ar) / nsd
    assert abs(tot / (1 << n) - abar) <= 1e-10 * abar


# --------------------------------------------------------------------------- interface and hygiene
def test_manifest_fields_complete():
    out = subprocess.run([sys.executable, os.path.join(ITEM, "run_units.py"), "--manifest"], capture_output=True,
                         text=True, check=True, cwd=S.ROOT)
    rows = [json.loads(x) for x in out.stdout.splitlines() if x.strip()]
    need = {"unit": str, "mem_gb": float, "threads": int, "est_seconds": int, "where": str, "tier": int, "result": str}
    # "c<k>" units; a "<id>__shift" copy of every unit (shifted rule, results_shift/)
    assert len(rows) == len({r["unit"] for r in rows}) == 2 * (40 + 6 * 4 * 2 + 9)
    for r in rows:
        assert set(need) <= set(r)
        for k, ty in need.items():
            assert isinstance(r[k], ty), (k, r)
        assert r["where"] in ("laptop", "cluster") and r["tier"] == 2 and r["threads"] == 1
        assert r["est_seconds"] > 0 and r["mem_gb"] > 0
        assert not os.path.isabs(r["result"]) and r["result"].startswith("experiments/rev/S2_array_sensitivity/")
        if r["unit"].endswith("__shift"):
            assert "/results_shift/units/" in r["result"]
            big = r["unit"].startswith(("M__nhanesi__", "M__communities_and_crime__"))
            assert (r["where"] == "cluster") == big
        else:
            assert "/results/units/" in r["result"]
            assert (r["where"] == "laptop") == r["unit"].startswith("T__")
    lst = subprocess.run([sys.executable, os.path.join(ITEM, "run_units.py"), "--list"], capture_output=True,
                         text=True, check=True, cwd=S.ROOT).stdout.split()
    assert lst == [r["unit"] for r in rows]


def test_settings_registry():
    st = S.settings()
    off = [s for s in st if not s["in_class"]]
    assert len(off) == 26 and len(st) - len(off) == 29
    assert sum(s["part"] == "T" for s in off) == 20 and sum(s["part"] == "M" for s in off) == 6
    assert {s["n"] for s in off if s["part"] == "M"} == {30, 79, 101}


def test_no_absolute_paths_or_names():
    home = os.path.expanduser("~")
    user = os.path.basename(home)
    pats = [re.escape(home), r"/" + "Users/", r"/" + "home/", r"/" + "private/", r"\b" + re.escape(user) + r"\b"]
    bad = []
    for dirpath, dirnames, files in os.walk(ITEM):
        dirnames[:] = [d for d in dirnames if d not in ("results", "__pycache__", ".pytest_cache")]
        for f in files:
            if f.endswith((".py", ".md", ".sh", ".txt", ".tex", ".json")):
                txt = open(os.path.join(dirpath, f), encoding="utf-8").read()
                for p in pats:
                    if re.search(p, txt):
                        bad.append((os.path.relpath(os.path.join(dirpath, f), ITEM), p))
    assert not bad, bad


def test_shift_fields_projection():
    """Shifted error = raw error - gap^2/n, and the shift lands on the efficiency hyperplane."""
    rng = np.random.default_rng(1)
    phi = rng.normal(size=12)
    hat = phi + rng.normal(scale=0.1, size=12)
    gap = float(hat.sum() - phi.sum())
    f = S.shift_fields(hat, hat - gap / 12, gap, phi, float(phi @ phi), 0)
    raw = float((hat - phi) @ (hat - phi)) / float(phi @ phi)
    assert abs(f["nmse_sh"] - (raw - gap * gap / 12 / float(phi @ phi))) <= 1e-14
    assert f["nmse_sh"] <= raw and f["shift_identity"] <= 1e-14 and f["gap_minus_direct"] <= 1e-14
