"""Fast tests of item F's validation checks and of the unit plumbing.

Run from the project root:  .venv/bin/python -m pytest -q experiments/rev/F_media/tests
No instance, image or model output of the experiment is used (synthetic tables, a tiny cached LM, a
fake archive); the F2 texts are only split into sentences (no model call).
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tarfile
from math import comb, factorial

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import fcommon as F  # noqa: E402

PY = sys.executable
ENV = dict(os.environ, HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1")
if sys.platform == "darwin":                     # LightGBM's libomp (see fcommon.ensure_dyld)
    import sysconfig
    _d = os.path.join(sysconfig.get_paths()["purelib"], "sklearn", ".dylibs")
    ENV["DYLD_LIBRARY_PATH"] = _d + (os.pathsep + ENV["DYLD_LIBRARY_PATH"] if ENV.get("DYLD_LIBRARY_PATH") else "")


def run_py(code: str, timeout=300) -> str:
    r = subprocess.run([PY, "-c", f"import sys; sys.path.insert(0, {HERE!r}); import fcommon as F\n"
                        + code], capture_output=True, text=True, env=ENV, timeout=timeout)
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout.strip().splitlines()[-1]


# ------------------------------------------------------------------ coalitions and chunks
def test_chunks_cover_range_once():
    for fam, f in F.FAMILIES.items():
        N = 1 << f["n"]
        cover = np.zeros(N, int)
        for c in range(f["chunks"]):
            lo, hi = F.chunk_range(fam, c)
            cover[lo:hi] += 1
        assert (cover == 1).all(), fam


def test_bit_order_matches_e3():
    m = np.array([0, 1, 5, 2 ** 15 + 3])
    b = F.bits(m, 16)
    assert b[1, 0] and not b[1, 1] and b[2, 0] and b[2, 2] and b[3, 15]
    assert (F.masks_of(b) == m).all()
    out = run_py("import numpy as np; F.use_vendor(); import e3_blackbox as E3; "
                 "print(int((E3.coalition_bits(np.array([0,1,5,32771]),16) == F.bits(np.array([0,1,5,32771]),16)).all()))")
    assert out == "1"


def test_seeded_masks_deterministic_and_distinct():
    a = F.seeded_masks(F.SEED_V6, 3, 16, 512, interior=False)
    b = F.seeded_masks(F.SEED_V6, 3, 16, 512, interior=False)
    assert (a == b).all() and len(set(a.tolist())) == 512
    p = F.probe_masks("f1_image", 0, 16)
    assert p[0] == 0 and p[1] == 2 ** 16 - 1 and len(set(p.tolist())) == 10


# ------------------------------------------------------------------ V3 / V4 table assembly
def _write_chunks(root, fam, game, t, anchor_masks, anchor_vals, probe=True, nan_at=None, shift=None,
                  bad_anchor_chunk=None):
    n = F.FAMILIES[fam]["n"]
    for c in range(F.FAMILIES[fam]["chunks"]):
        lo, hi = F.chunk_range(fam, c)
        if shift is not None and c == 1:
            lo, hi = lo - shift, hi - shift
        vals = t[lo:hi].copy()
        if nan_at is not None and lo <= nan_at < hi:
            vals[nan_at - lo] = np.nan
        av = anchor_vals.copy()
        if bad_anchor_chunk == c:
            av[3] += 1.0
        arrays = dict(values=vals, lo=np.int64(lo), hi=np.int64(hi), anchor_masks=anchor_masks, anchor_values=av,
                      meta=np.array(json.dumps(dict(seconds=1.0, target=1, target_label="x", device="cpu"))))
        if probe and c == 0:
            pm = F.probe_masks(fam, game, n)
            arrays["probe_masks"], arrays["probe_values"] = pm, t[pm]
        F.write_npz_atomic(F.enum_path(fam, game, c, root), **arrays)


def _anchor(n, t):
    m = np.array([0, (1 << n) - 1] + [1 << i for i in range(n)] + [((1 << n) - 1) ^ (1 << i) for i in range(n)])
    return m, t[m]


def test_assemble_ok(tmp_path):
    import enumeration as EN
    fam, n = "f2_image", 16
    t = np.random.default_rng(0).normal(size=1 << n)
    am, av = _anchor(n, t)
    _write_chunks(str(tmp_path), fam, 0, t, am, av)
    tab, rec = EN.assemble(fam, 0, str(tmp_path))
    assert rec["status"] == "ok" and np.array_equal(tab, t)
    assert rec["v3_max_abs"] == 0 and rec["v4_probes_max_abs"] == 0


@pytest.mark.parametrize("fault", ["missing", "nan", "overlap", "anchor", "value"])
def test_assemble_detects_faults(tmp_path, fault):
    import enumeration as EN
    fam, n = "f2_image", 16
    t = np.random.default_rng(1).normal(size=1 << n)
    am, av = _anchor(n, t)
    kw = dict(nan=dict(nan_at=40000), overlap=dict(shift=5), anchor=dict(bad_anchor_chunk=2)).get(fault, {})
    if fault == "value":
        av = av.copy()
        av[5] += 1e-3                          # the table disagrees with the anchor
    _write_chunks(str(tmp_path), fam, 0, t, am, av, **kw)
    if fault == "missing":
        os.remove(F.enum_path(fam, 0, 3, str(tmp_path)))
    tab, rec = EN.assemble(fam, 0, str(tmp_path))
    assert tab is None
    assert rec["status"] == ("incomplete" if fault == "missing" else "failed_validation")


# ------------------------------------------------------------------ V2 / exact pairs / noise floor
def test_exact_pairs_against_definition():
    import checks_live as L
    n = 5
    rng = np.random.default_rng(2)
    t = rng.normal(size=1 << n)
    ex = L.exact_pairs(t, n)
    # definition: I_ij = sum_{S subset N\{i,j}} |S|!(n-|S|-2)!/(n-1)! [v(S+ij) - v(S+i) - v(S+j) + v(S)]
    for i in range(n):
        for j in range(i + 1, n):
            tot = 0.0
            for S in range(1 << n):
                if S >> i & 1 or S >> j & 1:
                    continue
                s = bin(S).count("1")
                w = factorial(s) * factorial(n - s - 2) / factorial(n - 1)
                tot += w * (t[S | 1 << i | 1 << j] - t[S | 1 << i] - t[S | 1 << j] + t[S])
            assert abs(tot - ex[i, j]) < 1e-12


def test_v2_spectrum_on_known_game():
    out = run_py("import numpy as np; F.use_vendor(); import e3_blackbox as E3; from shapcub.games import random_k_additive\n"
                 "g = random_k_additive(10, 6, seed=4); t = np.asarray(g(F.bits(np.arange(1024), 10)), float)\n"
                 "sp = E3.spectrum(t, 10); print(float(np.max(np.abs(sp['phi'] - g.shapley_values()))), "
                 "sp['record']['gt_ok'], sp['record']['eff_ok'])")
    err, gt, eff = out.split()
    assert float(err) < 1e-10 and gt == "True" and eff == "True"


def test_noise_floor_weight_sum_bruteforce():
    import analyze as A
    n = 5
    tot = 0.0
    for i in range(n):
        c = np.zeros(1 << n)
        for S in range(1 << n):
            if S >> i & 1:
                continue
            s = bin(S).count("1")
            w = factorial(s) * factorial(n - s - 1) / factorial(n)
            c[S | 1 << i] += w
            c[S] -= w
        tot += float(np.sum(c ** 2))
    assert abs(tot - A.shapley_weight_sq_sum(n)) < 1e-14


# ------------------------------------------------------------------ V5: live hybrid == frozen hybrid
def test_v5_live_equals_vendor():
    code_v = ("import numpy as np, json; F.use_vendor(); import methods as M\n"
              "t = np.random.default_rng(5).normal(size=4096)\n"
              "print(json.dumps(M.vendor_estimate(t, 12, 'hybrid', 7).tolist()))")
    code_l = ("import numpy as np, json; import checks_live as L\n"
              "t = np.random.default_rng(5).normal(size=4096)\n"
              "print(json.dumps(L.library_check(t, 12, 7)['raw_values'].tolist()))")
    a, b = np.array(json.loads(run_py(code_v))), np.array(json.loads(run_py(code_l)))
    assert np.linalg.norm(a - b) / np.linalg.norm(a) < F.TOL_V5


# ------------------------------------------------------------------ V1: methods loop reproduces a stored E3 game
def test_v1_methods_loop_reproduces_e3(tmp_path):
    out = run_py(
        "import os, json; import run_units as R\n"
        f"d = R.parse('v1__adult_census__knn__i000'); R.unit_v1(d, {str(tmp_path)!r})\n"
        f"r = json.load(open(os.path.join({str(tmp_path)!r}, 'v1', 'v1__adult_census__knn__i000.json')))\n"
        "print(r['ok'], r['rows_compared'], r['n_mismatches'])", timeout=600)
    ok, n, bad = out.split()
    assert ok == "True" and int(n) > 400 and bad == "0"


# ------------------------------------------------------------------ runlist rule
def _calib(img_rate, txt_rate, bf16_rate=None):
    pad = {str(k): 100 for k in range(17)}
    return dict(rates={"f2_image": img_rate, "f2_image_bf16": bf16_rate or img_rate / 3, "f2_text": txt_rate},
                load_seconds={"f2_image": 60, "f2_image_bf16": 60, "f2_text": 60}, seconds=900,
                padding_T={"0": pad, "1": pad, "2": pad})


def test_runlist_prefix_and_switch():
    import run_units as R
    rl = R.runlist(_calib(0.1, 0.1))                  # ~1.85 h per game: all 9 fit in 22 h? 9 x 1.85 > 20
    order = [tuple(x) for x in rl["games"]]
    assert order == [tuple(x) for x in F.PRIORITY[:len(order)]]
    assert (rl["projected_hours"]) * F.F2_MARGIN <= F.F2_CAP_HOURS
    rl2 = R.runlist(_calib(0.6, 0.05, bf16_rate=0.05))  # fp32 VLM too slow for 2 image games -> bf16
    assert rl2["vlm_precision"] == "bfloat16"
    assert sum(1 for f, _ in rl2["games"] if f == "f2_image") >= 2


def test_gpu_runner_reserves_hours_for_higher_priority_text_games(tmp_path, monkeypatch):
    """Image games run first (VLM first); an image unit must leave room for the unfinished text games that
    precede it in the priority order."""
    sys.path.insert(0, os.path.join(HERE, "slurm"))
    import gpu_runner as GR
    import run_units as R
    monkeypatch.setattr(R, "result_path", lambda uid, root=None: str(tmp_path / uid))
    ph = {f"f2_text|{g}": 2.0 + g for g in range(3)}
    c = dict(runlist=dict(games=[list(x) for x in F.PRIORITY[:7]], per_game_hours=ph))
    assert GR.reserved_hours(c, "enum__f2_image__g00__c0") == 0.0          # priority 1: nothing before it
    assert GR.reserved_hours(c, "v6__f2_image__g01") == 2.0                 # priority 3: T1 (priority 2)
    assert GR.reserved_hours(c, "enum__f2_image__g03__c2") == 2.0 + 3.0 + 4.0
    (tmp_path / "v6__f2_text__g00").write_text("x")                         # T1 finished: no longer reserved
    assert GR.reserved_hours(c, "enum__f2_image__g03__c2") == 3.0 + 4.0
    assert GR.reserved_hours(c, "enum__f2_text__g01__c0") == 0.0            # text units reserve nothing
    assert GR.reserved_hours(c, "enum__f1_image__g05__c1") == 0.0


# ------------------------------------------------------------------ unit plumbing
def test_manifest_fields_and_paths():
    import run_units as R
    us = R.all_units()
    ids = [u["unit"] for u in us]
    assert len(ids) == len(set(ids))
    for u in us:
        assert {"unit", "mem_gb", "threads", "est_seconds", "where", "tier", "result"} <= set(u)
        assert u["where"] in ("laptop", "cluster") and u["tier"] == 4
        assert not os.path.isabs(u["result"])
        assert R.result_path(u["unit"]).startswith(F.UNITS)
        if R.is_gpu_unit(u["unit"]):
            assert u["where"] == "cluster" and u.get("partition") in ("gpu_rtx_2000", "gpu")
            if "f1_image" in u["unit"] or u["unit"] == "calib__gpu":
                assert u["partition"] == "gpu_rtx_2000"
            elif u["unit"].split("__")[1] in ("f2_image", "f2_text", "l40s"):
                assert u["partition"] == "gpu"          
    assert sum(1 for i in ids if i.startswith("enum__f1_image")) == 120


def test_gpu_unit_blocked_without_cuda(tmp_path):
    import torch
    if torch.cuda.is_available():
        pytest.skip("CUDA present")
    import run_units as R
    if os.path.exists(R.result_path("v6__f2_image__g05")):
        pytest.skip("the unit's result is present (raw result files unpacked); the runner skips it")
    r = subprocess.run([PY, os.path.join(HERE, "run_units.py"), "--unit", "v6__f2_image__g05"], env=ENV,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 3, r.stdout + r.stderr


def test_extra_columns():
    import pandas as pd
    import methods as M
    df = pd.DataFrame(dict(seconds=[0.5, 1.0], n_distinct=[10, 20], nmse=[0.04, np.nan]))
    out = M.add_extra_columns(df, "f1_text", 0.01)
    assert out.model_seconds.tolist() == [0.1, 0.2] and out.threads.tolist() == [1, 1]
    assert abs(out.sqrt_nmse.iloc[0] - 0.2) < 1e-15 and np.isnan(out.sqrt_nmse.iloc[1])


# ------------------------------------------------------------------ instance rules
def test_select_image_rule(tmp_path):
    import select_f1 as S
    tgz = tmp_path / "fake.tgz"
    with tarfile.open(tgz, "w:gz") as tf:
        for c in [f"n0{k}" for k in range(10)]:
            for f in ("b.JPEG", "a.JPEG", "d.JPEG", "c.JPEG"):
                data = f"{c}/{f}".encode()
                ti = tarfile.TarInfo(f"imagenette2-320/val/{c}/{f}")
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
            ti = tarfile.TarInfo(f"imagenette2-320/train/{c}/z.JPEG")
            ti.size = 1
            tf.addfile(ti, io.BytesIO(b"x"))
    csv = S.select_image(str(tgz), str(tmp_path / "img"), str(tmp_path / "inst.csv"))
    import pandas as pd
    d = pd.read_csv(csv)
    assert len(d) == 30 and d.instance.tolist() == list(range(30))
    assert d[d.class_folder == "n00"].file.tolist() == ["a.JPEG", "b.JPEG", "c.JPEG"]
    assert (tmp_path / "img" / "n09" / "c.JPEG").read_bytes() == b"n09/c.JPEG"


def test_f2_texts_split_into_their_sixteen_sentences():
    F.use_live()
    from shapcub import language
    texts = json.load(open(F.TEXTS_JSON))
    for key, t in texts["texts"].items():
        sents = [s for _, s in t["sentences"]]
        text = " ".join(sents)
        u = language.units(text, unit="sentence")
        assert u.n == 16, key
        assert [text[a:b] for a, b in np.asarray(u.spans)] == sents, key


# ------------------------------------------------------------------ F2-text game path on a tiny cached LM
def test_size_padded_lm_matches_anchor():
    """Per-size left padding gives the anchor's values (library padding) on a tiny LM in float32;
    the V6 rescorer (reverse order, other batch and padding) agrees too. Synthetic text."""
    try:
        from huggingface_hub import try_to_load_from_cache
        if not isinstance(try_to_load_from_cache("HuggingFaceTB/SmolLM2-135M-Instruct", "config.json"), str):
            pytest.skip("tiny LM not cached")
    except Exception:  # noqa: BLE001
        pytest.skip("huggingface_hub unavailable")
    F.use_live()
    import enumeration as EN
    import f2_games as G2
    sents = ["The red door is open.", "A cat sleeps on the mat.", "Rain is expected at noon.",
             "The red door leads to the garden.", "Tea is served at four."]
    spec = dict(sentences=sents, text=" ".join(sents), answer="The door leads to the garden",
                rival="The door leads to the kitchen",
                instruction="Use the notes to answer the question.\n\nQuestion: Where does the red door lead?\n\nNotes: {text}")
    lm = G2.load_lm("float32", "cpu", model_id="HuggingFaceTB/SmolLM2-135M-Instruct")
    gd = G2.f2_text_game(0, "float32", device="cpu", spec=spec, lm=lm)
    n = gd.n
    t = EN.score_masks(gd.score, np.arange(1 << n), n)
    am, av = gd.anchor()
    assert np.max(np.abs(t[am] - av)) < 1e-4
    re = G2.rescorer_text(gd, batch=3)(F.bits(np.arange(1 << n), n))
    assert np.max(np.abs(re - t)) < 1e-4
    pads = gd.meta["_pad"]
    assert all(pads[k] <= pads[k + 1] for k in range(n))


# ------------------------------------------------------------------ L40S set-up
def test_lm_precision_switch(monkeypatch):
    import run_units as R
    monkeypatch.delenv("F_LM_PRECISION", raising=False)
    monkeypatch.delenv("F_VLM_PRECISION", raising=False)
    assert R.precision_kw("f2_text") == dict(dtype="bfloat16")          # RTX 2000 default unchanged
    assert R.precision_kw("f2_image") == dict(dtype="float32")
    assert R.precision_kw("f1_image") == {}
    monkeypatch.setenv("F_LM_PRECISION", "float32")
    assert R.precision_kw("f2_text") == dict(dtype="float32")
    monkeypatch.setenv("F_LM_PRECISION", "float16")
    with pytest.raises(ValueError):
        R.precision_kw("f2_text")


def test_calib_selection_and_paths(monkeypatch):
    import run_units as R
    assert R.result_path("calib__gpu").endswith(os.path.join("calib", "calib.json"))
    assert R.result_path("calib__l40s").endswith(os.path.join("calib", "calib_l40s.json"))
    with pytest.raises(KeyError):
        R.parse("calib__other")
    monkeypatch.delenv("F_CALIB", raising=False)
    assert R.calib_path() == R.CALIB_PATH
    monkeypatch.setenv("F_CALIB", "l40s")
    assert R.calib_path() == R.CALIB_L40S_PATH


def test_runlist_counts_prior_calibration():
    import run_units as R
    c = _calib(0.05, 0.05)
    a = R.runlist(c)
    c2 = dict(c, prior_f2_seconds=3600.0, lm_precision="float32")
    b = R.runlist(c2)
    assert abs(b["calibration_hours"] - a["calibration_hours"] - 1.0) < 1e-12
    assert b["lm_precision"] == "float32" and a["lm_precision"] == "bfloat16"


def test_gpu_runner_text_first_order(tmp_path, monkeypatch):
    """L40S job: no F1-image unit; text games (priority order) twice, delete the LM, image games twice;
    default order unchanged; the F2 hours include the earlier RTX calibration; in text-first order a text
    unit keeps room for the unfinished image games that precede it in the priority order."""
    sys.path.insert(0, os.path.join(HERE, "slurm"))
    import gpu_runner as GR
    import run_units as R
    games = [list(x) for x in F.PRIORITY[:7]]
    c = dict(setup="l40s", seconds=1800.0, prior_f2_seconds=1800.0,
             runlist=dict(games=games, vlm_precision="float32", lm_precision="float32",
                          per_game_hours={**{f"f2_image|{g}": 1.0 + g for g in range(6)},
                                          **{f"f2_text|{g}": 2.0 for g in range(3)}}))
    monkeypatch.delenv("F_ORDER", raising=False)
    p0 = GR.plan(c)
    assert p0[0] == "enum__f1_image__g00__c0" and "@delete_vlm" in p0
    monkeypatch.setenv("F_ORDER", "text_first")
    p = GR.plan(c)
    assert not any("f1_image" in u for u in p) and "@delete_vlm" not in p
    i = p.index("@delete_lm")
    assert all("f2_text" in u for u in p[:i]) and all("f2_image" in u for u in p[i + 1:])
    txt = [u for u in p[:i]]
    assert txt[:5] == [f"enum__f2_text__g00__c{k}" for k in range(4)] + ["v6__f2_text__g00"]
    assert txt[:15] == txt[15:] and len(txt) == 30                     # second pass = one retry
    img = p[i + 1:]
    assert [u for u in img if u.startswith("v6")][:4] == [f"v6__f2_image__g{g:02d}" for g in range(4)]
    monkeypatch.setattr(GR, "LEDGER", str(tmp_path / "ledger.json"))
    assert abs(GR.f2_hours(c) - 1.0) < 1e-12                            # both calibrations
    GR.add_ledger("enum__f2_text__g00__c0", 1800.0)
    assert abs(GR.f2_hours(c) - 1.5) < 1e-12
    monkeypatch.setattr(R, "result_path", lambda uid, root=None: str(tmp_path / uid))
    assert GR.reserved_hours(c, "enum__f2_text__g00__c0") == 1.0        # image game 0 (priority 1)
    assert GR.reserved_hours(c, "enum__f2_text__g02__c1") == 1.0 + 2.0 + 3.0
    assert GR.reserved_hours(c, "v6__f2_image__g03") == 0.0
    (tmp_path / "v6__f2_image__g00").write_text("x")
    assert GR.reserved_hours(c, "enum__f2_text__g02__c1") == 2.0 + 3.0
