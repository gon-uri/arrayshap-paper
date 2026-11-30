#!/usr/bin/env python
"""Item F units.

    python experiments/rev/F_media/run_units.py --list
    python experiments/rev/F_media/run_units.py --manifest
    python experiments/rev/F_media/run_units.py --unit enum__f1_text__g00__c0
    python experiments/rev/F_media/run_units.py --smoke

Laptop: the project's ``.venv`` (Python 3.12), with ``HF_HUB_OFFLINE=1`` (nothing is downloaded at run
time). Cluster GPU: the venv of ``slurm/setup_gpu_env.sh`` (Python 3.11, system torch).

Unit kinds (one result file each, written atomically, skipped when present; exit 3 = blocked: an input
is missing or the unit needs a CUDA device that is not there):

    enum__<family>__gNN__cK   one chunk of the 2^n table (live library)         laptop (f1_text) / GPU
    v6__<family>__gNN         512 coalitions re-scored, other batching (F2)       GPU
    v5img__f1_image__g00      live explain_image(method="hybrid") on the model    GPU
    calib__gpu                rates of the three GPU set-ups, anchor checks       GPU
    methods__<family>__gNN    E3 methods loop on the table (frozen library)       laptop
    live__<family>__gNN       library check, exact pairs, shapiq pair estimators  laptop
    xcheck__<family>__gNN     float32 re-scoring on the laptop               laptop (MPS)
    v1__<e3 game>             the methods loop reproduces two stored E3 games     laptop
    v8                        pair estimators on order-2 DividendGame tables      laptop
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fcommon as F  # noqa: E402

BLOCKED = 3
GPU_KINDS = {"v6", "v5img", "calib"}
CALIB_UNITS = ("calib__gpu", "calib__l40s")      # RTX 2000 (gpu_rtx_2000) / L40S (gpu), 
PARTITION = {"f1_image": "gpu_rtx_2000", "f2_image": "gpu", "f2_text": "gpu"}   # A22: F2 on the L40S
V1_GAMES = [("breast_cancer", "mlp", 0), ("adult_census", "knn", 0)]
CALIB_PATH = os.path.join(F.UNITS, "calib", "calib.json")
# the calibration of the L40S of partition "gpu" is a separate file (calib__l40s), selected by
# F_CALIB=l40s; without the variable every reader uses calib.json (the RTX 2000 calibration) as before.
CALIB_L40S_PATH = os.path.join(F.UNITS, "calib", "calib_l40s.json")


class Blocked(Exception):
    pass


def calib_path() -> str:
    return CALIB_L40S_PATH if os.environ.get("F_CALIB") == "l40s" else CALIB_PATH


# =========================================================================== registry
def is_gpu_unit(uid: str) -> bool:
    kind = uid.split("__")[0]
    if kind in GPU_KINDS:
        return True
    return kind == "enum" and uid.split("__")[1] != "f1_text"


def calib() -> dict | None:
    try:
        with open(calib_path()) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def est_gpu(fam: str, what: str = "chunk") -> float:
    """Seconds of one GPU unit, from the calibration when it exists (else the design's estimates)."""
    c = calib()
    defaults = {"f1_image": 600.0, "f2_image": 3000.0, "f2_text": 3000.0}
    load = {"f1_image": 30.0, "f2_image": 120.0, "f2_text": 150.0}
    rate = None
    if c:
        key = "f2_image_bf16" if fam == "f2_image" and os.environ.get("F_VLM_PRECISION") == "bfloat16" else fam
        rate = (c.get("rates") or {}).get(key)
        load = {k: float((c.get("load_seconds") or {}).get(k, v)) for k, v in load.items()}
    n_coal = (1 << F.FAMILIES[fam]["n"]) // F.FAMILIES[fam]["chunks"] if what == "chunk" else F.N_V6
    if rate is None:
        return defaults[fam] if what == "chunk" else 300.0
    return float(load[fam] + rate * n_coal)


def all_units() -> list[dict]:
    u = []
    for g in range(F.N_GAMES_F1):
        u.append(dict(unit=f"enum__f1_text__g{g:02d}__c0", mem_gb=2.0, threads=1, est_seconds=150, where="laptop"))
    for fam in ("f1_image", "f2_image", "f2_text"):
        for g in range(F.FAMILIES[fam]["games"]):
            for c in range(F.FAMILIES[fam]["chunks"]):
                u.append(dict(unit=f"enum__{fam}__g{g:02d}__c{c}", mem_gb=14.0, threads=1,
                              est_seconds=round(est_gpu(fam)), where="cluster", partition=PARTITION[fam]))
            if fam != "f1_image":
                u.append(dict(unit=f"v6__{fam}__g{g:02d}", mem_gb=14.0, threads=1,
                              est_seconds=round(est_gpu(fam, "v6")), where="cluster", partition=PARTITION[fam]))
    u.append(dict(unit="v5img__f1_image__g00", mem_gb=4.0, threads=1, est_seconds=120, where="cluster",
                  partition="gpu_rtx_2000"))
    u.append(dict(unit="calib__gpu", mem_gb=14.0, threads=1, est_seconds=1800, where="cluster",
                  partition="gpu_rtx_2000"))
    u.append(dict(unit="calib__l40s", mem_gb=40.0, threads=1, est_seconds=1200, where="cluster",
                  partition="gpu"))
    for fam, f in F.FAMILIES.items():
        for g in range(f["games"]):
            u.append(dict(unit=f"methods__{fam}__g{g:02d}", mem_gb=2.0, threads=1, est_seconds=40, where="laptop"))
            u.append(dict(unit=f"live__{fam}__g{g:02d}", mem_gb=2.0, threads=1, est_seconds=40, where="laptop"))
    for fam in ("f2_image", "f2_text"):
        for g in range(F.FAMILIES[fam]["games"]):
            u.append(dict(unit=f"xcheck__{fam}__g{g:02d}", mem_gb=20.0, threads=1,
                          est_seconds=200 if fam == "f2_image" else 600, where="laptop"))
    for ds, m, i in V1_GAMES:
        u.append(dict(unit=f"v1__{ds}__{m}__i{i:03d}", mem_gb=2.0, threads=1, est_seconds=60, where="laptop"))
    u.append(dict(unit="v8", mem_gb=1.0, threads=1, est_seconds=30, where="laptop"))
    for x in u:
        x["tier"] = 4
        x["result"] = os.path.relpath(result_path(x["unit"]), F.ROOT)
    return u


def parse(uid: str) -> dict:
    p = uid.split("__")
    kind = p[0]
    d = dict(kind=kind, uid=uid)
    if kind in ("enum", "v6", "v5img", "methods", "live", "xcheck"):
        d["family"] = p[1]
        d["game"] = int(p[2][1:])
        if kind == "enum":
            d["chunk"] = int(p[3][1:])
        if d["family"] not in F.FAMILIES or not 0 <= d["game"] < F.FAMILIES[d["family"]]["games"]:
            raise KeyError(uid)
    elif kind == "v1":
        d["dataset"], d["model"], d["instance"] = p[1], p[2], int(p[3][1:])
    elif kind == "calib":
        if uid not in CALIB_UNITS:
            raise KeyError(uid)
    elif kind != "v8":
        raise KeyError(uid)
    return d


def result_path(uid: str, root: str = F.UNITS) -> str:
    d = parse(uid)
    k = d["kind"]
    if k == "enum":
        return F.enum_path(d["family"], d["game"], d["chunk"], root)
    if k in ("v6", "v5img", "xcheck"):
        return os.path.join(root, k, f"{F.game_stem(d['family'], d['game'])}.npz")
    if k in ("methods", "live"):
        return os.path.join(root, k, f"{F.game_stem(d['family'], d['game'])}.json")
    if k == "calib":
        return os.path.join(root, "calib", "calib.json" if uid == "calib__gpu" else "calib_l40s.json")
    if k == "v1":
        return os.path.join(root, "v1", f"{uid}.json")
    return os.path.join(root, "v8", "v8.json")


# =========================================================================== helpers
def need_cuda() -> str:
    import torch
    if not torch.cuda.is_available():
        raise Blocked("this unit runs on the cluster GPU (no CUDA device here)")
    return "cuda"


def gpu_peak() -> dict:
    try:
        import torch
        if torch.cuda.is_available():
            return dict(gpu_peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30,
                        gpu_name=torch.cuda.get_device_name(0))
    except Exception:  # noqa: BLE001
        pass
    return {}


def manage_models() -> bool:
    return os.environ.get("F_MANAGE_MODELS") == "1"


def fetcher():
    sys.path.insert(0, os.path.join(HERE, "slurm"))
    import fetch
    return fetch


def build_game(fam: str, game: int, device: str | None = None, root: str = F.UNITS, **kw):
    """The game definition (anchor explanation + scorer) of one family/game, live library."""
    F.use_live()
    import f1_games as G1
    if fam == "f1_text":
        return G1.text_game(G1.text_instance(game), game, device=device or "cpu")
    if fam == "f1_image":
        p = G1.image_instance(game)
        if not os.path.exists(p):
            raise Blocked(f"image {p} missing")
        return G1.image_game(G1.load_imagenette(p), game, device=device)
    import f2_games as G2
    if fam == "f2_image":
        return G2.f2_image_game(game, kw.get("dtype", "float32"), device=device, labels=kw.get("labels"))
    pad_cache = os.path.join(root, "padding", f"{F.game_stem(fam, game)}.json")
    return G2.f2_text_game(game, kw.get("dtype", "bfloat16"), device=device, pad_cache=pad_cache)


PRECISIONS = ("float32", "bfloat16")


def precision_kw(fam: str) -> dict:
    """The VLM precision of the run list (float32 unless the timing rule switched it). The language model:
    ``F_LM_PRECISION`` (default bfloat16, the RTX 2000 set-up; float32 on the L40S)."""
    if fam == "f2_image":
        p = os.environ.get("F_VLM_PRECISION", "float32")
    elif fam == "f2_text":
        p = os.environ.get("F_LM_PRECISION", "bfloat16")
    else:
        return {}
    if p not in PRECISIONS:
        raise ValueError(f"precision {p!r} for {fam}: expected one of {PRECISIONS}")
    return dict(dtype=p)


def ensure_model_for(fam: str) -> None:
    if not manage_models():
        return
    fx = fetcher()
    if fam == "f1_image":
        fx.ensure("vit_b32_384")
    elif fam == "f2_image":
        if fx.present("qwen35_4b"):              # text-first order: never both Qwen models on disk
            raise Blocked("the language model is still on disk; the GPU runner deletes it after the last text game")
        fx.ensure("qwen3vl_2b")
    elif fam == "f2_text":
        if fx.present("qwen3vl_2b"):
            raise Blocked("the VLM is still on disk; the GPU runner deletes it after the last image game")
        fx.ensure("qwen35_4b")


def v6_tolerance(fam: str, game: int, root: str = F.UNITS) -> float | None:
    """V3/V4 tolerance: 1e-5 for the F1 games; for F2 games the measured V6 level (max abs, x 2, at least
    1e-5; the VLM's float32 outputs depend on the batch size, as bf16 outputs do)."""
    if not fam.startswith("f2"):
        return F.TOL_ANCHOR_FP32
    p = os.path.join(root, "v6", f"{F.game_stem(fam, game)}.npz")
    if not os.path.exists(p):
        return None
    import numpy as np
    import enumeration as EN
    with np.load(p) as z:
        masks, vals = z["masks"], z["values"]
    t = None
    for c in range(F.FAMILIES[fam]["chunks"]):
        d = EN.load_chunk(F.enum_path(fam, game, c, root))
        t = np.full(1 << F.FAMILIES[fam]["n"], np.nan) if t is None else t
        t[int(d["lo"]):int(d["hi"])] = d["values"]
    return float(max(F.TOL_ANCHOR_FP32, 2.0 * np.nanmax(np.abs(t[masks] - vals))))


def table_for(fam: str, game: int, root: str = F.UNITS):
    import enumeration as EN
    if EN.chunks_present(fam, game, root) != list(range(F.FAMILIES[fam]["chunks"])):
        raise Blocked(f"table of {F.game_stem(fam, game)} incomplete")
    tol = v6_tolerance(fam, game, root)
    if tol is None:
        raise Blocked(f"V6 of {F.game_stem(fam, game)} missing (needed for the F2 tolerance)")
    t, rec = EN.assemble(fam, game, root, tol)
    if t is None:
        raise RuntimeError(f"table validation failed: {json.dumps(rec, default=str)[:600]}")
    return t, rec


# =========================================================================== unit bodies
def unit_enum(d: dict, root: str) -> None:
    import enumeration as EN
    fam = d["family"]
    device = None
    if fam != "f1_text":
        device = need_cuda()
        ensure_model_for(fam)
    gd = build_game(fam, d["game"], device=device, root=root, **precision_kw(fam))
    meta = EN.run_chunk(gd, d["chunk"], result_path(d["uid"], root), extra_meta=gpu_peak())
    print(f"{d['uid']}: {meta['seconds']:.1f} s, {meta['sec_per_coalition'] * 1e3:.3f} ms/coalition")


def unit_v6(d: dict, root: str) -> None:
    import numpy as np
    import f2_games as G2
    fam, g = d["family"], d["game"]
    if fam not in ("f2_image", "f2_text"):
        raise KeyError(d["uid"])
    device = need_cuda()
    ensure_model_for(fam)
    gd = build_game(fam, g, device=device, root=root, **precision_kw(fam))
    masks = F.seeded_masks(F.SEED_V6, g, gd.n, F.N_V6, interior=False)[::-1].copy()   # another order
    t0 = time.perf_counter()
    if fam == "f2_image":
        score = G2.rescorer_image(gd, batch=5)
        vals = np.concatenate([score(F.bits(masks[s:s + 64], gd.n)) for s in range(0, len(masks), 64)])
        how = "reverse order, batch 5 (table: batch 8)"
    else:
        score = G2.rescorer_text(gd, batch=12, extra_pad=8)
        vals = score(F.bits(masks, gd.n))
        how = "reverse order within and across sizes, batch 12 (table: 16), padding P_k + 8"
    meta = dict(seconds=time.perf_counter() - t0, how=how, versions=F.versions(), written=F.now_iso(), **gpu_peak())
    F.write_npz_atomic(result_path(d["uid"], root), masks=masks, values=vals, meta=np.array(json.dumps(meta)))


def unit_v5img(d: dict, root: str) -> None:
    import numpy as np
    device = need_cuda()
    ensure_model_for("f1_image")
    shapcub = F.use_live()
    import f1_games as G1
    import warnings
    p = G1.image_instance(0)
    img = G1.load_imagenette(p)
    from shapcub import image
    _, _, adapter = G1.load_image_model(device)
    P = image.players(img, method="grid", k=G1.GRID, patch=G1.PATCH)
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e = shapcub.explain_image(adapter, img, P, removal="blur", output="log_odds", method="hybrid",
                                  batch_size=F.BATCH["f1_image"], seed=0)
    meta = dict(seconds=time.perf_counter() - t0, method=e.method, n_evaluations=int(e.n_evaluations),
                versions=F.versions(), written=F.now_iso(), **gpu_peak())
    F.write_npz_atomic(result_path(d["uid"], root), raw_values=np.asarray(e.raw_values, dtype=float),
                       values=np.asarray(e.values, dtype=float), meta=np.array(json.dumps(meta)))


def unit_calib(d: dict, root: str) -> None:
    """Rates per GPU set-up on 1,024 seeded coalitions of each family's first game (values discarded
    unseen), the anchor checks (max abs difference only), peak memory, load times, run list."""
    if d["uid"] == "calib__l40s":
        return unit_calib_l40s(d, root)
    import gc

    import numpy as np
    import torch
    device = need_cuda()
    import enumeration as EN
    out = dict(written=None, rates={}, load_seconds={}, anchor_max_abs={}, gpu_peak_gb={}, notes=[],
               versions=None, coalitions=F.N_CALIB)

    def measure(key: str, fam: str, n_coal: int, **kw):
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        gd = build_game(fam, 0, device=device, root=root, **kw)
        out["load_seconds"][key] = time.perf_counter() - t0
        a_m, a_v = gd.anchor()
        re = EN.score_masks(gd.score, a_m[::-1].copy(), gd.n)[::-1]              # other batch composition
        out["anchor_max_abs"][key] = float(np.max(np.abs(re - a_v)))
        masks = F.seeded_masks(F.SEED_CALIB, F.FAMILY_INDEX[fam], gd.n, n_coal, interior=False)
        t1 = time.perf_counter()
        vals = EN.score_masks(gd.score, masks, gd.n)
        out["rates"][key] = (time.perf_counter() - t1) / n_coal
        out["finite"] = bool(out.get("finite", True) and np.isfinite(vals).all())
        del vals                                                                  # discarded unseen
        out["gpu_peak_gb"][key] = torch.cuda.max_memory_allocated() / 2 ** 30
        if fam == "f2_text":                         # padding tables (and anchors) of the other texts
            out["padding_T"] = {"0": gd.meta["_pad"]}
            for g in (1, 2):
                gd2 = build_game("f2_text", g, device=device, root=root, **kw)
                a2, v2 = gd2.anchor()
                re2 = EN.score_masks(gd2.score, a2[::-1].copy(), gd2.n)[::-1]
                out["anchor_max_abs"][f"f2_text_g{g}"] = float(np.max(np.abs(re2 - v2)))
                out["padding_T"][str(g)] = gd2.meta["_pad"]
                del gd2
        del gd
        gc.collect()
        torch.cuda.empty_cache()

    t_all = time.perf_counter()
    if manage_models():
        fetcher().ensure("vit_b32_384")
    measure("f1_image", "f1_image", F.N_CALIB)
    _free_models()
    if manage_models():
        fetcher().ensure("qwen3vl_2b")
    measure("f2_image", "f2_image", F.N_CALIB, dtype="float32")
    _free_models()
    measure("f2_image_bf16", "f2_image", F.N_CALIB_BF16, dtype="bfloat16")
    _free_models()
    if manage_models():
        fetcher().delete("qwen3vl_2b")
        fetcher().ensure("qwen35_4b")
    measure("f2_text", "f2_text", F.N_CALIB, dtype="bfloat16")
    _free_models()
    if manage_models():
        fetcher().delete("qwen35_4b")
    out["seconds"] = time.perf_counter() - t_all
    out["versions"] = F.versions()
    out["gpu_name"] = torch.cuda.get_device_name(0)
    out["written"] = F.now_iso()
    out["runlist"] = runlist(out)
    F.write_json_atomic(result_path(d["uid"], root), out)


F32_ANCHOR_TOL = 5e-4      # A23: float32 anchor differences "at the 1e-4 level or below" pass


def unit_calib_l40s(d: dict, root: str) -> None:
    """The calibration of the L40S (partition gpu). Both Qwen models in float32 (plus the
    256-coalition bf16 VLM rate that the timing switch needs). Rates on 1,024 seeded
    coalitions of the first game of each family (values discarded unseen), the anchor checks of every game
    whose anchor was built (max abs difference only; for F2-text the check that gave 0.25 in bf16), peak
    memory, load times, the run list. Order: VLM (fetched, measured, deleted), then the language model
    (fetched, measured, deleted), so the two models are never on disk together."""
    import gc

    import numpy as np
    import torch
    device = need_cuda()
    import enumeration as EN
    prior = None
    try:
        with open(CALIB_PATH) as fh:
            prior = json.load(fh)
    except (OSError, ValueError):
        pass
    out = dict(written=None, setup="l40s", rates={}, load_seconds={}, anchor_max_abs={}, gpu_peak_gb={}, notes=[],
               versions=None, coalitions=F.N_CALIB, lm_precision="float32",
               precisions={"f2_image": "float32", "f2_image_bf16": "bfloat16", "f2_text": "float32"},
               prior_f2_seconds=float(prior["seconds"]) if prior and "seconds" in prior else 0.0,
               prior_f2_note="the RTX 2000 calibration (calib.json) is counted against the 22 GPU-hour F2 cap",
               anchor_tol_fp32=F32_ANCHOR_TOL)

    def measure(key: str, fam: str, n_coal: int, **kw):
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        gd = build_game(fam, 0, device=device, root=root, **kw)
        out["load_seconds"][key] = time.perf_counter() - t0
        a_m, a_v = gd.anchor()
        re = EN.score_masks(gd.score, a_m[::-1].copy(), gd.n)[::-1]              # other batch composition
        out["anchor_max_abs"][key] = float(np.max(np.abs(re - a_v)))
        masks = F.seeded_masks(F.SEED_CALIB, F.FAMILY_INDEX[fam], gd.n, n_coal, interior=False)
        t1 = time.perf_counter()
        vals = EN.score_masks(gd.score, masks, gd.n)
        out["rates"][key] = (time.perf_counter() - t1) / n_coal
        out["finite"] = bool(out.get("finite", True) and np.isfinite(vals).all())
        del vals                                                                  # discarded unseen
        out["gpu_peak_gb"][key] = torch.cuda.max_memory_allocated() / 2 ** 30
        if fam == "f2_text":                         # padding tables and anchors of the other two texts
            out["padding_T"] = {"0": gd.meta["_pad"]}
            for g in (1, 2):
                gd2 = build_game("f2_text", g, device=device, root=root, **kw)
                a2, v2 = gd2.anchor()
                re2 = EN.score_masks(gd2.score, a2[::-1].copy(), gd2.n)[::-1]
                out["anchor_max_abs"][f"f2_text_g{g}"] = float(np.max(np.abs(re2 - v2)))
                out["padding_T"][str(g)] = gd2.meta["_pad"]
                del gd2
        del gd
        gc.collect()
        torch.cuda.empty_cache()

    t_all = time.perf_counter()
    fx = fetcher() if manage_models() else None
    if fx:
        fx.delete("qwen35_4b")
        fx.ensure("qwen3vl_2b")
    measure("f2_image", "f2_image", F.N_CALIB, dtype="float32")
    _free_models()
    measure("f2_image_bf16", "f2_image", F.N_CALIB_BF16, dtype="bfloat16")
    _free_models()
    if fx:
        fx.delete("qwen3vl_2b")
        fx.ensure("qwen35_4b")
    measure("f2_text", "f2_text", F.N_CALIB, dtype="float32")
    _free_models()
    if fx:
        fx.delete("qwen35_4b")
    out["seconds"] = time.perf_counter() - t_all
    out["versions"] = F.versions()
    tv = sys.modules.get("torchvision")
    out["versions"]["torchvision"] = getattr(tv, "__version__", None) if tv else None
    out["gpu_name"] = torch.cuda.get_device_name(0)
    out["gpu_total_gb"] = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    fp32_keys = [k for k in out["anchor_max_abs"] if k != "f2_image_bf16"]
    out["anchor_ok_fp32"] = bool(out["finite"] and all(out["anchor_max_abs"][k] <= F32_ANCHOR_TOL for k in fp32_keys))
    out["written"] = F.now_iso()
    out["runlist"] = runlist(out)
    F.write_json_atomic(result_path(d["uid"], root), out)


def _free_models() -> None:
    import gc
    for mod in ("f1_games", "f2_games"):
        m = sys.modules.get(mod)
        if m is None:
            continue
        for name in ("_TEXT_MODEL", "_IMAGE_MODEL", "_VLM", "_LM"):
            if hasattr(m, name):
                getattr(m, name).clear()
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def projected_hours(c: dict) -> dict:
    """Projected GPU hours per F2 game (4 chunks + V6 + 5 model loads) from the calibration rates.
    Image games: the rate of the first (largest) photo for all. Text games: the T1 rate scaled by the
    padded tokens sum_k C(16,k) P_k of each text relative to T1."""
    from math import comb
    n = 16
    N = 1 << n
    out = {}
    for img_key in ("f2_image", "f2_image_bf16"):
        r, L = c["rates"][img_key], c["load_seconds"].get(img_key, 120.0)
        for g in range(6):
            out[f"{img_key}|{g}"] = (r * (N + F.N_V6) + 5 * L) / 3600.0
    pads = c.get("padding_T") or {}
    r, L = c["rates"]["f2_text"], c["load_seconds"].get("f2_text", 150.0)

    def w(g):
        p = {int(k): int(v) for k, v in pads[str(g)].items()} if str(g) in pads else \
            {int(k): int(v) for k, v in pads[g].items()}
        return sum(comb(n, k) * p[k] for k in range(n + 1))
    for g in range(3):
        scale = w(g) / w(0) if pads else 1.0
        out[f"f2_text|{g}"] = (r * scale * (N + F.N_V6) + 5 * L) / 3600.0
    return out


def runlist(c: dict) -> dict:
    """The longest prefix of the priority order whose projected total x 1.1 (with the
    calibration's own hours) fits 22 GPU-hours; if it holds fewer than 2 image or 2 text games, the
    VLM switches to bfloat16 for all image games and the prefix is recomputed."""
    ph = projected_hours(c)
    # the calibration's own hours; on the L40S also the earlier RTX 2000 calibration (prior_f2_seconds)
    calib_h = (float(c.get("seconds", 0.0)) + float(c.get("prior_f2_seconds", 0.0))) / 3600.0

    def prefix(img_key):
        total, chosen = calib_h, []
        for fam, g in F.PRIORITY:
            h = ph[f"{img_key if fam == 'f2_image' else fam}|{g}"]
            if (total + h) * F.F2_MARGIN > F.F2_CAP_HOURS:
                break
            total += h
            chosen.append([fam, g])
        return chosen, total
    chosen, total = prefix("f2_image")
    vlm = "float32"
    n_img = sum(1 for f, _ in chosen if f == "f2_image")
    n_txt = len(chosen) - n_img
    if n_img < 2 or n_txt < 2:
        vlm = "bfloat16"
        chosen, total = prefix("f2_image_bf16")
    return dict(games=chosen, vlm_precision=vlm, lm_precision=c.get("lm_precision", "bfloat16"),
                projected_hours=total, per_game_hours=ph,
                calibration_hours=calib_h, cap_hours=F.F2_CAP_HOURS, margin=F.F2_MARGIN)


def methods_payload(t, n: int, fam: str, g: int, dataset: str, model: str, sec_per_coalition: float,
                    validation: dict) -> dict:
    """Everything the methods unit stores for one game (frozen library; also used by the smoke run)."""
    import numpy as np
    import methods as M
    C, _, E3 = M.modules()
    surrogate = M.assert_oddshap_lightgbm()
    base = dict(dataset=dataset, n=n, model=model, nominal_depth=n, realised_order=n, instance=g,
                ground_truth="enumeration", n_active=n)
    t0 = time.perf_counter()
    df, ginfo = M.run_methods_on_table(t, n, base, g)
    df = M.add_extra_columns(df, fam, sec_per_coalition)
    ginfo["family"] = fam
    ginfo["enum_sec_per_coalition"] = sec_per_coalition
    hyb = M.vendor_estimate(t, n, "hybrid", g)
    budget = int(C.rule_count("hybrid", n, g))
    est = {}
    for name in C.baselines_for(n):
        for s in C.baseline_seeds(n, g, 3):
            try:
                est[f"{name}|{s}"] = np.asarray(C.build_baseline(name, n, budget, s)(E3.LookupGame(t, n)),
                                                dtype=float).reshape(n).tolist()
            except Exception as err:  # noqa: BLE001
                est[f"{name}|{s}"] = f"{type(err).__name__}: {err}"[:200]
    spread = None
    if fam.startswith("f2"):
        spread = {str(s): M.vendor_estimate(t, n, "hybrid", s).tolist() for s in range(30)}
    return dict(rows=json.loads(df.to_json(orient="records")), ginfo=ginfo, hybrid_raw=hyb.tolist(),
                hybrid_budget=budget, baseline_estimates_at_hybrid_budget=est, seed_spread=spread,
                validation=validation, oddshap_surrogate=surrogate, seconds=time.perf_counter() - t0,
                versions=F.versions(), written=F.now_iso())


def unit_methods(d: dict, root: str) -> None:
    fam, g = d["family"], d["game"]
    t, rec = table_for(fam, g, root)
    f = F.FAMILIES[fam]
    model = f["model"]
    if fam == "f2_image":
        prec = (rec.get("meta0") or {}).get("precision", "float32")
        model = "qwen3vl_2b_fp32" if prec == "float32" else "qwen3vl_2b_bf16"
    elif fam == "f2_text":                           # A23: float32 on the L40S
        prec = (rec.get("meta0") or {}).get("precision", "bfloat16")
        model = "qwen35_4b_fp32" if prec == "float32" else "qwen35_4b_bf16"
    out = methods_payload(t, f["n"], fam, g, f["dataset"], model, rec["sec_per_coalition"], rec)
    F.write_json_atomic(result_path(d["uid"], root), out)


def live_payload(t, n: int, g: int) -> dict:
    F.use_live()
    import checks_live as L
    from shapcub import theory
    t0 = time.perf_counter()
    budget = int(theory.n_evaluations("hybrid", n, seed=g))
    res = L.run_game(t, n, g, budget, [g + 1000 * j for j in range(3)])
    out = dict(res, seconds=time.perf_counter() - t0, budget=budget, live_hash=F.live_hash(),
               versions=F.versions(), written=F.now_iso())
    return json.loads(json.dumps(out, default=F._jsonable))


def unit_live(d: dict, root: str) -> None:
    fam, g = d["family"], d["game"]
    t, _ = table_for(fam, g, root)
    F.write_json_atomic(result_path(d["uid"], root), live_payload(t, F.FAMILIES[fam]["n"], g))


def unit_xcheck(d: dict, root: str) -> None:
    """V7: float32 re-scoring on the laptop (MPS) of 64 (image) / 256 (text) seeded coalitions."""
    import numpy as np
    import enumeration as EN
    fam, g = d["family"], d["game"]
    if fam not in ("f2_image", "f2_text"):
        raise KeyError(d["uid"])
    p0 = F.enum_path(fam, g, 0, root)
    if not os.path.exists(p0):
        raise Blocked(f"{p0} missing (the labels / padding of the GPU game are needed)")
    c0 = EN.load_chunk(p0)
    F.use_live()
    import f1_games as G1
    dev = G1.pick_device()
    n = F.FAMILIES[fam]["n"]
    if fam == "f2_image":
        gd = build_game(fam, g, device=dev, dtype="float32", labels=c0["game_labels"])
        if not np.array_equal(np.asarray(gd.arrays["labels"]), c0["game_labels"]):
            raise RuntimeError("label map differs from the GPU game's")
        masks = F.seeded_masks(F.SEED_V7, g, n, F.N_V7_IMAGE, interior=False)
    else:
        import f2_games as G2
        pc = os.path.join(root, "padding", f"{F.game_stem(fam, g)}.json")
        if not os.path.exists(pc):
            F.write_json_atomic(pc, c0["meta"]["padding"])
        gd = G2.f2_text_game(g, "float32", device=dev, pad_cache=pc)
        masks = F.seeded_masks(F.SEED_V7, g, n, F.N_V7_TEXT, interior=False)
    t0 = time.perf_counter()
    vals = EN.score_masks(gd.score, masks, n, sub=64)
    meta = dict(seconds=time.perf_counter() - t0, device=dev, precision="float32", versions=F.versions(),
                written=F.now_iso())
    F.write_npz_atomic(result_path(d["uid"], root), masks=masks, values=vals, meta=np.array(json.dumps(meta)))


def unit_v1(d: dict, root: str) -> None:
    import numpy as np
    import pandas as pd
    import methods as M
    C, _, E3 = M.modules()
    M.assert_oddshap_lightgbm()
    ds, model, inst = d["dataset"], d["model"], d["instance"]
    stem = E3.stem(ds, model, inst)
    path = E3.table_path(ds, model, inst)
    if not os.path.exists(path):
        raise Blocked(f"stored E3 table {stem} not found under the current E3 cache")
    t = np.load(path)
    n = E3.DATASETS_E3[ds]
    stored = pd.concat([c[(c.dataset == ds) & (c.model == model) & (c.instance == inst)] for c in
                        pd.read_csv(os.path.join(E3.results_root(), "all_rows.csv"), chunksize=200_000)])
    base = dict(dataset=ds, n=n, model=model, nominal_depth=E3.order_bound(model, n),
                realised_order=E3.order_bound(model, n), instance=inst, ground_truth="enumeration",
                n_active=int(stored.n_active.iloc[0]))
    df, _ = M.run_methods_on_table(t, n, base, inst,
                                   model_order=E3.POLY_DEGREE.get(model))
    key = ["method", "budget", "seed", "budget_tag"]
    a = df.set_index(key)
    b = stored.set_index(key)
    common = a.index.intersection(b.index)
    bad = []
    for k in common:
        ra, rb = a.loc[k], b.loc[k]
        sa, sb = str(ra.status), str(rb.status)
        if not (sa.startswith("ok") and sb.startswith("ok")):
            if sa.split(":")[0] != sb.split(":")[0] and not ("timeout" in sa + sb):
                bad.append(dict(key=list(map(str, k)), why=f"status {sa} vs {sb}"))
            continue
        if int(ra.n_distinct) != int(rb.n_distinct):
            bad.append(dict(key=list(map(str, k)), why=f"n_distinct {ra.n_distinct} vs {rb.n_distinct}"))
            continue
        x, y = float(ra.nmse), float(rb.nmse)
        if np.isfinite(x) or np.isfinite(y):
            rel = abs(x - y) / max(abs(y), 1e-300)
            if not (rel < F.TOL_V1 or (x < 1e-16 and y < 1e-16)):
                bad.append(dict(key=list(map(str, k)), why=f"nmse {x:.6e} vs {y:.6e} (rel {rel:.1e})"))
    out = dict(game=stem, rows_new=len(df), rows_stored=len(stored), rows_compared=len(common),
               missing_in_new=len(b.index.difference(a.index)), missing_in_stored=len(a.index.difference(b.index)),
               mismatches=bad[:50], n_mismatches=len(bad),
               ok=bool(len(bad) == 0 and len(common) == len(stored) == len(df)),
               written=F.now_iso())
    F.write_json_atomic(result_path(d["uid"], root), out)
    if not out["ok"]:
        raise RuntimeError(f"V1 failed on {stem}: {len(bad)} mismatches, compared {len(common)} of "
                           f"{len(stored)} stored / {len(df)} new rows")


def unit_v8(d: dict, root: str) -> None:
    import checks_live as L
    r = L.v8()
    F.write_json_atomic(result_path(d["uid"], root), dict(r, written=F.now_iso()))
    if not r["ok"]:
        raise RuntimeError(f"V8 failed: {r}")


BODIES = dict(enum=unit_enum, v6=unit_v6, v5img=unit_v5img, calib=unit_calib, methods=unit_methods,
              live=unit_live, xcheck=unit_xcheck, v1=unit_v1, v8=unit_v8)


def run_unit(uid: str, root: str = F.UNITS, force: bool = False) -> int:
    d = parse(uid)
    out = result_path(uid, root)
    if os.path.exists(out) and not force:
        print(f"{uid}: result exists, skipped")
        return 0
    t0 = time.time()
    try:
        BODIES[d["kind"]](d, root)
    except Blocked as b:
        print(f"{uid}: BLOCKED: {b}")
        return BLOCKED
    except Exception as e:  # noqa: BLE001
        tb = traceback.format_exc()
        F.write_json_atomic(out + ".FAILED.json", dict(unit=uid, error=f"{type(e).__name__}: {e}"[:2000],
                                                      traceback=tb[-4000:], written=F.now_iso()))
        print(tb, file=sys.stderr)
        return 1
    print(f"{uid}: done in {time.time() - t0:.1f} s")
    return 0


# =========================================================================== smoke
def smoke() -> int:
    """Synthetic inputs only (no instance, image or text of the experiment); under 2 minutes."""
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    cmd = [sys.executable, os.path.join(HERE, "smoke_f.py")]
    t0 = time.time()
    r = subprocess.run(cmd, env=env)
    print(f"smoke: exit {r.returncode} in {time.time() - t0:.0f} s")
    return r.returncode


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--list", action="store_true")
    g.add_argument("--manifest", action="store_true")
    g.add_argument("--unit")
    g.add_argument("--smoke", action="store_true")
    ap.add_argument("--where", choices=["laptop", "cluster"], default=None)
    a = ap.parse_args(argv)
    if a.unit or a.smoke:
        F.ensure_dyld()
    if a.list or a.manifest:
        for u in all_units():
            if a.where and u["where"] != a.where:
                continue
            if a.list:
                done = os.path.exists(os.path.join(F.ROOT, u["result"]))
                print(f"{u['unit']}\t{u['where']}\t{u['est_seconds']}\t{'done' if done else ''}")
            else:
                print(json.dumps(u))
        return 0
    if a.smoke:
        return smoke()
    return run_unit(a.unit)


if __name__ == "__main__":
    raise SystemExit(main())
