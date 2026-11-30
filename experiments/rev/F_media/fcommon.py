"""Item F: shared constants, paths, unit naming and atomic file helpers (no heavy imports).

Every path is resolved from this file's location: ``HERE`` is ``experiments/rev/F_media``, ``EXP`` the
``experiments`` folder, ``ROOT`` the project root (or, on the cluster, the root of the synced mirror,
which has the same layout for the parts it holds).

Two copies of the library exist and never meet in one process:
* the LIVE library (``ROOT/shapcub``) defines the games (media layer) and gives the library check;
* the FROZEN copy (``experiments/vendor/shapcub``) computes every estimate (methods loop).
``use_live()`` / ``use_vendor()`` put the right one first on ``sys.path`` and check where it came from.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(os.path.dirname(HERE))
ROOT = os.path.dirname(EXP)
VENDOR = os.path.join(EXP, "vendor")
LIVE = ROOT
DATA = os.path.join(HERE, "data")
RESULTS = os.path.join(HERE, "results")
UNITS = os.path.join(RESULTS, "units")
SMOKE = os.path.join(RESULTS, "smoke")          # never read by collect/analyze
PHOTOS = os.path.join(DATA, "photos")
TEXTS_JSON = os.path.join(HERE, "f2_texts.json")

# ------------------------------------------------------------------ families
N_GAMES_F1 = 30
FAMILIES = {
    "f1_text": dict(n=14, dataset="imdb_sentences", model="distilbert_sst2", games=N_GAMES_F1, chunks=1,
                    device="laptop", precision="float32"),
    "f1_image": dict(n=16, dataset="imagenette", model="vit_b32_384", games=N_GAMES_F1, chunks=4,
                     device="gpu", precision="float32"),
    "f2_image": dict(n=16, dataset="s8_photos", model="qwen3vl_2b_fp32", games=6, chunks=4,
                     device="gpu", precision="float32"),
    "f2_text": dict(n=16, dataset="f2_texts", model="qwen35_4b_bf16", games=3, chunks=4,
                    device="gpu", precision="bfloat16"),
}
FAMILY_LABEL = {"f1_text": "F1-text", "f1_image": "F1-image", "f2_image": "F2-image", "f2_text": "F2-text"}
FAMILY_INDEX = {"f1_text": 0, "f1_image": 1, "f2_image": 2, "f2_text": 3}

# model ids and the revisions fixed (hub API; the local caches hold the same revisions)
MODEL_IDS = {
    "distilbert_sst2": ("distilbert/distilbert-base-uncased-finetuned-sst-2-english",
                        "714eb0fa89d2f80546fda750413ed43d93601a13"),
    "vit_b32_384": ("google/vit-base-patch32-384", "d285164d04ed60526ea1b462ba8cc7afbe53a31b"),
    "qwen3vl_2b": ("Qwen/Qwen3-VL-2B-Instruct", "89644892e4d85e24eaac8bacfd4f463576704203"),
    "qwen35_4b": ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"),
}
IMDB = ("stanfordnlp/imdb", "e6281661ce1c48d982bc483cf8a173c1bbeb5d31", "plain_text/test-00000-of-00001.parquet")
IMAGENETTE_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"

# F2 games (instance numbering) and the priority order
F2_IMAGE_GAMES = [("cats_ehrenbach", "count"), ("cats_ehrenbach", "yes"), ("cats_chair", "count"),
                  ("cats_chair", "yes"), ("staffordshire_dogs", "count"), ("staffordshire_dogs", "yes")]
F2_TEXT_GAMES = ["T1_chain", "T2_override", "T3_majority"]
PRIORITY = [("f2_image", 0), ("f2_text", 0), ("f2_image", 1), ("f2_text", 1), ("f2_image", 2), ("f2_text", 2),
            ("f2_image", 3), ("f2_image", 4), ("f2_image", 5)]
F2_CAP_HOURS = 22.0
F2_MARGIN = 1.10

# batch sizes (fixed; recorded per unit)
BATCH = {"f1_text": 32, "f1_image": 64, "f2_image": 8, "f2_text": 16}
SUB = 2048                                       # coalitions handed to the game per call inside a chunk

# seeds and sizes
SEED_V6, N_V6 = 20261114, 512
SEED_V7, N_V7_TEXT, N_V7_IMAGE = 20261115, 256, 64
SEED_CALIB, N_CALIB, N_CALIB_BF16 = 20261116, 1024, 256
N_PROBES = 8
TOL_ANCHOR_FP32 = 1e-5                            # V3 / V4 absolute (fp32 games)
TOL_V2 = 1e-10                                    # E3 thresholds (refusal above 1e-6)
TOL_V5 = 1e-12                                    # live = vendor hybrid, relative
TOL_V1 = 1e-9                                     # nmse relative difference


# ------------------------------------------------------------------ unit names
def game_stem(family: str, game: int) -> str:
    return f"{family}__g{game:02d}"


def chunk_range(family: str, chunk: int) -> tuple[int, int]:
    f = FAMILIES[family]
    N = 1 << f["n"]
    size = N // f["chunks"]
    return chunk * size, (chunk + 1) * size


def enum_path(family: str, game: int, chunk: int, root: str = UNITS) -> str:
    return os.path.join(root, "enum", f"{game_stem(family, game)}__c{chunk}.npz")


# ------------------------------------------------------------------ macOS: LightGBM / xgboost need libomp
def ensure_dyld() -> None:
    """On macOS, LightGBM (OddSHAP's surrogate) and xgboost find libomp only through
    DYLD_LIBRARY_PATH pointing at scikit-learn's bundled copy; launchers such as caffeinate strip DYLD_*
    variables, so the process re-executes itself once with it set (as e2_regime_map.ensure_environment)."""
    if sys.platform != "darwin" or not sys.argv or sys.argv[0] in ("-c", ""):
        return
    import sysconfig
    d = os.path.join(sysconfig.get_paths()["purelib"], "sklearn", ".dylibs")
    if not os.path.isdir(d) or d in os.environ.get("DYLD_LIBRARY_PATH", "").split(os.pathsep):
        return
    os.environ["DYLD_LIBRARY_PATH"] = d + (os.pathsep + os.environ["DYLD_LIBRARY_PATH"]
                                           if os.environ.get("DYLD_LIBRARY_PATH") else "")
    if os.environ.get("F_REEXEC") != "1":
        os.environ["F_REEXEC"] = "1"
        os.execv(sys.executable, [sys.executable] + sys.argv)


# ------------------------------------------------------------------ library selection
def _drop_shapcub_modules() -> None:
    for k in [k for k in sys.modules if k == "shapcub" or k.startswith("shapcub.")]:
        del sys.modules[k]


def use_live():
    """Import and return the LIVE shapcub (project root first on sys.path)."""
    for p in (VENDOR,):
        while p in sys.path:
            sys.path.remove(p)
    if LIVE in sys.path:
        sys.path.remove(LIVE)
    sys.path.insert(0, LIVE)
    _drop_shapcub_modules()
    import shapcub
    if not os.path.abspath(shapcub.__file__).startswith(os.path.join(LIVE, "shapcub") + os.sep):
        raise RuntimeError(f"live shapcub expected under {LIVE}, imported from {shapcub.__file__}")
    return shapcub


def use_vendor():
    """Put experiments/vendor and experiments first on sys.path; import and return the FROZEN shapcub."""
    for p in (VENDOR, EXP):
        while p in sys.path:
            sys.path.remove(p)
    sys.path.insert(0, EXP)
    sys.path.insert(0, VENDOR)
    _drop_shapcub_modules()
    import shapcub
    if not os.path.abspath(shapcub.__file__).startswith(os.path.join(VENDOR, "shapcub") + os.sep):
        raise RuntimeError(f"frozen shapcub expected under {VENDOR}, imported from {shapcub.__file__}")
    return shapcub


def tree_hash(folder: str) -> str:
    """sha256 over (file name, content) of the *.py files of a package folder, sorted (E3 recipe)."""
    h = hashlib.sha256()
    for f in sorted(os.listdir(folder)):
        if f.endswith(".py"):
            h.update(f.encode() + b"\0")
            with open(os.path.join(folder, f), "rb") as fh:
                h.update(fh.read())
    return h.hexdigest()[:16]


def live_hash() -> str:
    return tree_hash(os.path.join(LIVE, "shapcub"))


def code_hash() -> str:
    h = hashlib.sha256()
    for f in sorted(os.listdir(HERE)):
        if f.endswith(".py") or f == "f2_texts.json":
            h.update(f.encode() + b"\0")
            with open(os.path.join(HERE, f), "rb") as fh:
                h.update(fh.read())
    return h.hexdigest()[:16]


# ------------------------------------------------------------------ atomic files
def _tmp(path: str) -> str:
    return f"{path}.tmp{os.getpid()}"


def write_text_atomic(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = _tmp(path)
    with open(tmp, "w") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def write_json_atomic(path: str, obj) -> None:
    write_text_atomic(path, json.dumps(obj, indent=1, sort_keys=True, default=_jsonable) + "\n")


def _jsonable(o):
    import numpy as np
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o).__name__)


def write_npz_atomic(path: str, **arrays) -> None:
    import numpy as np
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = _tmp(path) + ".npz"
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def write_csv_atomic(path: str, df) -> None:
    write_text_atomic(path, df.to_csv(index=False))


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


# ------------------------------------------------------------------ coalitions
def bits(masks, n: int):
    """Boolean coalitions (m, n) of integer masks, bit i <-> player i (as E3.coalition_bits)."""
    import numpy as np
    return ((np.asarray(masks, dtype=np.int64)[:, None] >> np.arange(n)) & 1).astype(bool)


def masks_of(coal):
    import numpy as np
    c = np.atleast_2d(np.asarray(coal, dtype=bool))
    return (c.astype(np.int64) << np.arange(c.shape[1])).sum(1)


def seeded_masks(seed, game_key: int, n: int, k: int, interior: bool = True):
    """k distinct seeded coalition masks (interior: neither empty nor full)."""
    import numpy as np
    rng = np.random.default_rng([seed, game_key])
    lo, hi = (1, (1 << n) - 1) if interior else (0, 1 << n)
    return np.sort(rng.choice(np.arange(lo, hi), k, replace=False)).astype(np.int64)


def probe_masks(family: str, game: int, n: int):
    """Empty, full and N_PROBES seeded interior coalitions (as E3.probe_masks)."""
    import zlib

    import numpy as np
    rng = np.random.default_rng([zlib.crc32(game_stem(family, game).encode()), 991])
    inner = rng.choice(np.arange(1, (1 << n) - 1), N_PROBES, replace=False)
    return np.concatenate([[0, (1 << n) - 1], np.sort(inner)]).astype(np.int64)


def versions() -> dict:
    out = {"python": sys.version.split()[0]}
    for m in ("numpy", "torch", "transformers", "scipy", "skimage", "PIL", "tokenizers", "huggingface_hub",
              "shapiq", "pandas", "lightgbm"):
        mod = sys.modules.get(m)                 # only what this process loaded (no import here)
        if mod is not None:
            out[m] = getattr(mod, "__version__", "?")
    return out
