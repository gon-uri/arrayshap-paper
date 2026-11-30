"""Item Y: paths, the fresh instance lists, the fixity checks and the loading of item F's modules.

Item F's code is imported, never copied and never modified. F's modules are loaded from their own
folder under their own names (``run_units``, ``analyze``, ``collect``, ...), so that the many other
modules of the same names on ``sys.path`` (items S2, B, ...) can never be picked up by mistake.
Every Y path below lives in ``experiments/rev/Y_fresh_media``; nothing here writes into item F.

Instance numbers:
    Y-text   30..59  the IMDb test sentences (ranks 16-30 within each label)
    Y-image  30..89  Imagenette-320 validation, positions 4..9 of each class folder (sorted names);
                     instance = 30 + 6 * class position + (position - 4)
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
FDIR = os.path.join(REV, "F_media")
RSHIFT = os.path.join(REV, "R_shift")

if FDIR in sys.path:
    sys.path.remove(FDIR)
sys.path.insert(0, FDIR)
import fcommon as F  # noqa: E402

if not os.path.abspath(F.__file__).startswith(FDIR + os.sep):
    raise RuntimeError(f"fcommon imported from {F.__file__}, expected item F's")

ROOT = F.ROOT
RESULTS = os.path.join(HERE, "results")
UNITS = os.path.join(RESULTS, "units")
DATA = os.path.join(HERE, "data")
INPUTS = os.path.join(HERE, "inputs")
SMOKE = os.path.join(RESULTS, "smoke")              # never read by collect/analyze of the experiment
ANALYSIS = os.path.join(RESULTS, "analysis")
IMAGE_DIR = os.path.join(DATA, "imagenette")
TEXT_CSV = os.path.join(RESULTS, "y_text_instances.csv")
IMAGE_CSV = os.path.join(RESULTS, "y_image_instances.csv")
POSITIONS_CSV = os.path.join(RESULTS, "selection", "imagenette_val_positions_1_9.csv")
ARCHIVE_JSON = os.path.join(RESULTS, "selection", "imagenette_archive_y.json")
SELECTION_LOG = os.path.join(RESULTS, "selection", "selection_log.txt")
G0_REFS = os.path.join(INPUTS, "g0_refs.npz")
FROZEN = os.path.join(HERE, "FROZEN.json")

# ------------------------------------------------------------------ the design
TEXT_INSTANCES = list(range(30, 60))
IMAGE_PER_CLASS = 6                                   # positions 4..9 (1-based) of each class folder
IMAGE_FIRST_POS = 4
IMAGE_POSITIONS = list(range(IMAGE_FIRST_POS, IMAGE_FIRST_POS + IMAGE_PER_CLASS))
N_CLASSES = 10
IMAGE_INSTANCES = list(range(30, 30 + N_CLASSES * IMAGE_PER_CLASS))
INSTANCES = {"f1_text": TEXT_INSTANCES, "f1_image": IMAGE_INSTANCES}
FAMILIES = ("f1_image", "f1_text")
COMPLETE_MIN = {"f1_text": 25, "f1_image": 50}       # below: the family's verdict is flagged "incomplete"
ARCHIVE_SHA256 = "569b4497c98db6dd29f335d1f109cf315fe127053cedf69010d047f0188e158c"
ARCHIVE_BYTES = 341663724
F_IMAGE_CSV = os.path.join(F.RESULTS, "f1_image_instances.csv")
F_TEXT_CSV = os.path.join(F.RESULTS, "f1_text_instances.csv")
REF_IMAGE_CSV = os.path.join(INPUTS, "f1_image_instances.csv")   # byte copy of F_IMAGE_CSV (unit g0refs); used on the cluster
G0_TEXT_GAMES = (0, 29)
G0_IMAGE_GAME = 0
G0_SEED, G0_N = 20261118, 64                         # 64 seeded interior coalitions per G0 game

#: (instance, IMDb test row, label, rank within label, first 12 hex of sha256(sentence))
FRESH_TEXT = [
    (30, 20824, 1, 16, "594b320097eb"), (31, 17793, 1, 17, "985b38f18d87"), (32, 8056, 0, 16, "5a4bf89e5cfc"),
    (33, 18234, 1, 18, "920ef55daec6"), (34, 3889, 0, 17, "d92c023a2e15"), (35, 13741, 1, 19, "5ec64b390df2"),
    (36, 21949, 1, 20, "fe1b9b3db962"), (37, 14253, 1, 21, "bcbef909a98c"), (38, 10534, 0, 18, "a1de4bf0c954"),
    (39, 2791, 0, 19, "f8d8167c8814"), (40, 5171, 0, 20, "30b461e7de23"), (41, 700, 0, 21, "c6e3e7574d88"),
    (42, 2551, 0, 22, "efe1a76da6bb"), (43, 9202, 0, 23, "36d36ee775d1"), (44, 12908, 1, 22, "d3eff206f283"),
    (45, 12047, 0, 24, "98b089b8e31d"), (46, 16502, 1, 23, "18320bc4f826"), (47, 5646, 0, 25, "22363aefc848"),
    (48, 1495, 0, 26, "93031fbf74b2"), (49, 24753, 1, 24, "4dabbf2afe38"), (50, 9439, 0, 27, "ac9568e30192"),
    (51, 20066, 1, 25, "3a5631a27fdd"), (52, 13451, 1, 26, "3e896260c7f7"), (53, 2597, 0, 28, "e3b04f99807e"),
    (54, 10484, 0, 29, "9778eb298f71"), (55, 10934, 0, 30, "68087a797884"), (56, 21441, 1, 27, "20be63bb8b14"),
    (57, 14112, 1, 28, "2f00adef9569"), (58, 14418, 1, 29, "3e84e8f909cf"), (59, 12622, 1, 30, "ffeb4e1c0be3"),
]

# the comparator item F selected on its first 30 (secondary S2)
F_SELECTED = {"f1_image": "RegressionMSR", "f1_text": "OddSHAP-eta5"}

def image_instance_number(class_pos: int, position: int) -> int:
    """class_pos 0..9, position 4..9 (1-based within the sorted class folder)."""
    if not (0 <= class_pos < N_CLASSES and position in IMAGE_POSITIONS):
        raise ValueError((class_pos, position))
    return 30 + IMAGE_PER_CLASS * class_pos + (position - IMAGE_FIRST_POS)


def class_of_image_instance(g: int) -> int:
    return (g - 30) // IMAGE_PER_CLASS


# ------------------------------------------------------------------ item F's modules
def load_f(name: str, sub: str = ""):
    """Item F's module ``name`` (from ``F_media/<sub>``), registered as ``sys.modules[name]``."""
    folder = os.path.join(FDIR, sub) if sub else FDIR
    path = os.path.join(folder, f"{name}.py")
    m = sys.modules.get(name)
    if m is not None and os.path.abspath(getattr(m, "__file__", "") or "") == os.path.abspath(path):
        return m
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def f_modules() -> None:
    """Pin F's modules under their plain names (F's code imports them by these names)."""
    for name in ("enumeration", "f1_games", "methods", "checks_live", "run_units", "select_f1", "collect", "analyze"):
        load_f(name)


def analyze_shift():
    """F's re-scoring with the shift (``F_media/results_shift/analyze_shift.py``), imported, not run."""
    f_modules()
    return load_f("analyze_shift", "results_shift")


# ------------------------------------------------------------------ hashing and small files
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha12(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def rel(path: str) -> str:
    return os.path.relpath(path, ROOT)


def log_line(path: str, msg: str) -> None:
    """Append one line and fsync (the selection record must be on disk before the first model call)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as fh:
        fh.write(f"{F.now_iso()} {msg}\n")
        fh.flush()
        os.fsync(fh.fileno())


# ------------------------------------------------------------------ fresh inputs
def text_instance(g: int, csv: str = TEXT_CSV) -> str:
    import pandas as pd
    d = pd.read_csv(csv)
    row = d[d.instance == g]
    if len(row) != 1:
        raise KeyError(f"instance {g} not in {rel(csv)}")
    s = str(row.sentence.iloc[0])
    want = {i: h for i, _, _, _, h in FRESH_TEXT}
    if g in want and sha12(s) != want[g]:
        raise ValueError(f"sentence of instance {g} does not match the fixed list (hash {sha12(s)} != {want[g]})")
    return s


def image_instance(g: int, csv: str = IMAGE_CSV, data: str = IMAGE_DIR) -> str:
    """Path of the photograph of instance g, after checking its sha256 against the selection record."""
    import pandas as pd
    d = pd.read_csv(csv)
    row = d[d.instance == g]
    if len(row) != 1:
        raise KeyError(f"instance {g} not in {rel(csv)}")
    p = os.path.join(data, str(row.relpath.iloc[0]))
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    if sha256_file(p) != str(row.sha256.iloc[0]):
        raise ValueError(f"{rel(p)}: sha256 differs from the selection record")
    return p


