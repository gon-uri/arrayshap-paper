"""Item P: pair indices on the tabular black-box games (functions).

The LIVE library (project root ``shapcub``) gives the hybrid's pair quantities, as in item F
(``F_media/checks_live.py``); shapiq 1.8.0 gives the comparators; exact pair indices come from the
saved E3 tables. No model is called.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import warnings  # noqa: E402
import zlib  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
EXP = os.path.dirname(REV)
ROOT = os.path.dirname(EXP)
VENDOR = os.path.join(EXP, "vendor")
RESULTS = os.path.join(HERE, "results")
UNITS = os.path.join(RESULTS, "units")
SMOKE = os.path.join(RESULTS, "smoke")

DATASETS = {"bike_sharing": 12, "adult_census": 14, "real_estate": 15, "breast_cancer": 16}
OFF, IN = ["mlp", "knn", "svm"], ["poly2", "poly3"]
MODELS = OFF + IN
INSTANCES = list(range(30))
SEEDS_J = (0, 1000, 2000)                    # comparator seeds: instance + these
PAIR_ESTIMATORS = ("KernelSHAPIQ", "SVARMIQ", "PermutationSamplingSII")
LIB_QUANTITIES = ("pair_index", "simpson_raw", "trapezoid_raw")
NEGLIGIBLE_PAIRS = 1e-12                     # sum I^2 < this * sum phi^2: pair error undefined
EXACT_TOL = 1e-20                            # pair nmse at most this: "exact" (polynomial controls)
GATE_REL = 1e-9
GATE_ABS_REL_ERR = 1e-12
FLOOR, FLOOR_SENS = 1e-16, 1e-12
N_BOOT = 2000


def rel(path: str) -> str:
    return os.path.relpath(path, ROOT)


# =========================================================================== imports
def _drop_shapcub():
    for k in [k for k in sys.modules if k == "shapcub" or k.startswith("shapcub.")]:
        del sys.modules[k]


def use_live():
    """Import and return the LIVE shapcub (project root first on sys.path), checked by location."""
    while VENDOR in sys.path:
        sys.path.remove(VENDOR)
    while ROOT in sys.path:
        sys.path.remove(ROOT)
    sys.path.insert(0, ROOT)
    mod = sys.modules.get("shapcub")
    if mod is None or not os.path.abspath(mod.__file__).startswith(os.path.join(ROOT, "shapcub") + os.sep):
        _drop_shapcub()
        import shapcub  # noqa: F401
    import shapcub
    if not os.path.abspath(shapcub.__file__).startswith(os.path.join(ROOT, "shapcub") + os.sep):
        raise RuntimeError("live shapcub expected under the project root")
    return shapcub


def tree_hash(folder: str) -> str:
    """As F_media.fcommon.tree_hash: sha256 over sorted *.py names and contents, first 16 hex."""
    h = hashlib.sha256()
    for f in sorted(os.listdir(folder)):
        if f.endswith(".py"):
            h.update(f.encode() + b"\0")
            with open(os.path.join(folder, f), "rb") as fh:
                h.update(fh.read())
    return h.hexdigest()[:16]


def e3():
    if EXP not in sys.path:
        sys.path.append(EXP)
    import e3_blackbox as E3
    use_live()                                   # e3_blackbox puts experiments/ first; keep ROOT first
    return E3


# =========================================================================== exact quantities
def moebius(t: np.ndarray, n: int) -> np.ndarray:
    a = np.asarray(t, dtype=np.float64).copy()
    for i in range(n):
        v = a.reshape(-1, 2, 1 << i)
        v[:, 1, :] -= v[:, 0, :]
    return a


def popcount(n: int) -> np.ndarray:
    masks = np.arange(1 << n, dtype=np.int64)
    pc = np.zeros(1 << n, dtype=np.int64)
    for i in range(n):
        pc += (masks >> i) & 1
    return pc


def exact_pairs(t: np.ndarray, n: int) -> np.ndarray:
    """(n, n) symmetric pairwise Shapley interaction index, zero diagonal: sum_{T > ij} m(T) / (|T| - 1)."""
    m = moebius(t, n)
    pc = popcount(n)
    masks = np.arange(1 << n, dtype=np.int64)
    w = np.where(pc >= 2, m / np.maximum(pc - 1, 1), 0.0)
    out = np.zeros((n, n))
    for i in range(n):
        si = ((masks >> i) & 1) == 1
        for j in range(i + 1, n):
            out[i, j] = out[j, i] = float(np.sum(w[si & (((masks >> j) & 1) == 1)]))
    return out


def exact_values(t: np.ndarray, n: int) -> np.ndarray:
    m = moebius(t, n)
    pc = popcount(n)
    masks = np.arange(1 << n, dtype=np.int64)
    w = np.where(pc >= 1, m / np.maximum(pc, 1), 0.0)
    return np.array([float(np.sum(w[((masks >> i) & 1) == 1])) for i in range(n)])


def upper(M: np.ndarray) -> np.ndarray:
    return np.asarray(M)[np.triu_indices(M.shape[0], 1)]


# =========================================================================== estimators
class Lookup:
    """A game served from a table; bit i of the row index = player i. Counts requested rows."""

    def __init__(self, t, n):
        self.t, self.n = np.asarray(t, dtype=np.float64), n
        self.w = (1 << np.arange(n)).astype(np.int64)
        self.calls = 0
        self.seen: set[int] = set()

    def __call__(self, c):
        c = np.atleast_2d(np.asarray(c, dtype=bool))
        idx = c.astype(np.int64) @ self.w
        self.calls += len(c)
        self.seen.update(int(k) for k in idx)
        return self.t[idx]


def library_pairs(t: np.ndarray, n: int, instance: int) -> dict:
    shapcub = use_live()
    g = Lookup(t, n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e = shapcub.explain_game(g, n, method="hybrid", seed=instance)
    raw = e.pair_index_raw or {}
    return dict(pair_index=np.asarray(e.pair_index, dtype=float),
                simpson_raw=np.asarray(raw["simpson"], dtype=float),
                trapezoid_raw=np.asarray(raw["trapezoid"], dtype=float),
                pair_index_rule=str(e.pair_index_rule), raw_values=np.asarray(e.raw_values, dtype=float),
                n_evaluations=int(e.n_evaluations), distinct_seen=len(g.seen),
                status=str(e.verdict.status), headline=str(e.verdict.headline))


def pairs_of(iv, n) -> np.ndarray:
    out = np.zeros((n, n))
    for T, idx in iv.interaction_lookup.items():
        if len(T) == 2:
            i, j = T
            out[i, j] = out[j, i] = float(iv.values[idx])
    return out


def shapiq_pairs(t: np.ndarray, n: int, budget: int, seed: int, name: str) -> tuple[np.ndarray, int, int]:
    """(pair matrix, rows requested, distinct coalitions requested), as F's checks_live.shapiq_pairs."""
    from shapiq.approximator import KernelSHAPIQ, PermutationSamplingSII, SVARMIQ
    cls = dict(KernelSHAPIQ=KernelSHAPIQ, SVARMIQ=SVARMIQ, PermutationSamplingSII=PermutationSamplingSII)[name]
    g = Lookup(t, n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        iv = cls(n, max_order=2, index="SII", random_state=seed).approximate(int(budget), g)
    return pairs_of(iv, n), g.calls, len(g.seen)


def pair_metrics(est: np.ndarray, exact: np.ndarray, phi_sq: float, top: int = 5) -> dict:
    e, x = upper(est), upper(exact)
    order_x = np.argsort(-np.abs(x), kind="stable")
    order_e = np.argsort(-np.abs(e), kind="stable")
    rank_of_top = int(np.nonzero(order_e == order_x[0])[0][0]) + 1
    nrm = float(np.sum(x ** 2))
    sq = float(np.sum((e - x) ** 2))
    return dict(top5_overlap=int(len(set(order_x[:top]) & set(order_e[:top]))), rank_exact_top_pair=rank_of_top,
                pair_sq_err=sq, pair_nmse=sq / nrm if nrm > 0 else float("nan"),
                pair_err_in_values=sq / phi_sq if phi_sq > 0 else float("nan"))


# =========================================================================== one game
def run_game(t: np.ndarray, n: int, instance: int, seeds=None, phi_ref: np.ndarray | None = None) -> dict:
    """Every pair estimate of one game with its metrics, the exact quantities and the gate inputs."""
    from shapcub import theory
    use_live()
    budget = int(theory.n_evaluations("hybrid", n, seed=instance))
    ex = exact_pairs(t, n)
    phi = exact_values(t, n) if phi_ref is None else np.asarray(phi_ref, dtype=float)
    phi_sq = float(phi @ phi)
    pair_sq = float(np.sum(upper(ex) ** 2))
    lib = library_pairs(t, n, instance)
    rows = []
    for q in LIB_QUANTITIES:
        rows.append(dict(estimator=q, seed=instance, calls=lib["n_evaluations"], distinct=lib["distinct_seen"],
                         **pair_metrics(lib[q], ex, phi_sq)))
    seeds = [instance + j for j in SEEDS_J] if seeds is None else seeds
    for name in PAIR_ESTIMATORS:
        for s in seeds:
            try:
                P, calls, distinct = shapiq_pairs(t, n, budget, s, name)
                rows.append(dict(estimator=name, seed=int(s), calls=calls, distinct=distinct,
                                 **pair_metrics(P, ex, phi_sq)))
            except Exception as err:  # noqa: BLE001
                rows.append(dict(estimator=name, seed=int(s), error=f"{type(err).__name__}: {err}"[:200]))
    d = lib["raw_values"] - phi
    vals_sq_err = float(d @ d)
    return dict(instance=instance, n=n, budget=budget, n_evaluations=lib["n_evaluations"],
                pair_index_rule=lib["pair_index_rule"], status=lib["status"], headline=lib["headline"],
                phi_sq=phi_sq, pair_sq=pair_sq, pair_share=pair_sq / phi_sq if phi_sq > 0 else float("nan"),
                negligible_pairs=bool(pair_sq < NEGLIGIBLE_PAIRS * phi_sq),
                hybrid_values_sq_err=vals_sq_err, hybrid_values_nmse=vals_sq_err / phi_sq if phi_sq > 0 else float("nan"),
                exact_top_pair=[int(a) for a in np.unravel_index(int(np.argmax(np.abs(np.triu(ex, 1)))), ex.shape)],
                estimates=rows)


def gate_ok(nmse: float, stored_nmse: float) -> tuple[bool, float]:
    rd = abs(nmse - stored_nmse) / max(abs(stored_nmse), 1e-300)
    ok = rd <= GATE_REL or abs(np.sqrt(max(nmse, 0)) - np.sqrt(max(stored_nmse, 0))) <= GATE_ABS_REL_ERR
    return bool(ok), float(rd)


# =========================================================================== I/O
def write_json_atomic(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    with os.fdopen(fd, "w") as fh:
        json.dump(obj, fh, default=_jsonable)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    raise TypeError(type(x))


# =========================================================================== statistics
def log_ratio(base, rule, floor: float = FLOOR) -> np.ndarray:
    return np.log10(np.maximum(np.asarray(base, float), floor) / np.maximum(np.asarray(rule, float), floor))


def boot_median(x, rng, n_boot: int = N_BOOT):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    med = float(np.median(x))
    if len(x) < 3:
        return med, np.nan, np.nan
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    lo, hi = np.percentile(np.median(x[idx], axis=1), [2.5, 97.5])
    return med, float(lo), float(hi)


def verdict(lo: float, hi: float) -> str:
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "undefined"
    if lo > 0:
        return "better"
    if hi < 0:
        return "worse"
    return "not distinguished"


def boot_rng(key: str):
    return np.random.default_rng([zlib.crc32(key.encode()), 20261114])
