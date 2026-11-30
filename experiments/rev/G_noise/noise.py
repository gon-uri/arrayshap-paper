"""Item G: noise generator, noisy and cached games, level grid, blocks and units.

Light module (numpy and scipy only at import).  Paths are relative to this file.

Noise field: for a key built from (dataset, model, instance, draw,
replicate), ``z(S) = ndtri(((h >> 11) + 0.5) / 2^53)`` with ``h`` the little-endian uint64 of
``blake2b(packbits(S), key=key, digest_size=8)``.  z depends on the coalition only (not on the
method, the level or the order of evaluation), so all methods and levels of a draw see the same
field (common random numbers) and a level only rescales it.
"""
from __future__ import annotations

import hashlib
import os
import time

import numpy as np
from scipy.special import ndtri

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
EXPERIMENTS = os.path.dirname(REV)
ROOT = os.path.dirname(EXPERIMENTS)
RESULTS = os.path.join(HERE, "results")
UNITS_DIR = os.path.join(RESULTS, "units")
INPUTS = os.path.join(HERE, "inputs")

BLOCK_SEED = 20261114
TAU = [10.0 ** (-5 + k / 2) for k in range(13)]          # tau_k, k = 0..12
LEVELS = {"A": list(range(2, 13)), "B": list(range(0, 9)), "R": list(range(0, 9))}
DRAWS = {"A": 20, "B": 4, "R": 4}                         # rules and light baselines
HEAVY_DRAWS = 1

E3_DATASETS = {"bike_sharing": 12, "adult_census": 14, "real_estate": 15, "breast_cancer": 16}
E3_MODELS = ["poly2", "poly3", "mlp", "knn", "svm"]
E2_DATASETS = {"breast_cancer": 30, "nhanesi": 79, "communities_and_crime": 101}
B_MODELS = ["xgb2", "xgb6", "rf"]
R_MODELS = ["xgb6", "rf"]
N_INSTANCES = 30
A_BLOCK = 10          # instances per block-A unit
B_BLOCK = 3           # instances per block-B / block-R unit

# rev pool at n >= 79, light members
LARGE_EXTRA = ["SVARM"]
POOL_LABEL_LARGE = "E2 pool plus SVARM (without OddSHAP-eta5 and kADD-SHAP-3)"
POOL_LABEL_SMALL = "E2 pool"
HEAVY = {30: {"kADDSHAP-3", "PolySHAP-3"},
         79: {"OddSHAP", "OddSHAP-eta", "kADDSHAP-2-unpaired", "SVARM"},
         101: {"OddSHAP", "OddSHAP-eta", "kADDSHAP-2-unpaired", "SVARM"}}
RULES_ONLY_SMALL = {"hermite(3,2)", "simpson_oa"}          # block B/R: only for n <= 30
C_UNIFORM = 2000
C_B = (1, 20, 100)

VENDOR_SHA256 = "af742c1644a51ec9"
E3_CACHE_KEY = "678b605124"


# =========================================================================== noise field
def noise_key(dataset: str, model: str, instance: int, draw: int, replicate: int = 0) -> bytes:
    s = f"G_noise|{BLOCK_SEED}|{dataset}|{model}|{instance}|{draw}|{replicate}"
    return hashlib.sha256(s.encode()).digest()[:32]


def packed_keys(coalitions) -> list[bytes]:
    c = np.atleast_2d(np.asarray(coalitions, dtype=bool))
    return [r.tobytes() for r in np.packbits(c, axis=1)]


def hash_uniform_bits(key: bytes, keys: list[bytes]) -> np.ndarray:
    """uint64 hash of every packed coalition."""
    blake = hashlib.blake2b
    raw = b"".join(blake(k, key=key, digest_size=8).digest() for k in keys)
    return np.frombuffer(raw, dtype="<u8").astype(np.uint64)


U_MAX = float(np.nextafter(1.0, 0.0))


def z_from_hash(h: np.ndarray) -> np.ndarray:
    """ndtri(((h >> 11) + 0.5) / 2^53).  In float64, (2^53 - 1) + 0.5 rounds to 2^53, so the top
    value would give u = 1 and z = inf; u is therefore capped at the largest double below 1 (this
    changes only hashes with h >> 11 >= 2^53 - 1, probability 2^-52)."""
    u = ((h >> np.uint64(11)).astype(np.float64) + 0.5) / float(2 ** 53)
    return ndtri(np.minimum(u, U_MAX))


def hash_normal(key: bytes, coalitions) -> np.ndarray:
    """Standard normal z(S) for boolean coalitions (m, n)."""
    return z_from_hash(hash_uniform_bits(key, packed_keys(coalitions)))


class NoiseField:
    """z(S) of one key, cached by packed coalition (a draw is used at many levels and by many
    methods, so every coalition is hashed once per draw)."""

    def __init__(self, key: bytes) -> None:
        self.key = key
        self.cache: dict[bytes, float] = {}

    def z_keys(self, keys: list[bytes]) -> np.ndarray:
        cache = self.cache
        new = [k for k in dict.fromkeys(keys) if k not in cache]
        if new:
            cache.update(zip(new, z_from_hash(hash_uniform_bits(self.key, new)).tolist()))
        return np.fromiter((cache[k] for k in keys), dtype=np.float64, count=len(keys))

    def __call__(self, coalitions) -> np.ndarray:
        return self.z_keys(packed_keys(coalitions))


# =========================================================================== games
class CachedGame:
    """Noise-free values cached by packed coalition (tree games: each distinct coalition is
    evaluated from the trees once per unit).  ``seconds`` = time spent in the base game."""

    def __init__(self, base) -> None:
        self.base = base
        self.n = self.n_players = base.n
        self.cache: dict[bytes, float] = {}
        self.seconds = 0.0
        self.n_evaluated = 0

    def values_keys(self, c: np.ndarray, keys: list[bytes]) -> np.ndarray:
        cache = self.cache
        pos: dict[bytes, int] = {}
        for i, k in enumerate(keys):
            if k not in cache and k not in pos:
                pos[k] = i
        if pos:
            t0 = time.perf_counter()
            vals = np.asarray(self.base(c[list(pos.values())]), dtype=np.float64)
            self.seconds += time.perf_counter() - t0
            self.n_evaluated += len(pos)
            cache.update(zip(pos.keys(), vals.tolist()))
        return np.fromiter((cache[k] for k in keys), dtype=np.float64, count=len(keys))

    def __call__(self, coalitions) -> np.ndarray:
        c = np.atleast_2d(np.asarray(coalitions, dtype=bool))
        return self.values_keys(c, packed_keys(c))


class NoisyGame:
    """v(S) + sigma * z(S).  ``fields`` is a list of NoiseField (replicates 0..r-1); coalitions
    whose size is in ``replicate_sizes`` carry the mean of the r replicates, every other
    coalition replicate 0 only.  With sigma = 0 the base values are returned unchanged.

    ``seconds`` accumulates the time spent here (base values and noise): the value-function time
    of a call, reported separately from the estimator's own time."""

    def __init__(self, base, sigma: float, fields: list[NoiseField], replicate_sizes=None) -> None:
        self.base = base
        self.n = self.n_players = base.n
        self.sigma = float(sigma)
        self.fields = list(fields)
        self.rep_sizes = set(replicate_sizes or ())
        self.seconds = 0.0

    def z(self, c: np.ndarray, keys: list[bytes]) -> np.ndarray:
        z = self.fields[0].z_keys(keys)
        if self.rep_sizes and len(self.fields) > 1:
            sel = np.isin(c.sum(1), list(self.rep_sizes))
            if sel.any():
                sk = [k for k, s in zip(keys, sel) if s]
                z[sel] = np.mean([f.z_keys(sk) for f in self.fields], axis=0)
        return z

    def __call__(self, coalitions) -> np.ndarray:
        t0 = time.perf_counter()
        c = np.atleast_2d(np.asarray(coalitions, dtype=bool))
        keys = packed_keys(c)
        if isinstance(self.base, CachedGame):
            v = self.base.values_keys(c, keys)
        else:
            v = np.asarray(self.base(c), dtype=np.float64)
        if self.sigma != 0.0:
            v = v + self.sigma * self.z(c, keys)
        self.seconds += time.perf_counter() - t0
        return v


def z_effective(fields: list[NoiseField], coalitions, replicate_sizes=None) -> np.ndarray:
    """The z that NoisyGame adds (for the identity check V3)."""
    g = NoisyGame(_Zero(np.asarray(coalitions).shape[1]), 1.0, fields, replicate_sizes)
    return g(coalitions)


class _Zero:
    def __init__(self, n: int) -> None:
        self.n = n

    def __call__(self, c):
        return np.zeros(len(np.atleast_2d(c)))


# =========================================================================== blocks and units
def replication_factor(n: int, m: int) -> int:
    """r = 1 + floor(0.1 m / (2n + 2))."""
    return 1 + (m // 10) // (2 * n + 2)


def rep_sizes(n: int) -> set[int]:
    return {0, 1, n - 1, n}


def units() -> list[dict]:
    """All 239 units, in a fixed order.  Each: id, block, source (e2/e3), dataset, n, model,
    instances, mem_gb, est_seconds, where, tier."""
    out = []
    a_sec = {12: 600, 14: 650, 15: 700, 16: 750}          # measured (load ~200)
    for ds, n in E3_DATASETS.items():
        for model in E3_MODELS:
            for b in range(N_INSTANCES // A_BLOCK):
                out.append(dict(id=f"A__{ds}__{model}__b{b}", block="A", source="e3", dataset=ds, n=n, model=model,
                                instances=list(range(b * A_BLOCK, (b + 1) * A_BLOCK)), mem_gb=2.0,
                                est_seconds=a_sec[n], where="laptop", tier=3))
    b_sec = {30: 1450, 79: 4300, 101: 7500}          # laptop-based; n = 79 tau = 0 measured
    for ds, n in E2_DATASETS.items():
        for model in B_MODELS:
            for b in range(N_INSTANCES // B_BLOCK):
                out.append(dict(id=f"B__{ds}__{model}__b{b}", block="B", source="e2", dataset=ds, n=n, model=model,
                                instances=list(range(b * B_BLOCK, (b + 1) * B_BLOCK)),
                                mem_gb=3.0 if n <= 30 else 8.0, est_seconds=b_sec[n], where="cluster", tier=3))
    for ds, n in E3_DATASETS.items():
        for model in E3_MODELS:
            out.append(dict(id=f"C__e3__{ds}__{model}", block="C", source="e3", dataset=ds, n=n, model=model,
                            instances=list(range(N_INSTANCES)), mem_gb=3.0, est_seconds=60, where="laptop", tier=3))
    c_sec = {30: 100, 79: 150, 101: 250}
    for ds, n in E2_DATASETS.items():
        for model in B_MODELS:
            out.append(dict(id=f"C__e2__{ds}__{model}", block="C", source="e2", dataset=ds, n=n, model=model,
                            instances=list(range(N_INSTANCES)), mem_gb=3.0, est_seconds=c_sec[n], where="laptop",
                            tier=3))
    r_sec = {30: 1600, 79: 4700, 101: 8200}
    for ds, n in E2_DATASETS.items():
        for model in R_MODELS:
            for b in range(N_INSTANCES // B_BLOCK):
                out.append(dict(id=f"R__{ds}__{model}__b{b}", block="R", source="e2", dataset=ds, n=n, model=model,
                                instances=list(range(b * B_BLOCK, (b + 1) * B_BLOCK)),
                                mem_gb=3.0 if n <= 30 else 8.0, est_seconds=r_sec[n], where="cluster", tier=6))
    return out


def unit_by_id(uid: str) -> dict:
    for u in units():
        if u["id"] == uid:
            return u
    raise KeyError(f"unknown unit {uid!r} (see run_units.py --list)")


def result_path(uid: str, out_dir: str | None = None) -> str:
    return os.path.join(out_dir or UNITS_DIR, f"{uid}.csv")


def rel_to_root(path: str) -> str:
    return os.path.relpath(path, ROOT)
