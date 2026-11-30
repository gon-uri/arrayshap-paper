"""Item S2: sensitivity of the hybrid's verdicts to the orthogonal array (library of pure-ish functions).

Reuses item B's ``spectrum_lib`` (pure
functions) and the formulas of ``experiments/rev/B_spectrum/addendum_flips.py``.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
B_DIR = os.path.join(REV, "B_spectrum")
if B_DIR not in sys.path:
    sys.path.insert(0, B_DIR)
import spectrum_lib as L  # noqa: E402  (puts experiments/ and experiments/vendor first on sys.path)

import numpy as np  # noqa: E402

EXP = L.EXP
ROOT = os.path.dirname(EXP)
RESULTS = os.path.join(HERE, "results")
UNITS_DIR = os.path.join(RESULTS, "units")
SMOKE_DIR = os.path.join(RESULTS, "smoke")
# Shifted rule: rerun units "<id>__shift" write here, so that
# nothing in results/ is overwritten.  Their rows carry, besides every unshifted field (unchanged), the efficiency
# gap of the hybrid (CubatureResult.efficiency_gap = sum(values) - (v(N) - v(empty))) and the error of the shifted
# values (CubatureResult.efficient_values() = values - gap/n).
RESULTS_SHIFT = os.path.join(HERE, "results_shift")
UNITS_SHIFT_DIR = os.path.join(RESULTS_SHIFT, "units")


def shift_fields(hat: np.ndarray, hat_sh: np.ndarray, gap: float, phi: np.ndarray, ns: float, small: int) -> dict:
    """Fields of the shifted rule for one draw: the gap, the shifted nmse computed directly from the library's
    efficient values, and two checks (the projection identity nmse_sh = nmse - gap^2/(n |phi|^2), and the gap
    against sum(hat) - sum(phi), both in units of |phi|^2 and |phi|)."""
    n = len(phi)
    nsd = max(ns, 1e-300)
    e, es = hat - phi, hat_sh - phi
    sq, sq_sh = float(e @ e), float(es @ es)
    nmse_sh = sq_sh / ns if not small else float("nan")
    return dict(gap=float(gap), gap_rel=float(abs(gap) / np.sqrt(nsd)),
                nmse_sh=nmse_sh, sqrt_nmse_sh=float(np.sqrt(nmse_sh)) if np.isfinite(nmse_sh) else float("nan"),
                shift_identity=float(abs(sq_sh - (sq - gap * gap / n)) / nsd),
                gap_minus_direct=float(abs(gap - (hat.sum() - phi.sum())) / np.sqrt(nsd)))
E2_TABLES = os.path.join(B_DIR, "results", "e2_tables")

SEED_S2 = 2026111402
SEED_DIAG_TAG = 7777
INSTANCES = list(range(30))
SMOKE_INSTANCE = 30
FLOOR = 1e-16
FLOOR_SENS = 1e-12
SMALL_NORM = 1e-12                  # as common.SMALL_NORM
N_BOOT = 2000
BATCH = 20_000                      # batch_size of the rule calls, as common.build_rule
TOL_GATE = 1e-9                     # draw 0 against the stored nmse (relative) ...
TOL_GATE_REL_ERR = 1e-12            # ... or the relative error sqrt(nmse) to 1e-12 (absolute, units of |phi|)
TOL_DIRECT = 1e-10                  # library against direct formula, in units of |phi|
D_T, K_M, D_INCLASS = 200, 20, 5
M_BLOCK = 5                         # random draws per part-M unit
L_DIAG = 4

E3_DATASETS = {"bike_sharing": 12, "adult_census": 14, "real_estate": 15, "breast_cancer": 16}
E2_SMALL = {"bike_sharing": 12, "forest_fires": 13, "adult_census": 14, "real_estate": 15}
E2_LARGE = {"breast_cancer": 30, "nhanesi": 79, "communities_and_crime": 101}
E3_OFF, E3_IN = ["mlp", "knn", "svm"], ["poly2", "poly3"]
E2_OFF, E2_IN = ["xgb6", "rf"], ["xgb2", "xgb3", "xgb4"]
IN_CLASS = set(E3_IN) | set(E2_IN)


# =========================================================================== settings
def settings() -> list[dict]:
    """All 55 settings (26 off-class, 29 in-class) with part, block and number of random draws."""
    out = []
    for ds, n in E3_DATASETS.items():
        for m in E3_OFF + E3_IN:
            out.append(dict(part="T", src="e3", block="e3", dataset=ds, n=n, model=m, in_class=m in IN_CLASS))
    for ds, n in E2_SMALL.items():
        for m in E2_OFF + E2_IN:
            out.append(dict(part="T", src="e2", block="e2_small", dataset=ds, n=n, model=m, in_class=m in IN_CLASS))
    for ds, n in E2_LARGE.items():
        for m in E2_OFF + E2_IN:
            out.append(dict(part="M", src="e2", block="e2_large", dataset=ds, n=n, model=m, in_class=m in IN_CLASS))
    for s in out:
        s["n_draws"] = D_INCLASS if s["in_class"] else (D_T if s["part"] == "T" else K_M)
        s["cls"] = model_class(s["src"], s["model"])
        s["key"] = f"{s['block']}__{s['dataset']}__{s['model']}"
    return out


def model_class(src: str, model: str) -> str:
    return f"E3 {model}" if src == "e3" else f"E2 {model}"


def setting_by(block: str, dataset: str, model: str) -> dict:
    for s in settings():
        if (s["block"], s["dataset"], s["model"]) == (block, dataset, model):
            return s
    raise KeyError((block, dataset, model))


# =========================================================================== draws
ARMS = ("flip", "cols")             # "cols" = column choice only, no flip


def draw_spec(n: int, d: int, i: int, arm: str = "flip") -> tuple[int, np.ndarray]:
    """(column seed, flip pattern) of draw d for instance i.  Draw 0 = the benchmark's array.

    arm "flip": random column choice and random flips.  arm "cols": the SAME
    column seed as arm "flip" in that draw, no flip, i.e. the library's own randomisation (``seed=``) of the
    rule as published; the two arms are paired draw by draw."""
    if arm not in ARMS:
        raise ValueError(arm)
    if d == 0:
        return int(i), np.zeros(n, dtype=bool)
    rng = np.random.default_rng([SEED_S2, n, d, i])
    col_seed = int(rng.integers(0, 2**32))
    flip = rng.integers(0, 2, size=n).astype(bool)
    if arm == "cols":
        flip = np.zeros(n, dtype=bool)
    return col_seed, flip


def array_key(A: np.ndarray) -> str:
    """Content hash of the array as a SET of coalitions (row order ignored): equal keys = the same rule."""
    import hashlib

    P = np.packbits(np.asarray(A, dtype=bool), axis=1)
    P = P[np.lexsort(P.T[::-1])]
    return hashlib.blake2b(P.tobytes() + f"{A.shape}".encode(), digest_size=8).hexdigest()


def strength_spot_check(A: np.ndarray, seed: int, n_sets: int = 200) -> bool:
    """Necessary condition for strength 5, cheap at any size: in n_sets random 5-column subsets every one of the
    32 level combinations occurs N/32 times.  Used where the library's exact check is unaffordable (n = 79, 101);
    strength itself follows from the construction (column subset of the strength-5 mother array, then a flip,
    which preserves all Hamming distances and hence the strength)."""
    A = np.asarray(A, dtype=bool)
    N, n = A.shape
    if N % 32:
        return False
    rng = np.random.default_rng([SEED_S2, 5, seed])
    w = np.array([1, 2, 4, 8, 16])
    for _ in range(n_sets):
        cols = rng.choice(n, size=5, replace=False)
        if not np.all(np.bincount(A[:, cols].astype(np.int64) @ w, minlength=32) == N // 32):
            return False
    return True


def diag_flips(n: int, i: int, L_: int = L_DIAG) -> np.ndarray:
    """(L, n) flip patterns of the additional diagnostic (column seed = instance)."""
    rng = np.random.default_rng([SEED_S2, SEED_DIAG_TAG, n, i])
    return rng.integers(0, 2, size=(L_, n)).astype(bool)


def make_array(n: int, col_seed: int, flip: np.ndarray) -> np.ndarray:
    """assign_columns(n, None, col_seed) with the flipped columns complemented (a new array)."""
    from shapcub import designs

    A = np.asarray(designs.assign_columns(n, None, col_seed), dtype=bool)
    return np.ascontiguousarray(A ^ np.asarray(flip, dtype=bool)[None, :])


def flip_hex(flip: np.ndarray) -> str:
    return hex(int(sum(1 << j for j, f in enumerate(np.asarray(flip, dtype=bool)) if f)))


# =========================================================================== environment
def check_frozen_library() -> str:
    import e3_blackbox as E3
    import shapcub

    vendor = os.path.join(EXP, "vendor")
    if not os.path.abspath(shapcub.__file__).startswith(vendor + os.sep):
        raise RuntimeError("shapcub is not imported from the frozen copy in experiments/vendor")
    sha = E3.vendor_sha256()
    if sha != E3.VENDOR_SHA256:
        raise RuntimeError(f"frozen shapcub hash {sha} != {E3.VENDOR_SHA256}")
    if not np.allclose(shapcub.rules._W_HYBRID, L.W_HYBRID, rtol=0, atol=1e-15):
        raise RuntimeError("hybrid weights of the library differ from spectrum_lib")
    return sha


def rel(path: str) -> str:
    return os.path.relpath(path, ROOT)


# =========================================================================== stored rows
def load_stored_hybrid(src: str, dataset: str | None = None) -> dict:
    """(dataset, model, instance) -> dict(nmse, budget, n_distinct, seed, small_norm) of the stored hybrid row."""
    import pandas as pd

    path = os.path.join(EXP, "results", src, "all_rows.csv")
    cols = ["dataset", "model", "instance", "method", "budget_tag", "budget", "n_distinct", "seed", "nmse",
            "small_norm", "status"]
    out = {}
    for chunk in pd.read_csv(path, usecols=cols, chunksize=200_000, low_memory=False):
        d = chunk[(chunk.method == "hybrid") & (chunk.budget_tag == "hybrid")]
        if dataset is not None:
            d = d[d.dataset == dataset]
        for r in d.itertuples(index=False):
            out[(r.dataset, r.model, int(r.instance))] = dict(
                nmse=float(r.nmse), budget=int(r.budget), n_distinct=int(r.n_distinct), seed=int(r.seed),
                small_norm=int(r.small_norm), status=str(r.status))
    return out


def stored_best(src: str):
    """paired.csv rows of the hybrid against the best baseline (as item B's analyze.stored_best)."""
    import pandas as pd

    p = pd.read_csv(os.path.join(EXP, "results", src, "paired.csv"))
    h = p[(p.rule == "hybrid") & p.is_best].copy()
    h["best"] = h.baseline.str.replace("best: ", "", regex=False)
    h["src"] = src
    return h


def best_per_instance(src: str, best) -> "object":
    """Per-instance nmse of the setting's best baseline at the hybrid's budget, seeds averaged
    (as item B's analyze.best_per_instance and e2_summarize.per_instance)."""
    import pandas as pd

    cols = ["dataset", "model", "instance", "method", "kind", "budget_tag", "nmse", "status"]
    d = pd.read_csv(os.path.join(EXP, "results", src, "all_rows.csv"), usecols=cols, low_memory=False)
    d = d[d.kind == "baseline"]
    d = d[d.status.astype(str).str.startswith("ok") & np.isfinite(d.nmse)]
    d = d.assign(budget_tag=d.budget_tag.astype(str).str.split("|")).explode("budget_tag")
    d = d[d.budget_tag == "hybrid"]
    key = best[["dataset", "model", "best"]].rename(columns={"best": "method"})
    d = d.merge(key, on=["dataset", "model", "method"])
    return d.groupby(["dataset", "model", "instance"], as_index=False).nmse.mean().rename(
        columns={"nmse": "nmse_best"})


def gate_ok(nmse: float, stored: dict | None, n_distinct: int) -> tuple[bool, float]:
    """Draw 0 against the stored row: (pass, relative difference).  No stored row -> (True, nan)."""
    if stored is None:
        return True, float("nan")
    s = stored["nmse"]
    if not np.isfinite(s) and not np.isfinite(nmse):
        rd, ok = 0.0, True
    elif nmse < FLOOR and s < FLOOR:
        rd, ok = 0.0, True
    else:
        rd = abs(nmse - s) / max(abs(s), 1e-300)
        ok = rd <= TOL_GATE or abs(np.sqrt(max(nmse, 0.0)) - np.sqrt(max(s, 0.0))) <= TOL_GATE_REL_ERR
    return bool(ok and int(stored["budget"]) == int(n_distinct)), float(rd)


# =========================================================================== flip expectation
def wht(a: np.ndarray, n: int) -> np.ndarray:
    """B[T] = sum_S chi_T(S) a[S], chi_j = 2 x_j - 1 (as addendum_flips.wht)."""
    a = np.array(a, dtype=np.float64, copy=True)
    for i in range(n):
        v = a.reshape(-1, 2, 1 << i)
        x0, x1 = v[:, 0, :].copy(), v[:, 1, :].copy()
        v[:, 0, :] = x0 + x1
        v[:, 1, :] = x1 - x0
    return a


def char_sums(A: np.ndarray) -> np.ndarray:
    """c_A(U) = N^-1 sum_{S in A} chi_U(S) for every U (index = bitmask)."""
    n = A.shape[1]
    rows = L.mask_index(A)
    return wht(np.bincount(rows, minlength=1 << n).astype(float), n) / len(A)


def abar_unnormalised(b2: np.ndarray, A: np.ndarray, masks: np.ndarray) -> float:
    """(256/225) sum_i sum_{T != {i}} beta_T^2 c_A(T xor {i})^2 (flip-invariant in A)."""
    n = A.shape[1]
    c2 = char_sums(A) ** 2
    tot = 0.0
    for i in range(n):
        bit = 1 << i
        tot += float(b2 @ c2[masks ^ bit]) - float(b2[bit] * c2[0])
    return (256.0 / 225.0) * tot


# =========================================================================== games
class TimedGame:
    """Accumulates the seconds spent evaluating the game and the number of coalitions asked for."""

    def __init__(self, game) -> None:
        self.game, self.n = game, game.n
        self.n_players = game.n
        self.seconds = 0.0
        self.n_evaluated = 0

    def __call__(self, coalitions):
        t0 = time.perf_counter()
        try:
            out = self.game(coalitions)
            self.n_evaluated += len(np.atleast_2d(coalitions))
            return out
        finally:
            self.seconds += time.perf_counter() - t0


def load_table_game(block: str, dataset: str, model: str, instance: int):
    """(table, exact phi (the benchmark's reference), source) of a part-T game."""
    import common as C
    import e3_blackbox as E3

    if block == "e3":
        n = E3_DATASETS[dataset]
        path = E3.table_path(dataset, model, instance)
        if instance < 30:
            t = np.load(path)
            source = "saved"
        else:                                       # smoke instance: enumerate from the model
            b = E3.load_bundle(dataset)
            f = E3.output_fn(b["models"][model], model, b["task"])
            x, bg = E3.game_rows(dataset, instance)
            t = E3.enumerate_table(f, x, bg, E3.ENUM_ROWS[model])
            source = "enumerated"
        phi = np.asarray(E3.shapley_direct(t, n), dtype=float)
    else:
        n = E2_SMALL[dataset]
        game, x, bg, b = C.make_game(dataset, model, instance)
        phi = np.asarray(C.path_exact(b["ensembles"][model], x, bg), dtype=float)
        path = os.path.join(E2_TABLES, f"{E3.stem(dataset, model, instance)}.npy")
        if instance < 30:
            t = np.load(path)
            source = "saved"
        else:
            t = np.empty(1 << n)
            for s in range(0, 1 << n, 4096):
                masks = np.arange(s, min(1 << n, s + 4096))
                t[s: s + len(masks)] = game(E3.coalition_bits(masks, n))
            source = "enumerated"
    if not (t.shape == (1 << n,) and t.dtype == np.float64 and np.isfinite(t).all()):
        raise ValueError(f"bad table {block} {dataset} {model} i{instance}")
    return t, phi, source


# =========================================================================== part T
def process_T(block: str, dataset: str, model: str, instance: int, draws: list[int], stored: dict | None,
              diag: bool, arms: tuple[str, ...] = ("flip",), shift: bool = False) -> dict:
    """All draws of one table game, for each arm in ``arms`` (draw 0, arm "bench", once).
    Returns dict(rows, diag, gate)."""
    import e3_blackbox as E3
    import shapcub

    t0 = time.perf_counter()
    t, phi, source = load_table_game(block, dataset, model, instance)
    n = len(phi)
    masks, pc = L.popcounts(n)
    m = L.moebius(t, n)
    c = L.per_order_components(m, n, pc)
    phi_tab = c.sum(0)
    Q = L.r_vector(L.r_hybrid, n) @ c
    bz = L.banzhaf_from_table(t, n)
    b2 = (wht(t, n) / (1 << n)) ** 2
    ns = float(phi @ phi)
    nsd = max(ns, 1e-300)
    small = int(ns < SMALL_NORM)
    q = float(Q @ Q / nsd)
    game = E3.LookupGame(t, n)
    base = dict(block=block, dataset=dataset, n=n, model=model, instance=instance, part="T",
                small_norm=small, exact_norm_sq=ns, q=q, phi_tab_minus_ref=float(np.abs(phi_tab - phi).max() / np.sqrt(nsd)))

    def one(A):
        res = shapcub.hybrid(game, n, array=A, seed=None, check_array=True, batch_size=BATCH)
        if res.params.get("array_checked") is not True:
            raise RuntimeError("the flipped array was not strength-checked")
        hat = np.asarray(res.values, dtype=float)
        mid = L.array_contrast(A, t[L.mask_index(A)])
        Arr = L.MID_HYBRID * (mid - bz)
        direct = phi_tab + Q + Arr
        if shift:
            return hat, Arr, direct, int(res.n_evaluations), (np.asarray(res.efficient_values(), dtype=float),
                                                               float(res.efficiency_gap))
        return hat, Arr, direct, int(res.n_evaluations)

    rows, gate = [], dict(ok=True, rel_diff=float("nan"))
    jobs = [(d, arm) for d in sorted(draws) for arm in (("bench",) if d == 0 else arms)]
    for d, arm in jobs:
        col_seed, flip = draw_spec(n, d, instance, "flip" if arm == "bench" else arm)
        A = make_array(n, col_seed, flip)
        hat, Arr, direct, nd, *sh = one(A)
        e = hat - phi
        sq = float(e @ e)
        nmse = sq / ns if not small else float("nan")
        abar = abar_unnormalised(b2, A, masks) / nsd
        r = dict(base, draw=d, arm=arm, col_seed=col_seed, flip=flip_hex(flip), array_key=array_key(A), nmse=nmse,
                 sqrt_nmse=float(np.sqrt(nmse)) if np.isfinite(nmse) else float("nan"), n_distinct=nd,
                 a=float(Arr @ Arr / nsd), x=float(2 * (Q @ Arr) / nsd), abar=abar,
                 lib_minus_direct=float(np.abs(hat - direct).max() / np.sqrt(nsd)))
        if shift:
            r.update(shift_fields(hat, sh[0][0], sh[0][1], phi, ns, small))
        if d == 0:
            ok, rd = gate_ok(nmse, stored, nd)
            gate = dict(ok=ok, rel_diff=rd, stored_nmse=None if stored is None else stored["nmse"], nmse=nmse,
                        n_distinct=nd, stored_budget=None if stored is None else stored["budget"])
            r["gate_rel_diff"] = rd
        rows.append(r)
    dg = []
    if diag:
        col_seed, _ = draw_spec(n, 0, instance)
        flips = diag_flips(n, instance)
        hat0, A0, *_ = one(make_array(n, col_seed, np.zeros(n, dtype=bool)))
        hats, idmax, Arrs = [], 0.0, []
        for f in flips:
            h, Ar, *_ = one(make_array(n, col_seed, f))
            hats.append(h)
            Arrs.append(Ar)
            idmax = max(idmax, float(np.abs((h - hat0) - (Ar - A0)).max() / np.sqrt(nsd)))
        r0 = next(r for r in rows if r["draw"] == 0) if 0 in draws else None
        dg.append(diag_record(base, np.array(hats), phi, nsd,
                              nmse0=r0["nmse"] if r0 else float("nan"), a0=r0["a"] if r0 else float("nan"),
                              abar0=r0["abar"] if r0 else float("nan"), identity_max=idmax))
    for r in rows:
        r["seconds_game"] = time.perf_counter() - t0
    return dict(rows=rows, diag=dg, gate=gate)


def diag_record(base: dict, hats: np.ndarray, phi: np.ndarray, nsd: float, nmse0: float, a0: float,
                abar0: float, identity_max: float) -> dict:
    out = dict(base, nmse0=nmse0, a0=a0, abar0=abar0, identity_max=identity_max)
    for Lk in (2, 4):
        h = hats[:Lk]
        s2 = float(np.sum(np.var(h, axis=0, ddof=1)))
        mean = h.mean(0)
        out[f"pred_L{Lk}"] = s2 / nsd
        out[f"pred_practical_L{Lk}"] = s2 / max(float(mean @ mean), 1e-300)
    return out


# =========================================================================== part M
def process_M(dataset: str, model: str, instance: int, draws: list[int], stored: dict | None, diag: bool,
              arm: str = "flip", shift: bool = False) -> dict:
    """All draws of one tree game (model calls), random draws of one arm.  Draw 0 (arm "bench") first (gate);
    returns dict(rows, diag, gate)."""
    import common as C
    import shapcub

    t0 = time.perf_counter()
    tree_game, x, bg, b = C.make_game(dataset, model, instance)
    n = tree_game.n
    ens = b["ensembles"][model]
    phi = np.asarray(C.path_exact(ens, x, bg), dtype=float)
    c = L.leaf_components(ens, x, bg)
    Q = L.r_vector(L.r_hybrid, n) @ c
    ns = float(phi @ phi)
    nsd = max(ns, 1e-300)
    small = int(ns < SMALL_NORM)
    leaf_check = float(np.abs(c.sum(0) - phi).max() / np.sqrt(nsd))
    tg = TimedGame(tree_game)
    cg = C.CountedGame(tg)
    t_setup = time.perf_counter() - t0
    base = dict(block="e2_large", dataset=dataset, n=n, model=model, instance=instance, part="M",
                small_norm=small, exact_norm_sq=ns, q=float(Q @ Q / nsd), leaf_check=leaf_check,
                seconds_setup=t_setup)

    def one(A, key):
        # exact strength check where the library can afford it (n = 30); a spot check of necessary conditions
        # everywhere (the n = 79, 101 arrays rely on the construction, see strength_spot_check)
        if not strength_spot_check(A, zlib.crc32(key.encode())):
            raise RuntimeError(f"array of {key} fails the strength-5 spot check")
        exact = n <= 30
        s0, e0 = tg.seconds, tg.n_evaluated
        t1 = time.perf_counter()
        res = shapcub.hybrid(cg, n, array=A, seed=None, check_array=exact, batch_size=BATCH)
        if exact and res.params.get("array_checked") is not True:
            raise RuntimeError(f"array of {key} was not strength-checked")
        hat = np.asarray(res.values, dtype=float)
        out = (hat, int(res.n_evaluations), tg.n_evaluated - e0, tg.seconds - s0, time.perf_counter() - t1)
        if shift:
            out += ((np.asarray(res.efficient_values(), dtype=float), float(res.efficiency_gap)),)
        return out

    rows, gate = [], dict(ok=True, rel_diff=float("nan"))
    order = sorted(set(draws) | {0})
    for d in order:
        a_ = "bench" if d == 0 else arm
        col_seed, flip = draw_spec(n, d, instance, "flip" if a_ == "bench" else a_)
        A = make_array(n, col_seed, flip)
        hat, nd, new_evals, msec, wsec, *sh = one(A, f"{dataset}-{instance}-{a_}-{d}")
        e = hat - phi
        nmse = float(e @ e) / ns if not small else float("nan")
        Arr = hat - phi - Q
        r = dict(base, draw=d, arm=a_, col_seed=col_seed, flip=flip_hex(flip), array_key=array_key(A), nmse=nmse,
                 sqrt_nmse=float(np.sqrt(nmse)) if np.isfinite(nmse) else float("nan"), n_distinct=nd,
                 a=float(Arr @ Arr / nsd), x=float(2 * (Q @ Arr) / nsd), abar=float("nan"),
                 lib_minus_direct=float("nan"), new_evaluations=new_evals, model_seconds=msec, wall_seconds=wsec)
        if shift:
            r.update(shift_fields(hat, sh[0][0], sh[0][1], phi, ns, small))
        if d == 0:
            ok, rd = gate_ok(nmse, stored, nd)
            gate = dict(ok=ok, rel_diff=rd, stored_nmse=None if stored is None else stored["nmse"], nmse=nmse,
                        n_distinct=nd, stored_budget=None if stored is None else stored["budget"])
            r["gate_rel_diff"] = rd
            if not ok:
                return dict(rows=[r], diag=[], gate=gate)
            r0 = r
        rows.append(r)
    dg = []
    if diag:
        col_seed, _ = draw_spec(n, 0, instance)
        hats = []
        for li, f in enumerate(diag_flips(n, instance)):
            h, *_ = one(make_array(n, col_seed, f), f"{dataset}-{instance}-diag-{li}")
            hats.append(h)
        dg.append(diag_record(base, np.array(hats), phi, nsd, nmse0=r0["nmse"], a0=r0["a"], abar0=float("nan"),
                              identity_max=float("nan")))
    rows = [r for r in rows if r["draw"] in set(draws) or r["draw"] == 0]
    for r in rows:
        r["seconds_game"] = time.perf_counter() - t0
    return dict(rows=rows, diag=dg, gate=gate)


# =========================================================================== statistics
def boot_median(x, rng, n_boot: int = N_BOOT):
    """(median, lo, hi): percentile bootstrap 95 % interval of the median (as e2_summarize.boot_median)."""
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


def boot_rng(key: str, d: int):
    return np.random.default_rng([zlib.crc32(key.encode()), d])


def log_ratio(nmse_base, nmse_rule, floor: float = FLOOR) -> np.ndarray:
    return np.log10(np.maximum(np.asarray(nmse_base, float), floor) / np.maximum(np.asarray(nmse_rule, float), floor))
