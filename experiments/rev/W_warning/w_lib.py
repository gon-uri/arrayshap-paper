"""Item W: the library's warning against the error (definitions).

The CURRENT library (``shapcub/`` at the project root) is imported, never the frozen copy in
``experiments/vendor``: only the current package has the checks.  ``experiments/`` is put on the
path after the root, for ``common.make_game`` (which imports shapcub only inside functions that are
not used here).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
EXP = os.path.dirname(REV)
ROOT = os.path.dirname(EXP)
sys.path[:] = [p for p in sys.path if os.path.basename(p.rstrip(os.sep)) != "vendor"]
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if EXP not in sys.path:
    sys.path.insert(1, EXP)

import numpy as np  # noqa: E402

RESULTS = os.path.join(HERE, "results")
UNITS = os.path.join(RESULTS, "units")
E3_TABLES = os.path.join(EXP, "results", "e3", "cache", "678b605124", "tables")
E2_TABLES = os.path.join(REV, "B_spectrum", "results", "e2_tables")
E2_ROWS = os.path.join(EXP, "results", "e2", "all_rows.csv")
E3_ROWS = os.path.join(EXP, "results", "e3", "all_rows.csv")
J_ROWS = os.path.join(REV, "J_controlled_games", "results", "all_rows.csv")
F_CALIB = os.path.join(REV, "F_media", "results", "check_calibration.csv")
F_ADJ = os.path.join(REV, "F_media", "results", "adjusted_vs_raw.csv")
F_LIVE = os.path.join(REV, "F_media", "results", "units", "live")
B_DECOMP = os.path.join(REV, "B_spectrum", "results", "decomp.csv")

E3_N = {"adult_census": 14, "bike_sharing": 12, "breast_cancer": 16, "real_estate": 15}
E3_MODELS = ["knn", "mlp", "poly2", "poly3", "svm"]
E2_SMALL = {"adult_census": 14, "bike_sharing": 12, "forest_fires": 13, "real_estate": 15}
E2_LARGE = {"breast_cancer": 30, "nhanesi": 79, "communities_and_crime": 101}
E2_MODELS = ["rf", "xgb2", "xgb3", "xgb4", "xgb6"]
IN_CLASS = {"poly2", "poly3", "xgb2", "xgb3", "xgb4"}
INSTANCES = range(30)
BIT_D1, BIT_D2 = 2, 4                                      # shapcub._types._BITS


def rel(path: str) -> str:
    return os.path.relpath(path, ROOT)


# --------------------------------------------------------------------------- games
class LookupGame:
    """v(S) from a table of all 2^n values (bit i of the index = feature i)."""

    def __init__(self, table: np.ndarray, n: int) -> None:
        self.table, self.n = np.asarray(table, dtype=np.float64), n
        self._w = (1 << np.arange(n)).astype(np.int64)

    def __call__(self, coalitions) -> np.ndarray:
        c = np.atleast_2d(np.asarray(coalitions, dtype=bool))
        return self.table[c.astype(np.int64) @ self._w]


def stem(dataset: str, model: str, instance: int) -> str:
    return f"{dataset}__{model}__i{instance:03d}"


def load_game(block: str, dataset: str, model: str, instance: int):
    """(game, n, background_rows) of one benchmark game; tables for e3 and e2s, the tree game for e2l."""
    if block == "e3":
        n = E3_N[dataset]
        return LookupGame(np.load(os.path.join(E3_TABLES, stem(dataset, model, instance) + ".npy")), n), n, 1
    if block == "e2s":
        n = E2_SMALL[dataset]
        return LookupGame(np.load(os.path.join(E2_TABLES, stem(dataset, model, instance) + ".npy")), n), n, 1
    if block == "e2l":
        import common as C                                  # experiments/common.py

        game, x, bg, _ = C.make_game(dataset, model, instance)
        return game, game.n, len(bg)
    raise ValueError(block)


# --------------------------------------------------------------------------- the library's check
def library_check(game, n: int, seed: int, background_rows: int = 1) -> dict:
    """The current library's verdict record for the hybrid (explain_game, float64 output)."""
    import shapcub

    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e = shapcub.explain_game(game, n, method="hybrid", seed=seed, background_rows=background_rows)
    d = e.diagnostics
    out = {k: float(d[k]) for k in ("gap", "R", "C", "F", "floor_G", "floor_R", "floor_C", "floor_F", "s_end",
                                     "delta", "s_raw")}
    raw = np.asarray(e.raw_values, dtype=float)
    out.update(fired=int(d["fired"]), status=str(e.verdict.status), n_eval=int(e.n_evaluations),
               raw_norm=float(np.sqrt(np.sum(raw ** 2))), seconds=time.perf_counter() - t0,
               library=os.path.relpath(os.path.dirname(os.path.abspath(shapcub.__file__)), ROOT))
    return out


# --------------------------------------------------------------------------- statistics
def check_statistic(gap, R, floor_G, floor_R):
    """s = max(|gap| / G, (8/15) max|R| / F_R); warned iff s > 1 (vectorised)."""
    gap, R = np.abs(np.asarray(gap, float)), np.abs(np.asarray(R, float))
    with np.errstate(divide="ignore", invalid="ignore"):
        s1 = gap / np.asarray(floor_G, float)
        s2 = (8.0 / 15.0) * R / np.asarray(floor_R, float)
    return np.fmax(s1, s2), s1, s2


def gap_lower_bound(gap, n, exact_norm_sq):
    """Cauchy-Schwarz: ||phi_raw - phi|| >= |gap| / sqrt(n); as a relative error (divided by ||phi||)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.abs(np.asarray(gap, float)) / np.sqrt(np.asarray(n, float) * np.asarray(exact_norm_sq, float))


def spearman(x, y) -> float:
    from scipy.stats import spearmanr

    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return float("nan")
    return float(spearmanr(x[ok], y[ok]).statistic)


def spearman_ci(x, y, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    rho = spearman(x, y)
    if not np.isfinite(rho):
        return rho, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    m = len(x)
    bs = [spearman(x[i], y[i]) for i in (rng.integers(0, m, m) for _ in range(n_boot))]
    bs = np.asarray([b for b in bs if np.isfinite(b)])
    return rho, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def two_by_two(warned, err, thr: float) -> dict:
    """Counts and rates of warned (bool) against err > thr."""
    warned, big = np.asarray(warned, bool), np.asarray(err, float) > thr
    tp, fn = int((warned & big).sum()), int((~warned & big).sum())
    fp, tn = int((warned & ~big).sum()), int((~warned & ~big).sum())
    return dict(err_above_warned=tp, err_above_unwarned=fn, err_below_warned=fp, err_below_unwarned=tn,
                sensitivity=tp / (tp + fn) if tp + fn else float("nan"),
                specificity=tn / (tn + fp) if tn + fp else float("nan"))
