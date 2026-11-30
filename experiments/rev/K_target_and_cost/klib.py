"""Item K library: per-row exact Shapley values, the K1a statistics, estimator calls that report
the error against both the explained game and the target ``train_full``, and cost records.

Nothing here writes
outside this item's folder; the harness (``experiments/common.py``, ``e3_blackbox.py``) and the
frozen library (``experiments/vendor``) are imported read-only through ``shared/_paths.py``.

Notation: ``Phi`` is the (N, n) matrix of exact Shapley values of the single-row games
v_b(S) = f(x_S, b_notS), one row per training row b; phi(B) = mean of the rows of B;
phi_N = mean of all rows (target ``train_full``).
"""
from __future__ import annotations

import os
import sys
import time
from math import factorial

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
EXP = os.path.dirname(REV)
ROOT = os.path.dirname(EXP)
if REV not in sys.path:
    sys.path.insert(0, REV)
import shared._paths  # noqa: E402,F401  (experiments/vendor first, then experiments/)

import common as C  # noqa: E402

RESULTS = os.path.join(HERE, "results")
UNITS_DIR = os.path.join(RESULTS, "units")

# --------------------------------------------------------------------------- fixed settings
INSTANCES = list(range(30))
SMOKE_INSTANCE = 30                     # outside the 30 test instances
SEED_MC = 20261114                      # K1a draws without replacement
SEED_DRAW = 20261115                    # K1c draws with replacement
SMOKE_SEED_TAG = 99                     # prefix of every smoke-only draw seed
B_GRID = (20, 100, 500, 2000)           # plus N
R_MC = 200
K1B_B = (100, 500)
K1B_INSTANCES = list(range(10))
K1C_DRAWS = 3
FLOOR = 1e-16
FLOOR_SENS = 1e-12
TAUS = (1e-2, 1e-4, 1e-6)
TOL_PHI = 1e-10                         # Phi mean vs stored / reference phi (relative L2)
TOL_TABLE = 1e-12                       # mean of per-row tables vs cached E3 table (relative)
TOL_ROW_EFF = 1e-9                      # per-row efficiency (relative to the output scale)
K1_TIMEOUT = 900.0
K2_TIMEOUT = 3600.0
MAX_REFUSED = 3

E2_DATASETS = dict(C.DATASETS)          # 8 data sets, n = 8 .. 101
E2_MODELS = list(C.MODELS)
E3_DATASETS = {"bike_sharing": 12, "adult_census": 14, "real_estate": 15, "breast_cancer": 16}
E3_ENUM_MODELS = ["poly2", "poly3", "mlp", "knn"]
SVM_DATASETS = {"breast_cancer": 30, "nhanesi": 79, "communities_and_crime": 101}

E3_REF_CACHE = "678b605124"             # the E3 cache key


# =========================================================================== helpers
def lower_median(x) -> float:
    """The (m/2)-th smallest of m finite values (m even), the middle one (m odd)."""
    x = np.sort(np.asarray(x, dtype=float)[np.isfinite(np.asarray(x, dtype=float))])
    if len(x) == 0:
        return float("nan")
    return float(x[(len(x) - 1) // 2])


def boot_lower_median(x, rng, n_boot: int = 2000):
    """(lower median, lo, hi): percentile bootstrap of the lower median."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    med = lower_median(x)
    if len(x) < 3:
        return med, np.nan, np.nan
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    srt = np.sort(x[idx], axis=1)
    meds = srt[:, (len(x) - 1) // 2]
    lo, hi = np.percentile(meds, [2.5, 97.5])
    return med, float(lo), float(hi)


def rel_l2(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def paper_bg_index(dataset: str, instance: int, n_train: int) -> np.ndarray:
    """Indices into Xtr of the paper's 20 background rows (C.make_game / E3.game_rows)."""
    rng = np.random.default_rng([C.SEED_BG, C.crc(dataset), instance])
    return rng.choice(n_train, C.N_BG, replace=False)


def mc_draws(dataset: str, instance: int, B: int, N: int, R: int = R_MC, smoke: bool = False) -> list:
    """K1a: R draws of B row indices without replacement (shared by all models of a data set)."""
    key = [SMOKE_SEED_TAG] if smoke else []
    rng = np.random.default_rng(key + [SEED_MC, C.crc(dataset), instance, B])
    return [rng.choice(N, B, replace=False) for _ in range(R)]


def k1c_draw(dataset: str, instance: int, B: int, draw: int, N: int, smoke: bool = False) -> np.ndarray:
    """K1c: B row indices WITH replacement (common random numbers across policies with equal B)."""
    key = [SMOKE_SEED_TAG] if smoke else []
    rng = np.random.default_rng(key + [SEED_DRAW, C.crc(dataset), instance, B, draw])
    return rng.integers(0, N, B)


def counts_of(idx, N: int) -> np.ndarray:
    return np.bincount(np.asarray(idx, dtype=np.int64), minlength=N).astype(np.float64)


def host_label() -> str:
    """Machine label (never a user name or a path)."""
    lab = os.environ.get("REV_HOST_LABEL")
    if lab:
        return lab
    import platform

    h = platform.node().lower()
    if "cpu-03" in h or "cpu03" in h:
        return "cluster-cpu03"
    if "cpu-04" in h or "cpu04" in h:
        return "cluster-cpu04"
    if "cpu-05" in h or "cpu05" in h:
        return "cluster-cpu05"
    if sys.platform == "darwin":
        return "laptop-m1pro"
    return "other-linux"


def blas_threads() -> int:
    try:
        from threadpoolctl import threadpool_info

        info = threadpool_info()
        return int(max((d.get("num_threads", 1) for d in info), default=1))
    except Exception:  # noqa: BLE001
        return -1


# =========================================================================== exact per-row values
def tree_phi_rows(ens: dict, x, rows) -> np.ndarray:
    """Row-resolved ``C.path_exact``: Phi[b] = exact Shapley values of the single-row game of
    background row b (the same leaf decomposition, accumulated per row instead of averaged)."""
    x = np.asarray(x, dtype=np.float32).astype(np.float64)
    bg = np.atleast_2d(np.asarray(rows, dtype=np.float32)).astype(np.float64)
    n, nb, rule = len(x), len(bg), ens["left_rule"]
    paths = [(val, path) for t in ens["trees"] for val, path in C._leaf_paths(t)]
    kmax = max(len(p) for _, p in paths) + 1
    wpos = np.zeros((kmax + 1, kmax + 1))
    wneg = np.zeros((kmax + 1, kmax + 1))
    for r in range(kmax + 1):
        for f in range(kmax + 1 - r):
            if r >= 1:
                wpos[r, f] = factorial(r - 1) * factorial(f) / factorial(r + f)
            if f >= 1:
                wneg[r, f] = factorial(r) * factorial(f - 1) / factorial(r + f)
    Phi = np.zeros((nb, n))
    for val, path in paths:
        if val == 0.0 or not path:
            continue
        feats = sorted({p[0] for p in path})
        pos = {f: k for k, f in enumerate(feats)}
        okx = np.ones(len(feats), dtype=bool)
        okb = np.ones((nb, len(feats)), dtype=bool)
        for f, thr, went_left in path:
            okx[pos[f]] &= bool(C._goes_left(x[f], thr, rule)) == went_left
            okb[:, pos[f]] &= C._goes_left(bg[:, f], thr, rule) == went_left
        alive = ~((~okx[None, :]) & (~okb)).any(1)
        if not alive.any():
            continue
        ia = np.nonzero(alive)[0]
        R = okx[None, :] & ~okb[ia]
        F = (~okx[None, :]) & okb[ia]
        r, f = R.sum(1), F.sum(1)
        contrib = R * wpos[r, f][:, None] - F * wneg[r, f][:, None]
        Phi[np.ix_(ia, feats)] += val * contrib
    return ens["scale"] * Phi


_W_CACHE: dict = {}


def shapley_matrix(n: int) -> np.ndarray:
    """W (2^n, n) with phi = table @ W (index = coalition mask, bit i <-> player i); the weights of
    ``E3.shapley_direct``."""
    if n in _W_CACHE:
        return _W_CACHE[n]
    masks = np.arange(1 << n, dtype=np.int64)
    pc = np.zeros(1 << n, dtype=np.int64)
    for i in range(n):
        pc += (masks >> i) & 1
    fn = factorial(n)
    wplus = np.array([factorial(s - 1) * factorial(n - s) / fn if s >= 1 else 0.0 for s in range(n + 1)])
    wminus = np.array([factorial(s) * factorial(n - s - 1) / fn if s < n else 0.0 for s in range(n + 1)])
    W = np.empty((1 << n, n))
    for i in range(n):
        inside = ((masks >> i) & 1) == 1
        W[:, i] = np.where(inside, wplus[pc], -wminus[pc])
    _W_CACHE[n] = W
    return W


def enum_tables(f, x, rows, rows_per_call: int) -> np.ndarray:
    """(len(rows), 2^n) table of every single-row game: T[b, S] = f(x_S, b_notS) (float64, the
    semantics of ``E3.value_of`` with one background row)."""
    x = np.asarray(x, dtype=np.float64)
    rows = np.atleast_2d(np.asarray(rows, dtype=np.float64))
    n = len(x)
    M = 1 << n
    masks = np.arange(M, dtype=np.int64)
    coal = ((masks[:, None] >> np.arange(n)) & 1).astype(bool)
    T = np.empty((len(rows), M))
    if rows_per_call >= M:
        per = max(1, rows_per_call // M)
        for s in range(0, len(rows), per):
            r = rows[s: s + per]
            Z = np.where(coal[None, :, :], x[None, None, :], r[:, None, :]).reshape(-1, n)
            T[s: s + len(r)] = np.asarray(f(Z), dtype=np.float64).reshape(len(r), M)
    else:
        for b in range(len(rows)):
            for s in range(0, M, rows_per_call):
                c = coal[s: s + rows_per_call]
                Z = np.where(c, x[None, :], rows[b][None, :])
                T[b, s: s + len(c)] = np.asarray(f(Z), dtype=np.float64)
    return T


# =========================================================================== K1a statistics
def k1a_instance(Phi: np.ndarray, paper_idx, dataset: str, instance: int, smoke: bool = False,
                 b_grid=B_GRID, R: int = R_MC) -> tuple[dict, list[dict]]:
    """Per-instance K1a record and Monte Carlo rows (one per B).  Everything is relative to
    ||phi_N||^2 (target train_full)."""
    N, n = Phi.shape
    phiN = Phi.mean(0)
    nn = float(phiN @ phiN)
    rec = dict(N=N, n=n, phiN_norm_sq=nn, small_norm=int(nn < C.SMALL_NORM))
    if nn < C.SMALL_NORM:
        return rec, []
    dev = ((Phi - phiN) ** 2).sum(1) / nn
    s2 = float(dev.mean())
    s2u = s2 * N / (N - 1)
    F = s2 / N
    phi20 = Phi[np.asarray(paper_idx)].mean(0)
    rec.update(s2=s2, s2_unb=s2u, F=F, nmse_paper20=float(((phi20 - phiN) ** 2).sum() / nn),
               exp_nmse20=s2 * (N - 20) / (20 * (N - 1)))
    for tau in TAUS:
        rec[f"Bstar_{tau:.0e}"] = s2 * N / (tau * (N - 1) + s2)
        rec[f"Bstar_iid_{tau:.0e}"] = s2u / tau if tau > F else np.nan
        rec[f"tau_above_floor_{tau:.0e}"] = int(tau > F)
    rows = []
    for B in [b for b in b_grid if b < N] + [N]:
        analytic = s2 * (N - B) / (B * (N - 1))
        row = dict(B=B, analytic=analytic, analytic_two_draw=2 * analytic, analytic_iid=s2u / B)
        if B == N:
            row.update(mc_mean=0.0, mc_median=0.0, mc_p90=0.0, mc_se=0.0, mc_agree=1, two_mean=0.0,
                       two_median=0.0, two_p90=0.0, mc_deterministic=1)
        else:
            draws = mc_draws(dataset, instance, B, N, R, smoke)
            est = np.stack([Phi[d].mean(0) for d in draws])
            nm = ((est - phiN) ** 2).sum(1) / nn
            two = ((est[0::2] - est[1::2]) ** 2).sum(1) / nn
            se = float(nm.std(ddof=1) / np.sqrt(len(nm)))
            row.update(mc_mean=float(nm.mean()), mc_median=float(np.median(nm)),
                       mc_p90=float(np.percentile(nm, 90)), mc_se=se,
                       mc_agree=int(abs(nm.mean() - analytic) <= 3 * se + 1e-300),
                       two_mean=float(two.mean()), two_median=float(np.median(two)),
                       two_p90=float(np.percentile(two, 90)), mc_deterministic=0)
        rows.append(row)
    return rec, rows


def derived_ratios(rec: dict, nmse_hyb: float) -> dict:
    """R20, R20_paper, B_match: ratios of separately measured errors, never sums."""
    out = dict(nmse_hyb=nmse_hyb, hyb_below_floor=np.nan, R20=np.nan, R20_paper=np.nan, B_match=np.nan,
               B_match_iid=np.nan)
    if "s2" not in rec or not np.isfinite(nmse_hyb):
        return out
    h = max(nmse_hyb, FLOOR)
    N, s2 = rec["N"], rec["s2"]
    out.update(hyb_below_floor=int(nmse_hyb < FLOOR), R20=rec["exp_nmse20"] / h, R20_paper=rec["nmse_paper20"] / h,
               B_match=s2 * N / (h * (N - 1) + s2), B_match_iid=rec["s2_unb"] / h)
    return out


# =========================================================================== games and calls
class TimedGame:
    """Times the model function (below the cache): seconds, number of calls, largest batch."""

    def __init__(self, game) -> None:
        self.game, self.n = game, game.n
        self.n_players = game.n
        self.seconds, self.calls, self.max_batch = 0.0, 0, 0

    def __call__(self, coalitions):
        c = np.atleast_2d(np.asarray(coalitions, dtype=bool))
        t0 = time.perf_counter()
        try:
            return self.game(c)
        finally:
            self.seconds += time.perf_counter() - t0
            self.calls += 1
            self.max_batch = max(self.max_batch, len(c))


class OuterTimer:
    """Times the counting wrapper from outside (model + cache time)."""

    def __init__(self, counted) -> None:
        self.counted, self.n = counted, counted.n
        self.n_players = counted.n
        self.seconds = 0.0

    def __call__(self, coalitions):
        t0 = time.perf_counter()
        try:
            return self.counted(coalitions)
        finally:
            self.seconds += time.perf_counter() - t0


class LookupGame:
    """v(S) from a 2^n table (index = mask, bit i <-> player i), as E3.LookupGame."""

    def __init__(self, table, n: int) -> None:
        self.table, self.n, self.n_players = table, n, n
        self._w = (1 << np.arange(n)).astype(np.int64)

    def __call__(self, coalitions):
        c = np.atleast_2d(np.asarray(coalitions, dtype=bool))
        return self.table[c.astype(np.int64) @ self._w]


class BlackBoxGame:
    """v(S) = mean over background rows of f(x_S, b_notS), batches of ``batch`` coalitions."""

    def __init__(self, f, x, bg, batch: int = C.GAME_BATCH) -> None:
        self.f = f
        self.x = np.asarray(x, dtype=np.float64).reshape(-1)
        self.bg = np.atleast_2d(np.asarray(bg, dtype=np.float64))
        self.n = self.n_players = len(self.x)
        self.batch = int(batch)

    def __call__(self, coalitions):
        c = np.atleast_2d(np.asarray(coalitions, dtype=bool))
        out = np.empty(len(c))
        nb = len(self.bg)
        for s in range(0, len(c), self.batch):
            mk = c[s: s + self.batch]
            Z = np.where(mk[:, None, :], self.x[None, None, :], self.bg[None, :, :]).reshape(-1, self.n)
            out[s: s + len(mk)] = np.asarray(self.f(Z), dtype=np.float64).reshape(len(mk), nb).mean(1)
        return out


def run_estimate(fn, game, exact, target, timeout: float) -> dict:
    """One estimator call on a fresh counting wrapper; errors against the explained game
    (``exact``, column nmse, target ``empirical``) and against ``target`` (phi_N, nmse_target),
    both from the same estimate.  Never raises."""
    import warnings

    timed = TimedGame(game)
    counted = C.CountedGame(timed)
    outer = OuterTimer(counted)
    norm = float(np.sum(exact ** 2))
    tnorm = float(np.sum(target ** 2))
    out = dict(n_distinct=0, nmse=np.nan, sq_err=np.nan, exact_norm_sq=norm, small_norm=int(norm < C.SMALL_NORM),
               max_abs_err=np.nan, efficiency_gap=np.nan, seconds=np.nan, status="ok", n_zero=np.nan,
               warnings="", nmse_target=np.nan, target_norm_sq=tnorm)
    caught = []
    t0 = time.perf_counter()
    est = None
    try:
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                est = np.asarray(C.call_with_timeout(lambda: fn(outer), timeout), dtype=np.float64).reshape(-1)
        finally:
            out["seconds"] = time.perf_counter() - t0
        if est.shape != exact.shape:
            raise ValueError(f"estimate has shape {est.shape}")
        if not np.isfinite(est).all():
            out["status"] = "error:non_finite_estimate"
        else:
            sq = float(np.sum((est - exact) ** 2))
            out.update(sq_err=sq, max_abs_err=float(np.abs(est - exact).max()),
                       n_zero=int(np.sum((est == 0.0) & (exact != 0.0))))
            if norm >= C.SMALL_NORM:
                out["nmse"] = sq / norm
            else:
                out["status"] = "ok:small_norm"
            if tnorm >= C.SMALL_NORM:
                out["nmse_target"] = float(np.sum((est - target) ** 2)) / tnorm
    except C.CallTimeout:
        out["status"] = f"timeout>{timeout:.0f}s"
    except KeyboardInterrupt:
        raise
    except MemoryError:
        out["status"] = "error:MemoryError"
    except BaseException as e:  # noqa: BLE001
        out["status"] = ("error:" + type(e).__name__ + ":" + str(e).replace("\n", " ").replace(",", ";"))[:160]
    out["n_distinct"] = counted.n_distinct
    out["maxrss_mb"] = C.maxrss_mb()
    out.update(cost_columns(out["seconds"], timed, counted, outer))
    try:
        out["warnings"] = C._warning_text(caught)
    except Exception:  # noqa: BLE001
        pass
    return out


def cost_columns(total: float, timed: TimedGame, counted, outer: OuterTimer) -> dict:
    sm = timed.seconds
    sc = max(0.0, outer.seconds - sm)
    return dict(seconds_total=total, seconds_model=sm, seconds_cache=sc,
                seconds_estimator=(total - outer.seconds) if np.isfinite(total) else np.nan,
                n_requested=counted.n_rows, n_game_calls=counted.n_calls, n_model_batches=timed.calls,
                max_batch=timed.max_batch)


def rule_fn(rule: str, n: int, seed: int):
    return C.build_rule(rule, n, seed)


def baseline_fn(name: str, n: int, budget: int, seed: int, info: dict | None = None):
    """Baselines through the shared rev pool (OddSHAP asserts its LightGBM surrogate)."""
    from shared import pool

    return pool.rev_fn(name, n, budget, seed, info)


# =========================================================================== row schema
def e3_columns() -> list[str]:
    import e3_blackbox as E3

    return list(E3.COLUMNS)


REPORTING_COLUMNS = ["rel_err", "target", "bg_size", "predictions", "seconds_total", "seconds_model",
                     "seconds_cache", "seconds_estimator", "n_requested", "n_game_calls", "n_model_batches",
                     "max_batch", "peak_rss_mb", "pyheap_peak_mb", "mem_method", "rep", "threads",
                     "concurrent", "load1", "host"]
K_COLUMNS = ["part", "policy", "draw", "nmse_target", "rel_err_target", "target_norm_sq", "setting_source",
             "unit", "setup_rss_mb", "rss_before_mb"]


def all_columns() -> list[str]:
    return e3_columns() + REPORTING_COLUMNS + K_COLUMNS


def finish_row(row: dict) -> dict:
    """Fill rel_err columns and the run context; every schema column present (NaN if n/a)."""
    for a, b in (("nmse", "rel_err"), ("nmse_target", "rel_err_target")):
        v = row.get(a, np.nan)
        row[b] = float(np.sqrt(v)) if v is not None and np.isfinite(v) and v >= 0 else np.nan
    row.setdefault("threads", blas_threads())
    row.setdefault("concurrent", int(os.environ.get("K_CONCURRENT", "0")) or np.nan)
    try:
        row.setdefault("load1", os.getloadavg()[0])
    except OSError:
        row.setdefault("load1", np.nan)
    row.setdefault("host", host_label())
    for c in all_columns():
        row.setdefault(c, np.nan)
    return row
