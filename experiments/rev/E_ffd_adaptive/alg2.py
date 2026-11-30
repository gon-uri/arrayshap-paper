"""Algorithm 2 of Zhou, Mee, Hamers and Zheng (JASA 2026): adaptive bias correction of FFD-RD.

Our own implementation, written from the paper's text and the settings recorded in
no code of the authors' (unlicensed)
R repository was opened or copied.  Algorithm 1 is the frozen library's ``shapcub.ffd_rd``.

One call of :func:`ffd_rd_corr` runs Algorithm 1 once and Algorithm 2 for several Latin-square
seeds; all variants are computed from ONE set of evaluations (a shared value
cache), and the cost of each variant is the number of distinct coalitions in the union of the
coalitions it needs.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

T1 = 6
T2 = 21
T2_SMALL = 11                 # secondary variant for n <= 16 (t2 - 1 a multiple of t1 - 1)
SMALL_N_MAX = 16
M_SQUARES = 4
ALPHA = 0.05
R2_MIN = 0.75
TIE_REL = 1e-12               # ties in the fit's x, intercept test when SSE = 0, undefined shrinkage

MAIN = "FFD-RD+corr"
SHRINK = "FFD-RD+shrink"
RESHRINK = "FFD-RD+corr+reshrink"
TEXTREG = "FFD-RD+corr-textreg"
T2S = "FFD-RD+corr-t2=11"
SEEDED_METHODS = [MAIN, RESHRINK, TEXTREG, T2S]
ALL_METHODS = [SHRINK] + SEEDED_METHODS


# =========================================================================== building blocks
def r_seq(n: int, t: int) -> np.ndarray:
    """R's ``seq(1, n, by = (n - 1) / (t - 1))`` in float64 (``seq.default``: from + (0:k) * by,
    k = floor((to - from) / by + 1e-10), then ``pmin(x, to)``)."""
    if t < 2:
        raise ValueError("t must be at least 2")
    by = (n - 1) / (t - 1)
    if by <= 0:
        return np.array([1.0])
    k = int((n - 1) / by + 1e-10)
    return np.minimum(1.0 + np.arange(k + 1) * by, float(n))


def key_positions(n: int, t: int) -> np.ndarray:
    """0-based sorted ranks of the key players: ``round(seq(...))`` with R's half-to-even rounding
    (``np.rint``), minus 1, duplicates removed (step 2)."""
    return np.unique(np.rint(r_seq(n, t)).astype(np.int64) - 1)


def key_players(phi_tilde: np.ndarray, t: int) -> np.ndarray:
    """Players at the key ranks of Phi~ (ascending, stable order as R ``order``)."""
    order = np.argsort(np.asarray(phi_tilde), kind="stable")
    return order[key_positions(len(phi_tilde), t)]


def latin_orders(n: int, m: int, rng: np.random.Generator) -> np.ndarray:
    """(m*n, n) player orders: the rows of m random Latin squares ``L[r, c] = (a[r] + b[c]) mod n``
    with independent uniform permutations a, b (cyclic square, random row and column
    permutations).  Every row is a uniform random permutation."""
    out = np.empty((m * n, n), dtype=np.int64)
    for s in range(m):
        a = rng.permutation(n)
        b = rng.permutation(n)
        out[s * n:(s + 1) * n] = (a[:, None] + b[None, :]) % n
    return out


def ls_coalitions(orders: np.ndarray, K) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For every order and every position j holding a player of K: the coalitions
    ``P_j + {pi[j]}`` (with) and ``P_j`` (without), and that player.  Shapes (L, n), (L, n), (L,)."""
    R, n = orders.shape
    isk = np.zeros(n, dtype=bool)
    isk[np.asarray(K, dtype=np.int64)] = True
    r_idx, j_idx = np.nonzero(isk[orders])
    rank = np.empty_like(orders, dtype=np.int32)
    rank[np.arange(R)[:, None], orders] = np.arange(n, dtype=np.int32)[None, :]
    without = rank[r_idx] < j_idx[:, None].astype(np.int32)
    players = orders[r_idx, j_idx]
    with_ = without.copy()
    with_[np.arange(len(players)), players] = True
    return with_, without, players


def authors_count(orders: np.ndarray, K) -> int:
    """The authors' counter for one Latin-square step with key set K: per order and per key
    position j, 1 evaluation if j = 0 or the previous position holds a key player of the same
    step (prefix value reused), else 2.  No deduplication."""
    n = orders.shape[1]
    isk = np.zeros(n, dtype=bool)
    isk[np.asarray(K, dtype=np.int64)] = True
    k = isk[orders]
    prev = np.zeros_like(k)
    prev[:, 1:] = k[:, :-1]
    prev[:, 0] = True                     # j = 0: v(empty) is not evaluated by the authors
    return int(np.sum(k * np.where(prev, 1, 2)))


@dataclass
class LinTest:
    passed: bool
    p_slope: float
    p_intercept: float
    r2: float
    slope: float
    intercept: float
    note: str = ""


def linearity_test(x, y, alpha: float = ALPHA, r2_min: float = R2_MIN) -> LinTest:
    """OLS of y on x with two-sided t-tests (df = len - 2).  Pass iff slope significant
    (p < alpha), intercept not significant (p > alpha) and R^2 > r2_min.  Degenerate cases
    (step 5): var(x) = 0 or var(y) = 0 -> fail; SSE = 0 exactly -> slope
    p = 0 and the intercept is "not significant" iff |b0| <= 1e-12 max|y|."""
    from scipy import stats

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    k = len(x)
    if k < 3:
        return LinTest(False, np.nan, np.nan, np.nan, np.nan, np.nan, "fewer_than_3_points")
    xb, yb = x.mean(), y.mean()
    sxx = float(np.sum((x - xb) ** 2))
    sst = float(np.sum((y - yb) ** 2))
    if np.ptp(x) == 0 or sxx == 0:
        return LinTest(False, np.nan, np.nan, np.nan, np.nan, np.nan, "var_x_zero")
    if np.ptp(y) == 0 or sst == 0:
        return LinTest(False, np.nan, np.nan, np.nan, np.nan, np.nan, "var_y_zero")
    b1 = float(np.sum((x - xb) * (y - yb)) / sxx)
    b0 = float(yb - b1 * xb)
    sse = float(np.sum((y - b0 - b1 * x) ** 2))
    r2 = 1.0 - sse / sst
    df = k - 2
    if sse == 0.0:
        p1 = 0.0
        p0 = 1.0 if abs(b0) <= TIE_REL * float(np.max(np.abs(y))) else 0.0
        note = "sse_zero"
    else:
        s2 = sse / df
        se1 = np.sqrt(s2 / sxx)
        se0 = np.sqrt(s2 * (1.0 / k + xb * xb / sxx))
        p1 = float(2.0 * stats.t.sf(abs(b1 / se1), df))
        p0 = float(2.0 * stats.t.sf(abs(b0 / se0), df)) if se0 > 0 else (1.0 if b0 == 0 else 0.0)
        note = ""
    passed = bool(p1 < alpha and p0 > alpha and r2 > r2_min)
    return LinTest(passed, p1, p0, float(r2), b1, b0, note)


def fit_smoother(x, y):
    """(callable f, fit name, number of distinct x).  Exact ties in x (|dx| <= 1e-12 max|x| after
    sorting) are merged (x kept, y averaged, weight = multiplicity).  >= 5 distinct x: cubic
    smoothing spline, penalty by GCV (``scipy.interpolate.make_smoothing_spline``, lam=None);
    2-4: weighted least-squares line; 1: identity (output Phi~ unchanged)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    o = np.argsort(x, kind="stable")
    xs, ys = x[o], y[o]
    scale = float(np.max(np.abs(xs))) if len(xs) else 0.0
    gx, gy, gw = [], [], []
    for xi, yi in zip(xs, ys):
        if gx and abs(xi - gx[-1]) <= TIE_REL * scale:
            gy[-1].append(yi)
        else:
            gx.append(xi)
            gy.append([yi])
    ux = np.array(gx)
    uy = np.array([np.mean(v) for v in gy])
    uw = np.array([float(len(v)) for v in gy])
    k = len(ux)
    if k >= 5:
        from scipy.interpolate import make_smoothing_spline

        spl = make_smoothing_spline(ux, uy, w=uw, lam=None)
        return (lambda z: np.asarray(spl(np.asarray(z, dtype=np.float64)), dtype=np.float64)), "spline", k
    if k >= 2:
        sw = np.sqrt(uw)
        b1, b0 = np.polyfit(ux, uy, 1, w=sw)
        return (lambda z: b0 + b1 * np.asarray(z, dtype=np.float64)), "line", k
    return (lambda z: np.asarray(z, dtype=np.float64).copy()), "none", k


def shrink(phi: np.ndarray, v0: float, vN: float) -> tuple[np.ndarray, float, bool]:
    """(Phi * (vN - v0) / sum(Phi), factor, defined).  Undefined when
    |sum| <= 1e-12 max(|vN - v0|, max|Phi|): Phi returned unchanged."""
    s = float(np.sum(phi))
    if abs(s) <= TIE_REL * max(abs(vN - v0), float(np.max(np.abs(phi)))):
        return np.asarray(phi, dtype=np.float64).copy(), np.nan, False
    f = (vN - v0) / s
    return np.asarray(phi, dtype=np.float64) * f, f, True


# =========================================================================== evaluation with a shared cache
def keys_of(C: np.ndarray) -> list[bytes]:
    return [r.tobytes() for r in np.packbits(np.atleast_2d(np.asarray(C, dtype=bool)), axis=1)]


class SharedCache:
    """Every distinct coalition evaluated once; the seconds spent in the game are accumulated."""

    def __init__(self, game, n: int) -> None:
        self.game, self.n = game, n
        self.cache: dict[bytes, float] = {}
        self.eval_seconds = 0.0
        self.n_evaluated = 0

    def values(self, C: np.ndarray) -> tuple[np.ndarray, list[bytes]]:
        C = np.atleast_2d(np.asarray(C, dtype=bool))
        keys = keys_of(C)
        new: dict[bytes, int] = {}
        for i, k in enumerate(keys):
            if k not in self.cache and k not in new:
                new[k] = i
        if new:
            t0 = time.perf_counter()
            vals = np.asarray(self.game(C[list(new.values())]), dtype=np.float64).reshape(-1)
            self.eval_seconds += time.perf_counter() - t0
            self.n_evaluated += len(new)
            self.cache.update(zip(new.keys(), vals.tolist()))
        return np.fromiter((self.cache[k] for k in keys), dtype=np.float64, count=len(keys)), keys


class _Tracker:
    """Callable game for shapcub: values through the shared cache, keys recorded."""

    def __init__(self, sc: SharedCache) -> None:
        self.sc, self.n, self.n_players = sc, sc.n, sc.n
        self.keys: set[bytes] = set()
        self.rows: list[np.ndarray] = []

    def __call__(self, coalitions):
        C = np.atleast_2d(np.asarray(coalitions, dtype=bool))
        v, k = self.sc.values(C)
        self.keys.update(k)
        self.rows.append(C.copy())
        return v


def ls_estimates(sc: SharedCache, orders: np.ndarray, K) -> tuple[dict, set, np.ndarray]:
    """({player: mean marginal contribution over all orders}, keys used, stacked coalitions).
    v(empty) is the game's true value (step 4)."""
    K = np.asarray(K, dtype=np.int64)
    if len(K) == 0:
        return {}, set(), np.zeros((0, orders.shape[1]), bool)
    w, wo, pl = ls_coalitions(orders, K)
    C = np.vstack([w, wo])
    v, keys = sc.values(C)
    mc = v[:len(w)] - v[len(w):]
    sums = np.bincount(pl, weights=mc, minlength=orders.shape[1])
    cnt = np.bincount(pl, minlength=orders.shape[1])
    est = {int(i): float(sums[i] / cnt[i]) for i in K}
    return est, set(keys), C


# =========================================================================== the method
@dataclass
class Alg1:
    phi: np.ndarray
    keys: set
    coalitions: np.ndarray
    n_distinct: int
    seconds: float
    eval_seconds: float
    v0: float
    vN: float


def run_alg1(sc: SharedCache, n: int, seed: int) -> Alg1:
    import shapcub

    tr = _Tracker(sc)
    e0 = sc.eval_seconds
    t0 = time.perf_counter()
    res = shapcub.ffd_rd(tr, n, seed=seed, batch_size=20_000)
    sec = time.perf_counter() - t0
    if res.n_evaluations != len(tr.keys):
        raise RuntimeError(f"ffd_rd reports {res.n_evaluations} evaluations, the tracker saw {len(tr.keys)}")
    return Alg1(phi=np.asarray(res.values, dtype=np.float64), keys=tr.keys, coalitions=np.vstack(tr.rows),
                n_distinct=len(tr.keys), seconds=sec, eval_seconds=sc.eval_seconds - e0,
                v0=float(res.empty_value), vN=float(res.grand_value))


@dataclass
class SeedResult:
    seed: int
    estimates: dict = field(default_factory=dict)        # method -> (n,)
    details: dict = field(default_factory=dict)          # method -> dict
    keys: dict = field(default_factory=dict)             # stage name -> set of keys
    coalitions: dict = field(default_factory=dict)       # stage name -> stacked coalitions (for G3)
    seconds: float = 0.0
    eval_seconds: float = 0.0
    ls_new: int = 0


def _branch_output(phi_t, est, T, v0, vN):
    x = phi_t[T]
    y = np.array([est[int(i)] for i in T])
    f, fit, k = fit_smoother(x, y)
    return f(phi_t), fit, k


def run_seed(sc: SharedCache, a1: Alg1, n: int, seed: int, m: int = M_SQUARES, t1: int = T1,
             t2: int = T2, small_variant: bool | None = None, rng_tag: int = 2) -> SeedResult:
    """Algorithm 2 for one Latin-square seed (generator ``default_rng([seed, rng_tag])``), all
    seeded variants.  Coalitions of a stage are evaluated only if some variant needs them."""
    t0 = time.perf_counter()
    e0, n0 = sc.eval_seconds, sc.n_evaluated
    phi_t, v0, vN = a1.phi, a1.v0, a1.vN
    rng = np.random.default_rng([seed, rng_tag])
    orders = latin_orders(n, m, rng)
    if small_variant is None:
        small_variant = n <= SMALL_N_MAX
    K1 = key_players(phi_t, t1)
    K2 = key_players(phi_t, t2)
    if not set(K1.tolist()) <= set(K2.tolist()):
        raise RuntimeError(f"T1 is not a subset of T2 at n = {n}")
    out = SeedResult(seed=seed)
    est1, keys1, C1 = ls_estimates(sc, orders, K1)
    out.keys["T1"], out.coalitions["T1"] = keys1, C1
    x1 = phi_t[K1]
    y1 = np.array([est1[int(i)] for i in K1])
    test_code = linearity_test(y1, x1)        # authors' code: Phi~ (response) on Phi^ (regressor)
    test_text = linearity_test(x1, y1)        # paper text: Phi^ on Phi~
    shr, factor, defined = shrink(phi_t, v0, vN)
    est = dict(est1)
    need_t2 = (not test_code.passed) or (not test_text.passed)
    ac1 = authors_count(orders, K1)
    rest2 = np.array([i for i in K2 if int(i) not in est1], dtype=np.int64)
    ac2 = authors_count(orders, rest2) if len(rest2) else 0
    if need_t2:
        est2, keys2, C2 = ls_estimates(sc, orders, rest2)
        est.update(est2)
        out.keys["T2"], out.coalitions["T2"] = keys2, C2
    spline_out = fit2 = k2 = None
    if need_t2:
        spline_out, fit2, k2 = _branch_output(phi_t, est, K2, v0, vN)

    def cost(stages) -> int:
        u = set(a1.keys)
        for s in stages:
            u |= out.keys.get(s, set())
        return len(u)

    def det(test: LinTest, other: LinTest, branch: str, fit: str | None, nfit, stages, ac_extra, T2set):
        return dict(branch=branch, passed=test.passed, p_slope=test.p_slope, p_intercept=test.p_intercept,
                    r2=test.r2, slope=test.slope, intercept=test.intercept, test_note=test.note,
                    other_passed=other.passed, other_p_slope=other.p_slope, other_p_intercept=other.p_intercept,
                    other_r2=other.r2, decided_differently=int(test.passed != other.passed),
                    fit=fit or "", n_fit_points=nfit if nfit is not None else np.nan,
                    shrink_factor=factor, shrink_defined=int(defined),
                    main_count=cost(stages), authors_count=a1.n_distinct + ac1 + ac_extra,
                    alg1_count=a1.n_distinct, t1_players=len(K1), t2_players=len(T2set),
                    ls_orders=len(orders), ls_coalitions_t1=len(keys1),
                    ls_coalitions_t2=len(out.keys.get("T2", set())) if "T2" in stages else 0)

    # main (code direction) and its re-shrunk variant
    if test_code.passed:
        out.estimates[MAIN] = shr
        out.details[MAIN] = det(test_code, test_text, "shrink", None, None, ["T1"], 0, K2)
        out.estimates[RESHRINK] = shr
        out.details[RESHRINK] = dict(out.details[MAIN], reshrink_factor=np.nan)
    else:
        out.estimates[MAIN] = spline_out
        out.details[MAIN] = det(test_code, test_text, "spline", fit2, k2, ["T1", "T2"], ac2, K2)
        rs, rf, _ = shrink(spline_out, v0, vN)
        out.estimates[RESHRINK] = rs
        out.details[RESHRINK] = dict(out.details[MAIN], reshrink_factor=rf)
    # text direction
    if test_text.passed:
        out.estimates[TEXTREG] = shr
        out.details[TEXTREG] = det(test_text, test_code, "shrink", None, None, ["T1"], 0, K2)
    else:
        out.estimates[TEXTREG] = spline_out
        out.details[TEXTREG] = det(test_text, test_code, "spline", fit2, k2, ["T1", "T2"], ac2, K2)
    # t2 = 11 (n <= 16)
    if small_variant:
        K2s = key_players(phi_t, T2_SMALL)
        if not set(K1.tolist()) <= set(K2s.tolist()):
            raise RuntimeError(f"T1 is not a subset of T2 (t2 = {T2_SMALL}) at n = {n}")
        rest_s = np.array([i for i in K2s if int(i) not in est1], dtype=np.int64)
        ac_s = authors_count(orders, rest_s) if len(rest_s) else 0
        if test_code.passed:
            out.estimates[T2S] = shr
            out.details[T2S] = det(test_code, test_text, "shrink", None, None, ["T1"], 0, K2s)
        else:
            est_s, keys_s, C_s = ls_estimates(sc, orders, rest_s)
            out.keys["T2s"], out.coalitions["T2s"] = keys_s, C_s
            e_all = dict(est1)
            e_all.update(est_s)
            o_s, fit_s, k_s = _branch_output(phi_t, e_all, K2s, v0, vN)
            out.estimates[T2S] = o_s
            d = det(test_code, test_text, "spline", fit_s, k_s, ["T1", "T2s"], ac_s, K2s)
            d["ls_coalitions_t2"] = len(keys_s)
            out.details[T2S] = d
    for meth, d in out.details.items():
        d["shrink_undefined"] = int(d["branch"] == "shrink" and not defined)
    out.seconds = time.perf_counter() - t0
    out.eval_seconds = sc.eval_seconds - e0
    out.ls_new = sc.n_evaluated - n0
    return out


@dataclass
class GameResult:
    alg1: Alg1
    shrink: np.ndarray
    shrink_factor: float
    shrink_defined: bool
    seeds: list


def ffd_rd_corr(game, n: int, perm_seed: int, ls_seeds, m: int = M_SQUARES, t1: int = T1, t2: int = T2,
                small_variant: bool | None = None) -> GameResult:
    """Algorithm 1 (seed ``perm_seed``) and Algorithm 2 for each LS seed, on one shared cache."""
    sc = SharedCache(game, n)
    a1 = run_alg1(sc, n, perm_seed)
    shr, f, ok = shrink(a1.phi, a1.v0, a1.vN)
    seeds = [run_seed(sc, a1, n, s, m=m, t1=t1, t2=t2, small_variant=small_variant) for s in ls_seeds]
    return GameResult(alg1=a1, shrink=shr, shrink_factor=f, shrink_defined=ok, seeds=seeds)


def union_count_independent(a1: Alg1, sr: SeedResult, stages) -> int:
    """G3: the distinct count recomputed from the stacked coalitions with the library's
    ``designs.unique_coalitions`` (independent of the key sets)."""
    from shapcub import designs

    blocks = [a1.coalitions] + [sr.coalitions[s] for s in stages if s in sr.coalitions]
    return int(len(designs.unique_coalitions(np.vstack(blocks))[0]))


def stages_of(method: str, detail: dict) -> list[str]:
    if detail["branch"] == "shrink":
        return ["T1"]
    return ["T1", "T2s"] if method == T2S else ["T1", "T2"]


# =========================================================================== error (common.run_call's rule)
def metrics(est, exact, v_empty: float, v_grand: float, small_norm: float = 1e-12) -> dict:
    """The error block of ``common.run_call`` for a given estimate (same small-norm rule)."""
    est = np.asarray(est, dtype=np.float64).reshape(-1)
    exact = np.asarray(exact, dtype=np.float64).reshape(-1)
    norm = float(np.sum(exact ** 2))
    out = dict(nmse=np.nan, sq_err=np.nan, exact_norm_sq=norm, small_norm=int(norm < small_norm),
               max_abs_err=np.nan, efficiency_gap=np.nan, status="ok", n_zero=np.nan)
    if est.shape != exact.shape:
        out["status"] = f"error:ValueError:estimate has shape {est.shape}"
        return out
    if not np.isfinite(est).all():
        out["status"] = "error:non_finite_estimate"
        return out
    sq = float(np.sum((est - exact) ** 2))
    out.update(sq_err=sq, max_abs_err=float(np.abs(est - exact).max()),
               efficiency_gap=float(est.sum() - (v_grand - v_empty)),
               n_zero=int(np.sum((est == 0.0) & (exact != 0.0))))
    if norm >= small_norm:
        out["nmse"] = sq / norm
    else:
        out["status"] = "ok:small_norm"
    return out
