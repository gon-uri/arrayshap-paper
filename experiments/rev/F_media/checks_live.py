"""Library check, exact pair indices and the shapiq pair estimators on a saved table.

LIVE library (``fcommon.use_live()`` first). Runs in its own process (run_units does it), because the
methods loop must import the FROZEN copy.

* ``library_check``: ``shapcub.explain_game(lookup, n, method="hybrid", seed=instance,
  output_kind="log_odds", output_dtype=np.float32)``: verdict (status, headline, every check with
  fired/statistic/threshold), raw and adjusted values, ``pair_index``, ``pair_index_raw``.
* ``exact_pairs``: I_ij = sum over T containing i and j of m(T) / (|T| - 1) (Moebius dividends m).
* ``shapiq_pairs``: KernelSHAPIQ, SVARMIQ, PermutationSamplingSII (index SII, order 2) at a budget.
* ``v8``: the above on DividendGame tables of order 2, where SII pair indices equal the pair
  dividends; KernelSHAPIQ at the full budget must be exact, the sampling estimators must converge.
"""
from __future__ import annotations

import warnings

import numpy as np

import fcommon as F

PAIR_ESTIMATORS = ("KernelSHAPIQ", "SVARMIQ", "PermutationSamplingSII")


class Lookup:
    def __init__(self, t, n):
        self.t, self.n = np.asarray(t, dtype=np.float64), n
        self.w = (1 << np.arange(n)).astype(np.int64)
        self.calls = 0

    def __call__(self, c):
        c = np.atleast_2d(np.asarray(c, dtype=bool))
        self.calls += len(c)
        return self.t[c.astype(np.int64) @ self.w]


def moebius(t, n):
    a = np.asarray(t, dtype=np.float64).copy()
    for i in range(n):
        v = a.reshape(-1, 2, 1 << i)
        v[:, 1, :] -= v[:, 0, :]
    return a


def exact_pairs(t, n) -> np.ndarray:
    """(n, n) symmetric matrix of the pairwise Shapley interaction index, zero diagonal."""
    m = moebius(t, n)
    masks = np.arange(1 << n, dtype=np.int64)
    pc = np.zeros(1 << n, dtype=np.int64)
    for i in range(n):
        pc += (masks >> i) & 1
    w = np.where(pc >= 2, 1.0 / np.maximum(pc - 1, 1), 0.0) * m
    out = np.zeros((n, n))
    for i in range(n):
        si = ((masks >> i) & 1) == 1
        for j in range(i + 1, n):
            sel = si & (((masks >> j) & 1) == 1)
            out[i, j] = out[j, i] = float(np.sum(w[sel]))
    return out


def upper(M: np.ndarray) -> np.ndarray:
    iu = np.triu_indices(M.shape[0], 1)
    return np.asarray(M)[iu]


def library_check(t, n, instance: int) -> dict:
    shapcub = F.use_live()
    g = Lookup(t, n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e = shapcub.explain_game(g, n, method="hybrid", seed=instance, output_kind="log_odds",
                                 output_dtype=np.float32)
    v = e.verdict
    checks = []
    for c in getattr(v, "checks", ()):
        checks.append(dict(id=str(getattr(c, "id", "")), fired=bool(getattr(c, "fired", False)),
                           statistic=_num(getattr(c, "statistic", None)), threshold=_num(getattr(c, "threshold", None))))
    headline = str(v.headline)
    status = str(v.status)
    if status == "no_warning":
        cls = "no_warning"
    elif "5 or more" in headline:
        cls = "warned_order5"
    else:
        cls = "other_warning"
    raw_pairs = {k: np.asarray(x, dtype=float) for k, x in (e.pair_index_raw or {}).items()}
    return dict(status=status, headline=headline, verdict_class=cls, checks=checks,
                fired=[c["id"] for c in checks if c["fired"]], n_evaluations=int(e.n_evaluations),
                raw_values=np.asarray(e.raw_values, dtype=float), values=np.asarray(e.values, dtype=float),
                pair_index=None if e.pair_index is None else np.asarray(e.pair_index, dtype=float),
                pair_index_rule=str(e.pair_index_rule), pair_index_raw=raw_pairs,
                efficiency_gap=float(e.efficiency_gap), library_version=shapcub.__version__)


def _num(x):
    try:
        return None if x is None else float(x)
    except (TypeError, ValueError):
        return None


def pairs_of(iv, n) -> np.ndarray:
    out = np.zeros((n, n))
    for T, idx in iv.interaction_lookup.items():
        if len(T) == 2:
            i, j = T
            out[i, j] = out[j, i] = float(iv.values[idx])
    return out


def shapiq_pairs(t, n, budget: int, seed: int, name: str) -> tuple[np.ndarray, int]:
    from shapiq.approximator import KernelSHAPIQ, PermutationSamplingSII, SVARMIQ
    cls = dict(KernelSHAPIQ=KernelSHAPIQ, SVARMIQ=SVARMIQ, PermutationSamplingSII=PermutationSamplingSII)[name]
    g = Lookup(t, n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        iv = cls(n, max_order=2, index="SII", random_state=seed).approximate(int(budget), g)
    return pairs_of(iv, n), g.calls


def pair_metrics(est: np.ndarray, exact: np.ndarray, top: int = 5) -> dict:
    e, x = upper(est), upper(exact)
    order_x = np.argsort(-np.abs(x), kind="stable")
    order_e = np.argsort(-np.abs(e), kind="stable")
    rank_of_top = int(np.nonzero(order_e == order_x[0])[0][0]) + 1
    nrm = float(np.sum(x ** 2))
    return dict(top5_overlap=int(len(set(order_x[:top]) & set(order_e[:top]))), rank_exact_top_pair=rank_of_top,
                pair_nmse=float(np.sum((e - x) ** 2) / nrm) if nrm > 0 else float("nan"))


def run_game(t, n, instance: int, budget: int, seeds: list[int]) -> dict:
    lib = library_check(t, n, instance)
    ex = exact_pairs(t, n)
    out = dict(library=lib, exact_pairs=ex, shapiq={})
    for name in PAIR_ESTIMATORS:
        for s in seeds:
            try:
                P, calls = shapiq_pairs(t, n, budget, s, name)
                out["shapiq"][f"{name}|{s}"] = dict(pairs=P, calls=calls, **pair_metrics(P, ex))
            except Exception as err:  # noqa: BLE001
                out["shapiq"][f"{name}|{s}"] = dict(error=f"{type(err).__name__}: {err}"[:200])
    if lib["pair_index"] is not None:
        out["hybrid_pairs"] = pair_metrics(lib["pair_index"], ex)
    return out


def v8(n: int = 8, n_games: int = 3) -> dict:
    """Pair estimators on order-2 DividendGame tables (answer known: the SII pair index equals the pair
    dividend). Pass: exact pairs equal the dividends to 1e-12; the library's hybrid pair index exact
    (order 2 is inside its class) to 1e-9; KernelSHAPIQ and SVARMIQ at budget 2^n exact to pair nmse
    1e-10; PermutationSamplingSII converges (pair nmse at 4 * 2^n below a fifth of that at 2^n / 4). The
    pair nmse at budgets 4n and 2^n / 4 is recorded (seeds 0..2, mean)."""
    F.use_live()
    from shapcub.games import DividendGame
    recs, ok = [], True
    full = {"KernelSHAPIQ": 1 << n, "SVARMIQ": 1 << n, "PermutationSamplingSII": 4 << n}
    for gi in range(n_games):
        rng = np.random.default_rng([20261117, gi])
        terms = [(i,) for i in range(n)] + [tuple(sorted(rng.choice(n, 2, replace=False))) for _ in range(12)]
        coef = rng.normal(size=len(terms))
        G = DividendGame(n, terms, coef, constant=0.3)
        allc = F.bits(np.arange(1 << n), n)
        t = np.asarray(G(allc), dtype=np.float64)
        truth = np.zeros((n, n))
        for T, c in zip(terms, coef):
            if len(T) == 2:
                truth[T[0], T[1]] += c
                truth[T[1], T[0]] += c
        ex = exact_pairs(t, n)
        r = dict(game=gi, exact_vs_truth=float(np.max(np.abs(ex - truth))))
        lib = library_check(t, n, 0)
        r["hybrid_pair_err"] = float(np.max(np.abs(lib["pair_index"] - truth))) if lib["pair_index"] is not None else None
        for name in PAIR_ESTIMATORS:
            for label, b in (("4n", 4 * n), ("quarter", (1 << n) // 4), ("full", full[name])):
                r[f"{name}_nmse_{label}"] = float(np.mean([pair_metrics(shapiq_pairs(t, n, b, s, name)[0], truth)
                                                           ["pair_nmse"] for s in range(3)]))
            if name == "PermutationSamplingSII":               # sampling: must converge
                ok &= bool(r[f"{name}_nmse_full"] < 0.2 * r[f"{name}_nmse_quarter"])
            else:                                               # exact at the full budget
                ok &= bool(r[f"{name}_nmse_full"] < 1e-10)
        ok &= r["exact_vs_truth"] < 1e-12
        ok &= r["hybrid_pair_err"] is not None and r["hybrid_pair_err"] < 1e-9
        recs.append(r)
    return dict(ok=bool(ok), games=recs)
