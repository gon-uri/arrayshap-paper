"""Run shapiq 1.8.0 regression estimators on a FIXED coalition set with a chosen weighting.

shapiq's regression estimators (``Regression`` subclasses: KernelSHAP, kADDSHAP and the harness's
``common.stable_regression`` versions, PolySHAP, OddSHAP) read only these members of their
``_sampler`` (grep of ``shapiq/approximator/regression/{base,kadd_shap,kernelshap,polyshap,
oddshap}.py`` and ``experiments/common.py``; re-checked by ``tests/test_fixed_sampler.py``):

    sample(budget), coalitions_matrix, coalitions_size, log_sampling_adjustment_weights,
    empty_coalition_index

``FixedSampler`` implements exactly these (``sample`` does nothing but check the budget) and
raises AttributeError on anything else, so an estimator that starts using another member fails
loudly.  ``install(approximator, sampler)`` swaps it in; ``approximate(len(E), FixedGame(...))``
is then called unchanged.  ``FixedGame`` refuses any coalition outside the set.

shapiq's row weight is exp(log_kernel(|S|) + log_adj(S)).  ``log_adj`` is supplied by the
caller: ``log_adj_from_sampler`` copies shapiq's own (to reproduce a shapiq run), and
``weighting_log_adj`` gives the three fixed weightings of item A:

    own    complete size: 0; incomplete size s: log C(n,s) - log q(s) - log M
           (q = the estimator's own size distribution renormalised over the incomplete sizes,
           M = number of coalitions of incomplete sizes in the set)
    strat  complete size: 0; incomplete size s: log C(n,s) - log m_s (m_s coalitions of size s)
    kernel 0 everywhere

"Complete size" = every coalition of that size is in the set.  Empty and grand coalition always
have adjustment 0 (as in shapiq).
"""
from __future__ import annotations

import numpy as np

from . import _paths  # noqa: F401

SAMPLER_MEMBERS = ("sample", "coalitions_matrix", "coalitions_size",
                   "log_sampling_adjustment_weights", "empty_coalition_index")


class FixedSampler:
    """Stand-in for ``shapiq.approximator.sampling.CoalitionSampler`` holding a fixed set."""

    __slots__ = ("_C", "_log_adj", "n", "allow_budget_mismatch")

    def __init__(self, coalitions, log_adj, *, reorder: bool = True,
                 allow_budget_mismatch: bool = False) -> None:
        C = np.asarray(coalitions, dtype=bool)
        la = np.asarray(log_adj, dtype=np.float64).reshape(-1)
        if C.ndim != 2 or len(la) != len(C):
            raise ValueError("coalitions must be (m, n) with one log adjustment per row")
        n = C.shape[1]
        sizes = C.sum(1)
        ie, ig = np.flatnonzero(sizes == 0), np.flatnonzero(sizes == n)
        if len(ie) != 1 or len(ig) != 1:
            raise ValueError("the set must contain the empty and the grand coalition exactly once")
        if len(np.unique(np.packbits(C, axis=1), axis=0)) != len(C):
            raise ValueError("duplicate coalitions")
        if reorder and (ie[0] != 0 or ig[0] != 1):
            # PolySHAP assumes rows 0 and 1 are the empty and the grand coalition (polyshap.py:322-330)
            rest = [i for i in range(len(C)) if i not in (ie[0], ig[0])]
            order = [int(ie[0]), int(ig[0])] + rest
            C, la = C[order], la[order]
        self._C = C
        self._log_adj = la
        self.n = n
        self.allow_budget_mismatch = allow_budget_mismatch

    # --- the members the estimators use
    def sample(self, budget: int) -> None:
        if not self.allow_budget_mismatch and int(budget) != len(self._C):
            raise ValueError(f"FixedSampler holds {len(self._C)} coalitions; approximate() was "
                             f"called with budget {budget}")

    @property
    def coalitions_matrix(self) -> np.ndarray:
        return self._C.copy()

    @property
    def coalitions_size(self) -> np.ndarray:
        return self._C.sum(1)

    @property
    def log_sampling_adjustment_weights(self) -> np.ndarray:
        return self._log_adj.copy()

    @property
    def empty_coalition_index(self) -> int:
        return int(np.flatnonzero(self._C.sum(1) == 0)[0])

    @property
    def n_coalitions(self) -> int:
        return len(self._C)


def install(approximator, sampler: FixedSampler):
    """Replace the estimator's sampler; returns the estimator."""
    if sampler.n != approximator.n:
        raise ValueError("sampler and estimator have different n")
    approximator._sampler = sampler
    return approximator


def log_adj_from_sampler(sampler) -> tuple[np.ndarray, np.ndarray]:
    """(coalitions, log adjustment weights) of a shapiq sampler after ``sample``."""
    return sampler.coalitions_matrix, np.asarray(sampler.log_sampling_adjustment_weights, float)


class OutsideSetError(RuntimeError):
    pass


class FixedGame:
    """Game restricted to a fixed set: values from a table (or a wrapped game, called only on
    coalitions of the set); any other coalition raises ``OutsideSetError``.  ``n_evaluated``
    counts distinct coalitions handed out."""

    def __init__(self, coalitions, values=None, game=None) -> None:
        C = np.asarray(coalitions, dtype=bool)
        self.n = self.n_players = C.shape[1]
        self._keys = {k.tobytes(): i for i, k in enumerate(np.packbits(C, axis=1))}
        if values is None:
            if game is None:
                raise ValueError("give values or game")
            values = np.asarray(game(C), dtype=np.float64)
        self._values = np.asarray(values, dtype=np.float64).reshape(-1)
        if len(self._values) != len(C):
            raise ValueError("one value per coalition")
        self.seen: set[int] = set()

    @property
    def n_evaluated(self) -> int:
        return len(self.seen)

    def __call__(self, coalitions) -> np.ndarray:
        c = np.atleast_2d(np.asarray(coalitions, dtype=bool))
        idx = []
        for k in np.packbits(c, axis=1):
            i = self._keys.get(k.tobytes())
            if i is None:
                raise OutsideSetError("coalition outside the fixed set requested")
            idx.append(i)
        self.seen.update(idx)
        return self._values[np.asarray(idx, dtype=np.int64)]


def complete_sizes(C) -> np.ndarray:
    """Boolean (n+1,): every coalition of that size is in the set."""
    from math import comb

    C = np.asarray(C, dtype=bool)
    n = C.shape[1]
    cnt = np.bincount(C.sum(1), minlength=n + 1)
    return np.array([cnt[s] == comb(n, s) for s in range(n + 1)])


def weighting_log_adj(C, kind: str, size_probs=None) -> np.ndarray:
    """Log adjustment weights of the fixed weightings "own", "strat", "kernel" (see module doc).
    ``size_probs``: the estimator's own size distribution (n+1,) for "own" (e.g.
    ``approximator._sampler.sampling_size_probabilities`` before sampling is not set, so pass
    ``approximator._sampler._sampling_weights``)."""
    from scipy.special import gammaln

    C = np.asarray(C, dtype=bool)
    n = C.shape[1]
    s = C.sum(1)
    if kind == "kernel":
        return np.zeros(len(C))
    full = complete_sizes(C)
    full[0] = full[n] = True
    inc = ~full[s]
    logC = gammaln(n + 1) - gammaln(s + 1) - gammaln(n - s + 1)
    out = np.zeros(len(C))
    if kind == "strat":
        ms = np.bincount(s, minlength=n + 1)
        out[inc] = logC[inc] - np.log(ms[s[inc]])
        return out
    if kind == "own":
        if size_probs is None:
            raise ValueError("'own' needs the estimator's size distribution")
        q = np.asarray(size_probs, dtype=np.float64).copy()
        q[full] = 0.0
        if q.sum() <= 0:
            return out
        q /= q.sum()
        if np.any(q[s[inc]] <= 0):
            raise ValueError("the set has coalitions of a size the estimator never samples")
        M = int(inc.sum())
        out[inc] = logC[inc] - np.log(q[s[inc]]) - np.log(M)
        return out
    raise ValueError(kind)
