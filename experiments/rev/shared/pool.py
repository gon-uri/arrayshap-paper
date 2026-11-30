"""The baseline pool of the follow-up experiments ("rev pool").

* n <= 30: the E2 pool of ``experiments/common.py`` unchanged (``common.baselines_for(n)``,
  ``common.build_baseline``: kADD-SHAP-3 through the harness's gelsy solve, PolySHAP-3 as shipped).
* n >= 79: the E2 pool plus OddSHAP-eta5 and SVARM (``common.build_baseline``; the cap
  ``CHEAP_N`` is lifted only here) plus kADD-SHAP-3 on shapiq's own sample for that
  (n, budget, seed), solved by ``kadd_kernel.solve_kadd`` (minimum-norm, odd block).  kADD-SHAP-3
  is listed at n >= 79 only while ``validation/kadd_validation.json`` records a passed
  validation (``validate.py``), unless ``require_validated=False``.
* 30 < n < 79 is not part of any benchmark: ValueError.

Every OddSHAP call goes through ``assert_lightgbm_surrogate``.

Typical use with the harness's call wrapper (``common.run_call`` charges distinct coalitions)::

    info = {}
    res = common.run_call(pool.rev_fn(name, n, budget, seed, info), game, exact, v0, v1, timeout)
    row["config"] = pool.rev_config(name, n, budget); row["warnings"] += info.get("solver", "")
"""
from __future__ import annotations

import json
import os

import numpy as np

from . import _paths

SMALL_N_MAX = 30
LARGE_N_MIN = 79
LARGE_EXTRA = ["OddSHAP-eta5", "SVARM", "kADDSHAP-3"]
VALIDATION_FILE = os.path.join(_paths.SHARED, "validation", "kadd_validation.json")

# families as in paper/common/calls_lib.py (copied: that module imports the
# figure style; tests/test_pool.py checks the copy against it)
FAMILY = {"OddSHAP": "OddSHAP", "OddSHAP-eta": "OddSHAP", "OddSHAP-eta5": "OddSHAP (tuned)",
          "kADDSHAP-2": "kADD-SHAP-2", "kADDSHAP-2-unpaired": "kADD-SHAP-2",
          "kADDSHAP-3": "kADD-SHAP-3", "PolySHAP-3": "PolySHAP-3", "RegressionMSR": "RegressionMSR",
          "LeverageSHAP": "Leverage SHAP", "KernelSHAP": "KernelSHAP", "Permutation": "permutation",
          "PermutationAntithetic": "antithetic permutation", "SVARM": "SVARM"}


def _common():
    import common

    return common


def kadd_validated() -> bool:
    try:
        with open(VALIDATION_FILE) as f:
            return bool(json.load(f).get("passed", False))
    except (OSError, ValueError):
        return False


def rev_baselines(n: int, require_validated: bool = True) -> list[tuple[str, str]]:
    """[(name, family)] of the rev pool at n, in the order of ``common.BASELINES``."""
    C = _common()
    if n <= SMALL_N_MAX:
        names = C.baselines_for(n)
    elif n >= LARGE_N_MIN:
        extra = [x for x in LARGE_EXTRA if x != "kADDSHAP-3" or kadd_validated() or not require_validated]
        names = [b for b in C.BASELINES if b in set(C.baselines_for(n)) | set(extra)]
    else:
        raise ValueError(f"n = {n}: the rev pool is defined for n <= 30 and n >= 79 only")
    return [(b, FAMILY[b]) for b in names]


def uses_kernel_solver(name: str, n: int) -> bool:
    return name == "kADDSHAP-3" and n >= LARGE_N_MIN


def rev_config(name: str, n: int, budget: int) -> str:
    if uses_kernel_solver(name, n):
        return ("shapiq kADDSHAP order 3 paired (shapiq 1.8.0 sample and weights); minimum-norm "
                "solve by rev/shared/kadd_kernel (odd block; exact efficiency)")
    return _common().baseline_config(name, n, budget)


def rev_skip_reason(name: str, n: int, budget: int) -> str:
    """E2 skip rule (paired kADD-SHAP-2 at n > 30 once determined); empty string = run."""
    return _common().baseline_skip_reason(name, n, budget)


def oddshap_dedup_key(name: str, n: int, budget: int, seed: int):
    """(eta, seed) of an OddSHAP configuration (None otherwise).  Two names with the same key at
    a budget are the same run (E2 writes ``ok:same_run_as_<first>``, e2_regime_map.run_game)."""
    if not name.startswith("OddSHAP"):
        return None
    return (_common().oddshap_factor(name, n, budget), seed)


class SurrogateError(RuntimeError):
    pass


def assert_lightgbm_surrogate(approximator) -> None:
    """Raise unless an OddSHAP approximator's surrogate is LightGBM's ``LGBMRegressor`` (shapiq
    silently falls back to a decision tree when LightGBM cannot be imported, e.g. when libomp is
    not found on macOS)."""
    try:
        from lightgbm import LGBMRegressor
    except Exception as e:  # noqa: BLE001
        raise SurrogateError(f"LightGBM cannot be imported ({type(e).__name__}: {e}); on macOS set "
                             "DYLD_LIBRARY_PATH to sklearn/.dylibs") from e
    sur = getattr(approximator, "_surrogate_template", None)
    if not isinstance(sur, LGBMRegressor):
        raise SurrogateError(f"OddSHAP surrogate is {type(sur).__name__}, not LGBMRegressor")


def shapiq_kadd_sample(n: int, budget: int, seed: int, order: int = 3, pairing: bool = True):
    """(coalitions, weights, approximator) exactly as ``common.build_baseline("kADDSHAP-<order>")``
    samples them: the harness class, ``random_state=seed``, one ``sample(budget)``.  Weights are
    shapiq's exp(log_kernel(|S|) + log_adjustment(S)) (1e8 on the empty and grand coalition)."""
    C = _common()
    ap = C.stable_regression("kADDSHAP")(n, max_order=order, pairing_trick=pairing, random_state=seed)
    ap._sampler.sample(budget)
    coal = ap._sampler.coalitions_matrix
    w = np.exp(ap._init_log_kernel_weights(1)[coal.sum(1)] + ap._sampler.log_sampling_adjustment_weights)
    return coal, w, ap


def kadd_kernel_estimate(game, n: int, budget: int, seed: int, order: int = 3, info: dict | None = None):
    """kADD-SHAP of ``order`` on shapiq's own paired sample, by the kernel solver.  ``game`` is
    called once, on the sampled coalitions.  Returns the Shapley estimates (n,)."""
    from . import kadd_kernel

    coal, w, _ = shapiq_kadd_sample(n, budget, seed, order=order, pairing=True)
    vals = np.asarray(game(coal), dtype=np.float64)
    res = kadd_kernel.solve_kadd(coal, w, vals, order=order)
    if not res.separated:          # recorded by common.run_call in the row's warnings column
        import warnings

        warnings.warn(f"kadd_kernel rank not separated: {res.tag()}", RuntimeWarning, stacklevel=2)
    if info is not None:
        info.update(solver=res.tag(), path=res.path, rank=res.rank, gap=res.gap,
                    separated=res.separated, m_kernel=res.m_kernel,
                    solver_seconds=res.seconds.get("total"))
    return res.phi


def rev_fn(name: str, n: int, budget: int, seed: int, info: dict | None = None):
    """Callable game -> Shapley estimates of one rev-pool baseline (for ``common.run_call``).
    ``info`` (optional dict) receives ``solver`` (path, rank, gap) for kernel-solved calls and
    ``surrogate`` for OddSHAP."""
    C = _common()
    if name not in {b for b, _ in rev_baselines(n, require_validated=False)}:
        raise ValueError(f"{name} is not in the rev pool at n = {n}")
    if uses_kernel_solver(name, n):
        return lambda game: kadd_kernel_estimate(game, n, budget, seed, 3, info)
    if name.startswith("OddSHAP"):
        def run(game):
            from shapiq import approximator as A

            ap = A.OddSHAP(n, interaction_factor=C.oddshap_factor(name, n, budget), random_state=seed)
            assert_lightgbm_surrogate(ap)
            if info is not None:
                info["surrogate"] = type(ap._surrogate_template).__name__
            return C.sv_from_iv(ap.approximate(budget, game), n)
        return run
    return C.build_baseline(name, n, budget, seed)


def rev_build(name: str, game, n: int, budget: int, seed: int):
    """Run one rev-pool baseline on ``game``: returns (estimates (n,), info dict)."""
    info: dict = {"config": rev_config(name, n, budget)}
    phi = np.asarray(rev_fn(name, n, budget, seed, info)(game), dtype=np.float64)
    return phi, info
