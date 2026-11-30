"""The reference the kernel solver must reproduce: shapiq 1.8.0 kADD-SHAP as patched in
``experiments/common.py`` (``stable_regression("kADDSHAP")``, gelsy minimum-norm path)."""
from __future__ import annotations

import numpy as np

from . import _paths  # noqa: F401
from . import kadd_kernel


def harness_kadd(game, n: int, budget: int, seed: int, order: int = 3, pairing: bool = True,
                 force_gelsy: bool = False):
    """Run the harness's kADD-SHAP exactly as ``common.build_baseline`` does and return
    (phi, coalitions, weights, solver) where solver is the harness's ``e2_solver``
    ("lstsq" = gelsy, "chunked" = normal equations).  ``force_gelsy`` raises ``LEAN_BYTES`` for
    this call only (restored afterwards) so that large matrices also take the gelsy path."""
    import common as C

    old = C.LEAN_BYTES
    if force_gelsy:
        C.LEAN_BYTES = float("inf")
    try:
        ap = C.stable_regression("kADDSHAP")(n, max_order=order, pairing_trick=pairing, random_state=seed)
        phi = C.sv_from_iv(ap.approximate(budget, game), n)
    finally:
        C.LEAN_BYTES = old
    coal = ap._sampler.coalitions_matrix
    w = np.exp(ap._init_log_kernel_weights(1)[coal.sum(1)] + ap._sampler.log_sampling_adjustment_weights)
    return phi, coal, w, ap.e2_solver


def compare(game, n: int, budget: int, seed: int, order: int = 3, pairing: bool = True,
            force_gelsy: bool = False, path: str = "auto") -> dict:
    """Kernel solver vs harness on the same sample: relative difference of the Shapley values."""
    ref, coal, w, solver = harness_kadd(game, n, budget, seed, order, pairing, force_gelsy)
    res = kadd_kernel.solve_kadd(coal, w, game(coal), order=order, path=path)
    rel = float(np.linalg.norm(res.phi - ref) / max(np.linalg.norm(ref), 1e-300))
    p = sum(__import__("math").comb(n, k) for k in range(order + 1))
    return dict(n=n, budget=budget, seed=seed, order=order, pairing=pairing, m=len(coal), p=p,
                harness_solver=solver, path=res.path, m_kernel=res.m_kernel, rank=res.rank,
                gap=res.gap, min_pivot_rel=res.min_pivot_rel, separated=res.separated, n_unpaired=res.n_unpaired,
                rel_diff=rel, seconds=res.seconds.get("total"))
