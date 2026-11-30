"""shapcub: exact Shapley cubature rules.

Deterministic rules that return exact Shapley values for every game whose Harsanyi dividends
vanish above a given size (the *interaction degree of exactness*), from a fixed set of
coalition values:

* :func:`hermite` -- end-layer rules H(a, b), exact to order ``a + b``;
* :func:`simpson_oa` -- Simpson's rule with a shared strength-5 orthogonal-array midpoint;
* :func:`hybrid` -- end-layer derivatives plus the orthogonal-array midpoint;
* :func:`ffd_rd` -- the published FFD-RD rule of Zhou, Mee, Hamers and Zheng (JASA 2025).

A game is any callable on boolean coalition arrays of shape ``(m, n)`` returning ``m`` floats.
The optional module ``shapcub.shapiq_compat`` wraps the rules as ``shapiq`` approximators.

In every rule ``seed=None`` (the default) means "no random column assignment" (deterministic),
not fresh randomness; ``ffd_rd`` is Algorithm 1 as published only with an explicit ``seed``.
Outside its exactness class every rule is biased and not efficient; see the "Fails on"
paragraphs of the rule docstrings, ``CubatureResult.efficiency_gap`` and
``shapcub.theory.weight_norm`` (noise amplification).
"""
from . import designs, games, rules, theory
from .rules import CubatureResult, ffd_rd, hermite, hybrid, simpson_oa
from .theory import error_constant, lower_bound, n_evaluations

__version__ = "0.1.0"

__all__ = [
    "designs",
    "games",
    "rules",
    "theory",
    "CubatureResult",
    "hermite",
    "simpson_oa",
    "hybrid",
    "ffd_rd",
    "lower_bound",
    "n_evaluations",
    "error_constant",
    "__version__",
]
