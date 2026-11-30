"""``shapiq`` approximators built on the cubature rules (optional; needs ``shapiq``).

>>> from shapcub.shapiq_compat import HybridSHAP          # doctest: +SKIP
>>> iv = HybridSHAP(n=16).approximate(budget=600, game=game)  # doctest: +SKIP

The rules are fixed designs with a fixed number of coalition values:

* a budget above ``required_budget()`` is NOT spent (``estimation_budget`` of the returned
  ``InteractionValues`` is the number actually used; tables made with ``shapiq_benchmark.run``
  list the requested budget, so request exactly ``required_budget()`` there);
* a smaller budget triggers a documented fall-back, announced by a ``UserWarning``; the
  approximators never evaluate more than ``budget`` distinct coalitions.

Unlike KernelSHAP or kADD-SHAP, the estimates are NOT efficient outside the exactness class
(they do not sum to ``v(N) - v(empty)``) unless ``efficient=True`` is passed.

Tested against shapiq 1.8 only; the wrappers use the internals ``Approximator.__init__``
keywords, ``_interaction_lookup``, ``approximation_index`` and the ``InteractionValues``
constructor.
"""
from __future__ import annotations

import hashlib
import warnings
from math import comb
from typing import Any, Callable

import numpy as np

try:
    from shapiq.approximator.base import Approximator
    from shapiq.interaction_values import InteractionValues
except Exception as exc:  # pragma: no cover - exercised only without shapiq
    raise ImportError(
        "shapcub.shapiq_compat needs the optional dependency 'shapiq' "
        "(pip install 'shapcub[shapiq]'; shapiq 1.8 needs Python >= 3.12)"
    ) from exc

from . import designs, rules, theory
from .rules import CubatureResult

__all__ = ["HermiteSHAP", "HybridSHAP"]


def _uniform_split(game: Callable, n: int) -> CubatureResult:
    """Budget below 2n + 2: only v(empty) and v(N) are evaluated."""
    ends = np.zeros((2, n), dtype=bool)
    ends[1] = True
    v = np.asarray(game(ends), dtype=float).reshape(-1)
    v0, vN = float(v[0]), float(v[1])
    return CubatureResult(
        values=np.full(n, (vN - v0) / n),
        n_evaluations=2,
        efficiency_gap=0.0,
        rule="uniform_split",
        exact_order=0,
        empty_value=v0,
        grand_value=vN,
    )


def _level_key(aa: int, bb: int) -> tuple[int, int, int]:
    """Preference among end-layer levels: highest exactness order first, then the most
    balanced level (smallest ``max(a', b')``: smallest error constants and cost), then larger a'."""
    return (aa + bb, -max(aa, bb), aa)


class _CubatureApproximator(Approximator):
    """Common machinery: argument checks, budget check, fall-back, ``InteractionValues``."""

    valid_indices = ("SV",)
    _full_name = "rule"

    def __init__(
        self,
        n: int,
        a: int,
        b: int,
        random_state: int | None,
        index: str,
        max_order: int,
        top_order: bool,
        efficient: bool,
        batch_size: int | None,
    ) -> None:
        if index != "SV" or max_order != 1 or top_order:
            raise ValueError(
                f"{type(self).__name__} only estimates Shapley values (index='SV', max_order=1, "
                f"top_order=False); got index={index!r}, max_order={max_order!r}, "
                f"top_order={top_order!r}"
            )
        super().__init__(n=n, max_order=1, index="SV", top_order=False, random_state=random_state)
        self.a, self.b = int(a), int(b)
        self.efficient = bool(efficient)
        self.batch_size = batch_size
        #: the :class:`shapcub.rules.CubatureResult` of the last call (efficiency gap, levels ...)
        self.last_result_: CubatureResult | None = None

    # -- to be provided by subclasses
    def _full_cost(self) -> int:
        raise NotImplementedError

    def _full_rule(self, game: Callable) -> CubatureResult:
        raise NotImplementedError

    def _extra_fallback(self, budget: int):
        """Optional non-Hermite fall-back: ``(description, cost, exact_order, run)`` or ``None``."""
        return None

    def _identity(self) -> tuple:
        return (type(self), self.n, self.a, self.b, self._random_state, self.efficient)

    # -- shared
    def _fallback_level(self, budget: int) -> tuple[int, int] | None:
        """Best level H(a', b') with a' <= a, b' <= b whose cost fits the budget.

        "Best" = highest exactness order ``a' + b'``; among levels of the same order the most
        balanced one (smallest ``max(a', b')``), then the larger ``a'``.  This is not the most
        expensive level that fits: H(4,1) costs more than H(3,3) but has a lower order.
        """
        best, best_key = None, None
        for aa in range(1, self.a + 1):
            for bb in range(1, self.b + 1):
                if theory.hermite_count(self.n, aa, bb) <= budget:
                    key = _level_key(aa, bb)
                    if best_key is None or key > best_key:
                        best, best_key = (aa, bb), key
        return best

    def required_budget(self) -> int:
        """Number of distinct coalitions the full rule evaluates."""
        return self._full_cost()

    def approximate(
        self,
        budget: int,
        game: Callable[[np.ndarray], np.ndarray],
        **kwargs: Any,  # noqa: ARG002
    ) -> InteractionValues:
        """Shapley values (index ``"SV"``, order 1) from at most ``budget`` coalition values.

        Uses the full rule when ``budget >= required_budget()``.  Otherwise it falls back, with
        a ``UserWarning`` that names the rule used, to (in this order of preference)

        1. for :class:`HybridSHAP` only: the shared-array Simpson rule, if it fits;
        2. the end-layer level H(a', b') (``a' <= a``, ``b' <= b``) of the highest exactness
           order that fits (ties: the most balanced level);
        3. the uniform split ``(v(N) - v(empty)) / n`` when even H(1,1) (2n + 2 values) does
           not fit.

        A larger budget is not used: the rules are fixed designs, and ``estimation_budget`` of
        the result is the number of coalitions actually evaluated.  The values are exact on
        the rule's class (``last_result_.exact_order``) and not efficient outside it unless
        the approximator was built with ``efficient=True``.
        """
        budget = int(budget)
        if budget < 2:
            raise ValueError("a budget of at least 2 coalitions is needed")
        name = type(self).__name__
        # Cheap screen first: computing the exact cost may need to build a large array.
        full = self._full_cost() if budget >= self._cost_lower_bound() else None
        if full is not None and budget >= full:
            result = self._full_rule(game)
        else:
            if full is not None:
                need = f"the {full} coalitions"
            else:
                need = f"the more than {self._cost_lower_bound()} coalitions"
            extra = self._extra_fallback(budget)
            level = self._fallback_level(budget)
            if extra is not None:
                description, cost, order, run = extra
                warnings.warn(
                    f"{name}: budget {budget} is below {need} needed by {self._full_name}; "
                    f"falling back to {description} with {cost} coalitions (exact up to "
                    f"interaction order {order}).",
                    UserWarning,
                    stacklevel=2,
                )
                result = run(game)
            elif level is not None:
                cost = theory.hermite_count(self.n, *level)
                warnings.warn(
                    f"{name}: budget {budget} is below {need} needed by {self._full_name}; "
                    f"falling back to the end-layer rule H({level[0]},{level[1]}) with {cost} "
                    f"coalitions, the level of the highest exactness order that fits (exact "
                    f"only up to interaction order {level[0] + level[1]}).",
                    UserWarning,
                    stacklevel=2,
                )
                result = rules.hermite(game, self.n, *level, batch_size=self.batch_size)
            else:
                warnings.warn(
                    f"{name}: budget {budget} is below the "
                    f"{theory.hermite_count(self.n, 1, 1)} coalitions of the smallest end-layer "
                    "rule H(1,1); returning the uniform split (v(N) - v(empty)) / n.",
                    UserWarning,
                    stacklevel=2,
                )
                result = _uniform_split(game, self.n)
        if result.n_evaluations > budget:  # pragma: no cover - guarded by the cost formulas
            raise RuntimeError("internal error: budget exceeded")
        self.last_result_ = result

        estimate = result.efficient_values() if self.efficient else result.values
        values = np.zeros(len(self._interaction_lookup), dtype=float)
        if () in self._interaction_lookup:
            values[self._interaction_lookup[()]] = result.empty_value
        for i in range(self.n):
            values[self._interaction_lookup[(i,)]] = estimate[i]
        return InteractionValues(
            values=values,
            index=self.approximation_index,
            interaction_lookup=self._interaction_lookup,
            baseline_value=result.empty_value,
            min_order=self.min_order,
            max_order=self.max_order,
            n_players=self.n,
            estimated=True,
            estimation_budget=result.n_evaluations,
            target_index=self.index,
        )

    def _cost_lower_bound(self) -> int:
        """A cheap lower bound on ``_full_cost()`` (no array is built); 0 = no screening."""
        return 0

    # -- identity: shapiq's base class compares n, order, index and random_state only
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Approximator):
            raise TypeError("Cannot compare Approximator with other types.")
        return isinstance(other, _CubatureApproximator) and self._identity() == other._identity()

    def __ne__(self, other: object) -> bool:
        return not self.__eq__(other)

    def __hash__(self) -> int:
        return hash(self._identity())

    def _repr_fields(self) -> str:
        return f"a={self.a}, b={self.b}"

    def __repr__(self) -> str:
        tail = ", efficient=True" if self.efficient else ""
        return (
            f"{type(self).__name__}(n={self.n}, {self._repr_fields()}, "
            f"random_state={self._random_state}{tail})"
        )


class HermiteSHAP(_CubatureApproximator):
    """End-layer Hermite rule H(a, b) as a ``shapiq`` approximator (index ``"SV"``, order 1).

    Evaluations: ``required_budget() = shapcub.theory.hermite_count(n, a, b)`` coalitions
    (``n^2 + n + 2`` for the default H(2,2)), all of size ``<= a`` or ``>= n - b``.

    Exact on: games whose dividends vanish above size ``a + b``.

    Fails on: games with larger dividends, with error constants that grow like ``k^(b-1)`` in
    the dividend size ``k`` (see :func:`shapcub.rules.hermite`); the values are then not efficient, and on
    threshold / majority games they are all 0.  Not for noisy value functions at depth >= 3.

    Not new as a design at the symmetric levels: at budgets of exactly ``2n + 2`` and
    ``n^2 + n + 2`` shapiq's ``kADDSHAP`` (orders 2 and 3) evaluates the same coalitions as
    H(1,1) and H(2,2) and is efficient; on random order-7 games (n = 12, 16, 30) it was 1.0 to
    3.4 times more accurate than these closed forms.

    Args:
        n: number of players.
        a, b: depth of the bottom and top end layers (integers >= 1).
        random_state: accepted for API compatibility only; the rule is deterministic.
        index, max_order, top_order: must be ``"SV"``, 1 and ``False`` (anything else raises
            ``ValueError``; they exist so that ``shapiq_benchmark`` can build the approximator).
        efficient: return ``last_result_.efficient_values()`` (uniform additive correction).
        batch_size: evaluate the game in chunks of this many coalitions.
    """

    def __init__(
        self,
        n: int,
        a: int = 2,
        b: int = 2,
        random_state: int | None = None,
        *,
        index: str = "SV",
        max_order: int = 1,
        top_order: bool = False,
        efficient: bool = False,
        batch_size: int | None = None,
    ) -> None:
        a, b = rules._as_int(a, "a"), rules._as_int(b, "b")
        if a < 1 or b < 1:
            raise ValueError("need a >= 1 and b >= 1")
        super().__init__(n, a, b, random_state, index, max_order, top_order, efficient, batch_size)
        self._full_name = f"H({self.a},{self.b})"

    def _full_cost(self) -> int:
        return theory.hermite_count(self.n, self.a, self.b)

    def _full_rule(self, game: Callable) -> CubatureResult:
        return rules.hermite(game, self.n, self.a, self.b, levels=True, batch_size=self.batch_size)


class HybridSHAP(_CubatureApproximator):
    """Hybrid rule (end layers of depth 2 + strength-5 array midpoint) as a ``shapiq``
    approximator (index ``"SV"``, order 1).

    Evaluations: ``required_budget()`` coalitions, about ``N5(n) + n^2 + n`` (528 at n = 16,
    2 978 at n = 30, 43 070 at n = 101); computed on first use because it needs the array.

    Exact on: games whose dividends vanish above size 4.

    Fails on: games with dividends of size >= 5 (array aliasing from size 5, quadrature error
    from size 7, growing linearly with the size); the values are then not efficient, null
    players do not get 0, and threshold / majority games are far off.  See
    :func:`shapcub.rules.hybrid`.

    Fall-back when the budget is too small: the shared-array Simpson rule
    (:func:`shapcub.rules.simpson_oa`, also exact to order 4, ``N5(n) + 2n`` coalitions) if it
    fits, otherwise the best end-layer level H(a', b') with ``a', b' <= 2``.

    Args:
        n: number of players.
        array: optional strength-5 orthogonal array with at least ``n`` columns and entries
            0/1 (default: the mother array of :func:`shapcub.designs.oa_strength5`).
        random_state: seed of the assignment of array columns to players, passed as ``seed``
            to :func:`shapcub.rules.hybrid`: ``None`` keeps the first ``n`` columns in order
            (deterministic -- NOT fresh randomness as elsewhere in shapiq); an integer draws
            ``n`` columns of the whole array at random.
        check_array: verify the strength of a user-supplied ``array`` at construction
            (:func:`shapcub.designs.check_strength5`).
        index, max_order, top_order, efficient, batch_size: as in :class:`HermiteSHAP`.
    """

    _full_name = "the hybrid rule"

    def __init__(
        self,
        n: int,
        array: np.ndarray | None = None,
        random_state: int | None = None,
        *,
        check_array: bool = True,
        index: str = "SV",
        max_order: int = 1,
        top_order: bool = False,
        efficient: bool = False,
        batch_size: int | None = None,
    ) -> None:
        super().__init__(n, 2, 2, random_state, index, max_order, top_order, efficient, batch_size)
        if array is not None:
            array = designs.as_binary_array(array)
            if array.shape[1] < n:
                raise ValueError(f"array must have at least n = {n} columns")
            if check_array:
                designs.check_strength5(array)
        self._array = array
        self._array_id = None
        if array is not None:
            digest = hashlib.blake2b(np.packbits(array).tobytes(), digest_size=16).hexdigest()
            self._array_id = (array.shape, digest)
        self._costs: dict[str, int] = {}

    def _cost(self, rule: str) -> int:
        if rule not in self._costs:
            self._costs[rule] = theory.n_evaluations(
                rule, self.n, array=self._array, seed=self._random_state
            )
        return self._costs[rule]

    def _full_cost(self) -> int:
        return self._cost("hybrid")

    def _cost_lower_bound(self) -> int:
        # Only for the largest default arrays (n >= 257: 524 288 x 512, about 0.3 GB), so that
        # a small budget does not build them.  A strength-5 array has at least
        # 1 + n + C(n, 2) distinct rows (Rao's bound, which also holds for the support of a
        # weighted design); the Simpson and hybrid rules evaluate all of them.
        n = self.n
        if self._array is None and designs.oa_strength5_rows(n) > 100_000:
            return 1 + n + comb(n, 2)
        return 0

    def _run(self, rule: Callable, game: Callable, **kwargs: Any) -> CubatureResult:
        return rule(
            game,
            self.n,
            array=self._array,
            seed=self._random_state,
            batch_size=self.batch_size,
            check_array=False,  # checked at construction
            **kwargs,
        )

    def _full_rule(self, game: Callable) -> CubatureResult:
        return self._run(rules.hybrid, game, levels=True)

    def _extra_fallback(self, budget: int):
        if budget < self._cost_lower_bound():
            return None
        cost = self._cost("simpson_oa")
        if cost > budget:
            return None
        return ("the shared-array Simpson rule", cost, 4, lambda game: self._run(rules.simpson_oa, game))

    def _identity(self) -> tuple:
        return (*super()._identity(), self._array_id)

    def _repr_fields(self) -> str:
        if self._array is None:
            return "array=None"
        return f"array=<{self._array.shape[0]} x {self._array.shape[1]}>"
