"""Shared builders for Taxi acceptance tests (small layout, small budgets)."""

from __future__ import annotations

from functools import cache
from typing import Any

from reprel.abstraction import make_abstraction
from reprel.abstraction.nodes import build_node_sets
from reprel.domains.taxi import TaxiDomain
from reprel.domains.taxi_adapter import TaxiAdapter
from reprel.domains.taxi_planning import make_taxi_planner
from reprel.execution.subtask import SubtaskSemantics
from reprel.planning.operators import OperatorSpec
from reprel.verification.exceptions import ExceptionPolicy
from reprel.verification.refine import RefineResult, refine
from reprel.verification.verifier import Verifier

# Terminal reward of a Taxi subtask in these tests. With failure switched on, a failed step
# gets the negative of it. The environment pays +10 on such a step, so 11 leaves a net of -1,
# the same as the penalty for an illegal action.
TERMINAL = 11.0
# The kept sets that mention only the taxi and the operator's own passenger P: for ``pickup``
# where the taxi and P are, for ``drop`` where the taxi is and where P wants to go. The
# acceptance tests compare the refined sets with these.
ROLE_PICKUP = frozenset({"at(taxi,Location)", "at(P,Location)"})
ROLE_DROP = frozenset({"at(taxi,Location)", "dest(P,Location)"})


def taxi_verifier(
    n: int = 2, *, distinct: bool = True, fail: bool = True, pairs: int = 320,
    episodes: int = 60, layout: str = "five", seed: int = 0,
) -> Verifier:  # fmt: skip
    """Verifier with the settings agreed for Taxi: failure on, terminal reward 11."""
    # ``n`` passengers on the small ``five`` layout with short episodes. ``distinct`` makes
    # the passengers wait at different depots, so that a pickup cannot take the wrong one.
    dom = TaxiDomain(num_passengers=n, layout=layout, distinct_pickups=distinct, max_steps=200)
    planner = make_taxi_planner(terminal_reward=TERMINAL)
    # The adapter is built directly instead of through the registry. ``fail`` ends a subtask
    # as failed when its precondition breaks. ``pairs`` and ``episodes`` are the sampling
    # budget, kept small so that the tests run quickly.
    return Verifier(
        dom, planner, TaxiAdapter(dom), build_node_sets(dom, planner.operator_specs),
        SubtaskSemantics(fail_on_precondition_break=fail),
        pairs=pairs, explore_episodes=episodes, seed=seed,
    )  # fmt: skip


def spec_of(verifier: Verifier, name: str) -> OperatorSpec:
    """The operator called ``name`` among the operators of the verifier's planner."""
    return next(s for s in verifier.planner.operator_specs if s.name == name)


def dfoci(verifier: Verifier) -> Any:
    """The hand-written D-FOCI abstraction of Taxi, for comparison with refined kept sets."""
    # ``signature`` gives the argument types of every predicate of the verifier's domain.
    return make_abstraction("dfoci", spec="taxi", signature=verifier.domain.predicates)


# ``@cache`` stores the result per argument combination: refinement takes seconds, and
# several tests look at the same run.
@cache
def taxi_refine(
    operator: str = "pickup", start: str = "empty", policy: str = "never", n: int = 2,
    distinct: bool = True, fail: bool = True,
) -> RefineResult:  # fmt: skip
    """Baseline refinement on Taxi; results are shared between tests."""
    v = taxi_verifier(n, distinct=distinct, fail=fail)
    # Every state node of the operator, which is the kept set for ``start="all"``.
    names = frozenset(node.name for node in v.node_sets[operator].state_nodes())
    # Any other ``start`` means the empty kept set.
    initial = names if start == "all" else frozenset()
    # Run the add-and-prune loop. Only ``never`` and ``always`` work as ``policy`` here,
    # because ``dominated`` also needs an exact solution that this helper does not build.
    return refine(v, spec_of(v, operator), initial, policy=ExceptionPolicy(policy))
