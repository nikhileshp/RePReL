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

TERMINAL = 11.0
ROLE_PICKUP = frozenset({"at(taxi,Location)", "at(P,Location)"})
ROLE_DROP = frozenset({"at(taxi,Location)", "dest(P,Location)"})


def taxi_verifier(
    n: int = 2, *, distinct: bool = True, fail: bool = True, pairs: int = 320,
    episodes: int = 60, layout: str = "five", seed: int = 0,
) -> Verifier:  # fmt: skip
    """Verifier with the settings agreed for Taxi: failure on, terminal reward 11."""
    dom = TaxiDomain(num_passengers=n, layout=layout, distinct_pickups=distinct, max_steps=200)
    planner = make_taxi_planner(terminal_reward=TERMINAL)
    return Verifier(
        dom, planner, TaxiAdapter(dom), build_node_sets(dom, planner.operator_specs),
        SubtaskSemantics(fail_on_precondition_break=fail),
        pairs=pairs, explore_episodes=episodes, seed=seed,
    )  # fmt: skip


def spec_of(verifier: Verifier, name: str) -> OperatorSpec:
    return next(s for s in verifier.planner.operator_specs if s.name == name)


def dfoci(verifier: Verifier) -> Any:
    return make_abstraction("dfoci", spec="taxi", signature=verifier.domain.predicates)


@cache
def taxi_refine(
    operator: str = "pickup", start: str = "empty", policy: str = "never", n: int = 2,
    distinct: bool = True, fail: bool = True,
) -> RefineResult:  # fmt: skip
    """Baseline refinement on Taxi; results are shared between tests."""
    v = taxi_verifier(n, distinct=distinct, fail=fail)
    names = frozenset(node.name for node in v.node_sets[operator].state_nodes())
    initial = names if start == "all" else frozenset()
    return refine(v, spec_of(v, operator), initial, policy=ExceptionPolicy(policy))
