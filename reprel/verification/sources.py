"""Where the verifier's base states come from, and the check that a domain is deterministic."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from reprel.core.domain import Action, Domain
from reprel.core.state import State
from reprel.logging.runlog import traced
from reprel.planning.operators import OperatorInstance
from reprel.planning.planner import Planner, PlanningFailure

from .counters import Counters


@traced
def explored_states(
    domain: Domain,
    planner: Planner,
    rng: np.random.Generator,
    episodes: int,
    counters: Counters,
    max_operator_steps: int = 50,
) -> list[tuple[State, OperatorInstance]]:
    """States met while the planner chooses operators and a uniformly random agent acts.

    A state is recorded with the operator that is active in it, and only while that
    operator's precondition holds and it has not completed. When the precondition breaks or
    the operator runs for ``max_operator_steps``, the planner is asked again.

    Raises:
        ValueError: if an atom of a predicate declared static was seen to change.
    """
    signature = domain.predicates
    static = domain.static_predicates
    found: list[tuple[State, OperatorInstance]] = []
    for _ in range(episodes):
        state = domain.reset(rng)
        goal = domain.goal(state)
        steps = 0
        over = False
        while not over and steps < domain.max_steps:
            try:
                plan = planner.plan(state, goal)
            except PlanningFailure:
                break
            op = next((o for o in plan if not o.is_terminated(state, signature=signature)), None)
            if op is None:
                break
            for _ in range(max_operator_steps):
                if not op.precondition_holds(state, signature=signature):
                    break
                found.append((state, op))
                action = domain.actions[int(rng.integers(domain.n_actions))]
                tr = domain.step(state, action, rng)
                counters.explore_steps += 1
                steps += 1
                _check_static(state, tr.next_state, static)
                state = tr.next_state
                if tr.done or steps >= domain.max_steps:
                    over = True
                    break
                if op.is_terminated(state, signature=signature):
                    break
    return found


def _check_static(before: State, after: State, static: frozenset[str]) -> None:
    if not static:
        return
    added, removed = before.diff(after)
    for atom in (*added, *removed):
        if atom.pred in static:
            raise ValueError(
                f"predicate {atom.pred!r} is declared static but {atom} changed in a step"
            )


def is_deterministic(
    domain: Domain, samples: Sequence[tuple[State, Action]], counters: Counters | None = None
) -> bool:
    """True if stepping every sample twice, with different seeds, gives the same result."""
    for state, action in samples:
        first = domain.step(state, action, np.random.default_rng(1))
        second = domain.step(state, action, np.random.default_rng(2))
        if counters is not None:
            counters.explore_steps += 2
        if (first.next_state, first.reward, first.done) != (
            second.next_state,
            second.reward,
            second.done,
        ):
            return False
    return True
