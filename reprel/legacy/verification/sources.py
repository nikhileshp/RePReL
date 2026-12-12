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


# ``@traced`` writes one line to the run log each time this function is called.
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
    # Predicate signature (predicate -> argument types), needed to evaluate operator
    # preconditions and termination conditions on a state.
    signature = domain.predicates
    # Predicates the domain declares as never changing; checked after every step below.
    static = domain.static_predicates
    # The result: every (state, active operator) met, in the order met, repeats included.
    found: list[tuple[State, OperatorInstance]] = []
    for _ in range(episodes):
        # Start an episode and read off the goal the planner has to reach from it.
        state = domain.reset(rng)
        goal = domain.goal(state)
        # ``steps`` counts primitive steps of this episode; ``over`` is set when it ends.
        steps = 0
        over = False
        # Each pass of this loop asks the planner once and runs one operator for a while.
        while not over and steps < domain.max_steps:
            # Plan from the current state. When no plan exists nothing more can be
            # recorded for this episode, so go on to the next one.
            try:
                plan = planner.plan(state, goal)
            except PlanningFailure:
                break
            # The active operator is the first one in the plan that has not yet completed.
            op = next((o for o in plan if not o.is_terminated(state, signature=signature)), None)
            # Every operator of the plan has completed: the task is done, end the episode.
            if op is None:
                break
            # Steps taken so far, to notice below when this operator allowed none.
            steps_before = steps
            # Let the random agent act under this operator for at most max_operator_steps.
            for _ in range(max_operator_steps):
                # Outside the operator's precondition the subtask is not defined, so such
                # a state is not recorded; leave the inner loop and ask the planner again.
                if not op.precondition_holds(state, signature=signature):
                    break
                # Record the state before acting: this is a state the operator's learner
                # would really be asked to act in.
                found.append((state, op))
                # Uniformly random primitive action; a random agent spreads over many states.
                action = domain.actions[int(rng.integers(domain.n_actions))]
                tr = domain.step(state, action, rng)
                # Charge the step to exploration and to this episode's step limit.
                counters.explore_steps += 1
                steps += 1
                # A declared-static predicate that changes would never be perturbed or
                # compared by the verifier, so stop with an error instead of going on.
                _check_static(state, tr.next_state, static)
                state = tr.next_state
                # The environment ended the episode, or the step limit was reached: leave
                # both loops (``over`` stops the outer one).
                if tr.done or steps >= domain.max_steps:
                    over = True
                    break
                # The operator completed: leave the inner loop so the planner picks the next.
                if op.is_terminated(state, signature=signature):
                    break
            # No step was possible: the planner proposed an operator whose precondition does
            # not hold here. Asking again from the same state would give the same answer, so
            # the episode ends instead of looping for ever.
            if steps == steps_before:
                break
    return found


def _check_static(before: State, after: State, static: frozenset[str]) -> None:
    """Raise ValueError if a step added or removed an atom of a predicate declared static."""
    # Nothing is declared static, so there is nothing to check.
    if not static:
        return
    # The atoms that the step made true and the atoms it made false.
    added, removed = before.diff(after)
    # Any changed atom of a static predicate means the declaration is wrong.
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
        # The same state and action with two differently seeded generators: in a
        # deterministic domain the generator is not used and the results are equal.
        first = domain.step(state, action, np.random.default_rng(1))
        second = domain.step(state, action, np.random.default_rng(2))
        # These two steps are part of the cost of preparing the verifier.
        if counters is not None:
            counters.explore_steps += 2
        # One difference in next state, reward or episode end is enough to say no. The
        # verifier compares single steps, which is only meaningful without randomness.
        if (first.next_state, first.reward, first.done) != (
            second.next_state,
            second.reward,
            second.done,
        ):
            return False
    # No sample differed. This is evidence from the samples given, not a proof.
    return True
