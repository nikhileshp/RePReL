"""Tests of where the verifier's base states come from, and of its cost counters.

Base states are collected by letting the planner choose operators while a uniformly random
agent acts. Each state is recorded together with the operator that was active in it.
"""

import numpy as np
import pytest

from reprel.verification.counters import Counters
from reprel.verification.sources import explored_states, is_deterministic
from tests.synthetic_domains import (
    CountingGrabber,
    Grabber,
    GrabberPlanner,
    Noisy,
    Switches,
    SwitchesPlanner,
)


def test_counters_sum_the_three_sources_of_simulator_steps() -> None:
    """``simulator_steps`` is the sum of the step counters, and a snapshot is a real copy."""
    c = Counters(verifier_calls=2, explore_steps=5, test_steps=7, attribution_steps=11)
    # 5 + 7 + 11; verifier calls are not simulator steps (solve_steps is left at 0 here)
    assert c.simulator_steps == 23
    # a snapshot must not follow later changes: it is stored in reports as "cost so far"
    snap = c.snapshot()
    c.test_steps += 1
    assert snap.test_steps == 7 and snap is not c


def test_every_recorded_state_is_in_scope_of_its_operator() -> None:
    """A state is recorded only where its operator can run and has not yet completed."""
    dom = Grabber(n_items=3)
    # 30 episodes of random play under the planner's operators
    found = explored_states(dom, GrabberPlanner(), np.random.default_rng(0), 30, Counters())
    # both operators of the planner were met
    assert {op.name for _, op in found} == {"get", "put"}
    # the precondition holds and the termination condition does not, in every recorded pair
    assert all(op.precondition_holds(s, signature=dom.predicates) for s, op in found)
    assert all(not op.is_terminated(s, signature=dom.predicates) for s, op in found)


def test_exploration_steps_are_counted_exactly() -> None:
    """Every simulator step taken during exploration is booked as an explore step."""
    # CountingGrabber counts the calls to step() itself, independently of the counters
    dom = CountingGrabber(n_items=2)
    counters = Counters()
    explored_states(dom, GrabberPlanner(), np.random.default_rng(1), 20, counters)
    assert counters.explore_steps == dom.calls > 0


def test_same_seed_gives_the_same_states() -> None:
    """Exploration is reproducible: the same seed gives the same list of base states."""
    a = explored_states(Switches(), SwitchesPlanner(), np.random.default_rng(3), 10, Counters())
    b = explored_states(Switches(), SwitchesPlanner(), np.random.default_rng(3), 10, Counters())
    assert a == b


def test_determinism_check_tells_switches_from_noisy() -> None:
    """``is_deterministic`` accepts Switches and catches the random flip of Noisy.

    The verifier compares single steps, which is meaningful only in a deterministic domain.
    """
    for dom, expected in ((Switches(), True), (Noisy(), False)):
        # 40 start states, each with the first five actions (noop and flips among them)
        states = [dom.reset(np.random.default_rng(k)) for k in range(40)]
        samples = [(s, a) for s in states for a in dom.actions[:5]]
        assert is_deterministic(dom, samples) is expected


def test_predicate_declared_static_that_changes_is_an_error() -> None:
    """A wrong ``static_predicates`` declaration is detected during exploration.

    Static nodes are left out of the state key, so a predicate wrongly declared static
    would silently be ignored.
    """

    class WrongStatic(Switches):
        """Switches that claims ``dusty`` never changes, although ``dust_<s>`` toggles it."""

        static_predicates = frozenset({"dusty"})

    with pytest.raises(ValueError, match=r"dusty.*static"):
        explored_states(WrongStatic(), SwitchesPlanner(), np.random.default_rng(0), 20, Counters())
