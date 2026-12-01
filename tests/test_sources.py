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
    c = Counters(verifier_calls=2, explore_steps=5, test_steps=7, attribution_steps=11)
    assert c.simulator_steps == 23
    snap = c.snapshot()
    c.test_steps += 1
    assert snap.test_steps == 7 and snap is not c


def test_every_recorded_state_is_in_scope_of_its_operator() -> None:
    dom = Grabber(n_items=3)
    found = explored_states(dom, GrabberPlanner(), np.random.default_rng(0), 30, Counters())
    assert {op.name for _, op in found} == {"get", "put"}
    assert all(op.precondition_holds(s, signature=dom.predicates) for s, op in found)
    assert all(not op.is_terminated(s, signature=dom.predicates) for s, op in found)


def test_exploration_steps_are_counted_exactly() -> None:
    dom = CountingGrabber(n_items=2)
    counters = Counters()
    explored_states(dom, GrabberPlanner(), np.random.default_rng(1), 20, counters)
    assert counters.explore_steps == dom.calls > 0


def test_same_seed_gives_the_same_states() -> None:
    a = explored_states(Switches(), SwitchesPlanner(), np.random.default_rng(3), 10, Counters())
    b = explored_states(Switches(), SwitchesPlanner(), np.random.default_rng(3), 10, Counters())
    assert a == b


def test_determinism_check_tells_switches_from_noisy() -> None:
    for dom, expected in ((Switches(), True), (Noisy(), False)):
        states = [dom.reset(np.random.default_rng(k)) for k in range(40)]
        samples = [(s, a) for s in states for a in dom.actions[:5]]
        assert is_deterministic(dom, samples) is expected


def test_predicate_declared_static_that_changes_is_an_error() -> None:
    class WrongStatic(Switches):
        static_predicates = frozenset({"dusty"})

    with pytest.raises(ValueError, match=r"dusty.*static"):
        explored_states(WrongStatic(), SwitchesPlanner(), np.random.default_rng(0), 20, Counters())
