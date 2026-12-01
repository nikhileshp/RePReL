import numpy as np
import pytest

from reprel.core.atoms import Atom
from reprel.core.domain import Domain
from reprel.core.state import State
from reprel.verification.adapter import make_adapter
from tests.synthetic_domains import (
    Grabber,
    GrabberAdapter,
    Switches,
    SwitchesAdapter,
    SwitchesMirror,
)
from tests.test_nodes import rollout_states


def test_make_adapter_returns_the_registered_adapter() -> None:
    assert isinstance(make_adapter(Grabber()), GrabberAdapter)
    assert isinstance(make_adapter(Switches()), SwitchesAdapter)


def test_unregistered_domain_is_an_error_naming_it_and_the_registered_ones() -> None:
    class Unknown(Switches):
        name = "nowhere"

    with pytest.raises(KeyError, match=r"nowhere.*grabber"):
        make_adapter(Unknown())


@pytest.mark.parametrize("dom", [Switches(), SwitchesMirror(), Grabber(n_items=3)])
def test_every_state_reached_by_random_play_is_valid(dom: Domain) -> None:
    adapter = make_adapter(dom)
    assert all(adapter.is_valid(s) for s in rollout_states(dom, 200))


def test_contradictory_states_are_rejected() -> None:
    dom = Grabber(n_items=2)
    adapter = make_adapter(dom)
    objects = dom.reset(np.random.default_rng(0)).objects

    def state(*texts: str) -> State:
        return State(frozenset(Atom.parse(t) for t in ("at(m1,x4)", *texts)), objects)

    assert adapter.is_valid(state("at(hand,x1)", "at(i1,x2)", "held(i2)"))
    assert not adapter.is_valid(state("at(hand,x1)", "at(i1,x2)", "held(i1)", "at(i2,x3)"))
    assert not adapter.is_valid(state("at(hand,x1)", "held(i1)", "held(i2)"))
    assert not adapter.is_valid(state("at(hand,x1)", "at(hand,x2)", "at(i1,x2)", "at(i2,x3)"))
    mirror = SwitchesMirror()
    objects = mirror.reset(np.random.default_rng(0)).objects
    broken = State(frozenset({Atom.parse("locked(s1)")}), objects)
    assert not make_adapter(mirror).is_valid(broken)


@pytest.mark.parametrize("dom", [Switches(n=2), Grabber(n_items=2)])
def test_enumeration_is_valid_duplicate_free_and_covers_random_play(dom: Domain) -> None:
    adapter = make_adapter(dom)
    listed = list(adapter.enumerate_states())  # type: ignore[attr-defined]
    assert len(listed) == len(set(listed)) and all(adapter.is_valid(s) for s in listed)
    assert set(rollout_states(dom, 300)) <= set(listed)
