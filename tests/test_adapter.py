"""Tests of the domain adapters and of the registry the verifier looks them up in.

An adapter tells the verifier which states of a domain are legal. The verifier manufactures
states by editing recorded ones, so a wrong ``is_valid`` would either let impossible states
into the comparison or throw away states the agent can really reach.
"""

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
    """``make_adapter`` finds the adapter by the domain's registry name."""
    # tests/synthetic_domains.py registers one adapter class per made-up domain on import
    assert isinstance(make_adapter(Grabber()), GrabberAdapter)
    assert isinstance(make_adapter(Switches()), SwitchesAdapter)


def test_unregistered_domain_is_an_error_naming_it_and_the_registered_ones() -> None:
    """A domain with no adapter fails with a message that says what is registered."""

    class Unknown(Switches):
        """A domain whose name nobody registered an adapter for."""

        name = "nowhere"

    # the message must name the missing domain and list the known ones (grabber is one)
    with pytest.raises(KeyError, match=r"nowhere.*grabber"):
        make_adapter(Unknown())


# One domain of each shape: free booleans, booleans tied by an invariant, and positions.
@pytest.mark.parametrize("dom", [Switches(), SwitchesMirror(), Grabber(n_items=3)])
def test_every_state_reached_by_random_play_is_valid(dom: Domain) -> None:
    """``is_valid`` never rejects a state the simulator itself produced."""
    adapter = make_adapter(dom)
    # 200 states of uniformly random play; a single rejection would mean the adapter is
    # stricter than the domain and the verifier would discard reachable states
    assert all(adapter.is_valid(s) for s in rollout_states(dom, 200))


def test_contradictory_states_are_rejected() -> None:
    """``is_valid`` rejects hand-built states that break a rule of the domain."""
    dom = Grabber(n_items=2)
    adapter = make_adapter(dom)
    # the typed objects of the domain, needed to build states by hand
    objects = dom.reset(np.random.default_rng(0)).objects

    def state(*texts: str) -> State:
        """A Grabber state from atom texts; the marker's fixed position is always added."""
        return State(frozenset(Atom.parse(t) for t in ("at(m1,x4)", *texts)), objects)

    # a legal state: one hand position, i1 lying on a position, i2 held
    assert adapter.is_valid(state("at(hand,x1)", "at(i1,x2)", "held(i2)"))
    # i1 is both lying on a position and held
    assert not adapter.is_valid(state("at(hand,x1)", "at(i1,x2)", "held(i1)", "at(i2,x3)"))
    # two items are held at once
    assert not adapter.is_valid(state("at(hand,x1)", "held(i1)", "held(i2)"))
    # the hand is at two positions
    assert not adapter.is_valid(state("at(hand,x1)", "at(hand,x2)", "at(i1,x2)", "at(i2,x3)"))
    # SwitchesMirror keeps sealed(s) equal to locked(s); locked without sealed breaks that
    mirror = SwitchesMirror()
    objects = mirror.reset(np.random.default_rng(0)).objects
    broken = State(frozenset({Atom.parse("locked(s1)")}), objects)
    assert not make_adapter(mirror).is_valid(broken)


# Small instances, so that listing every state stays cheap.
@pytest.mark.parametrize("dom", [Switches(n=2), Grabber(n_items=2)])
def test_enumeration_is_valid_duplicate_free_and_covers_random_play(dom: Domain) -> None:
    """``enumerate_states`` lists every legal state exactly once.

    The exact solver (the ground check) sweeps this list, so a missing or repeated state
    would make its "ground truth" wrong.
    """
    adapter = make_adapter(dom)
    # enumerate_states is not part of the base adapter protocol, hence the type: ignore
    listed = list(adapter.enumerate_states())  # type: ignore[attr-defined]
    # no state twice, and every listed state passes the adapter's own legality test
    assert len(listed) == len(set(listed)) and all(adapter.is_valid(s) for s in listed)
    # completeness, checked from the outside: whatever random play reaches is in the list
    assert set(rollout_states(dom, 300)) <= set(listed)
