"""Tests of ``TaxiAdapter``: the domain knowledge about Taxi that the verifier relies on.

The adapter says which Taxi states are legal, which values an argument may be changed to
when a state is edited, how to print a state, and how to list every state.
"""

import numpy as np
import pytest

from reprel.core.atoms import Atom
from reprel.core.state import State
from reprel.domains.taxi import TaxiDomain
from reprel.domains.taxi_adapter import TaxiAdapter
from reprel.verification.adapter import make_adapter


def walk(dom: TaxiDomain, resets: int = 50, steps: int = 40) -> list[State]:
    """States of uniformly random play: ``resets`` episodes of ``steps`` steps each."""
    rng = np.random.default_rng(0)
    states: list[State] = []
    for _ in range(resets):
        s = dom.reset(rng)
        for _ in range(steps):
            states.append(s)
            s = dom.step(s, dom.actions[int(rng.integers(dom.n_actions))], rng).next_state
    return states


def test_taxi_adapter_is_registered() -> None:
    """The verifier finds the Taxi adapter through the registry, by the domain's name."""
    assert isinstance(make_adapter(TaxiDomain(num_passengers=2)), TaxiAdapter)


# Both placement rules: passengers may share a pickup depot, or must wait at distinct ones.
@pytest.mark.parametrize("distinct", [False, True])
def test_every_state_reached_by_random_play_is_valid(distinct: bool) -> None:
    """``is_valid`` never rejects a state the simulator itself produced."""
    dom = TaxiDomain(num_passengers=3, layout="five", distinct_pickups=distinct)
    adapter = TaxiAdapter(dom)
    assert all(adapter.is_valid(s) for s in walk(dom))


def test_illegal_states_are_rejected() -> None:
    """Each rule of a legal Taxi state is enforced: one hand-built violation per rule."""
    dom = TaxiDomain(num_passengers=2, layout="five")
    adapter = TaxiAdapter(dom)
    # the wall atoms are the fixed part of every state; they are copied from a real state
    walls = {a for a in dom.reset(np.random.default_rng(0)).atoms if a.pred == "wall"}
    objects = dom.reset(np.random.default_rng(0)).objects

    def state(*texts: str) -> State:
        """A Taxi state with the walls plus the given atoms."""
        return State(frozenset(walls | {Atom.parse(t) for t in texts}), objects)

    # five layout depots: R l_0_0, G l_0_4, Y l_4_0, B l_4_3
    # a legal state: the taxi on a free cell, both passengers waiting at depots other than
    # their destinations
    ok = ("at(taxi,l_2_2)", "at(p1,l_0_0)", "dest(p1,l_0_4)", "at(p2,l_4_0)", "dest(p2,l_0_0)")
    assert adapter.is_valid(state(*ok))
    both = ("at(taxi,l_2_2)", "in(p1,taxi)", "dest(p1,l_0_4)", "in(p2,taxi)", "dest(p2,l_0_0)")
    assert not adapter.is_valid(state(*both))  # two riding
    assert not adapter.is_valid(state(*ok, "delivered(p1)"))  # delivered, not at its destination
    at_dest = ("at(taxi,l_2_2)", "at(p1,l_0_4)", "dest(p1,l_0_4)", "at(p2,l_4_0)", "dest(p2,l_0_0)")
    assert not adapter.is_valid(state(*at_dest))  # waiting at its own destination
    assert not adapter.is_valid(state(*ok[1:]))  # no taxi
    nowhere = ("at(taxi,l_2_2)", "dest(p1,l_0_4)", "at(p2,l_4_0)", "dest(p2,l_0_0)")
    assert not adapter.is_valid(state(*nowhere))  # p1 is nowhere
    off_depot = ("at(taxi,l_2_2)", "at(p1,l_2_2)", "dest(p1,l_0_4)", *ok[3:])
    assert not adapter.is_valid(state(*off_depot))  # waiting off a depot
    # two passengers waiting at the same depot: legal by default, illegal when the domain
    # is configured with distinct pickup depots
    shared = ("at(taxi,l_2_2)", "at(p1,l_4_0)", "dest(p1,l_0_4)", "at(p2,l_4_0)", "dest(p2,l_0_0)")
    assert adapter.is_valid(state(*shared))
    strict = TaxiAdapter(TaxiDomain(num_passengers=2, layout="five", distinct_pickups=True))
    assert not strict.is_valid(state(*shared))  # two waiting on one depot


def test_argument_ranges() -> None:
    """``argument_values`` gives the values an edit may move an argument to."""
    dom = TaxiDomain(num_passengers=2, layout="five")
    adapter = TaxiAdapter(dom)
    s = dom.reset(np.random.default_rng(0))
    depots = {"l_0_0", "l_0_4", "l_4_0", "l_4_3"}
    # the position atoms of the taxi and of passenger p1 in a start state
    taxi = next(a for a in s.atoms_with("at") if a.args[0] == "taxi")
    waiting = next(a for a in s.atoms_with("at") if a.args[0] == "p1")
    # the taxi can be on any free cell
    assert len(adapter.argument_values(s, taxi, 1)) == len(dom.grid.free_cells)
    # a waiting passenger and a destination can only be at one of the four depots
    assert set(adapter.argument_values(s, waiting, 1)) == depots
    assert set(adapter.argument_values(s, next(iter(s.atoms_with("dest"))), 1)) == depots
    # the object an atom is about cannot be edited: a single value means "cannot vary"
    assert adapter.argument_values(s, waiting, 0) == ("p1",)


@pytest.mark.parametrize("distinct", [False, True])
def test_enumeration_is_valid_duplicate_free_and_covers_random_play(distinct: bool) -> None:
    """``enumerate_states`` lists every legal state once; the exact solver depends on it."""
    dom = TaxiDomain(num_passengers=2, layout="five", distinct_pickups=distinct)
    adapter = TaxiAdapter(dom)
    listed = list(adapter.enumerate_states())
    # no duplicates; validity is checked on every 37th state to keep the test fast
    assert len(listed) == len(set(listed)) and all(adapter.is_valid(s) for s in listed[::37])
    # completeness, checked from the outside: whatever random play reaches is in the list
    assert set(walk(dom)) <= set(listed)


def test_description_names_every_object_once() -> None:
    """``describe`` gives one readable line without the wall atoms."""
    dom = TaxiDomain(num_passengers=2, layout="five")
    text = TaxiAdapter(dom).describe(dom.reset(np.random.default_rng(0)))
    # the taxi once, each passenger with its condition, and none of the many wall facts
    assert text.count("taxi at") == 1 and "p1 waiting at" in text and "wall" not in text


# ------------------------------------------------------------------ fickle passengers
def test_fickle_states_of_random_play_are_valid_and_listed() -> None:
    """With slips and fickle passengers, ``is_valid`` and ``enumerate_states`` still agree
    with the simulator, ``dest-fixed`` atoms included."""
    dom = TaxiDomain(num_passengers=2, layout="five", slip_prob=0.2, fickle_prob=0.5)
    adapter = TaxiAdapter(dom)
    listed = list(adapter.enumerate_states())
    assert len(listed) == len(set(listed)) and all(adapter.is_valid(s) for s in listed)
    played = set(walk(dom, resets=200, steps=60))
    assert any(s.atoms_with("dest-fixed") for s in played)
    assert played <= set(listed)


def test_dest_fixed_rules() -> None:
    dom = TaxiDomain(num_passengers=1, layout="five", fickle_prob=0.3)
    adapter = TaxiAdapter(dom)
    s0 = dom.reset(np.random.default_rng(0))
    walls = {a for a in s0.atoms if a.pred == "wall"}
    r, g = adapter.depots[0], adapter.depots[1]
    off_depot = next(c for c in adapter.cells if c not in adapter.depots)

    def state(*texts: str) -> State:
        return State(frozenset(walls | {Atom.parse(t) for t in texts}), s0.objects)

    riding = (f"dest(p1,{g})", "in(p1,taxi)")
    assert adapter.is_valid(state(f"at(taxi,{r})", *riding))  # just boarded at r
    assert not adapter.is_valid(state(f"at(taxi,{off_depot})", *riding))  # left, not fixed
    assert not adapter.is_valid(state(f"at(taxi,{g})", *riding))  # unfixed at its destination
    assert adapter.is_valid(state(f"at(taxi,{off_depot})", *riding, "dest-fixed(p1)"))
    waiting = (f"at(taxi,{off_depot})", f"at(p1,{r})", f"dest(p1,{g})")
    assert adapter.is_valid(state(*waiting))
    assert not adapter.is_valid(state(*waiting, "dest-fixed(p1)"))  # fixed before pickup
    done = (f"at(taxi,{g})", f"at(p1,{g})", f"dest(p1,{g})", "delivered(p1)")
    assert not adapter.is_valid(state(*done))  # delivered without the move away
    assert adapter.is_valid(state(*done, "dest-fixed(p1)"))
    # without fickle_prob the atom is never legal
    plain = TaxiAdapter(TaxiDomain(num_passengers=1, layout="five"))
    assert not plain.is_valid(state(*done, "dest-fixed(p1)"))
