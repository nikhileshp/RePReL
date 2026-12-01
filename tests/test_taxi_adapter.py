import numpy as np
import pytest

from reprel.core.atoms import Atom
from reprel.core.state import State
from reprel.domains.taxi import TaxiDomain
from reprel.domains.taxi_adapter import TaxiAdapter
from reprel.verification.adapter import make_adapter


def walk(dom: TaxiDomain, resets: int = 50, steps: int = 40) -> list[State]:
    rng = np.random.default_rng(0)
    states: list[State] = []
    for _ in range(resets):
        s = dom.reset(rng)
        for _ in range(steps):
            states.append(s)
            s = dom.step(s, dom.actions[int(rng.integers(dom.n_actions))], rng).next_state
    return states


def test_taxi_adapter_is_registered() -> None:
    assert isinstance(make_adapter(TaxiDomain(num_passengers=2)), TaxiAdapter)


@pytest.mark.parametrize("distinct", [False, True])
def test_every_state_reached_by_random_play_is_valid(distinct: bool) -> None:
    dom = TaxiDomain(num_passengers=3, layout="five", distinct_pickups=distinct)
    adapter = TaxiAdapter(dom)
    assert all(adapter.is_valid(s) for s in walk(dom))


def test_illegal_states_are_rejected() -> None:
    dom = TaxiDomain(num_passengers=2, layout="five")
    adapter = TaxiAdapter(dom)
    walls = {a for a in dom.reset(np.random.default_rng(0)).atoms if a.pred == "wall"}
    objects = dom.reset(np.random.default_rng(0)).objects

    def state(*texts: str) -> State:
        return State(frozenset(walls | {Atom.parse(t) for t in texts}), objects)

    # five layout depots: R l_0_0, G l_0_4, Y l_4_0, B l_4_3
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
    shared = ("at(taxi,l_2_2)", "at(p1,l_4_0)", "dest(p1,l_0_4)", "at(p2,l_4_0)", "dest(p2,l_0_0)")
    assert adapter.is_valid(state(*shared))
    strict = TaxiAdapter(TaxiDomain(num_passengers=2, layout="five", distinct_pickups=True))
    assert not strict.is_valid(state(*shared))  # two waiting on one depot


def test_argument_ranges() -> None:
    dom = TaxiDomain(num_passengers=2, layout="five")
    adapter = TaxiAdapter(dom)
    s = dom.reset(np.random.default_rng(0))
    depots = {"l_0_0", "l_0_4", "l_4_0", "l_4_3"}
    taxi = next(a for a in s.atoms_with("at") if a.args[0] == "taxi")
    waiting = next(a for a in s.atoms_with("at") if a.args[0] == "p1")
    assert len(adapter.argument_values(s, taxi, 1)) == len(dom.grid.free_cells)
    assert set(adapter.argument_values(s, waiting, 1)) == depots
    assert set(adapter.argument_values(s, next(iter(s.atoms_with("dest"))), 1)) == depots
    assert adapter.argument_values(s, waiting, 0) == ("p1",)


@pytest.mark.parametrize("distinct", [False, True])
def test_enumeration_is_valid_duplicate_free_and_covers_random_play(distinct: bool) -> None:
    dom = TaxiDomain(num_passengers=2, layout="five", distinct_pickups=distinct)
    adapter = TaxiAdapter(dom)
    listed = list(adapter.enumerate_states())
    assert len(listed) == len(set(listed)) and all(adapter.is_valid(s) for s in listed[::37])
    assert set(walk(dom)) <= set(listed)


def test_description_names_every_object_once() -> None:
    dom = TaxiDomain(num_passengers=2, layout="five")
    text = TaxiAdapter(dom).describe(dom.reset(np.random.default_rng(0)))
    assert text.count("taxi at") == 1 and "p1 waiting at" in text and "wall" not in text
