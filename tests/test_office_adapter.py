"""Tests of ``OfficeAdapter``: the domain knowledge about Office World the verifier relies on.

The adapter says which Office states are legal states to act in, which values an argument
may be changed to when a state is edited, how to print a state, and how to list every state.
"""

import numpy as np
import pytest

from reprel.core.atoms import Atom
from reprel.core.state import State
from reprel.domains.office import OfficeDomain
from reprel.domains.office_adapter import OfficeAdapter
from reprel.verification.adapter import is_enumerable, make_adapter

TASKS = ["deliver_both", "visit_abcd"]


def walk(dom: OfficeDomain, steps: int = 2000) -> list[State]:
    """The states acted from in ``steps`` uniformly random steps (reset when an episode ends)."""
    rng = np.random.default_rng(0)
    states: list[State] = []
    s = dom.reset(rng)
    for _ in range(steps):
        states.append(s)
        tr = dom.step(s, dom.actions[int(rng.integers(dom.n_actions))], rng)
        # a finished episode starts again; its last state is never acted from
        s = dom.reset(rng) if tr.done else tr.next_state
    return states


def test_office_adapter_is_registered_and_enumerable() -> None:
    """The verifier finds the adapter by the domain's name, and it can list every state."""
    adapter = make_adapter(OfficeDomain(task="deliver_both"))
    assert isinstance(adapter, OfficeAdapter) and is_enumerable(adapter)


def test_static_predicates_are_declared() -> None:
    """Walls, plants and the office cell never change; the domain says so."""
    assert OfficeDomain.static_predicates == {"office", "plant", "wall"}


@pytest.mark.parametrize("task", TASKS)
def test_every_state_reached_by_random_play_is_valid(task: str) -> None:
    """``is_valid`` never rejects a state the simulator itself produced and acted from."""
    dom = OfficeDomain(task=task)
    adapter = OfficeAdapter(dom)
    assert all(adapter.is_valid(s) for s in walk(dom))


def test_illegal_states_are_rejected() -> None:
    """Each rule of a legal Office state is enforced: one hand-built violation per rule."""
    dom = OfficeDomain(task="deliver_both")
    adapter = OfficeAdapter(dom)
    start = dom.reset(np.random.default_rng(0))
    # everything but the agent's position: items, walls, plants, the office cell
    fixed = {a for a in start.atoms if not (a.pred == "at" and a.args[0] == "agent")}

    def state(*texts: str, drop: tuple[str, ...] = ()) -> State:
        """The fixed atoms (minus ``drop``) plus the given atoms."""
        gone = {Atom.parse(t) for t in drop}
        return State(frozenset((fixed - gone) | {Atom.parse(t) for t in texts}), start.objects)

    # layout: a l_1_1, mail l_7_4, coffee l_3_6 and l_8_2, office l_4_4
    assert adapter.is_valid(state("at(agent,l_0_0)"))
    assert adapter.is_valid(state("at(agent,l_0_0)", "with(mail)", "with(a)"))
    # delivered and picked up again: the simulator allows it, so it is legal
    assert adapter.is_valid(
        state("at(agent,l_0_0)", "with(mail)", "delivered(mail)", "with(office)")
    )
    # the agent is nowhere, in two places, or off the map
    assert not adapter.is_valid(state())
    assert not adapter.is_valid(state("at(agent,l_0_0)", "at(agent,l_0_1)"))
    assert not adapter.is_valid(state("at(agent,l_12_0)"))
    # an item moved off its layout cell, and an item missing from the map
    assert not adapter.is_valid(
        state("at(agent,l_0_0)", "at(mail,l_0_5)", drop=("at(mail,l_7_4)",))
    )
    assert not adapter.is_valid(state("at(agent,l_0_0)", drop=("at(coffee,l_8_2)",)))
    # standing on an item's cell without having it: entering the cell always sets ``with``
    assert not adapter.is_valid(state("at(agent,l_1_1)"))
    assert adapter.is_valid(state("at(agent,l_1_1)", "with(a)"))
    # standing on the office cell while still holding mail: entering the office delivers it
    assert not adapter.is_valid(state("at(agent,l_4_4)", "with(office)", "with(mail)"))
    # something delivered although the office was never entered
    assert not adapter.is_valid(state("at(agent,l_0_0)", "delivered(mail)"))
    # only mail and coffee can be delivered
    assert not adapter.is_valid(state("at(agent,l_0_0)", "delivered(a)", "with(office)"))
    # the task's goal already holds: the episode is over and nothing acts from this state
    assert not adapter.is_valid(
        state("at(agent,l_0_0)", "delivered(mail)", "delivered(coffee)", "with(office)")
    )


def test_argument_ranges() -> None:
    """The agent's cell may be edited to any cell; an item's cell cannot be edited."""
    dom = OfficeDomain(task="deliver_both")
    adapter = OfficeAdapter(dom)
    s = dom.reset(np.random.default_rng(0))
    agent = next(a for a in s.atoms_with("at") if a.args[0] == "agent")
    assert len(adapter.argument_values(s, agent, 1)) == 12 * 9
    assert adapter.argument_values(s, Atom.parse("at(mail,l_7_4)"), 1) == ("l_7_4",)
    # the thing an atom is about is never edited
    assert adapter.argument_values(s, agent, 0) == ("agent",)
    assert adapter.argument_values(s, Atom.parse("with(mail)"), 0) == ("mail",)


def test_describe_reads_as_a_sentence() -> None:
    """One line: where the agent is, what it has, what is delivered."""
    dom = OfficeDomain(task="deliver_both")
    adapter = OfficeAdapter(dom)
    start = dom.reset(np.random.default_rng(0))
    fixed = {a for a in start.atoms if not (a.pred == "at" and a.args[0] == "agent")}
    extra = {
        Atom.parse(t)
        for t in ("at(agent,l_0_0)", "with(mail)", "with(office)", "delivered(coffee)")
    }
    text = adapter.describe(State(frozenset(fixed | extra), start.objects))
    assert text == "agent at l_0_0; with mail, office; delivered coffee"
    assert adapter.describe(start).endswith("with nothing; delivered nothing")


@pytest.mark.parametrize("task", TASKS)
def test_enumeration_is_valid_complete_and_without_duplicates(task: str) -> None:
    """``enumerate_states`` lists legal states only, each once, including all reached ones."""
    dom = OfficeDomain(task=task)
    adapter = OfficeAdapter(dom)
    listed = list(adapter.enumerate_states())
    as_set = set(listed)
    assert len(as_set) == len(listed)
    assert all(adapter.is_valid(s) for s in listed[::37])
    assert set(walk(dom)) <= as_set
