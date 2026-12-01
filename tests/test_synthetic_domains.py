"""Tests of the made-up domains themselves (``tests/synthetic_domains.py``).

The other test files use these domains as cases with a known answer: for example that
``locked(S)`` matters for turning a switch on and ``dusty(S)`` does not. Those tests are
only meaningful if the domains really behave as described, which is checked here.
"""

import numpy as np

from reprel.core.atoms import Atom
from reprel.core.state import State
from tests.synthetic_domains import (
    Grabber,
    GrabberPlanner,
    Noisy,
    Switches,
    SwitchesJoint,
    SwitchesMirror,
    SwitchesPlanner,
)


def atoms(*texts: str) -> frozenset[Atom]:
    """Ground atoms parsed from their text form."""
    return frozenset(Atom.parse(t) for t in texts)


def test_switches_flip_is_blocked_by_lock() -> None:
    """In Switches, a flip turns a switch on unless that switch is locked."""
    dom = Switches()
    rng = np.random.default_rng(0)
    # two states: no atom true at all, and the same with s1 locked
    free = State(atoms(), dom.reset(rng).objects)
    locked = free.with_atoms(add=atoms("locked(s1)"))
    # the flip works on the free switch and does nothing on the locked one
    assert dom.step(free, "flip_s1", rng).next_state.holds(Atom.parse("on(s1)"))
    assert not dom.step(locked, "flip_s1", rng).next_state.holds(Atom.parse("on(s1)"))
    # dust_<s> toggles dusty, the predicate that matters for nothing
    assert dom.step(free, "dust_s2", rng).next_state.holds(Atom.parse("dusty(s2)"))


def test_switches_joint_needs_both_causes() -> None:
    """In SwitchesJoint a flip is blocked only when the switch is locked and jammed."""
    dom = SwitchesJoint()
    rng = np.random.default_rng(0)
    base = State(atoms(), dom.reset(rng).objects)
    # the four combinations of locked and jammed; only both together stop the flip
    for extra, turns_on in (((), True), (("locked(s1)",), True), (("jammed(s1)",), True),
                            (("locked(s1)", "jammed(s1)"), False)):
        nxt = dom.step(base.with_atoms(add=atoms(*extra)), "flip_s1", rng).next_state
        assert nxt.holds(Atom.parse("on(s1)")) is turns_on


def test_switches_mirror_keeps_sealed_equal_to_locked() -> None:
    """In SwitchesMirror ``sealed`` is true for exactly the switches that are locked."""
    dom = SwitchesMirror()
    # checked on 20 different start states
    for seed in range(20):
        s = dom.reset(np.random.default_rng(seed))
        assert {a.args for a in s.atoms_with("sealed")} == {a.args for a in s.atoms_with("locked")}


def test_noisy_gives_different_results_for_different_seeds() -> None:
    """Noisy really is random: the same flip in the same state has two possible results."""
    dom = Noisy()
    s = State(atoms(), dom.reset(np.random.default_rng(0)).objects)
    # the same step with 20 different seeds: sometimes the flip works, sometimes not
    results = {dom.step(s, "flip_s1", np.random.default_rng(k)).next_state for k in range(20)}
    assert len(results) == 2


def test_switches_planner_turns_on_in_index_order() -> None:
    """The planner lists one ``turn_on`` per switch that is off, lowest number first."""
    dom = Switches()
    # s2 is already on, so only s1 and s3 are left
    s = State(atoms("on(s2)"), dom.reset(np.random.default_rng(0)).objects)
    plan = SwitchesPlanner().plan(s, dom.goal(s))
    assert [str(op) for op in plan] == ["turn_on(s1)", "turn_on(s3)"]


def test_grab_takes_the_lowest_numbered_item_under_the_hand() -> None:
    """``grab`` has no argument: it takes the lowest-numbered item under the hand.

    This is the property that lets a subtask about one item affect another item.
    """
    dom = Grabber(n_items=2)
    rng = np.random.default_rng(0)
    objects = dom.reset(rng).objects
    # both items lie under the hand
    s = State(atoms("at(m1,x4)", "at(hand,x2)", "at(i1,x2)", "at(i2,x2)"), objects)
    tr = dom.step(s, "grab", rng)
    # i1 is taken, for the step reward -1 plus the grab reward 5
    assert tr.next_state.holds(Atom.parse("held(i1)")) and tr.reward == -1.0 + 5.0
    # a second grab while holding something changes nothing and costs the illegal penalty
    again = dom.step(tr.next_state, "grab", rng)
    assert again.next_state == tr.next_state and again.reward == -1.0 - 2.0


def test_release_stores_only_at_the_bin_and_ends_the_task() -> None:
    """``release`` stores the held item only when the hand is at the bin (position x0)."""
    dom = Grabber(n_items=1)
    rng = np.random.default_rng(0)
    objects = dom.reset(rng).objects
    # holding i1 one position away from the bin: releasing is illegal (-1 step, -2 penalty)
    away = State(atoms("at(m1,x4)", "at(hand,x1)", "held(i1)"), objects)
    assert dom.step(away, "release", rng).reward == -3.0
    # one step left is the bin; releasing there stores the only item and ends the episode
    moved = dom.step(away, "left", rng).next_state
    tr = dom.step(moved, "release", rng)
    assert tr.done and tr.next_state.holds(Atom.parse("stored(i1)"))


def test_grabber_planner_stores_the_held_item_first() -> None:
    """The planner first stores what is held, then fetches and stores the rest in order."""
    dom = Grabber(n_items=2)
    objects = dom.reset(np.random.default_rng(0)).objects
    # i2 is in the hand, i1 still lies on a position
    s = State(atoms("at(m1,x4)", "at(hand,x1)", "at(i1,x3)", "held(i2)"), objects)
    plan = GrabberPlanner().plan(s, dom.goal(s))
    assert [str(op) for op in plan] == ["put(i2)", "get(i1)", "put(i1)"]


def test_distinct_reset_never_puts_two_items_on_one_position() -> None:
    """With ``distinct=True`` every item starts on a position of its own."""
    dom = Grabber(n_items=3, distinct=True)
    for seed in range(30):
        s = dom.reset(np.random.default_rng(seed))
        # the positions of the three items (object names starting with "i")
        spots = [a.args[1] for a in s.atoms_with("at") if a.args[0].startswith("i")]
        assert len(set(spots)) == 3
