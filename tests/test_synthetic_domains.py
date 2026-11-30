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
    return frozenset(Atom.parse(t) for t in texts)


def test_switches_flip_is_blocked_by_lock() -> None:
    dom = Switches()
    rng = np.random.default_rng(0)
    free = State(atoms(), dom.reset(rng).objects)
    locked = free.with_atoms(add=atoms("locked(s1)"))
    assert dom.step(free, "flip_s1", rng).next_state.holds(Atom.parse("on(s1)"))
    assert not dom.step(locked, "flip_s1", rng).next_state.holds(Atom.parse("on(s1)"))
    assert dom.step(free, "dust_s2", rng).next_state.holds(Atom.parse("dusty(s2)"))


def test_switches_joint_needs_both_causes() -> None:
    dom = SwitchesJoint()
    rng = np.random.default_rng(0)
    base = State(atoms(), dom.reset(rng).objects)
    for extra, turns_on in (((), True), (("locked(s1)",), True), (("jammed(s1)",), True),
                            (("locked(s1)", "jammed(s1)"), False)):
        nxt = dom.step(base.with_atoms(add=atoms(*extra)), "flip_s1", rng).next_state
        assert nxt.holds(Atom.parse("on(s1)")) is turns_on


def test_switches_mirror_keeps_sealed_equal_to_locked() -> None:
    dom = SwitchesMirror()
    for seed in range(20):
        s = dom.reset(np.random.default_rng(seed))
        assert {a.args for a in s.atoms_with("sealed")} == {a.args for a in s.atoms_with("locked")}


def test_noisy_gives_different_results_for_different_seeds() -> None:
    dom = Noisy()
    s = State(atoms(), dom.reset(np.random.default_rng(0)).objects)
    results = {dom.step(s, "flip_s1", np.random.default_rng(k)).next_state for k in range(20)}
    assert len(results) == 2


def test_switches_planner_turns_on_in_index_order() -> None:
    dom = Switches()
    s = State(atoms("on(s2)"), dom.reset(np.random.default_rng(0)).objects)
    plan = SwitchesPlanner().plan(s, dom.goal(s))
    assert [str(op) for op in plan] == ["turn_on(s1)", "turn_on(s3)"]


def test_grab_takes_the_lowest_numbered_item_under_the_hand() -> None:
    dom = Grabber(n_items=2)
    rng = np.random.default_rng(0)
    objects = dom.reset(rng).objects
    s = State(atoms("at(m1,x4)", "at(hand,x2)", "at(i1,x2)", "at(i2,x2)"), objects)
    tr = dom.step(s, "grab", rng)
    assert tr.next_state.holds(Atom.parse("held(i1)")) and tr.reward == -1.0 + 5.0
    again = dom.step(tr.next_state, "grab", rng)
    assert again.next_state == tr.next_state and again.reward == -1.0 - 2.0


def test_release_stores_only_at_the_bin_and_ends_the_task() -> None:
    dom = Grabber(n_items=1)
    rng = np.random.default_rng(0)
    objects = dom.reset(rng).objects
    away = State(atoms("at(m1,x4)", "at(hand,x1)", "held(i1)"), objects)
    assert dom.step(away, "release", rng).reward == -3.0
    moved = dom.step(away, "left", rng).next_state
    tr = dom.step(moved, "release", rng)
    assert tr.done and tr.next_state.holds(Atom.parse("stored(i1)"))


def test_grabber_planner_stores_the_held_item_first() -> None:
    dom = Grabber(n_items=2)
    objects = dom.reset(np.random.default_rng(0)).objects
    s = State(atoms("at(m1,x4)", "at(hand,x1)", "at(i1,x3)", "held(i2)"), objects)
    plan = GrabberPlanner().plan(s, dom.goal(s))
    assert [str(op) for op in plan] == ["put(i2)", "get(i1)", "put(i1)"]


def test_distinct_reset_never_puts_two_items_on_one_position() -> None:
    dom = Grabber(n_items=3, distinct=True)
    for seed in range(30):
        s = dom.reset(np.random.default_rng(seed))
        spots = [a.args[1] for a in s.atoms_with("at") if a.args[0].startswith("i")]
        assert len(set(spots)) == 3
