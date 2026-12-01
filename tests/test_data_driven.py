"""Tests of the data-driven check: lifting, the action rule, replay, and the instrument."""

from __future__ import annotations

from collections.abc import Hashable

import numpy as np
import pytest

from reprel.abstraction.nodes import build_node_sets
from reprel.core.atoms import Atom
from reprel.core.state import State
from reprel.data_driven.citest import g_statistic, permutation_test
from reprel.data_driven.instrument import (
    BLAMED,
    DONE,
    JOINT,
    NEXT,
    REWARD,
    STATUS_BLAMED,
    STATUS_CLEAN,
    STATUS_UNTESTED,
    UNEXPLAINED,
    Candidate,
    Table,
    check,
)
from reprel.data_driven.rows import (
    COMPLETES,
    CONTINUES,
    FAILS,
    OTHERS_COUNT,
    OTHERS_ON_CELL,
    OTHERS_REQUIRED,
    GroundStep,
    LiftedRow,
    Lifter,
    collect_random,
)
from reprel.data_driven.score import score
from reprel.data_driven.synthetic import SWITCHES_HINTS, grabber_hints, lift_named_action
from reprel.data_driven.truth import derive_truth
from reprel.execution.subtask import SubtaskSemantics
from reprel.verification.adapter import make_adapter
from tests.synthetic_domains import GET, TURN_ON, Grabber, GrabberPlanner, Switches, SwitchesPlanner

INTRINSIC = SubtaskSemantics(reward="intrinsic", step_cost=-1.0)
FAILING = SubtaskSemantics(reward="intrinsic", step_cost=-1.0, fail_on_precondition_break=True)


def switches_lifter(semantics: SubtaskSemantics = INTRINSIC) -> tuple[Switches, Lifter]:
    """Switches with three switches and the lifter of ``turn_on``."""
    dom = Switches(n=3)
    nodes = build_node_sets(dom, SwitchesPlanner().operator_specs)["turn_on"]
    return dom, Lifter(dom, TURN_ON, nodes, semantics, SWITCHES_HINTS)


def grabber_lifter(semantics: SubtaskSemantics = INTRINSIC, **kw: object) -> tuple[Grabber, Lifter]:
    """Grabber with three items and the lifter of ``get``."""
    dom = Grabber(n_items=3, **kw)  # type: ignore[arg-type]
    nodes = build_node_sets(dom, GrabberPlanner().operator_specs)["get"]
    return dom, Lifter(dom, GET, nodes, semantics, grabber_hints())


def state_of(dom: Switches, *atoms: str) -> State:
    """A Switches state with exactly the given atoms."""
    objects = dom.reset(np.random.default_rng(0)).objects
    return State(frozenset(Atom.parse(a) for a in atoms), objects)


# ------------------------------------------------------------------ action rule
def test_action_rule_renames_the_object_by_role() -> None:
    """``flip_s1`` is "my switch" for turn_on(s1) and "another switch" for turn_on(s2)."""
    assert lift_named_action("flip_s1", {"s1": "S"}) == "flip_S"
    assert lift_named_action("flip_s1", {"s2": "S"}) == "flip_other"
    assert lift_named_action("dust_s3", {"s3": "S"}) == "dust_S"
    # an action that names no object is left alone
    assert lift_named_action("noop", {"s1": "S"}) == "noop"
    assert lift_named_action("grab", {"i1": "X"}) == "grab"


# ------------------------------------------------------------------ lifting
def test_columns_are_role_and_global_nodes_plus_summaries() -> None:
    """Other objects appear only through the summary columns."""
    _, lifter = switches_lifter()
    # no agent position in Switches: the "on the agent's cell" column is left out
    assert lifter.columns == ("on(S)", "locked(S)", "dusty(S)", OTHERS_REQUIRED, OTHERS_COUNT)
    _, grab = grabber_lifter()
    assert OTHERS_ON_CELL in grab.columns and "at(X,Pos)" in grab.columns
    assert not any("Q" in c for c in grab.columns)


def test_one_ground_step_under_two_instances_differs_only_by_the_role_swap() -> None:
    """The same step, seen from turn_on(s1) and turn_on(s2), gives mirror-image rows."""
    dom, lifter = switches_lifter()
    # s1 is locked and dusty, s2 is neither; s3 is on (so not "required": it is not off)
    state = state_of(dom, "locked(s1)", "dusty(s1)", "on(s3)")
    tr = dom.step(state, "flip_s2", np.random.default_rng(0))
    step = GroundStep(4, 17, state, "flip_s2", tr.next_state, tr.reward, tr.done)
    one = lifter.lift(step, TURN_ON.instantiate(("s1",)))
    two = lifter.lift(step, TURN_ON.instantiate(("s2",)))
    # both rows point back to the same ground step
    assert (one.trajectory_id, one.step_id) == (two.trajectory_id, two.step_id) == (4, 17)
    assert one.step is two.step
    # the action is "another switch" for s1 and "my switch" for s2
    assert (one.action, two.action) == ("flip_other", "flip_S")
    # own columns: s1's facts in one row, s2's in the other
    assert dict(zip(lifter.columns, one.now, strict=True)) == {
        "on(S)": (), "locked(S)": ((),), "dusty(S)": ((),), OTHERS_REQUIRED: True, OTHERS_COUNT: 1,
    }  # fmt: skip
    assert dict(zip(lifter.columns, two.now, strict=True)) == {
        "on(S)": (), "locked(S)": (), "dusty(S)": (), OTHERS_REQUIRED: True, OTHERS_COUNT: 1,
    }  # fmt: skip
    # the flip turned s2 on: turn_on(s2) completes, turn_on(s1) just continues
    assert (one.done, two.done) == (CONTINUES, COMPLETES)
    assert (one.reward, two.reward) == (-1.0, -1.0 + TURN_ON.terminal_reward)
    # swapping the two objects in the state and the action swaps the two rows
    swapped = state_of(dom, "locked(s2)", "dusty(s2)", "on(s3)")
    tr2 = dom.step(swapped, "flip_s1", np.random.default_rng(0))
    step2 = GroundStep(4, 17, swapped, "flip_s1", tr2.next_state, tr2.reward, tr2.done)
    mirror = lifter.lift(step2, TURN_ON.instantiate(("s2",)))
    assert (mirror.now, mirror.action, mirror.next, mirror.reward, mirror.done) == (
        one.now, one.action, one.next, one.reward, one.done,
    )  # fmt: skip


def test_rows_are_made_for_every_instance_in_scope_only() -> None:
    """A step gives one row per instance whose precondition holds in its state."""
    dom, lifter = switches_lifter()
    state = state_of(dom, "on(s3)")
    tr = dom.step(state, "noop", np.random.default_rng(0))
    rows = lifter.rows([GroundStep(0, 0, state, "noop", tr.next_state, tr.reward, tr.done)])
    # turn_on(s3) is not applicable: s3 is already on
    assert sorted(r.args for r in rows) == [("s1",), ("s2",)]


def test_failure_is_a_done_value_with_its_penalty() -> None:
    """With failure termination, grabbing another item ends ``get`` as failed."""
    dom, lifter = grabber_lifter(FAILING, distinct=True)
    objects = dom.reset(np.random.default_rng(0)).objects
    atoms = ("at(m1,x4)", "at(hand,x2)", "at(i1,x1)", "at(i2,x2)", "at(i3,x3)")
    state = State(frozenset(Atom.parse(a) for a in atoms), objects)
    tr = dom.step(state, "grab", np.random.default_rng(0))
    step = GroundStep(0, 0, state, "grab", tr.next_state, tr.reward, tr.done)
    row = lifter.lift(step, GET.instantiate(("i1",)))
    assert row.done == FAILS and row.reward == -1.0 - GET.terminal_reward
    # another item lies under the hand
    assert row.now[lifter.columns.index(OTHERS_ON_CELL)] is True
    # the same step for the item that was grabbed completes its subtask
    assert lifter.lift(step, GET.instantiate(("i2",))).done == COMPLETES
    # without failure termination the wrong grab is an ordinary step
    _, plain = grabber_lifter(INTRINSIC, distinct=True)
    assert plain.lift(step, GET.instantiate(("i1",))).done == CONTINUES


# ------------------------------------------------------------------ replay
@pytest.mark.parametrize("make", [switches_lifter, grabber_lifter])
def test_every_logged_row_reproduces_from_its_ground_state(make: object) -> None:
    """Stepping the simulator from a row's ground state gives the row again.

    This is the only test that sets the simulator's state.
    """
    dom, lifter = make()  # type: ignore[operator]
    steps = collect_random(dom, 400, np.random.default_rng(3))
    assert len(steps) == 400 and [s.step_id for s in steps] == list(range(400))
    rows = lifter.rows(steps)
    assert rows
    for row in rows:
        tr = dom.step(row.step.state, row.step.action, np.random.default_rng(0))
        again = GroundStep(
            row.trajectory_id, row.step_id, row.step.state, row.step.action,
            tr.next_state, tr.reward, tr.done,
        )  # fmt: skip
        assert lifter.lift(again, lifter.spec.instantiate(row.args)) == row


def test_collection_starts_only_from_reset() -> None:
    """A new trajectory begins at the step limit or when the episode ends."""
    dom, _ = switches_lifter()
    steps = collect_random(dom, 120, np.random.default_rng(0))
    # within a trajectory each state is the previous step's next state
    for a, b in zip(steps, steps[1:], strict=False):
        if a.trajectory_id == b.trajectory_id:
            assert b.state == a.next_state
    lengths = np.bincount([s.trajectory_id for s in steps])
    assert int(np.max(lengths)) <= dom.max_steps


# ------------------------------------------------------------------ instrument on hand-made tables
COLUMNS = ("a", "b", "c")


def row(traj: int, now: tuple[Hashable, ...], action: str, reward: float) -> LiftedRow:
    """A hand-made row; only the fields the instrument reads are meaningful."""
    step = GroundStep(
        traj,
        0,
        State(frozenset(), frozenset()),
        action,
        State(frozenset(), frozenset()),
        0.0,
        False,
    )
    return LiftedRow(traj, 0, "op", ("o1",), now, action, now, reward, CONTINUES, step)


def table(rows: list[LiftedRow]) -> Table:
    """A table over the three hand-made columns."""
    return Table(COLUMNS, rows)


ONLY_A = Candidate({REWARD: frozenset({"a"}), DONE: frozenset({"a"}), NEXT + "a": frozenset({"a"})})


def test_kept_set_is_the_backward_closure_from_reward_and_done() -> None:
    """A column is kept if reward or done depends on it, directly or through a kept column."""
    chain = Candidate(
        {
            REWARD: frozenset({"a"}),
            NEXT + "a": frozenset({"a", "b"}),
            NEXT + "b": frozenset({"b"}),
            NEXT + "c": frozenset({"c"}),
        }
    )
    assert chain.kept() == {"a", "b"}
    assert chain.targets() == (REWARD, DONE, NEXT + "a", NEXT + "b")
    assert chain.without("b").kept() == {"a"}


def test_no_conflict_when_the_reward_depends_on_the_kept_column_only() -> None:
    """Reward = a: nothing to report, and b is covered where it varies enough."""
    rows = [row(t, (a, b, 0), "go", float(a)) for t in range(6) for a in (0, 1) for b in (0, 1)]
    report = check(table(rows), ONLY_A)
    assert report.conflicts == ()
    # b takes two values with 6 rows each in both groups of every target
    assert report.coverage[("b", REWARD)] == 2 and report.status["b"] == STATUS_CLEAN
    # c never varies: it has no coverage and is "untested", never "passed"
    assert report.coverage[("c", REWARD)] == 0 and report.status["c"] == STATUS_UNTESTED
    assert "passed" not in report.status.values()


def test_missing_parent_is_blamed_alone() -> None:
    """Reward = a xor b with b masked: every conflict blames b and nothing else."""
    rows = [
        row(t, (a, b, t % 2), "go", float(a ^ b)) for t in range(6) for a in (0, 1) for b in (0, 1)
    ]
    report = check(table(rows), ONLY_A)
    assert report.blamed_alone() == {"b"} and report.status["b"] == STATUS_BLAMED
    cx = next(c for c in report.conflicts if c.target == REWARD)
    assert cx.kind == BLAMED and cx.masked == (True,)
    # the two rows shown differ in b only, and in the reward
    assert [x != y for x, y in zip(cx.row_a.now, cx.row_b.now, strict=True)] == [False, True, False]
    assert cx.row_a.reward != cx.row_b.reward


def test_two_columns_that_only_change_together_are_blamed_jointly() -> None:
    """b and c always move together: neither can be blamed alone."""
    rows = [row(t, (0, v, v), "go", float(v)) for t in range(6) for v in (0, 1)]
    report = check(table(rows), ONLY_A)
    assert report.blamed_alone() == frozenset()
    cx = next(c for c in report.conflicts if c.target == REWARD)
    assert cx.kind == JOINT and set(cx.columns) == {"b", "c"}


def test_identical_rows_with_different_outcomes_blame_no_column() -> None:
    """Two rows equal in every column but not in outcome: reported, and nothing is blamed."""
    rows = [row(t, (0, 0, 0), "go", float(t % 2)) for t in range(6)]
    # a neighbour that differs in b only must not be blamed against the unexplained rows
    rows += [row(9, (0, 1, 0), "go", 1.0)]
    report = check(table(rows), ONLY_A)
    kinds = {c.kind for c in report.conflicts if c.target == REWARD}
    assert kinds == {UNEXPLAINED} and report.blamed_alone() == frozenset()
    cx = next(c for c in report.conflicts if c.kind == UNEXPLAINED)
    assert cx.columns == () and cx.row_a.now == cx.row_b.now


def test_score_counts_held_out_errors_and_size_separately() -> None:
    """A wrong candidate pays in errors, a larger one in size."""
    rows = [
        row(t, (a, b, 0), "go", float(a ^ b)) for t in range(20) for a in (0, 1) for b in (0, 1)
    ]
    both = Candidate(
        {REWARD: frozenset({"a", "b"}), NEXT + "a": frozenset({"a"}), NEXT + "b": frozenset({"b"})}
    )
    small, right = score(table(rows), ONLY_A), score(table(rows), both)
    assert right.errors == 0 and right.size == 2 and right.total == 2
    assert small.size == 1 and small.errors > 0
    # 4 of the 20 trajectories are held out, with 4 rows each
    assert right.held_out_rows == 16 and right.unseen == 0
    assert score(table(rows), both, free_columns=frozenset({"a"})).size == 1


# ------------------------------------------------------------------ independence test
def test_g_statistic_is_zero_for_independent_tables_and_positive_otherwise() -> None:
    """G of a perfectly balanced table is 0; of a diagonal table it is 2 n ln 2."""
    g = np.zeros(8, dtype=np.int64)
    m = np.array([0, 0, 1, 1, 0, 0, 1, 1])
    assert g_statistic(g, m, np.array([0, 1, 0, 1, 0, 1, 0, 1])) == pytest.approx(0.0)
    assert g_statistic(g, m, m) == pytest.approx(2 * 8 * np.log(2))


def test_permutation_test_rejects_dependence_and_not_independence() -> None:
    """A column that decides the outcome gets a small p-value; an unrelated one does not."""
    rng = np.random.default_rng(0)
    n = 400
    groups = [("g", int(k)) for k in rng.integers(0, 2, n)]
    trajectories = list(range(n))  # one row per trajectory: thinning removes nothing
    column = rng.integers(0, 2, n)
    noise = rng.integers(0, 2, n)
    dependent = [
        int(c) if u < 0.8 else int(1 - c) for c, u in zip(column, rng.random(n), strict=True)
    ]
    p = permutation_test(groups, trajectories, column.tolist(), dependent, rng, permutations=200)
    assert p is not None and p < 0.01
    q = permutation_test(groups, trajectories, noise.tolist(), dependent, rng, permutations=200)
    assert q is not None and q > 0.01
    # a column with one value per group cannot be tested at all
    flat = [k for _, k in groups]
    assert permutation_test(groups, trajectories, flat, dependent, rng, permutations=50) is None


def test_thinning_keeps_one_row_per_trajectory_and_group() -> None:
    """With all rows from one trajectory, thinning leaves one row per group: not testable."""
    rng = np.random.default_rng(0)
    column = [0, 1] * 50
    assert permutation_test(["g"] * 100, [0] * 100, column, column, rng, permutations=50) is None
    assert (
        permutation_test(["g"] * 100, [0] * 100, column, column, rng, permutations=50, thin=False)
        is not None
    )


# ------------------------------------------------------------------ ground truth
def test_brute_force_truth_on_switches() -> None:
    """Over all states, turning a switch on depends on its own on and locked bits."""
    dom, lifter = switches_lifter()
    states = list(make_adapter(dom).enumerate_states())  # type: ignore[attr-defined]
    everywhere = derive_truth(dom, lifter, states, in_scope=False)
    assert everywhere.parents[NEXT + "on(S)"] == {"on(S)", "locked(S)"}
    assert everywhere.parents[NEXT + "dusty(S)"] == {"dusty(S)"}
    assert "dusty(S)" not in everywhere.parents[REWARD] | everywhere.parents[DONE]
    # in scope the switch is always off, so on(S) cannot be seen to matter there
    scoped = derive_truth(dom, lifter, states, in_scope=True)
    assert "on(S)" in scoped.constant and scoped.parents[REWARD] == {"locked(S)"}


def test_truth_finds_parents_that_only_change_together() -> None:
    """``others:required`` never changes without ``others:count``; together they decide the
    next value of ``others:required`` for ``get``, and the extended key says so."""
    dom, lifter = grabber_lifter(distinct=True)
    states = list(make_adapter(dom).enumerate_states())  # type: ignore[attr-defined]
    truth = derive_truth(dom, lifter, states, in_scope=True)
    target = NEXT + "others:required"
    # the single-column rule misses both columns for this target
    assert not {"others:required", "others:count"} & truth.parents[target]
    assert ("others:count", "others:required") in truth.group_parents[target]
    assert {"others:required", "others:count"} <= truth.extended()[target]
    # a target that already has its parents gets no group, and its parents do not change
    assert truth.group_parents[REWARD] == ()
    assert truth.extended()[REWARD] == truth.parents[REWARD]
