"""Tests of the E0b check: a rule per target, nothing set aside, support for every blame."""

from __future__ import annotations

import numpy as np

from reprel.abstraction.nodes import build_node_sets
from reprel.data_driven.instrument import BLAMED, DONE, REWARD, Candidate, Table, check
from reprel.data_driven.mixed import EXACT, TEST, check_mixed, support
from reprel.data_driven.rows import GroundStep, LiftedRow, Lifter, collect_random
from reprel.data_driven.synthetic import SWITCHES_HINTS
from reprel.execution.subtask import SubtaskSemantics
from tests.synthetic_domains import Switches, SwitchesPlanner

CANDIDATE = Candidate({REWARD: frozenset({"kept"}), DONE: frozenset({"kept"})})


def _row(traj: int, step: int, kept: int, masked: int, done: str) -> LiftedRow:
    """A lifted row with one kept and one masked column and a chosen ``done`` value."""
    ground = GroundStep(traj, step, None, "a", None, 0.0, False)  # type: ignore[arg-type]
    now = (kept, masked)
    return LiftedRow(traj, step, "op", ("o",), now, "a", now, -1.0, done, ground)


def _decided(trajectories: list[int]) -> Table:
    """``done`` follows the masked column exactly; row k comes from ``trajectories[k]``."""
    rows = [
        _row(t, k, 0, k % 2, "completes" if k % 2 else "continues")
        for k, t in enumerate(trajectories)
    ]
    return Table(("kept", "masked"), rows)


def test_support_counts_disjoint_pairs_of_different_trajectories() -> None:
    """Sides {0, 1} and {1, 2}: (0, 1) and then nothing disjoint with a new partner but
    (1, 2) or (0, 2); two trajectories on each side allow at most one more pair."""
    assert support([({0, 1}, {2, 3})]) == 2
    assert support([({0}, {0})]) == 0
    assert support([({0}, {1}), ({0}, {1})]) == 1
    assert support([({0, 1}, {1})]) == 1


def test_exact_rule_blames_with_support() -> None:
    """Four trajectories, two on each side of the blame: support 2, rule exact."""
    report = check_mixed(_decided([0, 1, 2, 3]), CANDIDATE, np.random.default_rng(0))
    assert report.rule[DONE] == EXACT
    (blame,) = [b for b in report.blames if b.target == DONE]
    assert (blame.kind, blame.columns, blame.support) == (BLAMED, ("masked",), 2)


def test_blame_inside_one_trajectory_has_no_support() -> None:
    """All rows from one trajectory: the blame is reported with support 0."""
    report = check_mixed(_decided([0, 0, 0, 0]), CANDIDATE, np.random.default_rng(0))
    (blame,) = [b for b in report.blames if b.target == DONE]
    assert blame.support == 0


def _mixed_table() -> Table:
    """Equal rows with different outcomes, and a masked column that shifts the odds."""
    rng = np.random.default_rng(3)
    rows = []
    for k in range(600):
        masked = int(rng.integers(2))
        # completes with probability 0.9 when masked is 1, 0.1 when it is 0
        done = "completes" if rng.random() < (0.9 if masked else 0.1) else "continues"
        rows.append(_row(k, k, 0, masked, done))
    return Table(("kept", "masked"), rows)


def test_mixed_outcomes_switch_the_target_to_the_independence_test() -> None:
    """Nothing is set aside: the target is tested, and the column that matters rejects."""
    report = check_mixed(_mixed_table(), CANDIDATE, np.random.default_rng(0), permutations=200)
    assert report.rule[DONE] == TEST and report.rule[REWARD] == EXACT
    assert report.unexplained[DONE] > 0
    first, second = report.rounds[DONE]
    (test,) = [t for t in first.tests if t.column == "masked"]
    # three versions of the test, each over the default five draws; all reject here
    assert len(test.plain) == len(test.thin) == len(test.fallback) == 5
    assert test.rejects("plain") and test.rejects("thin") and test.rejects("fallback")
    # the loop adds the column; nothing is left to test in the second round
    assert second.added == ("masked",) and report.loop_blamed(DONE) == ("masked",)
    assert not [t for t in second.tests if t.rejects()]
    assert report.status["masked"] == "blamed"
    assert not [b for b in report.blames if b.target == DONE]


def test_set_aside_variant_keeps_the_exact_rule() -> None:
    """The E0 rule: mixed profiles are set aside and the exact rule is used on the rest."""
    report = check_mixed(_mixed_table(), CANDIDATE, np.random.default_rng(0), set_aside=True)
    assert report.rule[DONE] == EXACT and not report.rounds


def test_set_aside_variant_agrees_with_the_e0_instrument() -> None:
    """Same blamed columns per target as ``check`` on a real Switches log."""
    domain, planner = Switches(n=3), SwitchesPlanner()
    spec = planner.operator_specs[0]
    nodes = build_node_sets(domain, planner.operator_specs)[spec.name]
    lifter = Lifter(domain, spec, nodes, SubtaskSemantics(reward="intrinsic"), SWITCHES_HINTS)
    steps = collect_random(domain, 300, np.random.default_rng(0))
    table = Table(lifter.columns, lifter.rows(steps))
    # locked(S) is left out, so reward and done conflict
    candidate = Candidate({REWARD: frozenset(), DONE: frozenset()})
    old = check(table, candidate)
    new = check_mixed(table, candidate, np.random.default_rng(0), set_aside=True)
    assert {(c.target, c.columns) for c in old.conflicts if c.columns} == {
        (b.target, b.columns) for b in new.blames
    }
    assert "locked(S)" in {b.columns[0] for b in new.blames if b.kind == BLAMED}
