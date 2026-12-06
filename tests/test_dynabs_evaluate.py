"""Tests of dynabs evaluate: the model test, the edge check and the ranking."""

from __future__ import annotations

from reprel.dynabs.evaluate import (
    EXPLAINED,
    JOINT,
    MISSING,
    NO_PARENTS,
    SINGLE,
    TIE,
    UNEXPLAINED,
    UNSUPPORTED,
    edge_check,
    first_supported_step,
    label,
    model_test,
    pair_support,
    rank,
    single_difference,
)
from reprel.dynabs.replay import start_dbn
from tests.dynabs_helpers import (
    DUSTY,
    LOCKED,
    ON,
    TRUE_SWITCHES,
    Spec,
    dbn_of,
    hand_rows,
    switches_rows,
)

V = ("x", "y", "z")
N = "none"


def row(trajectory: int, now: tuple[int, int, int], reward: float) -> Spec:
    """One hand-made row of action ``a`` whose state does not change."""
    return (trajectory, now, "a", now, reward, N)


# The reward follows y; the two outcomes are seen in two pairs of trajectories.
SINGLE_ROWS = [row(1, (0, 0, 0), 0.0), row(2, (0, 1, 0), 1.0),
               row(3, (0, 0, 0), 0.0), row(4, (0, 1, 0), 1.0)]  # fmt: skip
# y and z always change together.
TIE_ROWS = [row(1, (0, 0, 0), 0.0), row(2, (0, 1, 1), 1.0),
            row(3, (0, 0, 0), 0.0), row(4, (0, 1, 1), 1.0)]  # fmt: skip
# The same full state gives two rewards: no variable can explain it.
UNEXPLAINED_ROWS = [row(1, (0, 0, 0), 0.0), row(2, (0, 0, 0), 1.0),
                    row(3, (0, 0, 0), 0.0), row(4, (0, 0, 0), 1.0)]  # fmt: skip


def test_one_candidate_is_explained() -> None:
    view, nodes = hand_rows(V, SINGLE_ROWS)
    ledger = model_test(view, start_dbn(nodes, ["x"]), "op")
    assert ledger.kept == ("x",) and ledger.rows == 4 and ledger.cells == 1
    (conflict,) = ledger.conflicts
    assert conflict.operator == "op" and conflict.target == "reward"
    assert conflict.status == EXPLAINED and conflict.candidates == ("y",)
    assert conflict.abstract_key == (0,) and conflict.action == "a"
    assert conflict.outcomes == (0.0, 1.0) and conflict.support == 2
    # Two logged rows, as (trajectory, step), one per outcome.
    assert conflict.ground_ids == ((1, 0), (2, 1))
    (evidence,) = ledger.evidence
    assert (evidence.variables, evidence.kind, evidence.support) == (("y",), SINGLE, 2)
    assert ledger.unresolved(2) == 1 and ledger.unresolved(3) == 0


def test_several_candidates_are_a_tie_and_none_is_unexplained() -> None:
    view, nodes = hand_rows(V, TIE_ROWS)
    ledger = model_test(view, start_dbn(nodes, ["x"]))
    assert [(c.status, c.candidates) for c in ledger.conflicts] == [(TIE, ("y", "z"))]
    assert [(e.kind, e.variables) for e in ledger.evidence] == [(JOINT, ("y", "z"))]
    view, nodes = hand_rows(V, UNEXPLAINED_ROWS)
    ledger = model_test(view, start_dbn(nodes, ["x"]))
    assert [(c.status, c.candidates) for c in ledger.conflicts] == [(UNEXPLAINED, ())]
    assert ledger.evidence == ()


def test_a_correct_model_has_no_conflict() -> None:
    view, nodes = hand_rows(V, SINGLE_ROWS)
    ledger = model_test(view, start_dbn(nodes, ["x", "y"]))
    assert ledger.conflicts == () and ledger.unresolved(1) == 0


def test_next_value_of_every_kept_variable_is_a_target() -> None:
    # x flips when y is 1: the next value of the kept variable x has two outcomes.
    still: Spec = (1, (0, 0, 0), "a", (0, 0, 0), 0.0, N)
    flips: Spec = (2, (0, 1, 0), "a", (1, 1, 0), 0.0, N)
    specs = [still, flips, (3, *still[1:]), (4, *flips[1:])]
    view, nodes = hand_rows(V, specs)
    ledger = model_test(view, start_dbn(nodes, ["x"]))
    assert ledger.targets == ("reward", "terminated", "x") and ledger.not_compared == ()
    assert [(c.target, c.candidates) for c in ledger.conflicts] == [("x", ("y",))]


def test_support_counts_different_trajectories_only() -> None:
    # Both outcomes inside one trajectory: seen, but with no independent pair.
    view, nodes = hand_rows(V, [row(1, (0, 0, 0), 0.0), row(1, (0, 1, 0), 1.0)])
    ledger = model_test(view, start_dbn(nodes, ["x"]))
    assert ledger.conflicts[0].support == 0 and ledger.unresolved(1) == 0
    # Each element: the trajectories on the two sides of one piece of evidence.
    assert pair_support([({1}, {2}), ({3}, {4})]) == 2
    assert pair_support([({1}, {2}), ({1}, {2})]) == 1 and pair_support([({1}, {1})]) == 0


def test_first_supported_step() -> None:
    view, nodes = hand_rows(V, SINGLE_ROWS)
    step, inside = first_supported_step(view, start_dbn(nodes, ["x"]), 2)
    # The second pair of trajectories is complete at the fourth row (step 3).
    assert step == 3 and inside.all()
    assert first_supported_step(view, start_dbn(nodes, ["x", "y"]), 2)[0] is None


def test_edge_check_missing_tie_and_unsupported() -> None:
    view, nodes = hand_rows(V, SINGLE_ROWS)
    report = edge_check(view, start_dbn(nodes, ["x"]), "op")
    (missing,) = report.of_kind(MISSING)
    assert (missing.target, missing.parents, missing.variable) == ("reward", ("x",), "y")
    assert missing.status == EXPLAINED and missing.support == 2 and missing.coverage == 1
    # x never varies in these rows: its edges are unsupported, and nothing compared them.
    unsupported = report.of_kind(UNSUPPORTED)
    assert {(e.variable, e.target) for e in unsupported} == {("x", "terminated"), ("x", "x")}
    assert all(e.varied == 0 for e in unsupported)
    view, nodes = hand_rows(V, TIE_ROWS)
    (missing,) = edge_check(view, start_dbn(nodes, ["x"])).of_kind(MISSING)
    assert missing.status == TIE and missing.variable is None and missing.candidates == ("y", "z")


def test_edge_check_no_parents_becomes_a_target() -> None:
    # y is kept (the reward needs it) but nothing says what y's next value depends on.
    still: Spec = (1, (0, 0, 0), "a", (0, 0, 0), 0.0, N)
    rises: Spec = (2, (0, 0, 1), "a", (0, 1, 1), 0.0, N)
    specs = [still, rises, (3, *still[1:]), (4, *rises[1:])]
    view, nodes = hand_rows(V, specs)
    dbn = dbn_of(nodes, {"reward": ["y", "action"]})
    report = edge_check(view, dbn)
    assert [(e.target, e.variable) for e in report.of_kind(NO_PARENTS)] == [("y", "y")]
    assert [(e.target, e.variable) for e in report.of_kind(MISSING)] == [("y", "z")]


def test_edge_check_on_switches() -> None:
    _, view, nodes = switches_rows()
    report = edge_check(view, dbn_of(nodes, TRUE_SWITCHES))
    assert report.of_kind(MISSING) == () and report.of_kind(NO_PARENTS) == ()
    # A switch that is on ends the subtask, so on(S) is constant in scope and adds nothing.
    assert {e.variable for e in report.of_kind(UNSUPPORTED)} <= {ON}
    wide = dbn_of(nodes, {**TRUE_SWITCHES, "reward": [ON, LOCKED, DUSTY, "action"]})
    dusty = [e for e in edge_check(view, wide).of_kind(UNSUPPORTED) if e.variable == DUSTY]
    assert [e.target for e in dusty] == ["reward"] and dusty[0].varied > 0


def test_rank_orders_by_conflicts_then_kept_then_edges() -> None:
    view, nodes = hand_rows(V, TIE_ROWS)
    wrong = start_dbn(nodes, ["x"])
    right = start_dbn(nodes, ["x", "y"])
    wide = start_dbn(nodes, ["x", "y", "z"])
    # The same kept variables as ``right`` with one more edge.
    more = right.with_edges([("x", "y")])
    candidates = [wrong, wide, more, right]
    order = rank(candidates, [model_test(view, d) for d in candidates], 2)
    assert [r.index for r in order] == [3, 2, 1, 0]
    assert [(r.unresolved, r.kept) for r in order] == [(0, 2), (0, 2), (0, 3), (1, 1)]
    assert order[0].edges < order[1].edges
    # Only conflicts without an edge found count: an explained conflict does not.
    view, nodes = hand_rows(V, SINGLE_ROWS)
    explained = model_test(view, start_dbn(nodes, ["x"]))
    assert explained.unresolved(2) == 1 and explained.open(2) == 0
    assert rank([start_dbn(nodes, ["x"])], [explained], 2)[0].unresolved == 0


def test_public_faces_of_the_old_helpers() -> None:
    # The old modules' helpers behind public names, unchanged in behaviour.
    assert label([None, None]) != label([0.5, 0.5])
    assert label([0.5, 0.5]) != label([0.001, 0.001])
    assert single_difference("reward", ["y"], []) == []
