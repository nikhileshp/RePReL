"""Tests of the pair-level rule: pairs of rows compared over the full ground state."""

from __future__ import annotations

import numpy as np
import pytest

from reprel.data_driven.coded_check import View
from reprel.dynabs.evaluate import (
    ANY_TARGET,
    EXPLAINED,
    GROUP_STATUSES,
    HIDDEN,
    MISSING,
    OPEN_HIDDEN,
    OPEN_TIE,
    PROVEN,
    RESOLVED,
    UNFIXABLE,
    Conflict,
    Ledger,
    PairCounts,
    edge_check,
    model_test,
    rank,
)
from reprel.dynabs.replay import start_dbn
from reprel.dynabs.rows import Hidden, out_of_scope
from reprel.dynabs.settings import FROZEN, Settings
from reprel.dynabs.taxi import TaxiSetup, taxi_problem
from reprel.dynabs.update import B_PROVEN, OpenTie, decide, open_ties
from tests.dynabs_helpers import Spec, hand_rows
from tests.test_dynabs_evaluate import SINGLE_ROWS, TIE_ROWS, V, row

# Two out-of-scope parts: the other object is at one place or at another.
HERE: Hidden = (("at(Q,here)",),)
THERE: Hidden = (("at(Q,there)",),)
ONE = Settings(min_support=1, edge_check=False)
# Two rows that agree in every variable in scope and differ in the reward.
BLIND = [row(5, (0, 0, 0), 1.0), row(6, (0, 0, 0), 1.0)]


def checked(specs: list[Spec], hidden: list[Hidden]) -> tuple[Ledger, Conflict]:
    """The ledger of the DBN that keeps only x, and its one conflict."""
    view, nodes = hand_rows(V, specs, hidden=hidden)
    ledger = model_test(view, start_dbn(nodes, ["x"]), full_state=True)
    (conflict,) = ledger.conflicts
    return ledger, conflict


def added(specs: list[Spec], hidden: list[Hidden], settings: Settings = ONE) -> list[str]:
    """The edges one decision adds, as "parent -> target (basis)"."""
    view, nodes = hand_rows(V, specs, hidden=hidden)
    dbn = start_dbn(nodes, ["x"])
    done = decide(model_test(view, dbn, full_state=True), None, dbn, settings, view=view)
    return [f"{c.parent} -> {c.target} ({c.basis})" for c in done.changes]


def test_proven_pair() -> None:
    # Exactly one variable differs between the two outcomes, and it is in scope.
    ledger, conflict = checked(SINGLE_ROWS, [HERE] * 4)
    assert conflict.pair_counts == PairCounts(proven=1)
    assert conflict.proven == ("y",) and conflict.constraints == ()
    # Keeping y separates every pair of the group.
    assert conflict.status == RESOLVED and ledger.open(1) == 0
    assert added(SINGLE_ROWS, [HERE] * 4) == [f"y -> reward ({B_PROVEN})"]


def test_tie_pair() -> None:
    # Two variables in scope differ and nothing outside the scope.
    ledger, conflict = checked(TIE_ROWS, [HERE] * 4)
    assert conflict.pair_counts == PairCounts(tie=1)
    assert conflict.proven == () and conflict.constraints == (("y", "z"),)
    assert conflict.status == OPEN_TIE and ledger.open(1) == 1
    assert added(TIE_ROWS, [HERE] * 4) == []
    assert open_ties(ledger, ONE) == (OpenTie("reward", ("y", "z")),)


def test_hidden_pair() -> None:
    # y differs between the outcomes, and so does the other object's place: no conclusion.
    hidden = [HERE, THERE, HERE, THERE]
    ledger, conflict = checked(SINGLE_ROWS, hidden)
    assert conflict.pair_counts == PairCounts(hidden=1) and conflict.hidden_pairs == 1
    assert conflict.proven == () and conflict.constraints == ()
    assert conflict.status == OPEN_HIDDEN
    assert ledger.pair_counts(1) == {"proven": 0, "tie": 0, HIDDEN: 1, "unexplained": 0}
    assert ledger.status_counts(1) == {**dict.fromkeys(GROUP_STATUSES, 0), OPEN_HIDDEN: 1}
    view, nodes = hand_rows(V, SINGLE_ROWS, hidden=hidden)
    dbn = start_dbn(nodes, ["x"])
    done = decide(ledger, None, dbn, ONE, view=view)
    # Nothing is added and no constraint is made; the pair is counted.
    assert done.changes == () and done.state.ties == () and done.state.counts()[HIDDEN] == 1
    # Compared over the variables in scope only, the same rows name y (the earlier rule).
    old = model_test(view, dbn)
    assert [(c.status, c.candidates) for c in old.conflicts] == [(EXPLAINED, ("y",))]
    assert decide(old, None, dbn, FROZEN, view=view).changes != ()


def test_unexplained_pair() -> None:
    # Only the out-of-scope part differs: no variable in scope can repair the group.
    specs = [row(1, (0, 0, 0), 0.0), row(2, (0, 0, 0), 1.0)]
    ledger, conflict = checked(specs, [HERE, THERE])
    assert conflict.pair_counts == PairCounts(unexplained=1)
    assert conflict.status == UNFIXABLE and conflict.proven == ()
    # The differing atoms outside the scope, on each side.
    assert conflict.hidden == (("at(Q,here)",), ("at(Q,there)",))
    assert ledger.open(1) == 1 and added(specs, [HERE, THERE]) == []
    assert ledger.groups(1, [UNFIXABLE]) == {((0,), "a")}


def test_a_proven_pair_adds_its_edge_beside_an_unexplained_pair() -> None:
    # Rows 0 and 1 differ in y only: y is proven. Rows 0 and 4 agree in scope, differ
    # outside it and in the reward: the group is unfixable in scope all the same.
    specs = [*SINGLE_ROWS, *BLIND]
    hidden = [HERE, HERE, HERE, HERE, THERE, THERE]
    ledger, conflict = checked(specs, hidden)
    # (0,0,0|HERE|0) with (0,1,0|HERE|1) is proven; with (0,0,0|THERE|1) it is unexplained.
    # (0,1,0|HERE|1) and (0,0,0|THERE|1) have the same outcome: not a pair.
    assert conflict.pair_counts == PairCounts(proven=1, unexplained=1)
    assert conflict.status == UNFIXABLE and conflict.proven == ("y",)
    assert added(specs, hidden) == [f"y -> reward ({B_PROVEN})"]
    # The group stays unfixable with y kept, and it counts against the candidate.
    view, nodes = hand_rows(V, specs, hidden=hidden)
    with_y = start_dbn(nodes, ["x", "y"])
    after = model_test(view, with_y, full_state=True)
    assert [c.status for c in after.conflicts] == [UNFIXABLE]
    assert rank([with_y], [after], 1)[0].unresolved == 1


def test_pairs_with_the_same_outcome_are_ignored() -> None:
    # Four different (values in scope, out-of-scope part), all with the same reward but
    # one. Only the three pairs across the two rewards are counted.
    specs = [row(1, (0, 0, 0), 0.0), row(2, (0, 1, 0), 1.0),
             row(3, (0, 0, 1), 1.0), row(4, (0, 1, 1), 1.0)]  # fmt: skip
    _, conflict = checked(specs, [HERE, HERE, HERE, THERE])
    # With (0,0,0|HERE|0): y alone, z alone, and y, z and the outside together.
    assert conflict.pair_counts == PairCounts(proven=2, hidden=1)
    assert conflict.proven == ("y", "z")
    # The same four rows with one reward: no conflict at all, whatever differs.
    quiet = [(t, now, a, nxt, 1.0, done) for t, now, a, nxt, _, done in specs]
    view, nodes = hand_rows(V, quiet, hidden=[HERE, HERE, HERE, THERE])
    assert model_test(view, start_dbn(nodes, ["x"]), full_state=True).conflicts == ()


def test_a_tie_met_by_a_proven_variable_is_no_constraint() -> None:
    # (0,0,0) against (0,1,1) alone is a tie of y and z; (0,0,0) against (0,1,0) proves y.
    specs = [*TIE_ROWS, row(5, (0, 1, 0), 1.0)]
    ledger, conflict = checked(specs, [HERE] * 5)
    assert conflict.pair_counts == PairCounts(proven=1, tie=1)
    assert conflict.proven == ("y",) and conflict.constraints == ()
    assert conflict.status == RESOLVED and open_ties(ledger, ONE) == ()


def test_one_observed_pair_is_a_conflict_with_support_one() -> None:
    # Both outcomes inside one trajectory: support one under the pair-level rule.
    specs = [row(1, (0, 0, 0), 0.0), row(1, (0, 1, 0), 1.0)]
    _, conflict = checked(specs, [HERE, HERE])
    assert conflict.support == 1 and added(specs, [HERE, HERE]) == ["y -> reward (proven)"]
    assert added(specs, [HERE, HERE], Settings(min_support=2, edge_check=False)) == []


def test_edge_check_missing_needs_one_difference_in_the_full_state() -> None:
    view, nodes = hand_rows(V, SINGLE_ROWS, hidden=[HERE] * 4)
    (missing,) = edge_check(view, start_dbn(nodes, ["x"]), full_state=True).of_kind(MISSING)
    assert (missing.variable, missing.target, missing.status) == ("y", "reward", PROVEN)
    # With the out-of-scope part differing too, no missing edge is named.
    view, nodes = hand_rows(V, SINGLE_ROWS, hidden=[HERE, THERE, HERE, THERE])
    report = edge_check(view, start_dbn(nodes, ["x"]), full_state=True)
    assert [e.variable for e in report.of_kind(MISSING)] == []


def test_full_state_needs_rows_with_the_hidden_part() -> None:
    view, nodes = hand_rows(V, SINGLE_ROWS)
    plain = View(view.table, view.table.arrays(), np.ones(4, dtype=bool), V)
    with pytest.raises(ValueError, match="out-of-scope"):
        model_test(plain, start_dbn(nodes, ["x"]), full_state=True)
    assert FROZEN.full_state is False and Settings().full_state is True


def test_out_of_scope_part_of_a_taxi_state() -> None:
    problem = taxi_problem(TaxiSetup(passengers=3))
    domain = problem.domain
    state = domain.reset(np.random.default_rng(0))
    spec = next(s for s in problem.planner.operator_specs if s.name == "pickup")
    static = domain.static_predicates
    first = out_of_scope(state, spec.instantiate(("p1",)), static)
    # Two other passengers, each with a place and a destination; no name of theirs is left.
    assert len(first) == 2 and all(len(atoms) == 2 for atoms in first)
    text = str(first)
    assert "at(Q," in text and "dest(Q," in text and "p2" not in text and "p3" not in text
    assert "wall" not in text and "taxi" not in text.replace("in(Q,taxi)", "")
    # The same state seen from another passenger has another hidden part.
    assert out_of_scope(state, spec.instantiate(("p2",)), static) != first


def test_a_pair_of_rows_is_counted_once_and_identical_rows_are_compared_once() -> None:
    # The second kind of row differs from the first in y, in the reward and in the ending.
    low: Spec = (1, (0, 0, 0), "a", (0, 0, 0), 0.0, "none")
    high: Spec = (2, (0, 1, 0), "a", (0, 1, 0), 1.0, "completes")
    specs = [low, high, (3, *low[1:]), (4, *high[1:]), (5, *low[1:])]
    view, nodes = hand_rows(V, specs, hidden=[HERE] * 5)
    ledger = model_test(view, start_dbn(nodes, ["x"]), full_state=True)
    # One conflict per target; each holds the same pair of ground states.
    assert sorted(c.target for c in ledger.conflicts) == ["reward", "terminated"]
    assert ledger.pair_counts(1, per_target=True)["proven"] == 2
    assert ledger.pair_counts(1)["proven"] == 1 and ledger.pairs_compared == 2
    # Five logged rows stand behind two distinct ground states.
    (group,) = ledger.joint
    assert (group.target, group.distinct, group.rows) == (ANY_TARGET, 2, 5)
    assert group.status == RESOLVED and ledger.group_counts(1)[RESOLVED] == 1
    assert ledger.seconds >= 0.0
