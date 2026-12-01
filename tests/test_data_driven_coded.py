"""Tests of the check on coded rows against the E0b check on the same lifted rows."""

from __future__ import annotations

import numpy as np

from reprel.abstraction.nodes import build_node_sets
from reprel.data_driven.coded import CodedRows
from reprel.data_driven.coded_check import (
    BORDERLINE,
    REJECTS,
    View,
    _label,
    cell_conflicts,
    check_coded,
    score_coded,
)
from reprel.data_driven.instrument import NEXT, Candidate, Table
from reprel.data_driven.mixed import EXACT, check_mixed
from reprel.data_driven.rows import Lifter, collect_random
from reprel.data_driven.score import score
from reprel.data_driven.synthetic import grabber_hints
from reprel.execution.subtask import SubtaskSemantics
from tests.synthetic_domains import Grabber, GrabberPlanner

HAND, ITEM, ON_CELL = "at(hand,Pos)", "at(X,Pos)", "others:on_agent_cell"


def grabber(n: int = 3000, seed: int = 0):  # type: ignore[no-untyped-def]
    """Lifted rows of ``get`` on Grabber with failure on, as a table and coded."""
    domain, planner = Grabber(n_items=3, distinct=True), GrabberPlanner()
    spec = next(s for s in planner.operator_specs if s.name == "get")
    nodes = build_node_sets(domain, planner.operator_specs)[spec.name]
    semantics = SubtaskSemantics(
        reward="intrinsic", step_cost=-1.0, fail_on_precondition_break=True
    )
    lifter = Lifter(domain, spec, nodes, semantics, grabber_hints())
    rows = lifter.rows(collect_random(domain, n, np.random.default_rng(seed)))
    coded = CodedRows(lifter.columns, lifter.own_columns, tuple(domain.actions))
    for row in rows:
        coded.add(row, True)
    view = View(coded, coded.arrays(), np.ones(len(coded), dtype=bool), lifter.columns)
    return Table(lifter.columns, rows), view, lifter


def candidate(*reward_parents: str) -> Candidate:
    """Reward and done depend on the given columns; each kept column on all of them."""
    parents = frozenset(reward_parents)
    sets = {"reward": parents, "done": parents}
    sets.update({NEXT + c: parents for c in reward_parents})
    return Candidate(sets)


def test_exact_rule_gives_the_blames_coverage_and_counts_of_the_e0b_check() -> None:
    """Own targets under the exact rule: the same blames with the same support, the same
    coverage and the same number of unexplained profiles as ``check_mixed``."""
    table, view, lifter = grabber()
    for cand in (candidate(HAND, ITEM, ON_CELL), candidate(HAND, ON_CELL), candidate(ITEM)):
        old = check_mixed(table, cand, np.random.default_rng(0))
        new = check_coded(view, cand, "get", [0])
        own = [t for t in cand.targets() if new["targets"][t]["own"]]
        assert own
        for target in own:
            if old.rule[target] != EXACT:
                continue
            assert new["targets"][target]["rule"] == EXACT
            assert new["targets"][target]["unexplained_profiles"] == old.unexplained[target]
            mine = sorted(
                (b["kind"], tuple(b["columns"]), b["support"], b["groups"])
                for b in new["blames"]
                if b["target"] == target
            )
            theirs = sorted(
                (b.kind, b.columns, b.support, b.conflicts)
                for b in old.blames
                if b.target == target
            )
            assert mine == theirs
            for column in old.masked:
                assert new["coverage"][f"{column}|{target}"] == old.coverage[(column, target)]


def test_removed_parent_is_blamed_and_shows_up_as_a_cell_with_two_outcomes() -> None:
    """Masking the item's position: it is blamed alone, and some cell has two outcomes."""
    _, view, _ = grabber()
    report = check_coded(view, candidate(HAND, ON_CELL), "get", [0])
    assert any(b["columns"] == [ITEM] and b["kind"] == "blamed" for b in report["blames"])
    cells = cell_conflicts(view, [HAND, ON_CELL], "get")
    assert cells["conflicts"]
    for conflict in cells["conflicts"].values():
        assert conflict["first"] is not None
        late = conflict["first_support_two"]
        assert late is None or late >= conflict["first"]
        assert (conflict["support"] >= 2) == (late is not None)
        assert len(conflict["examples"]) == 2


def test_true_parents_have_no_cell_with_two_outcomes() -> None:
    """With the true parents of ``get`` no cell has two outcomes and nothing is blamed."""
    _, view, _ = grabber()
    assert cell_conflicts(view, [HAND, ITEM, ON_CELL], "get")["conflicts"] == {}
    report = check_coded(view, candidate(HAND, ITEM, ON_CELL), "get", [0])
    assert [b for b in report["blames"] if report["targets"][b["target"]]["own"]] == []


def test_summary_target_is_reported_and_never_blamed() -> None:
    """The next value of a kept summary column gets no rule and no blame."""
    _, view, _ = grabber()
    report = check_coded(view, candidate(HAND, ITEM, ON_CELL), "get", [0])
    entry = report["targets"][NEXT + ON_CELL]
    assert entry["own"] is False and "summary" in entry["rule"]
    assert all(b["target"] != NEXT + ON_CELL for b in report["blames"])


def test_score_matches_the_row_score_on_own_targets() -> None:
    """True parents: no held-out error, as in ``score``; a masked parent gives errors."""
    table, view, _ = grabber()
    both = frozenset({HAND, ITEM})
    true = Candidate(
        {"reward": both, "done": both, NEXT + HAND: frozenset({HAND}), NEXT + ITEM: both}
    )
    free = frozenset({ITEM})
    old, new = score(table, true, free_columns=free), score_coded(view, true, free)
    assert (new["size"], new["held_out_rows"]) == (old.size, old.held_out_rows)
    assert new["size"] == 1
    only_hand = frozenset({HAND})
    masked = Candidate({"reward": only_hand, "done": only_hand, NEXT + HAND: only_hand})
    worse = score_coded(view, masked, free)
    assert worse["errors"] > 0


def test_borderline_is_p_values_on_both_sides_of_the_level() -> None:
    """Five p-values all below the level reject; on both sides they are borderline."""
    assert _label([0.01, 0.02, 0.03, 0.04, 0.049]) == REJECTS
    assert _label([0.04, 0.06, 0.03, 0.07, 0.049]) == BORDERLINE
