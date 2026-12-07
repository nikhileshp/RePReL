"""Tests of the scoring of candidate DBNs: abstraction share, DBN share, then size."""

from __future__ import annotations

import dataclasses
import itertools

import pytest

from reprel.abstraction.dbn import DBN
from reprel.data_driven.coded_check import View
from reprel.dynabs.evaluate import edge_check, model_test
from reprel.dynabs.replay import start_dbn
from reprel.dynabs.rows import Hidden
from reprel.dynabs.score import Score, order, score
from reprel.dynabs.settings import FROZEN, GROUPS, SHARES, Settings
from tests.dynabs_helpers import Spec, dbn_of, hand_rows
from tests.test_dynabs_evaluate import TIE_ROWS, V, row

HERE: Hidden = (("at(Q,here)",),)
THERE: Hidden = (("at(Q,there)",),)


def scored(view: View, dbn: DBN, support: int = 1) -> Score:
    """The score of ``dbn`` on ``view`` under the pair-level rule, with its edge check."""
    ledger = model_test(view, dbn, full_state=True)
    return score(view, dbn, ledger, edge_check(view, dbn, full_state=True), support)


def test_a_spurious_kept_variable_changes_no_share_and_ranks_lower() -> None:
    # x = 0: two rows that agree in scope and differ outside it (an other-object mismatch).
    # z follows x, so keeping z separates nothing.
    specs = [row(1, (0, 0, 0), 0.0), row(2, (0, 0, 0), 1.0), row(3, (1, 0, 1), 0.0)]
    view, nodes = hand_rows(V, specs, hidden=[HERE, THERE, HERE])
    lean, wide = start_dbn(nodes, ["x"]), start_dbn(nodes, ["x", "z"])
    a, b = scored(view, lean), scored(view, wide)
    assert (a.pairs, a.abstraction_pairs, a.dbn_pairs) == (3, 2, 2)
    assert (b.abstraction_pairs, b.dbn_pairs) == (a.abstraction_pairs, a.dbn_pairs)
    assert (a.kept, b.kept) == (1, 2)
    assert [r.index for r in order([b, a])] == [1, 0]


def test_a_variable_that_separates_a_mismatch_lowers_the_abstraction_share() -> None:
    # y and z change together: keeping x only leaves a several-suspects mismatch.
    view, nodes = hand_rows(V, TIE_ROWS)
    before, after = (
        scored(view, start_dbn(nodes, ["x"])),
        scored(view, start_dbn(nodes, ["x", "y"])),
    )
    # Four rows, two distinct (ground state, action): the same G for both candidates.
    assert (before.pairs, before.rows) == (after.pairs, after.rows) == (2, 4)
    assert before.abstraction_share == 1.0 and after.abstraction_share == 0.0
    assert before.abstraction_rows_share == 1.0 and after.abstraction_rows_share == 0.0


def _wide(nodes: object, reward: list[str]) -> DBN:
    """Keeps x, y and z (through the ending); the reward's parents are ``reward``."""
    return dbn_of(
        nodes,  # type: ignore[arg-type]
        {"reward": [*reward, "action"], "terminated": ["x", "y", "z", "action"],
         "x": ["x"], "y": ["y"], "z": ["z"]},
    )  # fmt: skip


def test_a_parent_that_separates_a_mismatch_lowers_the_dbn_share() -> None:
    view, nodes = hand_rows(V, TIE_ROWS)
    open_, closed = scored(view, _wide(nodes, ["x"])), scored(view, _wide(nodes, ["x", "y"]))
    # The same kept set: the abstraction share is the same, only the DBN share differs.
    assert open_.kept == closed.kept == 3
    assert open_.abstraction_share == closed.abstraction_share == 0.0
    assert open_.dbn_share == 1.0 and closed.dbn_share == 0.0


def test_the_same_kept_set_ranks_the_correct_parents_first() -> None:
    view, nodes = hand_rows(V, TIE_ROWS)
    tie_open, correct = scored(view, _wide(nodes, ["x"])), scored(view, _wide(nodes, ["x", "y"]))
    # The candidate whose reward stays open on the tie comes second, though it has fewer
    # edges.
    assert tie_open.edges < correct.edges
    assert [r.index for r in order([tie_open, correct])] == [1, 0]


# Several groups and every kind of mismatch: proven (y), tie (y with z), mixed and
# other-object. Used to check that no share ever rises when something is added.
MIXED_SPECS: list[Spec] = [
    row(1, (0, 0, 0), 0.0), row(2, (0, 1, 0), 1.0),
    row(3, (0, 0, 1), 0.0), row(4, (0, 1, 1), 2.0),
    row(5, (1, 0, 0), 0.0), row(6, (1, 1, 1), 1.0),
    row(7, (1, 0, 1), 0.0), row(8, (1, 0, 1), 3.0),
]  # fmt: skip
MIXED_HIDDEN = [HERE, HERE, HERE, THERE, HERE, HERE, HERE, THERE]
# y is proven by rows 0 and 1. Rows 2 and 3 differ in y and outside the scope (mixed). A
# rule that let the proven y separate the mixed pair would score x alone 0 and x with z
# above 0: a share that rises when z is added.
PROVEN_BESIDE_MIXED: list[Spec] = [
    row(1, (0, 0, 0), 0.0), row(2, (0, 1, 0), 1.0),
    row(3, (0, 0, 1), 0.0), row(4, (0, 1, 1), 1.0),
]  # fmt: skip


@pytest.mark.parametrize(
    ("specs", "hidden"),
    [(MIXED_SPECS, MIXED_HIDDEN), (PROVEN_BESIDE_MIXED, [HERE, HERE, HERE, THERE])],
)
def test_no_share_rises_when_a_variable_or_a_parent_is_added(
    specs: list[Spec], hidden: list[Hidden]
) -> None:
    view, nodes = hand_rows(V, specs, hidden=hidden)
    subsets = [list(s) for n in range(4) for s in itertools.combinations(V, n)]
    for small, large in itertools.product(subsets, subsets):
        if not set(small) < set(large):
            continue
        a, b = scored(view, start_dbn(nodes, small)), scored(view, start_dbn(nodes, large))
        assert b.abstraction_pairs <= a.abstraction_pairs, (small, large)
        assert b.abstraction_rows <= a.abstraction_rows, (small, large)
        # The same kept set x, y, z; only the reward's parents grow.
        a, b = scored(view, _wide(nodes, small)), scored(view, _wide(nodes, large))
        assert b.dbn_pairs <= a.dbn_pairs, (small, large)
        assert b.dbn_rows <= a.dbn_rows, (small, large)


def test_the_share_ranks_a_candidate_with_more_open_groups_first() -> None:
    # X keeps x only: one group, open (an other-object mismatch), holding every pair.
    # Z also keeps z, which the reward needs: two small open groups and one clean one.
    specs = [row(1, (0, 0, 0), 0.0), row(2, (0, 0, 0), 1.0),
             row(3, (0, 0, 1), 0.0), row(4, (0, 0, 1), 1.0),
             row(5, (0, 0, 2), 2.0), row(6, (0, 1, 2), 2.0), row(7, (0, 2, 2), 2.0)]  # fmt: skip
    hidden = [HERE, THERE, HERE, THERE, HERE, HERE, HERE]
    view, nodes = hand_rows(V, specs, hidden=hidden)
    x, z = scored(view, start_dbn(nodes, ["x"])), scored(view, start_dbn(nodes, ["x", "z"]))
    assert (x.unresolved_groups, z.unresolved_groups) == (1, 2)
    assert x.abstraction_share == 1.0 and z.abstraction_share == pytest.approx(4 / 7)
    assert [r.index for r in order([x, z])] == [1, 0]
    # The old criterion, kept for comparison, would have put X first.
    assert x.unresolved_groups < z.unresolved_groups


def test_a_mixed_mismatch_separated_only_by_a_kept_variable_is_counted() -> None:
    # Rows 0 and 1 differ in z and outside the scope (a mixed pair); keeping z puts them in
    # two groups although nothing shows that z is needed.
    specs = [row(1, (0, 0, 0), 0.0), row(2, (0, 0, 1), 1.0)]
    view, nodes = hand_rows(V, specs, hidden=[HERE, THERE])
    lean, wide = scored(view, start_dbn(nodes, ["x"])), scored(view, start_dbn(nodes, ["x", "z"]))
    assert lean.abstraction_pairs == 2 and lean.mixed_only == 0
    assert wide.abstraction_pairs == 0 and wide.mixed_only == 1
    # A proven difference in z (outside parts equal) is not counted.
    specs = [row(1, (0, 0, 0), 0.0), row(2, (0, 0, 1), 1.0), row(3, (0, 0, 1), 1.0)]
    view, nodes = hand_rows(V, specs, hidden=[HERE, THERE, HERE])
    assert scored(view, start_dbn(nodes, ["x", "z"])).mixed_only == 0


def test_the_scoring_setting() -> None:
    assert Settings().scoring == SHARES and FROZEN.scoring == GROUPS
    with pytest.raises(ValueError, match="scoring"):
        Settings(scoring="best")


def test_the_top_two_check_uses_the_runs_scoring() -> None:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import dynabs_exp1 as exp1

    # The X/Z case of above, each candidate on the same log as its own.
    specs = [row(1, (0, 0, 0), 0.0), row(2, (0, 0, 0), 1.0),
             row(3, (0, 0, 1), 0.0), row(4, (0, 0, 1), 1.0),
             row(5, (0, 0, 2), 2.0), row(6, (0, 1, 2), 2.0), row(7, (0, 2, 2), 2.0)]  # fmt: skip
    view, nodes = hand_rows(V, specs, hidden=[HERE, THERE, HERE, THERE, HERE, HERE, HERE])
    x, z = start_dbn(nodes, ["x"]), start_dbn(nodes, ["x", "z"])
    shares = Settings(min_support=1)
    numbers = [exp1.own_log_numbers(view, d, "op", shares) for d in (z, x)]
    # Z placed first holds under the shares; under the earlier rule the order turns round.
    assert exp1.outcome_of(numbers) == exp1.HOLDS
    assert numbers[0][:2] == [pytest.approx(4 / 7), pytest.approx(4 / 7)]
    assert numbers[1][:2] == [1.0, 1.0]
    earlier = dataclasses.replace(shares, scoring=GROUPS)
    numbers = [exp1.own_log_numbers(view, d, "op", earlier) for d in (z, x)]
    assert numbers == [[2, 2, 8], [1, 1, 5]] and exp1.outcome_of(numbers) == exp1.FLIPS


def test_groups_below_the_support_do_not_count() -> None:
    # One pair of trajectories behind the several-suspects mismatch: support 1.
    view, nodes = hand_rows(V, TIE_ROWS[:2])
    dbn = start_dbn(nodes, ["x"])
    assert scored(view, dbn, 1).abstraction_share == 1.0
    assert scored(view, dbn, 2).abstraction_share == 0.0
    assert scored(view, dbn, 2).dbn_share == 0.0


def test_a_group_with_a_proven_pair_is_not_counted_as_resolved_only_by_a_mixed_pair() -> None:
    # Keeping x and z. Without z the group of x = 0 holds rows 0 and 1 (mixed: z and
    # outside) and rows 0 and 2 (proven y). Its pairs are not all mixed: not counted.
    specs = [row(1, (0, 0, 0), 0.0), row(2, (0, 0, 1), 1.0), row(3, (0, 1, 0), 1.0)]
    view, nodes = hand_rows(V, specs, hidden=[HERE, THERE, HERE])
    assert scored(view, start_dbn(nodes, ["x", "z"])).mixed_only == 0
