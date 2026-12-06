"""The measures of Experiment 1's analysis, on hand-made records and keys (no simulator)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

# The experiment scripts are not a package; they import each other by bare name.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import dynabs_exp1_analyse as an  # noqa: E402
from dynabs_problems import dense_eval, make_problem  # noqa: E402

G1, G2, G3 = "((('a',),), 'go')", "((('b',),), 'go')", "((('c',),), 'go')"
# A key over variables x and y: reward depends on x only; kept set (x) has three violating groups.
KEY: dict[str, Any] = {
    "variables": ["x", "y"],
    "true_parents": {"reward": ["x"], "done": ["x"], "next:x": ["x"], "next:y": ["y"]},
    "kept_sets": [
        {"kept": ["x"], "groups": 6, "violating": 3, "violating_groups": [G1, G2, G3],
         "share_of_ground_states": 0.5, "groups_in_scope": 6},
        {"kept": ["x", "y"], "groups": 12, "violating": 0, "violating_groups": [],
         "share_of_ground_states": 0.0, "groups_in_scope": 12},
    ],
}  # fmt: skip


def change(
    action: str, parent: str, target: str, basis: str = "proven", **more: Any
) -> dict[str, Any]:
    """One stored edge change."""
    return {"action": action, "parent": parent, "target": target, "basis": basis,
            "round": 0, "replaced": None, "support": 1, **more}  # fmt: skip


def candidate(groups: list[tuple[str, str]], **more: Any) -> dict[str, Any]:
    """One stored candidate of a round, with these (group, status) in its ledger."""
    ledger = {
        "kept": ["x"], "groups_seen": 4, "not_compared": [], "pairs_compared": 2, "seconds": 0.1,
        "groups_by_status": {s: sum(g[1] == s for g in groups) for s in
                             (an.UNFIXABLE, an.OPEN_TIE, an.OPEN_HIDDEN, an.RESOLVED)},
        "pairs": {"proven": 0, "tie": 0, "hidden": 0, "unexplained": 1},
        "groups": [{"key": k, "status": s, "pairs": None} for k, s in groups],
    }  # fmt: skip
    return {"index": 0, "rank": 0, "ledger": ledger, "open_ties": [],
            "edge_report": {"missing": [], "no_parents": [], "unsupported": []},
            **more}  # fmt: skip


def record(
    groups: list[tuple[str, str]], changes: list[dict[str, Any]], **more: Any
) -> dict[str, Any]:
    """A stored run with one operator, one candidate and one round."""
    final = {"kept": ["x"], "edges": 3, "changes": changes, "picks": [], "unconfirmed_picks": [],
             "counts_per_basis": {"proven": len(changes)}}  # fmt: skip
    return {
        "run": "r", "rounds": [{"round": 0, "best": {"op": 0},
                                "candidates": {"op": [candidate(groups)]}}],
        "candidates": {"op": [final]},
        "final": {"op": {"dbn": {"parents": {"reward": ["x"]}}}},
        **more,
    }  # fmt: skip


def test_reach_counts_groups_with_a_conflict_not_groups_with_a_row(tmp_path: Path) -> None:
    # Two of the key's three violating groups hold a pair of rows with different outcomes
    # (one unfixable, one open); the third was at most visited.
    found = an.operator_measures(
        tmp_path, record([(G1, an.UNFIXABLE), (G2, an.OPEN_HIDDEN)], []), "op", KEY
    )
    key = found["answer_key"]
    assert key["violating_groups_detected"] == 2 and key["reach"] == 0.6667
    # No rows are stored here, so "visited" is unknown; the reach does not need them.
    assert key["visited"] is None and key["violating_groups_visited"] is None
    assert not key["unfixable_equals_violating"] and key["only_in_key"] == [G2, G3]
    assert key["only_in_log"] == []


def test_edges_are_marked_and_a_partial_key_marks_none(tmp_path: Path) -> None:
    changes = [change("add", "x", "reward"), change("add", "y", "reward"),
               change("remove", "x", "x", "removal"),
               change("replace", "x", "reward", replaced="y")]  # fmt: skip
    marks = an.edge_marks(changes, KEY)
    assert (marks["correct"], marks["wrong"], marks["harmful_removals"]) == (2, 2, 1)
    # Replacing a needed parent is wrong even when the new parent is needed too.
    both = {**KEY, "true_parents": {"next:x": ["x", "y"]}}
    swapped = an.edge_marks([change("replace", "y", "x", replaced="x")], both)
    assert swapped["wrong"] == 1
    # A partial key has violating groups and no true parents: groups are compared, edges not.
    partial = {**KEY, "partial": True, "true_parents": None, "kept_sets": KEY["kept_sets"][:1]}
    found = an.operator_measures(tmp_path, record([(G1, an.UNFIXABLE)], changes), "op", partial)
    assert found["correct"] is None and found["wrong"] is None
    assert found["answer_key"]["violating_groups_detected"] == 1
    # A kept set the partial key does not hold is said to be just that.
    other = {**partial, "kept_sets": KEY["kept_sets"][1:]}
    assert an.operator_measures(tmp_path, record([], []), "op", other)["answer_key"] == an.OTHER_SET
    assert an.operator_measures(tmp_path, record([], []), "op", None)["answer_key"] == an.NO_KEY


def test_removals_are_counted_by_position() -> None:
    # remove, add, remove of one edge in one round: the two removals are equal as records.
    gone = change("remove", "x", "reward", "removal")
    marks = an.removal_marks([gone, change("add", "x", "reward"), dict(gone)], KEY)
    assert marks == {"removed": 2, "harmful": 2, "removed_then_added_again": 1}


def test_how_a_dropped_edge_was_exposed() -> None:
    base = {"dropped_edge": "op|x|reward"}
    # Added back in round 0 on single-variable evidence: a proven pair.
    back = record([], [change("add", "x", "reward", "edge_check_missing")], **base)
    assert an.drop_exposure(back, {"x"})["class"] == an.BY_PROVEN
    # Not added; the round stores a tie that names the parent for this target.
    tied = record([], [], **base)
    tied["rounds"][0]["candidates"]["op"][0]["open_ties"] = [
        {"target": "reward", "candidates": ["x", "y"]}
    ]
    assert an.drop_exposure(tied, {"x"})["class"] == an.BY_TIE
    # Nothing: never exposed, and certain, since no other change touched the target.
    never = an.drop_exposure(record([], [], **base), {"x"})
    assert (never["class"], never["uncertain"], never["compared"]) == (an.NEVER, False, True)
    # Another edge was added in round 0: a tie may have gone with it.
    other = record([], [change("add", "y", "reward")], **base)
    assert an.drop_exposure(other, {"x"})["uncertain"]
    # A later record holds the report before the repair and every tie seen: certain.
    full = record([], [change("add", "y", "reward")], **base)
    full["rounds"][0]["candidates"]["op"][0]["first_edge_report"] = {"missing": []}
    full["candidates"]["op"][0]["ties_seen"] = [{"target": "reward", "candidates": ["x", "y"]}]
    found = an.drop_exposure(full, {"x"})
    assert (found["class"], found["uncertain"]) == (an.BY_TIE, False)
    # The next value of a variable that is not kept is never a target.
    hidden = record([], [], dropped_edge="op|x|z")
    found = an.drop_exposure(hidden, {"x"})
    assert (found["class"], found["compared"], found["uncertain"]) == (an.NEVER, False, False)


def test_picks_ranks_and_rounds_until_no_open_tie() -> None:
    picks = [{"target": "reward", "chosen": "x", "candidates": ["x", "y"], "status": "confirmed"},
             {"target": "reward", "chosen": "y", "candidates": ["x", "y"], "status": "unconfirmed"},
             {"target": "y", "chosen": "x", "candidates": ["x"],
              "status": "unconfirmed"}]  # fmt: skip
    marks = an.pick_marks(picks, KEY)
    assert (marks["correct"], marks["wrong"], marks["unconfirmed"]) == (1, 2, 2)
    # The third tie offered no true parent of its target: it could not be picked correctly.
    assert marks["no_true_parent_among_candidates"] == 1
    tie = {"target": "reward", "candidates": ["x", "y"]}
    rounds = [
        {"round": 0, "best": {"op": 0},
         "candidates": {"op": [candidate([], open_ties=[tie]), {**candidate([]), "rank": 1}]}},
        {"round": 1, "best": {"op": 1}, "candidates": {}},  # a log with two outcomes
        {"round": 2, "best": {"op": 1},
         "candidates": {"op": [{**candidate([]), "rank": 1}, candidate([])]}},
    ]  # fmt: skip
    run = {"rounds": rounds}
    assert an.rounds_until_no_open_tie(run, "op") == 3
    ranks = an.rank_strings(run, "op")
    assert ranks["per_candidate"] == ["0,1", "1,0"] and ranks["best_changed"] == 1
    # Share of the candidate's groups the shared log has rows of: 4 seen of the key's 6.
    assert an.group_shares(run, "op", KEY)[0] == [0.6667, 0.6667]


def test_key_table_has_the_row_of_every_node_variable(tmp_path: Path) -> None:
    import json

    (tmp_path / "keys").mkdir()
    (tmp_path / "keys" / "toy.json").write_text(
        json.dumps({"setting": "toy", "operators": {"op": KEY}})
    )
    runs = [{"setting": "toy", "operators": {"op": {"evaluated": True, "kept": ["x"]}}},
            {"setting": "toy",
             "operators": {"op": {"evaluated": True, "kept": ["z"]}}}]  # fmt: skip
    lines = an.key_table(runs, tmp_path)
    assert "| toy | op | every Skolem-constant variable | 12 | 0 | 0.0 |" in lines
    assert "| toy | op | x | 6 | 3 | 0.5 |" in lines
    assert any("| z | not in the simulator check |" in line for line in lines)


def test_the_interval_of_an_old_record_is_the_problems_own() -> None:
    # The first two evaluations of an old Taxi run are not 20,000 steps apart.
    old = {"domain": "taxi", "passengers": 2,
           "final_training": {"evaluations": [{"steps": 20953}, {"steps": 40320}]}}  # fmt: skip
    assert an.eval_every_of(old) == 20_000
    assert an.eval_every_of({**old, "eval_every": 5_000}) == 5_000
    assert an.eval_every_of({"domain": "switches", "passengers": None}) == 2_000


def test_dense_eval_changes_the_interval_only() -> None:
    taxi = make_problem("taxi", 1)
    dense = dense_eval(taxi)
    assert (taxi.eval_every, dense.eval_every) == (20_000, 5_000)
    assert dense.alpha == taxi.alpha and dense.schedule == taxi.schedule
    toy = make_problem("switches")
    assert dense_eval(toy).eval_every == toy.eval_every == 2_000
