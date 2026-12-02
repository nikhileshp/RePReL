"""Tests of the cell-based loop and of the stored rows."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from reprel.data_driven.coded_check import View, cell_conflicts
from reprel.data_driven.loop import DIRECT, cell_blames, run_loop, run_waiting_loop
from reprel.data_driven.stored import Determinism, load_rows, save_rows
from tests.test_data_driven_coded import HAND, ITEM, ON_CELL, grabber


def test_loop_adds_the_masked_parent_by_a_direct_blame_and_then_stops() -> None:
    """Grabber ``get`` with the item's position masked: the loop adds it, directly, and no
    cell has two outcomes afterwards."""
    _, view, lifter = grabber(n=6000)
    table, arrays = view.table, view.table.arrays()
    rows = np.ones(len(table), dtype=bool)
    result = run_loop(table, arrays, rows, [HAND, ON_CELL], lifter.columns, "get", [0])
    assert [a["variable"] for a in result["additions"]] == [ITEM]
    assert result["additions"][0]["how"] == DIRECT
    assert result["additions"][0]["support"] >= 2
    assert result["additions"][0]["step"] % 1000 == 0 and result["additions"][0]["step"] >= 1000
    assert result["final"] == [HAND, ON_CELL, ITEM]
    assert result["conflicts_left"] == 0


def test_loop_adds_nothing_to_the_true_parents() -> None:
    """With the true parents no cell has two outcomes and nothing is added."""
    _, view, lifter = grabber(n=6000)
    table, arrays = view.table, view.table.arrays()
    rows = np.ones(len(table), dtype=bool)
    result = run_loop(table, arrays, rows, [HAND, ITEM, ON_CELL], lifter.columns, "get", [0])
    assert result["additions"] == [] and result["first_conflict_support_two"] is None
    assert result["final"] == [HAND, ITEM, ON_CELL]


def test_cell_blames_agree_with_the_cells_that_have_two_outcomes() -> None:
    """The blames are made on exactly the cells ``cell_conflicts`` reports."""
    _, view, _ = grabber()
    blames = cell_blames(view, [HAND, ON_CELL], "get", [0], permutations=200)
    assert blames["conflicting_cells"] == len(
        cell_conflicts(view, [HAND, ON_CELL], "get")["conflicts"]
    )
    assert any(b["variables"] == [ITEM] for b in blames["direct"])
    assert blames["mixed_profiles"] == 0
    assert {t["variable"] for t in blames["tests"]} == set(view.columns) - {HAND, ON_CELL}


def test_saved_rows_come_back_as_they_were(tmp_path: Path) -> None:
    """Row arrays, value tables and examples survive ``save_rows`` and ``load_rows``."""
    _, view, lifter = grabber(n=500)
    table = view.table
    save_rows(tmp_path / "log", table, {"steps": 500})
    loaded, arrays, extra = load_rows(tmp_path / "log")
    assert extra == {"steps": 500}
    assert (
        list(loaded.values) == list(table.values)
        and loaded.examples.keys() == table.examples.keys()
    )
    again = View(loaded, arrays, np.ones(len(arrays["now"]), dtype=bool), lifter.columns)
    assert cell_conflicts(again, [HAND], "get") == cell_conflicts(view, [HAND], "get")


def test_determinism_check_counts_groups_with_two_outcomes() -> None:
    """One (state, action) followed by two outcomes is counted once."""
    _, view, _ = grabber(n=50)
    example = next(iter(view.table.examples.values()))
    check = Determinism()
    check.add(example.state, "a", (example.next_state, 0.0, False))
    check.add(example.state, "a", (example.next_state, 0.0, False))
    assert check.summary() == {"steps": 2, "groups": 1, "two_outcomes": 0}
    check.add(example.state, "a", (example.state, 1.0, False))
    check.add(example.state, "a", (example.state, 2.0, False))
    assert check.summary() == {"steps": 4, "groups": 1, "two_outcomes": 1}


def test_waiting_loop_adds_the_masked_parent_directly_and_nothing_to_the_true_parents() -> None:
    """The loop of E1c on Grabber: the masked parent is added by a direct blame with support
    two, not earlier than the plain loop adds it; the true parents get nothing."""
    _, view, lifter = grabber(n=6000)
    table, arrays = view.table, view.table.arrays()
    rows = np.ones(len(table), dtype=bool)
    plain = run_loop(table, arrays, rows, [HAND, ON_CELL], lifter.columns, "get", [0])
    waiting = run_waiting_loop(table, arrays, rows, [HAND, ON_CELL], lifter.columns, "get", [0])
    assert [a["variable"] for a in waiting["additions"]] == [ITEM]
    assert waiting["additions"][0]["how"] == DIRECT and waiting["additions"][0]["support"] >= 2
    assert waiting["additions"][0]["step"] >= plain["additions"][0]["step"]
    assert waiting["conflicts_left"] == 0
    nothing = run_waiting_loop(
        table, arrays, rows, [HAND, ITEM, ON_CELL], lifter.columns, "get", [0]
    )
    assert nothing["additions"] == [] and nothing["waits"] == {}
