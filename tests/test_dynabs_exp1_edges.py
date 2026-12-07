"""Edges of a run against the simulator check: added, removed, left spurious, left missing."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import dynabs_exp1_edges as edges  # noqa: E402

KEY = {
    "variables": ["x", "y", "z"],
    # reward needs x and y; x keeps itself; z is constant (no parent).
    "true_parents": {"reward": ["x", "y"], "done": [], "next:x": ["x"], "next:y": ["y"],
                     "next:z": []},
}  # fmt: skip
START = {"reward": ["action", "x", "z"], "x": ["x"], "z": ["z"]}
CHANGES = [
    {"action": "add", "parent": "y", "target": "reward", "basis": "proven", "round": 0},
    {"action": "add", "parent": "z", "target": "x", "basis": "proven", "round": 0},
    {"action": "remove", "parent": "x", "target": "x", "basis": "removal", "round": 1,
     "coverage": 4, "varied": 0},
    {"action": "remove", "parent": "z", "target": "z", "basis": "removal", "round": 1,
     "coverage": 6, "varied": 0},
]  # fmt: skip
FINAL = {"reward": ["action", "x", "y", "z"], "x": ["z"], "y": [], "z": []}


def test_the_edges_of_one_operator() -> None:
    found = edges.of_operator(START, FINAL, CHANGES, KEY)
    assert (found["added_correct"], found["added_wrong"]) == (["y -> reward"], ["z -> x"])
    assert found["removed"] == ["x -> x", "z -> z"]
    # x -> x is needed: a harmful removal, with the pairs the test had.
    assert found["removed_needed"] == [{"edge": "x -> x", "coverage": 4, "varied": 0,
                                        "round": 1}]  # fmt: skip
    # z -> reward was in the start and is not needed; z -> x was added, not left from the start.
    assert found["spurious_left_from_start"] == ["z -> reward"]
    # x -> x and y -> y are needed into kept variables (y is a parent of the reward).
    assert found["missing_left"] == ["x -> x", "y -> y"]


def test_spurious_edges_at_the_end_count_every_edge_left() -> None:
    found = edges.of_operator(START, FINAL, CHANGES, KEY)
    # z -> reward from the start and z -> x added by the loop.
    assert found["spurious_at_end"] == ["z -> reward", "z -> x"]


def test_only_llm_runs_of_the_two_candidate_generation_are_flagged() -> None:
    assert edges.two_candidates("1b", "switches", 3002)
    assert not edges.two_candidates("1g", "switches", 3002)
    assert not edges.two_candidates("1b", "switches", 3001)
