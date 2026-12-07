"""Condition 1g+static: static predicates of the operator's own arguments are kept."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import dynabs_exp1 as exp1  # noqa: E402
from dynabs_problems import make_problem  # noqa: E402


def test_office_item_position_is_the_only_static_role_predicate() -> None:
    problem = make_problem("office")
    for op in problem.operators:
        assert exp1.static_role_nodes(problem, op) == ["at(X,Location)"]


def test_boxworld_key_position_is_not_static() -> None:
    found = exp1.static_role_nodes(make_problem("boxworld"), "pick_key")
    assert "at(K,Location)" not in found and "own(K)" not in found
    assert "color(K,Sensed)" in found


def test_static_start_gives_reward_and_termination_the_static_parents() -> None:
    problem = make_problem("office")
    starts = exp1.starting(problem, "", "1g+static", Path("unused"), 3000)
    for (dbn,) in starts.values():
        assert set(dbn.parents["reward"]) == {"at(X,Location)"}
        assert set(dbn.parents["terminated"]) == {"at(X,Location)"}
    assert exp1.CONDITIONS["1g+static"] == exp1.CONDITIONS["1g"]
