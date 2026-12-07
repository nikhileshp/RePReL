"""Condition 1g: the loop starts from a DBN without edges, otherwise as 1b."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import dynabs_exp1 as exp1  # noqa: E402
import dynabs_exp1_edges as edges  # noqa: E402
from dynabs_problems import make_problem  # noqa: E402

from reprel.dynabs.unroll import unroll  # noqa: E402


def test_1g_starts_from_one_dbn_without_edges(tmp_path: Path) -> None:
    problem = make_problem("taxi")
    found = exp1.starting(problem, "", "1g", tmp_path, 3000)
    assert set(found) == {"pickup", "drop"}
    for (dbn,) in found.values():
        assert not any(dbn.parents.values()) and unroll(dbn) == frozenset()


def test_1g_has_the_settings_of_1b() -> None:
    assert exp1.settings_of("taxi", "1g") == exp1.settings_of("taxi", "1b")
    assert "1g" not in exp1.FROM_LLM


def test_the_edges_of_a_1g_run_start_from_nothing() -> None:
    key = {"variables": ["x"], "true_parents": {"reward": ["x"], "next:x": ["x"]}}
    added = [{"action": "add", "parent": "x", "target": "reward"}]
    found = edges.of_operator({}, {"reward": ["x"], "x": []}, added, key)
    assert found["added_correct"] == ["x -> reward"] and found["spurious_left_from_start"] == []
    assert found["missing_left"] == ["x -> x"]


def test_the_edge_table_leaves_out_runs_without_a_stored_start(tmp_path: Path) -> None:
    import json

    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "1a_switches_3000.json").write_text(json.dumps({"condition": "1a"}))
    assert edges.collect(tmp_path) == []


def test_1g_evaluates_as_often_as_1b() -> None:
    assert (
        exp1.problem_of("taxi", 2, "1g").eval_every == exp1.problem_of("taxi", 2, "1b").eval_every
    )
    assert exp1.problem_of("taxi", 2, "1g").eval_every == 5000
    assert exp1.problem_of("taxi", 2, "1a").eval_every == 20000
