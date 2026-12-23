"""The kept substrate still runs: domains, planners, the LLM start and the frozen legacy loop."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from reprel.abstraction.nodes import build_node_sets
from reprel.llm_start.generator import LLMGenerator
from reprel.llm_start.pddl_start import pddl_starts
from reprel.llm_start.prompt import load_prompts
from reprel.llm_start.reviser import RecordedReviser
from reprel.problems import DOMAINS, make_problem


@pytest.mark.parametrize("name", DOMAINS)
def test_domain_steps_and_plans(name: str) -> None:
    problem = make_problem(name)
    rng = np.random.default_rng(0)
    state = problem.domain.reset(rng)
    plan = problem.planner.plan(state, problem.domain.goal(state))
    assert plan, f"no plan for {name}"
    problem.domain.step(state, problem.domain.actions[0], rng)


@pytest.mark.parametrize("name", DOMAINS)
def test_pddl_start_has_edges(name: str) -> None:
    problem = make_problem(name)
    starts = pddl_starts(problem.domain, problem.planner)
    assert set(starts) == set(problem.operators)
    assert all(s.dbn.edges() for s in starts.values())


def _stored(path: str) -> str | None:
    """A file as committed on the old branch (results are kept there, not here)."""
    out = subprocess.run(
        ["git", "show", f"origin/feature/data-driven-check:{path}"],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    return out.stdout if out.returncode == 0 else None


@pytest.mark.parametrize(
    ("name", "operator", "folder", "stored"),
    [
        ("taxi", "pickup", "exp1",
         "results/archive/dynabs/exp1/llm/claude-haiku-5-5/transcripts/generate_taxi_g0/pickup/call_000/prompt.txt"),
        ("office", "deliver", "exp1_rewardparent",
         "results/archive/dynabs/exp1/llm/llama3.3-70b-rewardparent/transcripts/generate_office_g0/deliver/call_000/prompt.txt"),
    ],
)  # fmt: skip
def test_llm_prompt_is_the_one_sent_before(
    name: str, operator: str, folder: str, stored: str
) -> None:
    expected = _stored(stored)
    if expected is None:
        pytest.skip("old branch not fetched")
    problem = make_problem(name)
    prompts = load_prompts(
        Path("reprel/llm_start/generate/prompts") / folder, name, problem.operators
    )
    nodes = build_node_sets(problem.domain, problem.planner.operator_specs)
    assert LLMGenerator(RecordedReviser([]), nodes, prompts).prompt(operator) == expected


def test_legacy_imports() -> None:
    import reprel.legacy.dynabs.loop  # noqa: F401
