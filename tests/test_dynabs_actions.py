"""Role-based actions for the learner, and the check that the learner and the log agree."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from reprel.core.state import Atom, State
from reprel.data_driven.rows import DomainHints
from reprel.dynabs.actions import ActionMismatch, allowed_actions, learner
from reprel.dynabs.model import ModelSet
from reprel.dynabs.replay import start_dbn
from reprel.dynabs.unroll import abstraction
from reprel.execution.evaluation import train

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from dynabs_exp1 import starting  # noqa: E402
from dynabs_problems import make_problem  # noqa: E402

SWITCHES = make_problem("switches")
FILE_MODEL = ModelSet({op: c[0] for op, c in starting(SWITCHES, "", "1a", Path("."), 0).items()})
# The kept set of every 1a run at the end (the file's DBN keeps on(S) only).
FINAL_1A = ModelSet({"turn_on": start_dbn(SWITCHES.node_sets()["turn_on"], ["locked(S)", "on(S)"])})
ALL_OFF = State(frozenset(), SWITCHES.domain.reset(np.random.default_rng(0)).objects)


def instances(state: State) -> list[Any]:
    """The turn_on instances of the planner's plan."""
    plan = SWITCHES.planner.plan(state, SWITCHES.domain.goal(state))
    return [op for op in plan if op.name == "turn_on"]


def run(executor: Any, steps: int, logger: Any = None) -> Any:
    """A short training run."""
    return train(executor, np.random.default_rng([3000, 1000]), total_steps=steps,
                 eval_every=steps // 2, eval_episodes=200, eval_epsilon=0.0,
                 schedule=SWITCHES.schedule, logger=logger)  # fmt: skip


def test_every_instance_gives_the_same_key_and_the_same_actions() -> None:
    ops = instances(ALL_OFF)
    assert [op.args for op in ops] == [("s1",), ("s2",), ("s3",)]
    for model in (FILE_MODEL, FINAL_1A):
        assert {abstraction(model).abstract(ALL_OFF, op) for op in ops} == {frozenset()}
    sets = [allowed_actions(SWITCHES.domain.actions, SWITCHES.hints, op) for op in ops]
    assert [tuple(s) for s in sets] == [("noop", "flip_S", "dust_S")] * 3
    # Each instance's "flip S" is its own switch; flips of other switches are not offered.
    assert [s["flip_S"] for s in sets] == ["flip_s1", "flip_s2", "flip_s3"]


def test_the_greedy_action_in_the_unlocked_off_key_is_flip_s() -> None:
    executor, pool, _ = learner(SWITCHES, abstraction(FINAL_1A))
    history = run(executor, 4000)
    agent = pool.get("turn_on")
    assert agent.actions == ("noop", "flip_S", "dust_S")  # type: ignore[attr-defined]
    assert agent.greedy(frozenset()) == "flip_S"  # type: ignore[attr-defined]
    # Every episode with no locked switch is solved: about 0.7 ** 3 of them.
    assert list(history)[-1].eval.success_rate > 0.25


def test_a_log_that_names_the_actions_differently_fails_the_run() -> None:
    # The log keeps the domain's names (flip_s1); the learner updates "flip S".
    other = replace(SWITCHES, hints=DomainHints())
    executor, _, check = learner(
        other, abstraction(FINAL_1A), logger=Recorder(), learn_hints=SWITCHES.hints
    )
    with pytest.raises(ActionMismatch, match="flip_S"):
        run(executor, 200, check)


def test_the_learner_and_the_log_agree_in_a_round() -> None:
    executor, _, check = learner(SWITCHES, abstraction(FINAL_1A), logger=Recorder())
    run(executor, 500, check)
    assert check.checked == len(check.inner.records) > 0


def test_only_switches_lifts_the_learners_actions() -> None:
    assert SWITCHES.lift_actions and SWITCHES.eval_episodes == 200
    assert not make_problem("grabber").lift_actions and not make_problem("taxi").lift_actions


def test_an_action_on_another_object_is_not_offered() -> None:
    state = State(frozenset({Atom("on", ("s1",)), Atom("on", ("s3",))}), ALL_OFF.objects)
    (op,) = instances(state)
    assert op.args == ("s2",)
    assert allowed_actions(SWITCHES.domain.actions, SWITCHES.hints, op) == {
        "noop": "noop", "flip_S": "flip_s2", "dust_S": "dust_s2",
    }  # fmt: skip


class Recorder:
    """A logger that keeps the records."""

    def __init__(self) -> None:
        self.records: list[Any] = []

    def log(self, record: Any) -> None:
        self.records.append(record)


def test_the_evaluation_interval_does_not_change_training() -> None:
    tables = []
    for every in (500, 2000):
        executor, pool, _ = learner(SWITCHES, abstraction(FINAL_1A))
        train(executor, np.random.default_rng([3000, 1000]), total_steps=4000, eval_every=every,
              eval_episodes=20, eval_epsilon=0.0, schedule=SWITCHES.schedule,
              eval_rng=np.random.default_rng([3000, 1000, 7]))  # fmt: skip
        tables.append(pool.get("turn_on").state_dict()["inner"]["q"])
    assert tables[0].keys() == tables[1].keys()
    assert all(np.array_equal(tables[0][k], tables[1][k]) for k in tables[0])
