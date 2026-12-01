import numpy as np
import pytest

from reprel.core.atoms import Atom
from reprel.core.state import State
from reprel.execution.subtask import SubtaskSemantics, subtask_step
from tests.synthetic_domains import GET, Grabber

RNG = np.random.default_rng(0)
DOM = Grabber(n_items=2)
OBJECTS = DOM.reset(np.random.default_rng(0)).objects


def state(*texts: str) -> State:
    return State(frozenset(Atom.parse(t) for t in ("at(m1,x4)", *texts)), OBJECTS)


OP = GET.instantiate(("i2",))  # terminal reward 10
WRONG = state("at(hand,x2)", "at(i1,x2)", "at(i2,x3)")  # grab takes i1, not i2
RIGHT = state("at(hand,x3)", "at(i1,x2)", "at(i2,x3)")  # grab takes i2
FAILING = SubtaskSemantics(fail_on_precondition_break=True)


def test_env_reward_adds_the_terminal_reward_on_completion() -> None:
    out = subtask_step(DOM, OP, RIGHT, "grab", RNG)
    assert (out.env_reward, out.reward) == (4.0, 14.0)
    assert out.terminated and not out.failed and out.terminal


def test_ordinary_step_passes_the_environment_reward_through() -> None:
    out = subtask_step(DOM, OP, RIGHT, "left", RNG)
    assert (out.env_reward, out.reward) == (-1.0, -1.0)
    assert not out.terminal


def test_wrong_object_is_not_a_failure_by_default() -> None:
    out = subtask_step(DOM, OP, WRONG, "grab", RNG)
    assert not out.failed and not out.terminal and out.reward == 4.0


def test_precondition_break_fails_the_subtask_with_the_negated_terminal_reward() -> None:
    out = subtask_step(DOM, OP, WRONG, "grab", RNG, FAILING)
    assert out.failed and out.terminal and not out.terminated
    assert out.env_reward == 4.0 and out.reward == 4.0 - 10.0


def test_explicit_failure_reward_replaces_the_default() -> None:
    sem = SubtaskSemantics(fail_on_precondition_break=True, failure_reward=-3.0)
    assert subtask_step(DOM, OP, WRONG, "grab", RNG, sem).reward == 4.0 - 3.0


def test_completion_is_not_a_failure_even_though_the_precondition_no_longer_holds() -> None:
    out = subtask_step(DOM, OP, RIGHT, "grab", RNG, FAILING)
    assert out.terminated and not out.failed and out.reward == 14.0


def test_intrinsic_reward_ignores_the_environment_reward() -> None:
    sem = SubtaskSemantics(reward="intrinsic", step_cost=-0.5)
    assert subtask_step(DOM, OP, WRONG, "grab", RNG, sem).reward == -0.5
    assert subtask_step(DOM, OP, RIGHT, "grab", RNG, sem).reward == -0.5 + 10.0
    failing = SubtaskSemantics(reward="intrinsic", step_cost=-0.5, fail_on_precondition_break=True)
    out = subtask_step(DOM, OP, WRONG, "grab", RNG, failing)
    assert out.reward == -0.5 - 10.0 and out.env_reward == 4.0


def test_done_makes_the_outcome_terminal() -> None:
    one = Grabber(n_items=1)
    objects = one.reset(np.random.default_rng(0)).objects
    s = State(frozenset(Atom.parse(t) for t in ("at(m1,x4)", "at(hand,x0)", "held(i1)")), objects)
    out = subtask_step(one, GET.instantiate(("i1",)), s, "release", RNG)
    assert out.done and out.terminal


def test_unknown_reward_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="reward"):
        SubtaskSemantics(reward="shaped")
