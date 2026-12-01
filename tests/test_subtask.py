"""Tests of ``subtask_step``: one primitive action as seen by the subtask of an operator.

The simulator gives an environment reward and says whether the episode ended. The subtask
adds its own view: whether the operator completed, whether it failed, and the reward its
learner gets. The executor and the verifier both use this one function, so that what is
verified is what is learned. Grabber rewards: -1 per step, +5 for a grab that takes an item.
"""

import numpy as np
import pytest

from reprel.core.atoms import Atom
from reprel.core.state import State
from reprel.execution.subtask import SubtaskSemantics, subtask_step
from tests.synthetic_domains import GET, Grabber

# Grabber is deterministic; the generator is only there to satisfy the step signature.
RNG = np.random.default_rng(0)
# Two items, so that a grab can take the item the operator is not about.
DOM = Grabber(n_items=2)
# The typed objects of the domain, needed to build states by hand.
OBJECTS = DOM.reset(np.random.default_rng(0)).objects


def state(*texts: str) -> State:
    """A Grabber state from atom texts; the marker's fixed position is always added."""
    return State(frozenset(Atom.parse(t) for t in ("at(m1,x4)", *texts)), OBJECTS)


# The operator instance under test: fetch item i2.
OP = GET.instantiate(("i2",))  # terminal reward 10
# Two states that differ only in where the hand is.
WRONG = state("at(hand,x2)", "at(i1,x2)", "at(i2,x3)")  # grab takes i1, not i2
RIGHT = state("at(hand,x3)", "at(i1,x2)", "at(i2,x3)")  # grab takes i2
# Semantics in which breaking the operator's precondition ends the subtask as a failure.
FAILING = SubtaskSemantics(fail_on_precondition_break=True)


def test_env_reward_adds_the_terminal_reward_on_completion() -> None:
    """Completing the operator adds its terminal reward to the environment reward."""
    out = subtask_step(DOM, OP, RIGHT, "grab", RNG)
    # environment: -1 + 5 = 4; the subtask adds the terminal reward 10
    assert (out.env_reward, out.reward) == (4.0, 14.0)
    # completed, not failed, and the learner must not bootstrap from the next state
    assert out.terminated and not out.failed and out.terminal


def test_ordinary_step_passes_the_environment_reward_through() -> None:
    """A step that neither completes nor fails the subtask has the environment's reward."""
    out = subtask_step(DOM, OP, RIGHT, "left", RNG)
    assert (out.env_reward, out.reward) == (-1.0, -1.0)
    assert not out.terminal


def test_wrong_object_is_not_a_failure_by_default() -> None:
    """With default semantics, grabbing the other item is just a step: the subtask goes on.

    This is the behaviour of the original executor, which the default must reproduce.
    """
    out = subtask_step(DOM, OP, WRONG, "grab", RNG)
    # holding i1 breaks the precondition of get(i2) ("nothing is held"), yet nothing ends
    assert not out.failed and not out.terminal and out.reward == 4.0


def test_precondition_break_fails_the_subtask_with_the_negated_terminal_reward() -> None:
    """With the failure switch on, the same step ends the subtask and is penalised."""
    out = subtask_step(DOM, OP, WRONG, "grab", RNG, FAILING)
    # failed is a third way to end, distinct from completing
    assert out.failed and out.terminal and not out.terminated
    # the default penalty is minus the terminal reward; the environment reward is unchanged
    assert out.env_reward == 4.0 and out.reward == 4.0 - 10.0


def test_explicit_failure_reward_replaces_the_default() -> None:
    """``failure_reward`` sets the penalty directly."""
    sem = SubtaskSemantics(fail_on_precondition_break=True, failure_reward=-3.0)
    assert subtask_step(DOM, OP, WRONG, "grab", RNG, sem).reward == 4.0 - 3.0


def test_completion_is_not_a_failure_even_though_the_precondition_no_longer_holds() -> None:
    """Completing is checked before failing: success is never reported as a failure."""
    # after grabbing i2 the precondition "nothing is held" is false as well, but the
    # operator has completed
    out = subtask_step(DOM, OP, RIGHT, "grab", RNG, FAILING)
    assert out.terminated and not out.failed and out.reward == 14.0


def test_intrinsic_reward_ignores_the_environment_reward() -> None:
    """Under ``reward="intrinsic"`` the learner gets a fixed step cost plus the bonuses."""
    sem = SubtaskSemantics(reward="intrinsic", step_cost=-0.5)
    # the environment's +5 for grabbing i1 does not reach the learner
    assert subtask_step(DOM, OP, WRONG, "grab", RNG, sem).reward == -0.5
    # the terminal reward is still added on completion
    assert subtask_step(DOM, OP, RIGHT, "grab", RNG, sem).reward == -0.5 + 10.0
    # and so is the failure penalty; env_reward still reports what the environment paid
    failing = SubtaskSemantics(reward="intrinsic", step_cost=-0.5, fail_on_precondition_break=True)
    out = subtask_step(DOM, OP, WRONG, "grab", RNG, failing)
    assert out.reward == -0.5 - 10.0 and out.env_reward == 4.0


def test_done_makes_the_outcome_terminal() -> None:
    """The end of the whole episode ends the subtask too, whatever the operator's state."""
    # one item, held, with the hand at the bin: releasing stores it and the task is solved
    one = Grabber(n_items=1)
    objects = one.reset(np.random.default_rng(0)).objects
    s = State(frozenset(Atom.parse(t) for t in ("at(m1,x4)", "at(hand,x0)", "held(i1)")), objects)
    # seen from get(i1), the step neither completes nor fails; done alone makes it terminal
    out = subtask_step(one, GET.instantiate(("i1",)), s, "release", RNG)
    assert out.done and out.terminal


def test_unknown_reward_mode_is_rejected() -> None:
    """A reward mode other than ``env`` or ``intrinsic`` is refused at construction."""
    with pytest.raises(ValueError, match="reward"):
        SubtaskSemantics(reward="shaped")
