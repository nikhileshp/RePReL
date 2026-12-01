"""One step of a subtask: the single definition shared by the executor and the verifier.

The simulator reports the environment's reward and whether the whole episode ended. A subtask
adds its own view on top: whether the operator completed, whether it failed, and the reward
its learner receives.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from reprel.core.domain import Action, Domain
from reprel.core.state import State
from reprel.planning.operators import OperatorInstance

# Allowed values of ``SubtaskSemantics.reward``.
REWARD_MODES = ("env", "intrinsic")


@dataclass(frozen=True)
class SubtaskSemantics:
    """How a subtask rewards and ends.

    Attributes:
        reward: ``"env"`` passes the environment reward through; ``"intrinsic"`` replaces it
            with ``step_cost``. The terminal reward is added in both modes.
        step_cost: Per-step reward under ``"intrinsic"``.
        fail_on_precondition_break: End the subtask as failed when, after a step, it has not
            completed and its precondition no longer holds.
        failure_reward: Added on a failed step. ``None`` means the negative of the operator's
            terminal reward.
    """

    reward: str = "env"
    step_cost: float = -0.1
    fail_on_precondition_break: bool = False
    failure_reward: float | None = None

    def __post_init__(self) -> None:
        """Reject an unknown reward mode when the object is created."""
        # A misspelt mode would otherwise silently behave like "intrinsic" in subtask_step.
        if self.reward not in REWARD_MODES:
            raise ValueError(f"subtask reward must be one of {REWARD_MODES}, got {self.reward!r}")


@dataclass(frozen=True)
class SubtaskOutcome:
    """Result of one primitive action seen from a subtask."""

    # State after the action.
    next_state: State
    # Reward reported by the environment, used for the episode return.
    env_reward: float
    # Reward the subtask's learner receives (see SubtaskSemantics).
    reward: float
    # The operator's termination condition holds in next_state: the subtask completed.
    terminated: bool
    # The subtask was ended as failed (precondition broken); only with the option on.
    failed: bool
    # The environment reports the whole episode as over.
    done: bool

    @property
    def terminal(self) -> bool:
        """The learner must not bootstrap from the next state."""
        # The subtask ends in all three cases, so no future subtask reward follows.
        return self.terminated or self.failed or self.done


# The default semantics (env reward, no failure on a broken precondition) reproduce the
# original RePReL behaviour.
DEFAULT_SEMANTICS = SubtaskSemantics()


def subtask_step(
    domain: Domain,
    op: OperatorInstance,
    state: State,
    action: Action,
    rng: np.random.Generator,
    semantics: SubtaskSemantics = DEFAULT_SEMANTICS,
) -> SubtaskOutcome:
    """Apply ``action`` in ``state`` and evaluate it for the subtask ``op``."""
    # Advance the simulator by one primitive action (the domain's step is pure).
    tr = domain.step(state, action, rng)
    # The predicate signature is needed to evaluate the operator's conditions on a state.
    signature = domain.predicates
    # Did the action complete the subtask (termination condition beta holds afterwards)?
    terminated = op.is_terminated(tr.next_state, signature=signature)
    # Failure: only if the option is on, the subtask did not just complete, and the
    # action left a state in which the operator could no longer be applied. Completion is
    # tested first because completing a subtask usually also ends its precondition.
    failed = (
        semantics.fail_on_precondition_break
        and not terminated
        and not op.precondition_holds(tr.next_state, signature=signature)
    )
    # Per-step part of the learner's reward: the environment's reward, or a fixed cost.
    base = tr.reward if semantics.reward == "env" else semantics.step_cost
    # Completing the subtask earns the operator's terminal reward on top, in both modes.
    reward = base + (op.spec.terminal_reward if terminated else 0.0)
    if failed:
        # A failed step is penalised: by the configured amount, or by default with the
        # terminal reward negated so that failing is as bad as completing is good.
        penalty = semantics.failure_reward
        reward += -op.spec.terminal_reward if penalty is None else penalty
    # Both rewards are returned: env_reward for reporting, reward for learning.
    return SubtaskOutcome(tr.next_state, tr.reward, reward, terminated, failed, tr.done)
