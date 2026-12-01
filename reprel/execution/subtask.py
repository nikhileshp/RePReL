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
        if self.reward not in REWARD_MODES:
            raise ValueError(f"subtask reward must be one of {REWARD_MODES}, got {self.reward!r}")


@dataclass(frozen=True)
class SubtaskOutcome:
    """Result of one primitive action seen from a subtask."""

    next_state: State
    env_reward: float
    reward: float
    terminated: bool
    failed: bool
    done: bool

    @property
    def terminal(self) -> bool:
        """The learner must not bootstrap from the next state."""
        return self.terminated or self.failed or self.done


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
    tr = domain.step(state, action, rng)
    signature = domain.predicates
    terminated = op.is_terminated(tr.next_state, signature=signature)
    failed = (
        semantics.fail_on_precondition_break
        and not terminated
        and not op.precondition_holds(tr.next_state, signature=signature)
    )
    base = tr.reward if semantics.reward == "env" else semantics.step_cost
    reward = base + (op.spec.terminal_reward if terminated else 0.0)
    if failed:
        penalty = semantics.failure_reward
        reward += -op.spec.terminal_reward if penalty is None else penalty
    return SubtaskOutcome(tr.next_state, tr.reward, reward, terminated, failed, tr.done)
