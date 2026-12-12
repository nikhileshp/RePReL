"""The fitted exploration schedule (README 1.2 of Experiment 1).

Exploration falls linearly from the domain's starting value to ``FITTED_END`` by
``FITTED_SHARE`` of the episodes the same training has with the domain's own schedule, then
stays constant. Used for the final training and, with ``Settings.round_schedule="fitted"``,
for the learner of every round. With ``round_schedule="steps"`` a round's learner instead
uses a step-based schedule: linear in the round's environment steps, reaching the end
value at ``FITTED_SHARE`` of the round's steps, then held; no counting run.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from reprel.agents.schedules import EpsilonSchedule, LinearSchedule

FITTED_SHARE, FITTED_END = 0.8, 0.01


def fitted_schedule(schedule: EpsilonSchedule, episodes: int) -> LinearSchedule:
    """The fitted schedule for a training that had ``episodes`` episodes."""
    start = schedule.start if isinstance(schedule, LinearSchedule) else schedule.value(0)
    return LinearSchedule(start, FITTED_END, max(1, round(FITTED_SHARE * episodes)))


# ------------------------------------------------------------------ step-based schedule
@dataclass(frozen=True)
class StepSchedule:
    """Exploration that falls linearly with environment steps, then holds.

    ``value_at(step)`` goes from ``start`` at step 0 to ``end`` at step ``until``, then stays
    at ``end``. For a round of N steps, ``until`` is ``FITTED_SHARE`` x N.
    """

    start: float
    end: float
    until: int

    def value_at(self, step: int) -> float:
        if step >= self.until:
            return self.end
        return self.start + (self.end - self.start) * step / self.until


def step_schedule(schedule: EpsilonSchedule, steps: int) -> StepSchedule:
    """The step-based schedule of a round of ``steps`` steps (start: the domain's)."""
    start = schedule.start if isinstance(schedule, LinearSchedule) else schedule.value(0)
    return StepSchedule(start, FITTED_END, max(1, round(FITTED_SHARE * steps)))


class StepScheduledRunner:
    """Wraps an episode runner so that training episodes take ``epsilon`` from a
    ``StepSchedule`` at the round's step count when the episode starts.

    The trainer and the executor set one exploration rate per episode, so the rate is
    read at each episode's first step; within an episode it is held (at most one
    episode of lag: 1,000 steps in Taxi). Evaluation episodes (``learn=False``) keep the
    rate the trainer passes. ``schedule`` gives the trainer the rate of the next training
    episode, so the rates the trainer records are the ones used.
    """

    def __init__(self, runner: Any, steps: StepSchedule) -> None:
        self.runner = runner
        self.steps = steps
        self.done = 0

    @property
    def epsilon(self) -> float:
        return self.steps.value_at(self.done)

    def run_episode(self, rng: Any, epsilon: float, learn: bool, logger: Any = None) -> Any:
        if not learn:
            return self.runner.run_episode(rng, epsilon, learn=False, logger=logger)
        result = self.runner.run_episode(rng, self.epsilon, learn=True, logger=logger)
        self.done += result.env_steps
        return result

    @property
    def schedule(self) -> EpsilonSchedule:
        """An episode schedule for the trainer that reports the wrapper's current rate."""
        runner = self

        class _Current(EpsilonSchedule):
            def value(self, episode: int) -> float:
                return runner.epsilon

        return _Current()
