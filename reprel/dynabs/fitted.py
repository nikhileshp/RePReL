"""The fitted exploration schedule (README 1.2 of Experiment 1).

Exploration falls linearly from the domain's starting value to ``FITTED_END`` by
``FITTED_SHARE`` of the episodes the same training has with the domain's own schedule, then
stays constant. Used for the final training and, with ``Settings.round_schedule="fitted"``,
for the learner of every round.
"""

from __future__ import annotations

from reprel.agents.schedules import EpsilonSchedule, LinearSchedule

FITTED_SHARE, FITTED_END = 0.8, 0.01


def fitted_schedule(schedule: EpsilonSchedule, episodes: int) -> LinearSchedule:
    """The fitted schedule for a training that had ``episodes`` episodes."""
    start = schedule.start if isinstance(schedule, LinearSchedule) else schedule.value(0)
    return LinearSchedule(start, FITTED_END, max(1, round(FITTED_SHARE * episodes)))
