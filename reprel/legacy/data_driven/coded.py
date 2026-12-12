"""Lifted rows kept as integer codes, so that a log of a million steps fits in memory.

A row is stored as five small integers (current column values, action, reward, ending, next
column values) plus its trajectory, its step number and whether the operator's precondition
held. The distinct column tuples, rewards and endings are kept once. For every distinct
(values, action, outcome) the first ground step that showed it is kept as an example, so a
conflict can be printed with two ground rows without storing the whole log.

``LearnerHook`` fills such a table from the executor's transition-logger hook: one row per
step in which the chosen operator is running. Nothing here changes the executor.
"""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from reprel.core.domain import Domain
from reprel.core.state import State

from .rows import GroundStep, LiftedRow, Lifter

# Code of one distinct (values, action, reward, ending, next values).
Code = tuple[int, int, int, int, int]


@dataclass(frozen=True)
class Example:
    """The first ground step that showed one distinct coded row."""

    args: tuple[str, ...]
    state: State
    action: str
    next_state: State
    trajectory: int
    step: int


@dataclass
class CodedRows:
    """A growing table of coded lifted rows of one operator."""

    columns: tuple[str, ...]
    own_columns: tuple[str, ...]
    actions: tuple[str, ...]
    values: dict[tuple[Hashable, ...], int] = field(default_factory=dict)
    rewards: dict[float, int] = field(default_factory=dict)
    endings: dict[str, int] = field(default_factory=dict)
    examples: dict[Code, Example] = field(default_factory=dict)
    now: list[int] = field(default_factory=list)
    action: list[int] = field(default_factory=list)
    reward: list[int] = field(default_factory=list)
    done: list[int] = field(default_factory=list)
    next: list[int] = field(default_factory=list)
    trajectory: list[int] = field(default_factory=list)
    step: list[int] = field(default_factory=list)
    scope: list[bool] = field(default_factory=list)

    def add(self, row: LiftedRow, in_scope: bool) -> None:
        """Append one lifted row."""
        code: Code = (
            self.values.setdefault(row.now, len(self.values)),
            self.actions.index(row.action),
            self.rewards.setdefault(row.reward, len(self.rewards)),
            self.endings.setdefault(row.done, len(self.endings)),
            self.values.setdefault(row.next, len(self.values)),
        )
        if code not in self.examples:
            ground = row.step
            self.examples[code] = Example(
                row.args, ground.state, ground.action, ground.next_state,
                row.trajectory_id, row.step_id,
            )  # fmt: skip
        self.now.append(code[0])
        self.action.append(code[1])
        self.reward.append(code[2])
        self.done.append(code[3])
        self.next.append(code[4])
        self.trajectory.append(row.trajectory_id)
        self.step.append(row.step_id)
        self.scope.append(in_scope)

    def __len__(self) -> int:
        """Number of rows."""
        return len(self.now)

    def arrays(self) -> dict[str, np.ndarray]:
        """The row columns as arrays."""
        names = ("now", "action", "reward", "done", "next", "trajectory", "step")
        out = {name: np.array(getattr(self, name), dtype=np.int64) for name in names}
        out["scope"] = np.array(self.scope, dtype=bool)
        return out


class LearnerHook:
    """Stands in for the executor's transition logger and codes the rows of one operator.

    The executor calls ``log`` once per environment step with the running operator, the two
    states, the action and the environment's reward. The step number counts every call, so
    it is the number of environment steps of the run, whichever operator runs.
    """

    def __init__(self, domain: Domain, lifter: Lifter, table: CodedRows) -> None:
        """Rows of the lifter's operator go to ``table``."""
        self.domain = domain
        self.lifter = lifter
        self.table = table
        self.steps = 0

    def log(self, record: Any) -> None:
        """Take one ``TransitionRecord`` from the executor."""
        step_id = self.steps
        self.steps += 1
        if record.operator != self.lifter.spec.name:
            return
        op = self.lifter.spec.instantiate(record.args)
        in_scope = op.precondition_holds(record.state, signature=self.domain.predicates)
        ground = GroundStep(
            record.episode, step_id, record.state, record.action, record.next_state,
            record.reward, record.done,
        )  # fmt: skip
        self.table.add(self.lifter.lift(ground, op), in_scope)
