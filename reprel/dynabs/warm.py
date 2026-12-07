"""Carry a round's Q-values into the next round (``Settings.warm_start``).

The loop trains a fresh learner every round by default (``"none"``). Two other starts:

- ``"projection"``: the new round's learner starts a key it has not seen with the Q-row of
  its projection, the key the *previous* round's abstraction gave the same ground state.
  Exact when the new kept set contains the old one (the old key is then a function of the
  new one); per operator, when it does not, that operator starts from zero and the
  fallback is counted.
- ``"offline"``: before the round, batch Q-learning over every training step recorded in
  the earlier rounds (D), under the new abstraction, ``Settings.warm_sweeps`` sweeps in
  recorded order with the learner's own update (same alpha, gamma, subtask reward and
  terminal flag); no environment step. Then the round trains online as usual.

Nothing here changes the executor, the agents or the abstraction: the projection is read
by wrapping the abstraction (each new key is computed together with the old key of the
same ground state), and the recorded steps are taken from the updates the learner makes.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from reprel.abstraction.abstraction import Abstraction
from reprel.agents.q_learning import QLearningAgent
from reprel.core.state import State
from reprel.planning.operators import OperatorInstance

from .settings import WARM_STARTS

__all__ = ["WARM_STARTS", "Tracker", "WarmQ", "WarmStarter", "table_of"]


class Tracker(Abstraction):
    """Wraps the round's abstraction: remembers the operator and the last two ground states
    keyed, and (projection) the old key of each new key."""

    def __init__(self, inner: Abstraction, old: Abstraction | None = None) -> None:
        self.inner = inner
        self.old = old
        self.op: OperatorInstance | None = None
        # (state, op) of the last two calls: an update's state is the earlier one.
        self.calls: list[tuple[State, OperatorInstance]] = []
        # (operator name, new key) -> old key, filled when ``old`` is given.
        self.projection: dict[tuple[str, Hashable], Hashable] = {}

    def abstract(self, state: State, op: OperatorInstance) -> Hashable:
        key = self.inner.abstract(state, op)
        self.op = op
        self.calls = [*self.calls[-1:], (state, op)]
        if self.old is not None and (op.name, key) not in self.projection:
            self.projection[(op.name, key)] = self.old.abstract(state, op)
        return key


@dataclass
class Step:
    """One recorded training update: ground states, operator instance, action, reward."""

    state: State
    op: OperatorInstance
    action: int
    reward: float
    next_state: State
    terminal: bool


class WarmQ(QLearningAgent):
    """A Q-learner whose unseen keys may start from a given row; may record its updates.

    ``prior(key)`` returns the starting row of an unseen key or None (zeros). ``record``
    receives every update with the ground states the tracker saw (``offline``).
    """

    def __init__(
        self,
        n_actions: int,
        alpha: float,
        gamma: float,
        prior: Callable[[Hashable], np.ndarray | None],
        record: Callable[[int, float, bool], None] | None = None,
    ) -> None:
        super().__init__(n_actions, alpha, gamma)
        self.prior = prior
        self.record = record
        self.from_prior = 0

    def _start(self, key: Hashable) -> None:
        if key in self.q:
            return
        row = self.prior(key)
        if row is not None:
            self.q[key] = np.array(row, dtype=float)
            self.from_prior += 1

    def act(self, key: Hashable, rng: np.random.Generator, epsilon: float) -> int:
        self._start(key)
        return super().act(key, rng, epsilon)

    def update(
        self, key: Hashable, action: int, reward: float, next_key: Hashable, *, terminal: bool
    ) -> None:
        self._start(key)
        if not terminal:
            self._start(next_key)
        super().update(key, action, reward, next_key, terminal=terminal)
        if self.record is not None:
            self.record(action, reward, terminal)


def table_of(agent: Any) -> dict[Hashable, np.ndarray]:
    """The Q-table of a pool's agent (a lifted agent's inner learner, empty if unused)."""
    inner = getattr(agent, "inner", agent)
    return {} if inner is None else inner.q


@dataclass
class WarmStarter:
    """State carried from round to round: the last round's abstraction and Q-tables
    (projection) or every recorded step (offline)."""

    mode: str
    sweeps: int = 10
    old_abstraction: Any = None
    old_kept: dict[str, frozenset[str]] = field(default_factory=dict)
    old_q: dict[str, dict[Hashable, np.ndarray]] = field(default_factory=dict)
    steps: list[Step] = field(default_factory=list)
    _states: dict[State, State] = field(default_factory=dict)
    _pretraining: bool = False
    # The facts of the round just trained (``finish``), for the round's record.
    last: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.mode not in WARM_STARTS:
            raise ValueError(f"warm_start must be one of {WARM_STARTS}, got {self.mode!r}")

    def _intern(self, state: State) -> State:
        """One object per distinct ground state, so D holds each state once."""
        return self._states.setdefault(state, state)

    def prepare(
        self, made: Abstraction, kept: Mapping[str, frozenset[str]], alpha: float, gamma: float
    ) -> tuple[Tracker, Callable[[int], QLearningAgent], dict[str, Any]]:
        """The tracker, the agent factory and the round's starting facts (before training)."""
        info: dict[str, Any] = {"warm_start": self.mode}
        tracker = Tracker(made)
        made_agents: list[WarmQ] = []
        if self.mode == "projection" and self.old_abstraction is not None:
            tracker = Tracker(made, self.old_abstraction)
            usable = {op for op in kept if op in self.old_q and kept[op] >= self.old_kept[op]}
            info["projected_operators"] = sorted(usable)
            info["fallback_operators"] = sorted(set(self.old_q) - usable)

            def prior(key: Hashable) -> np.ndarray | None:
                op = tracker.op
                if op is None or op.name not in usable:
                    return None
                old = self.old_q[op.name].get(tracker.projection.get((op.name, key)))
                return None if old is None else old.copy()

        else:

            def prior(key: Hashable) -> np.ndarray | None:
                return None

        record = None
        if self.mode == "offline":

            def record(action: int, reward: float, terminal: bool) -> None:
                if self._pretraining:  # D grows only from online training steps
                    return
                (state, op), (next_state, _) = tracker.calls
                self.steps.append(Step(self._intern(state), op, action, reward,
                                       self._intern(next_state), terminal))  # fmt: skip

        def make(n: int) -> QLearningAgent:
            agent = WarmQ(n, alpha, gamma, prior, record)
            made_agents.append(agent)
            return agent

        info["_agents"] = made_agents
        return tracker, make, info

    def pretrain(self, executor: Any, info: dict[str, Any]) -> None:
        """Offline: batch Q-learning over D under the round's abstraction, no environment step."""
        if self.mode != "offline":
            return
        if not self.steps:
            info["offline_steps"] = 0
            return
        began = time.monotonic()
        abstraction, pool = executor.abstraction, executor.pool
        keys: dict[tuple[int, str, tuple[str, ...]], Hashable] = {}

        def key_of(state: State, op: OperatorInstance) -> Hashable:
            cache = (id(state), op.name, tuple(op.args))
            if cache not in keys:
                keys[cache] = abstraction.abstract(state, op)
            return keys[cache]

        self._pretraining = True
        try:
            for _ in range(self.sweeps):
                for step in self.steps:
                    key = key_of(step.state, step.op)
                    next_key = key_of(step.next_state, step.op)
                    pool.get(step.op.name).update(key, step.action, step.reward, next_key,
                                                  terminal=step.terminal)  # fmt: skip
        finally:
            self._pretraining = False
        info["offline_steps"] = len(self.steps)
        info["offline_sweeps"] = self.sweeps
        info["offline_seconds"] = round(time.monotonic() - began, 2)

    def finish(
        self, made: Abstraction, kept: Mapping[str, frozenset[str]], pool: Any,
        operators: Sequence[str], info: dict[str, Any],
    ) -> dict[str, Any]:  # fmt: skip
        """After the round: keep what the next round needs; return the round's facts."""
        agents: list[WarmQ] = info.pop("_agents")
        info["rows_from_prior"] = sum(a.from_prior for a in agents)
        if self.mode == "projection":
            self.old_abstraction = made
            self.old_kept = dict(kept)
            self.old_q = {op: {k: v.copy() for k, v in table_of(pool.get(op)).items()}
                          for op in operators}  # fmt: skip
        if self.mode == "offline":
            info["recorded_steps_total"] = len(self.steps)
        return info
