"""Exploration-only data collection inside subtasks: random policy, no learning, full logs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from reprel.abstraction.none import NoAbstraction
from reprel.agents.agent_pool import AgentPool
from reprel.agents.q_learning import RandomAgent
from reprel.core.domain import Domain
from reprel.logging.transitions import TransitionLogger, TransitionRecord
from reprel.planning.planner import Planner

from .executor import ExecutorConfig, RePReLExecutor


class _BranchingLogger(TransitionLogger):
    """Logs, for every visited state, the outcome of every action under the same operator.

    A uniform random walk rarely performs the one action that completes a subtask at the one
    state where it applies (e.g. ``dropoff`` at the destination), so trajectory logs alone can
    leave an operator's termination literal unchanged in the whole log. Branching makes the
    log cover the full action set at each visited state at ``n_actions`` times the size.
    """

    def __init__(
        self, domain: Domain, rng: np.random.Generator, path: str | Path, run_id: str, seed: int
    ) -> None:
        super().__init__(path, run_id=run_id, seed=seed)
        self.domain = domain
        self.rng = rng

    def log(self, record: TransitionRecord) -> None:
        super().log(record)
        for action in self.domain.actions:
            if action == record.action:
                continue
            tr = self.domain.step(record.state, action, self.rng)
            super().log(
                TransitionRecord(
                    episode=record.episode,
                    t=record.t,
                    operator=record.operator,
                    args=record.args,
                    state=record.state,
                    action=action,
                    reward=tr.reward,
                    done=tr.done,
                    next_state=tr.next_state,
                    terminated=record.terminated,
                )
            )


class ExplorationCollector:
    """Follows the planner's operator sequence but acts uniformly at random within each subtask.

    ``max_operator_steps`` bounds how long a random policy may wander inside one subtask before
    the executor replans; it keeps episodes finite and spreads data across operators.
    ``branch_all_actions`` additionally logs every other action's outcome at each visited state.
    """

    def __init__(
        self,
        domain: Domain,
        planner: Planner,
        max_operator_steps: int = 50,
        max_replans: int = 20,
        branch_all_actions: bool = False,
    ) -> None:
        self.domain = domain
        self.branch_all_actions = branch_all_actions
        self.executor = RePReLExecutor(
            domain,
            planner,
            NoAbstraction(),
            AgentPool(lambda: RandomAgent(domain.n_actions)),
            ExecutorConfig(max_operator_steps=max_operator_steps, max_replans=max_replans),
        )

    def collect(
        self,
        rng: np.random.Generator,
        episodes: int,
        path: str | Path,
        run_id: str = "explore",
        seed: int = -1,
    ) -> dict[str, Any]:
        successes = 0
        logger: TransitionLogger
        if self.branch_all_actions:
            logger = _BranchingLogger(self.domain, rng, path, run_id=run_id, seed=seed)
        else:
            logger = TransitionLogger(path, run_id=run_id, seed=seed)
        with logger:
            for _ in range(episodes):
                result = self.executor.run_episode(rng, epsilon=1.0, learn=False, logger=logger)
                successes += int(result.success)
        return {"episodes": episodes, "transitions": logger.count, "successes": successes}
