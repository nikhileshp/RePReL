"""RePReL execution: plan, run each operator with its subtask agent, replan on failure."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from reprel.abstraction.abstraction import Abstraction
from reprel.agents.agent_pool import AgentPool
from reprel.core.domain import Domain
from reprel.core.state import State
from reprel.logging.transitions import TransitionLogger, TransitionRecord
from reprel.planning.operators import Goal, OperatorInstance
from reprel.planning.planner import Planner, PlanningFailure

from .results import EpisodeResult
from .subtask import SubtaskSemantics, subtask_step


@dataclass(frozen=True)
class ExecutorConfig:
    """Failure handling and subtask semantics.

    The original RePReL had no operator budget and never replanned. The last four fields
    select the subtask's reward and whether a broken precondition fails it; their defaults
    reproduce the original behaviour (see :class:`SubtaskSemantics`).
    """

    # Steps one operator may take before it counts as failed; None means no limit.
    max_operator_steps: int | None = None
    # After a failed operator, plan again from the current state (otherwise end the episode).
    replan_on_timeout: bool = True
    # Upper limit on replans per episode, so repeated failures cannot loop for ever.
    max_replans: int = 10
    # Per-step reward of the subtask learner: "env" (environment reward) or "intrinsic"
    # (the fixed step_cost below). The terminal reward is added in both cases.
    subtask_reward: str = "env"
    # Reward per step when subtask_reward is "intrinsic"; unused otherwise.
    step_cost: float = -0.1
    # End a subtask as failed when a step breaks its precondition without completing it.
    fail_on_precondition_break: bool = False
    # Reward added on such a failed step; None means minus the operator's terminal reward.
    failure_reward: float | None = None

    @property
    def semantics(self) -> SubtaskSemantics:
        """The last four fields packed as the object ``subtask_step`` expects."""
        # Positional order follows the field order of SubtaskSemantics.
        return SubtaskSemantics(
            self.subtask_reward,
            self.step_cost,
            self.fail_on_precondition_break,
            self.failure_reward,
        )


class RePReLExecutor:
    """Algorithm 1 of the paper with explicit failure handling.

    One episode: reset, plan, and for each grounded operator run its agent on abstract keys
    until the operator's termination condition holds. Only the active operator's agent is
    updated. The episode ends on environment ``done`` or the domain's step limit. If an
    operator exceeds ``max_operator_steps`` the executor replans from the current state.
    """

    def __init__(
        self,
        domain: Domain,
        planner: Planner,
        abstraction: Abstraction,
        pool: AgentPool,
        config: ExecutorConfig | None = None,
    ) -> None:
        self.domain = domain
        self.planner = planner
        self.abstraction = abstraction
        self.pool = pool
        self.config = config or ExecutorConfig()
        self.episode_counter = 0

    def run_episode(
        self,
        rng: np.random.Generator,
        epsilon: float,
        learn: bool,
        logger: TransitionLogger | None = None,
        initial_state: State | None = None,
    ) -> EpisodeResult:
        domain, cfg = self.domain, self.config
        # Reward and failure rules of a subtask, built once per episode and passed to
        # every subtask_step call below.
        semantics = cfg.semantics
        state = initial_state if initial_state is not None else domain.reset(rng)
        goal = domain.goal(state)
        episode = self.episode_counter
        if learn or logger is not None:
            self.episode_counter += 1
        plan, planning_failures = self._plan(state, goal)
        steps, env_return, failures, replans = 0, 0.0, 0, 0
        run: list[str] = []
        idx = 0
        episode_over = False
        while not episode_over and idx < len(plan) and steps < domain.max_steps:
            op = plan[idx]
            if op.is_terminated(state, signature=domain.predicates):
                idx += 1
                continue
            run.append(str(op))
            agent = self.pool.get(op.name)
            key = self.abstraction.abstract(state, op)
            # Steps taken by this operator since it became active (for the operator budget).
            op_steps = 0
            # Inner loop: one primitive action per pass, until the operator completes or
            # fails, or the episode ends.
            while True:
                # The operator's agent picks an action (epsilon-greedy) from the abstract key.
                action_idx = agent.act(key, rng, epsilon)
                action = domain.actions[action_idx]
                # One simulator step, judged for this subtask: the same function the
                # verifier uses, so both agree on reward, completion and failure.
                out = subtask_step(domain, op, state, action, rng, semantics)
                # Count the step for the episode limit and for the operator budget.
                steps += 1
                op_steps += 1
                # Whether the operator's termination condition holds after the step.
                terminated = out.terminated
                # Key of the next state under the same operator: the learning target must
                # be read from the table that is being updated.
                next_key = self.abstraction.abstract(out.next_state, op)
                if learn:
                    # Q-learning update with the subtask reward; out.terminal (completed,
                    # failed or episode over) switches off bootstrapping.
                    agent.update(key, action_idx, out.reward, next_key, terminal=out.terminal)
                # Optionally record the full ground transition. The log stores the
                # environment's reward, not the subtask reward.
                if logger is not None:
                    logger.log(
                        TransitionRecord(
                            episode,
                            steps - 1,
                            op.name,
                            op.args,
                            state,
                            action,
                            out.env_reward,
                            out.done,
                            out.next_state,
                            terminated,
                        )
                    )
                # The episode return is always the environment's reward, whatever the
                # subtask reward mode, so results stay comparable across settings.
                env_return += out.env_reward
                # Move on to the next state.
                state, key = out.next_state, next_key
                # A completed operator is ticked off; the next one starts in the outer loop.
                if terminated:
                    idx += 1
                # The episode ends on environment success or on the domain's step limit.
                if out.done or steps >= domain.max_steps:
                    episode_over = True  # checked before moving on: never step a finished episode
                    break
                # Operator completed and the episode goes on: leave the inner loop.
                if terminated:
                    break
                # The operator used up its step budget (when one is set).
                timed_out = (
                    cfg.max_operator_steps is not None and op_steps >= cfg.max_operator_steps
                )
                # A broken precondition (out.failed) and a timeout are handled alike:
                # the current plan can no longer be trusted.
                if out.failed or timed_out:
                    failures += 1
                    if cfg.replan_on_timeout and replans < cfg.max_replans:
                        # Plan again from the current state and restart at its first
                        # operator; a planner failure gives an empty plan and is counted.
                        replans += 1
                        plan, failed = self._plan(state, goal)
                        planning_failures += failed
                        idx = 0
                    else:
                        # Replanning is off or its limit is reached: give up the episode.
                        episode_over = True
                    break
        return EpisodeResult(
            env_return=env_return,
            env_steps=steps,
            success=domain.is_success(state),
            subtask_failures=failures,
            replans=replans,
            planning_failures=planning_failures,
            operators_run=tuple(run),
        )

    def _plan(self, state: State, goal: Goal) -> tuple[list[OperatorInstance], int]:
        """Plan, or return an empty plan and a failure count of 1."""
        try:
            return self.planner.plan(state, goal), 0
        except PlanningFailure:
            return [], 1
