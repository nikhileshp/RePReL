"""The Taxi domain set up for the loop: hints, operators, training and file locations.

The training values are those of the earlier Taxi experiments of this programme: distinct
pickup depots, the intrinsic step cost, terminal reward 11, learning rate 0.1, and the
schedule of ``reprel/configs/taxi_reprel_dfoci.yaml``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from reprel.agents.schedules import LinearSchedule
from reprel.legacy.data_driven.rows import DomainHints
from reprel.domains.taxi import TaxiDomain
from reprel.domains.taxi_planning import make_taxi_planner
from reprel.execution.executor import ExecutorConfig

from .problem import Problem

# Starting DBN files (one per operator) and hand-written prompt text.
DBN_DIR = Path("reprel/llm_start/generate/dbn/taxi")
PROMPT_DIR = Path("reprel/llm_start/generate/prompts")


@dataclass(frozen=True)
class TaxiSetup:
    """Every value of a Taxi problem.

    Attributes:
        passengers: Number of passengers.
        failing: A step that breaks the operator's precondition ends the subtask as failed.
        layout: Name of the grid.
        max_steps: Step limit of an episode.
        distinct_pickups: No two passengers start at the same depot.
        terminal_reward: Reward added when an operator completes.
        step_cost: Subtask reward per step.
        alpha: Learning rate.
        gamma: Discount.
        epsilon_start: Share of random actions in the first training episode.
        epsilon_end: Share of random actions after the decay.
        epsilon_episodes: Training episodes over which the share falls.
        eval_every: Environment steps between evaluations.
        eval_episodes: Episodes per evaluation.
        eval_epsilon: Share of random actions in an evaluation.
        slip_prob: Probability that a move slips sideways (``TaxiConfig.slip_prob``).
        fickle_prob: Probability that a passenger changes destination on the first move
            away from its pickup cell (``TaxiConfig.fickle_prob``). Dietterich's (2000)
            Fickle Taxi is ``slip_prob=0.2, fickle_prob=0.3``; both 0 (default) is the
            deterministic Taxi of the earlier experiments.
    """

    passengers: int = 2
    failing: bool = True
    layout: str = "eight"
    max_steps: int = 1000
    distinct_pickups: bool = True
    terminal_reward: float = 11.0
    step_cost: float = -0.1
    alpha: float = 0.1
    gamma: float = 0.99
    epsilon_start: float = 0.75
    epsilon_end: float = 0.01
    epsilon_episodes: int = 2000
    eval_every: int = 20_000
    eval_episodes: int = 20
    eval_epsilon: float = 0.01
    slip_prob: float = 0.0
    fickle_prob: float = 0.0


def taxi_problem(setup: TaxiSetup | None = None) -> Problem:
    """The Taxi problem of ``setup``."""
    s = setup or TaxiSetup()
    domain = TaxiDomain(
        num_passengers=s.passengers, layout=s.layout, max_steps=s.max_steps,
        distinct_pickups=s.distinct_pickups, slip_prob=s.slip_prob, fickle_prob=s.fickle_prob,
    )  # fmt: skip
    return Problem(
        name="taxi",
        domain=domain,
        planner=make_taxi_planner(terminal_reward=s.terminal_reward),
        # Taxi's actions name no object, so the default action rule applies.
        hints=DomainHints(),
        executor=ExecutorConfig(
            subtask_reward="intrinsic",
            step_cost=s.step_cost,
            fail_on_precondition_break=s.failing,
        ),  # fmt: skip
        alpha=s.alpha,
        gamma=s.gamma,
        schedule=LinearSchedule(s.epsilon_start, s.epsilon_end, s.epsilon_episodes),
        eval_every=s.eval_every,
        eval_episodes=s.eval_episodes,
        eval_epsilon=s.eval_epsilon,
        dbn_dir=DBN_DIR,
        prompt_dir=PROMPT_DIR,
    )
