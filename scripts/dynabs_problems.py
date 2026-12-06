"""The problems of the dynabs experiments, and the settings fixed before the runs.

Taxi comes from ``reprel.dynabs.taxi``. The two toy domains (Switches, Grabber) live with
the tests; they are set up here in the same way.
"""

from __future__ import annotations

from pathlib import Path

from reprel.agents.schedules import ConstantSchedule
from reprel.data_driven.synthetic import SWITCHES_HINTS, grabber_hints
from reprel.dynabs.problem import Problem
from reprel.dynabs.taxi import TaxiSetup, taxi_problem
from reprel.execution.executor import ExecutorConfig
from tests.synthetic_domains import Grabber, GrabberPlanner, Switches, SwitchesPlanner

DOMAINS = ("taxi", "switches", "grabber")
# Environment steps of one round's training run, per domain.
STEPS = {"taxi": 100_000, "switches": 10_000, "grabber": 10_000}
# Toy-domain learner settings (those of the earlier toy experiments).
TOY_STEP_COST, TOY_ALPHA, TOY_GAMMA, TOY_EPSILON = -1.0, 0.1, 0.99, 0.3
TOY_EVAL_EVERY, TOY_EVAL_EPISODES = 2_000, 20
PROMPT_DIR = Path("Generate/prompts")


def _toy(name: str) -> Problem:
    """Switches or Grabber with an intrinsic step cost and the failure rule on."""
    domain = Switches() if name == "switches" else Grabber()
    planner = SwitchesPlanner() if name == "switches" else GrabberPlanner()
    return Problem(
        name=name,
        domain=domain,
        planner=planner,
        hints=SWITCHES_HINTS if name == "switches" else grabber_hints(),
        executor=ExecutorConfig(
            subtask_reward="intrinsic", step_cost=TOY_STEP_COST, fail_on_precondition_break=True
        ),
        alpha=TOY_ALPHA,
        gamma=TOY_GAMMA,
        schedule=ConstantSchedule(TOY_EPSILON),
        eval_every=TOY_EVAL_EVERY,
        eval_episodes=TOY_EVAL_EPISODES,
        eval_epsilon=0.0,
        dbn_dir=Path("Generate/dbn") / name,
        prompt_dir=PROMPT_DIR,
    )


def make_problem(domain: str, passengers: int = 1) -> Problem:
    """The problem of one domain; ``passengers`` matters for Taxi only."""
    if domain == "taxi":
        return taxi_problem(TaxiSetup(passengers=passengers))
    if domain in ("switches", "grabber"):
        return _toy(domain)
    raise ValueError(f"unknown domain {domain!r}; known: {DOMAINS}")


def setting_name(domain: str, passengers: int) -> str:
    """Short name of a domain setting, used in file names."""
    return f"taxi_p{passengers}" if domain == "taxi" else domain
