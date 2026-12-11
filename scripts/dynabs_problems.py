"""The problems of the dynabs experiments, and the settings fixed before the runs.

Taxi comes from ``reprel.dynabs.taxi``. The two toy domains (Switches, Grabber) live with
the tests; they are set up here in the same way.
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path

from reprel.agents.schedules import ConstantSchedule
from reprel.data_driven.synthetic import SWITCHES_HINTS, grabber_hints
from reprel.dynabs.office import GridSetup, boxworld_problem, office_problem
from reprel.dynabs.problem import Problem
from reprel.dynabs.taxi import TaxiSetup, taxi_problem
from reprel.execution.executor import ExecutorConfig
from tests.synthetic_domains import Grabber, GrabberPlanner, Switches, SwitchesPlanner

DOMAINS = ("taxi", "switches", "grabber", "office", "boxworld")
# Environment steps of one round's training run, per domain (Office and Box World: as Taxi).
STEPS = {"taxi": 100_000, "switches": 10_000, "grabber": 10_000, "office": 100_000,
         "boxworld": 100_000}
# Toy-domain learner settings (those of the earlier toy experiments).
TOY_STEP_COST, TOY_ALPHA, TOY_GAMMA, TOY_EPSILON = -1.0, 0.1, 0.99, 0.3
TOY_EVAL_EVERY, TOY_EVAL_EPISODES = 2_000, 20
PROMPT_DIR = Path("Generate/prompts")
# Prompt text of the LLM conditions of Experiment 1: copies in which the rules give the
# intrinsic subtask reward, which is what the learner and its rows use (see the README there).
EXP1_PROMPT_DIR = Path("Generate/prompts/exp1")


# Switches: the learner's actions are lifted (flip_s1 under turn_on(s1) is flip S) and each
# evaluation has 200 episodes. Runs before this setting are superseded (README, section 6).
SWITCHES_EVAL_EPISODES = 200


def _toy(name: str) -> Problem:
    """Switches or Grabber with an intrinsic step cost and the failure rule on."""
    switches = name == "switches"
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
        eval_episodes=SWITCHES_EVAL_EPISODES if switches else TOY_EVAL_EPISODES,
        eval_epsilon=0.0,
        dbn_dir=Path("Generate/dbn") / name,
        prompt_dir=PROMPT_DIR,
        lift_actions=switches,
    )


# Box World variants, chosen by the environment variable DYNABS_BOXWORLD (recorded in every
# run by ``describe``): "fixed6" (default; 6 x 6, colours fixed, finite state space) or
# "reprel" (RePReL's: 10 x 10, colours drawn every episode).
BOXWORLD_VARIANTS = {"fixed6": GridSetup(),
                     "reprel": GridSetup(box_size=10, box_fixed_colours=False)}  # fmt: skip


def boxworld_variant() -> str:
    """The Box World variant this process uses."""
    variant = os.environ.get("DYNABS_BOXWORLD", "fixed6")
    if variant not in BOXWORLD_VARIANTS:
        raise ValueError(f"DYNABS_BOXWORLD is one of {sorted(BOXWORLD_VARIANTS)}, not {variant!r}")
    return variant


def boxworld_setup() -> GridSetup:
    """The ``GridSetup`` of this process's Box World variant."""
    return BOXWORLD_VARIANTS[boxworld_variant()]


# Office variants, chosen by the environment variable DYNABS_OFFICE (recorded in every run by
# ``describe``, as the domain's configuration): "fixed" (default; the layout's item cells) or
# "random_items" (every item's cells drawn every episode; added 2026-12-09).
OFFICE_VARIANTS = {"fixed": GridSetup(),
                   "random_items": GridSetup(office_random_items=True)}  # fmt: skip


def office_variant() -> str:
    """The Office variant this process uses."""
    variant = os.environ.get("DYNABS_OFFICE", "fixed")
    if variant not in OFFICE_VARIANTS:
        raise ValueError(f"DYNABS_OFFICE is one of {sorted(OFFICE_VARIANTS)}, not {variant!r}")
    return variant


def make_problem(
    domain: str, passengers: int = 1, slip_prob: float = 0.0, fickle_prob: float = 0.0
) -> Problem:
    """The problem of one domain; ``passengers``, ``slip_prob`` and ``fickle_prob`` (the
    Fickle Taxi's randomness, see ``TaxiSetup``) matter for Taxi only."""
    if domain != "taxi" and (slip_prob or fickle_prob):
        raise ValueError("slip_prob and fickle_prob are Taxi settings")
    if domain == "taxi":
        return taxi_problem(
            TaxiSetup(passengers=passengers, slip_prob=slip_prob, fickle_prob=fickle_prob)
        )
    if domain in ("switches", "grabber"):
        return _toy(domain)
    if domain == "office":
        return office_problem(OFFICE_VARIANTS[office_variant()])
    if domain == "boxworld":
        return boxworld_problem(boxworld_setup())
    raise ValueError(f"unknown domain {domain!r}; known: {DOMAINS}")


def llm_problem(problem: Problem, prompt_dir: Path = EXP1_PROMPT_DIR) -> Problem:
    """``problem`` with the prompt text of Experiment 1 (or of ``prompt_dir``, e.g. the
    Fickle Taxi's ``Generate/prompts/exp1_fickle``); nothing else differs.

    Used by the scripts that call the LLM only, so that the file conditions and the
    earlier experiments keep the prompt folder they always had.
    """
    return dataclasses.replace(problem, prompt_dir=prompt_dir)


# Steps between evaluations where learning speed is measured (the LLM conditions of
# Experiment 1, and Experiment 2). The toy domains keep their interval, which is shorter.
DENSE_EVAL_EVERY = {"taxi": 5_000, "switches": TOY_EVAL_EVERY, "grabber": TOY_EVAL_EVERY,
                    "office": 5_000, "boxworld": 5_000}


def dense_eval(problem: Problem) -> Problem:
    """``problem`` evaluated every 5,000 steps (Taxi); nothing else differs.

    An evaluation has its own random generator, does not learn and logs no row, so the
    training run is the same whatever the interval.
    """
    return dataclasses.replace(problem, eval_every=DENSE_EVAL_EVERY[problem.name])


def setting_name(domain: str, passengers: int) -> str:
    """Short name of a domain setting, used in file names."""
    return f"taxi_p{passengers}" if domain == "taxi" else domain
