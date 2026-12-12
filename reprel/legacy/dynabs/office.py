"""Office World and Box World set up for the loop, with Taxi's learner settings.

Both domains come from ``feature/office-verification`` (``reprel/domains/office*.py``,
``boxworld*.py``). Their actions are moves that name no object, so the default action rule
applies (no lifting by role). The learner's values are Taxi's (``reprel.legacy.dynabs.taxi``):
the intrinsic step cost -0.1, terminal reward 11, learning rate 0.1, discount 0.99,
exploration 0.75 to 0.01 over 2,000 episodes, evaluation every 20,000 steps over 20
episodes at exploration 0.01, and a step that breaks the operator's precondition ends the
subtask as failed.

Box World runs with fixed colours (``BoxWorldConfig.fixed_colours``): the lifted values name
objects (``key_red``), which would otherwise change from episode to episode with the drawn
colours. The layout is still drawn per episode.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from reprel.agents.schedules import LinearSchedule
from reprel.legacy.data_driven.rows import DomainHints
from reprel.domains.boxworld import BoxWorldDomain
from reprel.domains.boxworld_planning import make_boxworld_planner
from reprel.domains.office import OfficeDomain
from reprel.domains.office_planning import make_office_planner
from reprel.execution.executor import ExecutorConfig

from .problem import Problem
from .taxi import TaxiSetup

PROMPT_DIR = Path("reprel/llm_start/generate/prompts")


@dataclass(frozen=True)
class GridSetup:
    """The domain values of Office World and Box World (the learner's are Taxi's).

    Attributes:
        office_task: Office World task (``reprel.domains.office.TASKS``).
        office_max_steps: Step limit of an Office World episode.
        office_random_items: Office's items are drawn on new cells every episode (``True``)
            or lie where the layout puts them (default).
        box_size: Side of the Box World grid.
        box_goal_length: Locks on the way to the gem.
        box_fixed_colours: The chain's colours are the same in every episode (``True``, a
            stopgap with a finite state space) or drawn every episode, as in RePReL.
    """

    office_task: str = "deliver_both"
    office_max_steps: int = 300
    office_random_items: bool = False
    box_size: int = 6
    box_goal_length: int = 2
    box_fixed_colours: bool = True


def _problem(name: str, domain: object, planner: object, dbn_dir: Path | None) -> Problem:
    t = TaxiSetup()
    return Problem(
        name=name,
        domain=domain,  # type: ignore[arg-type]
        planner=planner,  # type: ignore[arg-type]
        hints=DomainHints(),
        executor=ExecutorConfig(subtask_reward="intrinsic", step_cost=t.step_cost,
                                fail_on_precondition_break=t.failing),  # fmt: skip
        alpha=t.alpha,
        gamma=t.gamma,
        schedule=LinearSchedule(t.epsilon_start, t.epsilon_end, t.epsilon_episodes),
        eval_every=t.eval_every,
        eval_episodes=t.eval_episodes,
        eval_epsilon=t.eval_epsilon,
        dbn_dir=dbn_dir,
        prompt_dir=PROMPT_DIR,
    )


def office_problem(setup: GridSetup | None = None) -> Problem:
    """Office World (deliver mail and coffee by default)."""
    s = setup or GridSetup()
    domain = OfficeDomain(task=s.office_task, max_steps=s.office_max_steps,
                          random_items=s.office_random_items)  # fmt: skip
    planner = make_office_planner(terminal_reward=TaxiSetup().terminal_reward)
    return _problem("office", domain, planner, None)


def boxworld_problem(setup: GridSetup | None = None) -> Problem:
    """Box World (6 x 6, two locks, fixed colours by default; ``GridSetup`` for RePReL's)."""
    s = setup or GridSetup()
    domain = BoxWorldDomain(size=s.box_size, goal_length=s.box_goal_length,
                            fixed_colours=s.box_fixed_colours)  # fmt: skip
    planner = make_boxworld_planner(terminal_reward=TaxiSetup().terminal_reward)
    return _problem("boxworld", domain, planner, None)
