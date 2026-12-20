"""Each domain set up for learning: simulator, planner, subtask rules and learner settings.

One record per domain, used by the LLM start (``reprel.llm_start``) and by the refinement
loop (``reprel.largo``). The values are those of the earlier experiments (old
``reprel/dynabs/{taxi,office}.py`` and ``scripts/dynabs_problems.py``): intrinsic step cost
-0.1, terminal reward 11, learning rate 0.1, discount 0.99, exploration 0.75 to 0.01 over
2,000 episodes, and a step that breaks the operator's precondition fails the subtask.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from reprel.agents.schedules import ConstantSchedule, EpsilonSchedule, LinearSchedule
from reprel.core.domain import Domain
from reprel.execution.executor import ExecutorConfig
from reprel.planning.planner import Planner

DOMAINS = (
    "taxi", "office", "boxworld", "craftworld", "blocksworld", "miconic", "switches", "grabber",
)  # fmt: skip
DBN_DIR = Path("reprel/llm_start/generate/dbn")
PROMPT_DIR = Path("reprel/llm_start/generate/prompts/exp1")


@dataclass(frozen=True)
class Problem:
    """One domain set up for learning.

    Attributes:
        name: Name of the domain (also the prefix of its prompt files).
        domain: The simulator.
        planner: The planner; its operator specs are the operators.
        executor: Subtask reward and failure rule of the learner.
        alpha: Learning rate of the Q-learner.
        gamma: Discount of the Q-learner.
        schedule: Share of random actions per training episode.
        eval_every: Environment steps between evaluations during training.
        eval_episodes: Episodes per evaluation.
        eval_epsilon: Share of random actions in an evaluation.
        dbn_dir: Folder with one hand-written DBN file per operator, or ``None``.
    """

    name: str
    domain: Domain
    planner: Planner
    executor: ExecutorConfig
    alpha: float = 0.1
    gamma: float = 0.99
    schedule: EpsilonSchedule = LinearSchedule(0.75, 0.01, 2000)
    eval_every: int = 20_000
    eval_episodes: int = 20
    eval_epsilon: float = 0.01
    dbn_dir: Path | None = None

    @property
    def operators(self) -> tuple[str, ...]:
        """Names of the planner's operators."""
        return tuple(spec.name for spec in self.planner.operator_specs)


@dataclass(frozen=True)
class TaxiSetup:
    """Taxi values. ``slip_prob=0.2, fickle_prob=0.3`` is Dietterich's Fickle Taxi."""

    passengers: int = 2
    failing: bool = True
    layout: str = "eight"
    max_steps: int = 1000
    distinct_pickups: bool = True
    terminal_reward: float = 11.0
    step_cost: float = -0.1
    slip_prob: float = 0.0
    fickle_prob: float = 0.0


@dataclass(frozen=True)
class GridSetup:
    """Office World and Box World values (the learner's are Taxi's)."""

    office_task: str = "deliver_both"
    office_max_steps: int = 300
    office_random_items: bool = False
    office_random_office: bool = False
    box_size: int = 6
    box_goal_length: int = 2
    box_fixed_colours: bool = True
    box_random_side: bool = False


@dataclass(frozen=True)
class BlocksSetup:
    """Blocksworld values (the learner's are Taxi's): 4 blocks, one tower of all of them."""

    blocks: int = 4
    goal: str = "on_all"
    max_steps: int = 300


@dataclass(frozen=True)
class MiconicSetup:
    """Miconic values (the learner's are Taxi's): GRAPL level l2, 4 floors and 3 passengers."""

    floors: int = 4
    passengers: int = 3
    max_steps: int = 100


TERMINAL_REWARD = TaxiSetup().terminal_reward
STEP_COST = TaxiSetup().step_cost


def _intrinsic(step_cost: float = STEP_COST, failing: bool = True) -> ExecutorConfig:
    return ExecutorConfig(
        subtask_reward="intrinsic", step_cost=step_cost, fail_on_precondition_break=failing
    )


def taxi_problem(s: TaxiSetup | None = None) -> Problem:
    """Taxi (deterministic by default, Fickle with ``slip_prob``/``fickle_prob``)."""
    from reprel.domains.taxi import TaxiDomain
    from reprel.domains.taxi_planning import make_taxi_planner

    s = s or TaxiSetup()
    domain = TaxiDomain(
        num_passengers=s.passengers, layout=s.layout, max_steps=s.max_steps,
        distinct_pickups=s.distinct_pickups, slip_prob=s.slip_prob, fickle_prob=s.fickle_prob,
    )  # fmt: skip
    return Problem(
        "taxi", domain, make_taxi_planner(terminal_reward=s.terminal_reward),
        _intrinsic(s.step_cost, s.failing), dbn_dir=DBN_DIR / "taxi",
    )  # fmt: skip


def office_problem(s: GridSetup | None = None) -> Problem:
    """Office World (deliver mail and coffee by default)."""
    from reprel.domains.office import OfficeDomain
    from reprel.domains.office_planning import make_office_planner

    s = s or GridSetup()
    domain = OfficeDomain(
        task=s.office_task, max_steps=s.office_max_steps, random_items=s.office_random_items,
        random_office=s.office_random_office,
    )
    return Problem(
        "office", domain, make_office_planner(terminal_reward=TERMINAL_REWARD), _intrinsic()
    )


def boxworld_problem(s: GridSetup | None = None) -> Problem:
    """Box World (6 x 6, two locks, fixed colours by default)."""
    from reprel.domains.boxworld import BoxWorldDomain
    from reprel.domains.boxworld_planning import make_boxworld_planner

    s = s or GridSetup()
    domain = BoxWorldDomain(
        size=s.box_size, goal_length=s.box_goal_length, fixed_colours=s.box_fixed_colours,
        random_side=s.box_random_side,
    )
    return Problem(
        "boxworld", domain, make_boxworld_planner(terminal_reward=TERMINAL_REWARD), _intrinsic()
    )


def craftworld_problem(variant: str = "") -> Problem:
    """CraftWorld (8 x 8). Default: build a house among 13-19 objects; ``one_each``: one
    object of each kind (the original few_obj); ``make_bread``: make bread among 13-19."""
    from reprel.domains.craftworld import CraftWorldDomain
    from reprel.domains.craftworld_planning import make_craftworld_planner

    task = "make_bread" if variant == "make_bread" else "build_house"
    extra = {"min_extra": 0, "max_extra": 0} if variant == "one_each" else {}
    return Problem(
        "craftworld", CraftWorldDomain(task=task, **extra),
        make_craftworld_planner(terminal_reward=TERMINAL_REWARD, task=task), _intrinsic(),
    )  # fmt: skip


def blocksworld_problem(s: BlocksSetup | None = None) -> Problem:
    """Blocksworld from GRAPL (4 blocks, ``on_all`` goal by default)."""
    from reprel.domains.blocksworld import BlocksworldDomain
    from reprel.domains.blocksworld_planning import make_blocksworld_planner

    s = s or BlocksSetup()
    domain = BlocksworldDomain(blocks=s.blocks, goal=s.goal, max_steps=s.max_steps)
    return Problem(
        "blocksworld", domain, make_blocksworld_planner(terminal_reward=TERMINAL_REWARD),
        _intrinsic(),
    )


def miconic_problem(s: MiconicSetup | None = None) -> Problem:
    """Miconic from GRAPL with Taxi-style actions (4 floors, 3 passengers by default)."""
    from reprel.domains.miconic import MiconicDomain
    from reprel.domains.miconic_planning import make_miconic_planner

    s = s or MiconicSetup()
    domain = MiconicDomain(floors=s.floors, passengers=s.passengers, max_steps=s.max_steps)
    return Problem(
        "miconic", domain, make_miconic_planner(terminal_reward=TERMINAL_REWARD), _intrinsic()
    )


def toy_problem(name: str) -> Problem:
    """Switches or Grabber, with step cost -1 and constant exploration 0.3."""
    from reprel.domains.toy import Grabber, GrabberPlanner, Switches, SwitchesPlanner

    switches = name == "switches"
    return Problem(
        name,
        Switches() if switches else Grabber(),
        SwitchesPlanner() if switches else GrabberPlanner(),
        _intrinsic(step_cost=-1.0),
        schedule=ConstantSchedule(0.3),
        eval_every=2_000,
        eval_episodes=200 if switches else 20,
        eval_epsilon=0.0,
        dbn_dir=DBN_DIR / name,
    )


VARIANTS = {
    "office": ("random_office",), "boxworld": ("random_side",),
    "craftworld": ("one_each", "make_bread"), "blocksworld": ("on_a_b",),
}  # fmt: skip


def make_problem(
    domain: str, passengers: int = 1, slip_prob: float = 0.0, fickle_prob: float = 0.0,
    variant: str = "", blocks: int = BlocksSetup().blocks, floors: int = MiconicSetup().floors,
    max_steps: int = 0,
) -> Problem:
    """The problem of one domain; ``passengers`` matters for Taxi and Miconic only, ``slip_prob``
    and ``fickle_prob`` for Taxi only, ``blocks`` for Blocksworld only and ``floors`` for
    Miconic only; ``max_steps`` (Miconic only) overrides the episode limit when positive.
    ``variant``: ``random_office`` (Office: the office moves every episode),
    ``random_side`` (Box World: a box's content sits left or right of its lock at random) or
    ``on_a_b`` (Blocksworld: one ``on(a, b)`` goal instead of a tower of every block)."""
    if variant and variant not in VARIANTS.get(domain, ()):
        raise ValueError(f"unknown variant {variant!r} for {domain}")
    if domain != "taxi" and (slip_prob or fickle_prob):
        raise ValueError("slip_prob and fickle_prob are Taxi settings")
    if domain == "taxi":
        return taxi_problem(
            TaxiSetup(passengers=passengers, slip_prob=slip_prob, fickle_prob=fickle_prob)
        )
    if domain == "office":
        return office_problem(GridSetup(office_random_office=variant == "random_office"))
    if domain == "boxworld":
        return boxworld_problem(GridSetup(box_random_side=variant == "random_side"))
    if domain == "craftworld":
        return craftworld_problem(variant)
    if domain == "blocksworld":
        return blocksworld_problem(
            BlocksSetup(blocks=blocks, goal="on_a_b" if variant == "on_a_b" else "on_all")
        )
    if domain == "miconic":
        setup = MiconicSetup(floors=floors, passengers=passengers)
        return miconic_problem(replace(setup, max_steps=max_steps) if max_steps > 0 else setup)
    if domain in ("switches", "grabber"):
        return toy_problem(domain)
    raise ValueError(f"unknown domain {domain!r}; known: {DOMAINS}")
