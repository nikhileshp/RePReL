"""Blocksworld, ported from the GRAPL ``ijcai-22`` branch (AAIR-lab/GRAPL).

Objects: blocks ``b0 .. b(n-1)`` (type ``block``) and one implicit arm. Predicates and the
four actions are those of GRAPL's ``blocksworld.domain.pddl``, unchanged:

* ``pickup(x)``: ``clear(x), on-table(x), arm-empty`` -> ``holding(x)``
* ``putdown(x)``: ``holding(x)`` -> ``on-table(x), clear(x), arm-empty``
* ``stack(x, y)``: ``holding(x), clear(y)`` -> ``on(x, y), clear(x), arm-empty``, not ``clear(y)``
* ``unstack(x, y)``: ``on(x, y), clear(x), arm-empty`` -> ``holding(x), clear(y)``

Additions the PDDL does not need but an RL domain does:

* Actions are grounded, and the list is fixed for ``MAX_BLOCKS`` (10) blocks whatever the
  instance size, as ``Switches`` does: ``pickup_b0``, ``putdown_b0``, ``stack_b1_b0`` (put b1 on
  b0), ``unstack_b1_b0`` (take b1 off b0). 200 actions. An action whose precondition fails, or
  that names a block the instance does not have, leaves the state as it is and costs
  ``invalid_reward`` on top of the step reward (as Taxi's illegal actions do).
* The goal is part of the state, as the static predicate ``goal-on(x, y)``, because it changes
  from one episode to the next (Taxi does the same with ``dest``). A full-state key then tells
  apart two episodes that look alike but ask for different towers.
* Rewards (PDDL has none): ``step_reward`` per step, ``goal_reward`` when every goal literal
  holds, which also ends the episode.

Start states and goals follow GRAPL's generator (``benchmarks/blocksworld/generator.py``): the
arm is empty and the blocks form random towers, built by drawing a tower height uniformly from
1 to the number of blocks left and filling it with randomly chosen blocks, until none are left.
This favours tall towers over a uniform draw of arrangements. Goal ``on_a_b``: ``on(a, b)`` for
two random blocks. Goal ``on_all``: one tower of every block in random order (``n - 1`` ``on``
literals). As GRAPL does, a start that already satisfies its goal is drawn again.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, ClassVar

import numpy as np

from reprel.core.atoms import Atom, Literal, Obj
from reprel.core.domain import Action, Domain, Goal, Transition, register_domain
from reprel.core.state import State

# The action list is built for this many blocks, whatever the instance size.
MAX_BLOCKS = 10
GOAL_TYPES = ("on_a_b", "on_all")
ARM_EMPTY = Atom("arm-empty", ())


def block_name(index: int) -> str:
    """``3`` -> ``b3``."""
    return f"b{index}"


def _build_actions(n: int) -> tuple[Action, ...]:
    """Every grounded action for ``n`` blocks, in a fixed order: pickup, putdown, stack, unstack."""
    blocks = [block_name(i) for i in range(n)]
    pairs = [(x, y) for x in blocks for y in blocks if x != y]
    return (
        *(f"pickup_{x}" for x in blocks),
        *(f"putdown_{x}" for x in blocks),
        *(f"stack_{x}_{y}" for x, y in pairs),
        *(f"unstack_{x}_{y}" for x, y in pairs),
    )


@dataclass(frozen=True)
class BlocksworldConfig:
    blocks: int = 4
    goal: str = "on_all"
    max_steps: int = 300
    step_reward: float = -0.1
    invalid_reward: float = -1.0
    goal_reward: float = 10.0
    # Draws of a start state before giving up when every draw already satisfies its goal.
    max_draws: int = 1000

    def __post_init__(self) -> None:
        if not 2 <= self.blocks <= MAX_BLOCKS:
            raise ValueError(f"blocks must be in [2, {MAX_BLOCKS}], got {self.blocks}")
        if self.goal not in GOAL_TYPES:
            raise ValueError(f"unknown goal {self.goal!r}; known: {GOAL_TYPES}")


@register_domain("blocksworld")
class BlocksworldDomain(Domain):
    name: ClassVar[str] = "blocksworld"
    types: ClassVar[dict[str, str | None]] = {"block": None}
    predicates: ClassVar[dict[str, tuple[str, ...]]] = {
        "on": ("block", "block"),
        "on-table": ("block",),
        "clear": ("block",),
        "holding": ("block",),
        "arm-empty": (),
        "goal-on": ("block", "block"),
    }
    actions: ClassVar[tuple[Action, ...]] = _build_actions(MAX_BLOCKS)
    # The goal is fixed for the episode; everything else can change.
    static_predicates: ClassVar[frozenset[str]] = frozenset({"goal-on"})

    def __init__(self, config: BlocksworldConfig | None = None, **overrides: Any) -> None:
        self.cfg = replace(config or BlocksworldConfig(), **overrides)
        self.max_steps = self.cfg.max_steps
        self.blocks = tuple(block_name(i) for i in range(self.cfg.blocks))
        self._present = frozenset(self.blocks)
        self._objects = frozenset(Obj(b, "block") for b in self.blocks)

    # ------------------------------------------------------------------ Domain API
    def reset(self, rng: np.random.Generator) -> State:
        for _ in range(self.cfg.max_draws):
            towers = self._random_towers(rng)
            goal = self._random_goal(rng)
            state = State(frozenset(self._tower_atoms(towers) | goal), self._objects)
            if not self.is_success(state):
                return state
        raise RuntimeError("every drawn start already satisfies its goal")

    def step(self, state: State, action: Action, rng: np.random.Generator) -> Transition:
        self.validate_action(action)
        kind, *args = action.split("_")
        next_state = None
        if all(a in self._present for a in args):
            next_state = self._apply(state, kind, args)
        invalid = next_state is None
        reward = self.cfg.step_reward + (self.cfg.invalid_reward if invalid else 0.0)
        next_state = state if next_state is None else next_state
        done = self.is_success(next_state)
        if done:
            reward += self.cfg.goal_reward
        return Transition(next_state, reward, done, {"success": done, "invalid": invalid})

    def goal(self, state: State) -> Goal:
        return frozenset(Literal(Atom("on", a.args)) for a in state.atoms_with("goal-on"))

    def is_success(self, state: State) -> bool:
        return all(state.holds(Atom("on", a.args)) for a in state.atoms_with("goal-on"))

    # ------------------------------------------------------------------ dynamics
    @staticmethod
    def _apply(state: State, kind: str, args: list[str]) -> State | None:
        """The PDDL action, or None when its precondition does not hold."""
        holds = state.holds
        if kind == "pickup":
            (x,) = args
            if not (holds(Atom("clear", (x,))) and holds(Atom("on-table", (x,)))
                    and holds(ARM_EMPTY)):  # fmt: skip
                return None
            return state.with_atoms(
                add=[Atom("holding", (x,))],
                remove=[Atom("clear", (x,)), Atom("on-table", (x,)), ARM_EMPTY],
            )
        if kind == "putdown":
            (x,) = args
            if not holds(Atom("holding", (x,))):
                return None
            return state.with_atoms(
                add=[Atom("clear", (x,)), ARM_EMPTY, Atom("on-table", (x,))],
                remove=[Atom("holding", (x,))],
            )
        if kind == "stack":
            x, y = args
            if not (holds(Atom("clear", (y,))) and holds(Atom("holding", (x,)))):
                return None
            return state.with_atoms(
                add=[ARM_EMPTY, Atom("clear", (x,)), Atom("on", (x, y))],
                remove=[Atom("clear", (y,)), Atom("holding", (x,))],
            )
        if kind == "unstack":
            x, y = args
            if not (holds(Atom("on", (x, y))) and holds(Atom("clear", (x,)))
                    and holds(ARM_EMPTY)):  # fmt: skip
                return None
            return state.with_atoms(
                add=[Atom("holding", (x,)), Atom("clear", (y,))],
                remove=[Atom("on", (x, y)), Atom("clear", (x,)), ARM_EMPTY],
            )
        raise ValueError(f"unknown action kind {kind!r}")

    # ------------------------------------------------------------------ instances
    def _random_towers(self, rng: np.random.Generator) -> list[list[str]]:
        """GRAPL's towers: a uniform height, then that many random blocks; top block first."""
        remaining = list(self.blocks)
        towers: list[list[str]] = []
        while remaining:
            height = int(rng.integers(1, len(remaining) + 1))
            picked = rng.choice(len(remaining), size=height, replace=False)
            tower = [remaining[int(i)] for i in picked]
            towers.append(tower)
            remaining = [b for b in remaining if b not in tower]
        return towers

    def _random_goal(self, rng: np.random.Generator) -> set[Atom]:
        """``goal-on`` atoms: one pair (``on_a_b``) or a tower of every block (``on_all``)."""
        if self.cfg.goal == "on_a_b":
            a, b = (self.blocks[int(i)] for i in rng.choice(len(self.blocks), 2, replace=False))
            return {Atom("goal-on", (a, b))}
        order = [self.blocks[int(i)] for i in rng.permutation(len(self.blocks))]
        return {Atom("goal-on", (order[i - 1], order[i])) for i in range(1, len(order))}

    @staticmethod
    def _tower_atoms(towers: list[list[str]]) -> set[Atom]:
        atoms = {ARM_EMPTY}
        for tower in towers:
            atoms.add(Atom("clear", (tower[0],)))
            atoms |= {Atom("on", (tower[i - 1], tower[i])) for i in range(1, len(tower))}
            atoms.add(Atom("on-table", (tower[-1],)))
        return atoms
