"""Miconic (elevator) from GRAPL's ijcai-22 branch, with Taxi-style primitive actions.

Objects: floors ``f0..f(F-1)`` and passengers ``p0..p(P-1)``.
Predicates, as in GRAPL's PDDL: ``origin(p, f)`` (p waits at f; removed when p boards),
``destin(p, f)``, ``lift-at(f)``, ``boarded(p)``, ``served(p)`` and the static
``above(f1, f2)`` (f2 is higher than f1, for every pair of floors).

The PDDL actions ``board(f, p)``, ``depart(f, p)``, ``up(f1, f2)`` and ``down(f1, f2)``
take objects as arguments. Here the primitives take none, like Taxi's:

* ``up`` / ``down`` move the lift one floor. At the top (bottom) floor the move does
  nothing, like Taxi driving into a wall.
* ``board`` takes in the lowest-numbered passenger waiting at the lift's floor.
* ``depart`` lets out the boarded passenger if the lift is at its destination; that
  passenger is served.

As in Taxi the lift carries one passenger at a time: ``board`` with someone aboard, with
nobody waiting here, or ``depart`` away from the rider's destination is illegal (no change,
``illegal_reward``). Rewards are Taxi's: a step costs ``step_reward``, boarding gives
``pickup_reward`` and serving gives ``drop_reward``. The episode ends when every passenger
is served.

Start states follow GRAPL's generator: the lift is at ``f0`` and every passenger has a
uniformly random origin and a uniformly random different destination.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, ClassVar

import numpy as np

from reprel.core.atoms import Atom, Literal, Obj
from reprel.core.domain import Action, Domain, Transition, register_domain
from reprel.core.state import State


@dataclass(frozen=True)
class MiconicConfig:
    floors: int = 4
    passengers: int = 3
    max_steps: int = 500
    step_reward: float = -0.1
    pickup_reward: float = 10.0
    drop_reward: float = 20.0
    illegal_reward: float = -1.0

    def __post_init__(self) -> None:
        if self.floors < 2:
            raise ValueError("floors must be >= 2 (origin and destination differ)")
        if self.passengers < 1:
            raise ValueError("passengers must be >= 1")


def floor_name(i: int) -> str:
    return f"f{i}"


def floor_index(name: str) -> int:
    return int(name[1:])


def passenger_name(i: int) -> str:
    return f"p{i}"


def passenger_order(name: str) -> int:
    return int(name[1:])


@register_domain("miconic")
class MiconicDomain(Domain):
    name: ClassVar[str] = "miconic"
    types: ClassVar[dict[str, str | None]] = {"passenger": None, "floor": None}
    predicates: ClassVar[dict[str, tuple[str, ...]]] = {
        "origin": ("passenger", "floor"),
        "destin": ("passenger", "floor"),
        "above": ("floor", "floor"),
        "boarded": ("passenger",),
        "served": ("passenger",),
        "lift-at": ("floor",),
    }
    actions: ClassVar[tuple[Action, ...]] = ("up", "down", "board", "depart")
    static_predicates: ClassVar[frozenset[str]] = frozenset({"above"})

    def __init__(self, config: MiconicConfig | None = None, **overrides: Any) -> None:
        self.cfg = replace(config or MiconicConfig(), **overrides)
        self.max_steps = self.cfg.max_steps
        floors = range(self.cfg.floors)
        self._objects = frozenset(
            {Obj(floor_name(i), "floor") for i in floors}
            | {Obj(passenger_name(i), "passenger") for i in range(self.cfg.passengers)}
        )
        self._static_atoms = frozenset(
            Atom("above", (floor_name(i), floor_name(j))) for i in floors for j in floors if i < j
        )

    # ------------------------------------------------------------------ Domain API
    def reset(self, rng: np.random.Generator) -> State:
        atoms = set(self._static_atoms)
        atoms.add(Atom("lift-at", (floor_name(0),)))
        for i in range(self.cfg.passengers):
            origin, destin = rng.choice(self.cfg.floors, size=2, replace=False)
            atoms.add(Atom("origin", (passenger_name(i), floor_name(int(origin)))))
            atoms.add(Atom("destin", (passenger_name(i), floor_name(int(destin)))))
        return State(frozenset(atoms), self._objects)

    def step(self, state: State, action: Action, rng: np.random.Generator) -> Transition:
        self.validate_action(action)
        floor = self.lift_floor(state)
        reward = self.cfg.step_reward
        legal = True
        if action in ("up", "down"):
            next_state = self._move(state, floor, 1 if action == "up" else -1)
        elif action == "board":
            next_state, legal = self._board(state, floor)
            reward += self.cfg.pickup_reward if legal else self.cfg.illegal_reward
        else:
            next_state, legal = self._depart(state, floor)
            reward += self.cfg.drop_reward if legal else self.cfg.illegal_reward
        done = self.is_success(next_state)
        return Transition(next_state, reward, done, {"success": done, "illegal": not legal})

    def goal(self, state: State) -> frozenset[Literal]:
        return frozenset(Literal(Atom("served", (p,))) for p in state.objects_of_type("passenger"))

    def is_success(self, state: State) -> bool:
        return all(state.holds(Atom("served", (p,))) for p in state.objects_of_type("passenger"))

    # ------------------------------------------------------------------ dynamics
    @staticmethod
    def lift_floor(state: State) -> str:
        for atom in state.atoms_with("lift-at"):
            return atom.args[0]
        raise ValueError("state has no lift-at atom")

    @staticmethod
    def aboard(state: State) -> str | None:
        for atom in state.atoms_with("boarded"):
            return atom.args[0]
        return None

    def _move(self, state: State, floor: str, delta: int) -> State:
        target = floor_index(floor) + delta
        if not 0 <= target < self.cfg.floors:
            return state
        return state.with_atoms(
            add=[Atom("lift-at", (floor_name(target),))], remove=[Atom("lift-at", (floor,))]
        )

    def _board(self, state: State, floor: str) -> tuple[State, bool]:
        if self.aboard(state) is not None:
            return state, False
        waiting = sorted(
            (a.args[0] for a in state.atoms_with("origin") if a.args[1] == floor),
            key=passenger_order,
        )
        if not waiting:
            return state, False
        p = waiting[0]
        return state.with_atoms(
            add=[Atom("boarded", (p,))], remove=[Atom("origin", (p, floor))]
        ), True

    def _depart(self, state: State, floor: str) -> tuple[State, bool]:
        p = self.aboard(state)
        if p is None or not state.holds(Atom("destin", (p, floor))):
            return state, False
        return state.with_atoms(add=[Atom("served", (p,))], remove=[Atom("boarded", (p,))]), True
