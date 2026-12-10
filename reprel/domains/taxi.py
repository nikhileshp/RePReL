"""Relational multi-passenger Taxi domain.

Objects: ``taxi``, passengers ``p1..pN``, locations ``l_<row>_<col>``, directions.
Predicates: ``at(thing, loc)``, ``in(passenger, taxi)``, ``dest(passenger, loc)``,
``delivered(passenger)``, ``wall(loc, dir)`` (static).
Dynamics and rewards follow the RePReL-domains Taxi environment.

Two optional sources of randomness reproduce the Fickle Taxi task of Dietterich (2000, MAXQ,
Section 7.1), whose base Taxi task (Section 3.1) is deterministic. Both are off by default, and
then a step draws nothing from the generator, so the random streams of existing runs are
unchanged. Fickle Taxi is ``slip_prob=0.2, fickle_prob=0.3``.

* ``TaxiConfig.slip_prob`` p: a move goes to one of the two perpendicular directions instead,
  each with probability p/2 (Dietterich: 0.8 intended, 0.1 left, 0.1 right). A slip into a
  wall leaves the taxi in place, like any blocked move.
* ``TaxiConfig.fickle_prob`` q: "after the taxi has picked up the passenger and moved one
  square away from the passenger's source location, the passenger changes his or her
  destination location with probability 0.3" (Dietterich). Here: the first step that takes
  the taxi off the pickup cell with the passenger aboard replaces ``dest(p, L)`` with
  probability q by a depot drawn uniformly from the other depots (the paper does not say
  what the new destination is drawn from). Each passenger gets this chance once.

The state stays relational. A slip only changes which ``at(taxi, loc)`` atom the step
produces, and a change of mind replaces the passenger's ``dest`` atom. So that the step stays
Markov, a fickle domain also has the predicate ``dest-fixed(passenger)``: it is added on that
first move away from the pickup cell, whether or not the destination changed, and marks that
the passenger will not change its mind again. Without ``fickle_prob`` the predicate is not
declared and never appears, so the deterministic domain's predicates are as before.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, ClassVar

import numpy as np

from reprel.core.atoms import Atom, Literal, Obj
from reprel.core.domain import Action, Domain, Transition, register_domain
from reprel.core.state import State

from .taxi_layouts import DIRECTIONS, LAYOUTS, Cell, Grid

TAXI = "taxi"
# Predicate of a fickle domain: the passenger has had its one chance to change destination.
FIXED = "dest-fixed"

# The two directions at right angles to each move: where a slipping move can end up.
PERPENDICULAR: dict[str, tuple[str, str]] = {
    "north": ("west", "east"),
    "south": ("east", "west"),
    "west": ("south", "north"),
    "east": ("north", "south"),
}


@dataclass(frozen=True)
class TaxiConfig:
    num_passengers: int = 1
    layout: str = "eight"
    max_steps: int = 1000
    step_reward: float = -0.1
    pickup_reward: float = 10.0
    drop_reward: float = 20.0
    illegal_reward: float = -1.0
    # When True, every passenger starts at a depot of its own (no two share a pickup
    # depot). Needs at least as many depots as passengers. Default False: the original
    # behaviour, where pickup depots are drawn independently and may coincide.
    distinct_pickups: bool = False
    # Probability that a move slips to one of the two perpendicular directions (half each).
    # 0.0 (default) is deterministic; Dietterich's (2000) stochastic Taxi is 0.2.
    slip_prob: float = 0.0
    # Probability that a passenger changes destination on the taxi's first move away from
    # its pickup cell. 0.0 (default) never; Dietterich's (2000) Fickle Taxi is 0.3.
    fickle_prob: float = 0.0

    def __post_init__(self) -> None:
        if self.num_passengers < 1:
            raise ValueError("num_passengers must be >= 1")
        if not 0.0 <= self.slip_prob <= 1.0:
            raise ValueError(f"slip_prob must be in [0, 1], got {self.slip_prob}")
        if not 0.0 <= self.fickle_prob <= 1.0:
            raise ValueError(f"fickle_prob must be in [0, 1], got {self.fickle_prob}")


def loc_name(cell: Cell) -> str:
    return f"l_{cell[0]}_{cell[1]}"


def passenger_name(index: int) -> str:
    return f"p{index}"


def passenger_order(name: str) -> int:
    return int(name[1:])


@register_domain("taxi")
class TaxiDomain(Domain):
    name: ClassVar[str] = "taxi"
    types: ClassVar[dict[str, str | None]] = {
        "taxi": None,
        "passenger": None,
        "location": None,
        "dir": None,
    }
    predicates: ClassVar[dict[str, tuple[str, ...]]] = {
        "at": ("object", "location"),
        "in": ("passenger", "taxi"),
        "dest": ("passenger", "location"),
        "delivered": ("passenger",),
        "wall": ("location", "dir"),
    }
    actions: ClassVar[tuple[Action, ...]] = ("north", "south", "west", "east", "pickup", "dropoff")
    static_predicates: ClassVar[frozenset[str]] = frozenset({"wall"})

    def __init__(self, config: TaxiConfig | None = None, **overrides: Any) -> None:
        self.cfg = replace(config or TaxiConfig(), **overrides)
        if self.cfg.layout not in LAYOUTS:
            raise ValueError(f"unknown layout {self.cfg.layout!r}; known: {sorted(LAYOUTS)}")
        self.grid: Grid = LAYOUTS[self.cfg.layout]
        self.max_steps = self.cfg.max_steps
        # Distinct pickup depots are impossible with more passengers than depots: refuse
        # the configuration here instead of failing later inside reset.
        if self.cfg.distinct_pickups and self.cfg.num_passengers > len(self.grid.depots):
            raise ValueError(
                f"distinct_pickups needs one depot per passenger: {self.cfg.num_passengers} "
                f"passengers, {len(self.grid.depots)} depots"
            )
        self._objects, self._static_atoms = self._build_static()
        # A fickle domain declares one more predicate (see the module description). It is
        # added per instance so that the deterministic domain keeps exactly its predicates.
        if self.fickle:
            self.predicates = {**TaxiDomain.predicates, FIXED: ("passenger",)}  # type: ignore[misc]

    @property
    def fickle(self) -> bool:
        """True if passengers may change their destination during the ride."""
        return self.cfg.fickle_prob > 0.0

    # ------------------------------------------------------------------ static parts
    def _build_static(self) -> tuple[frozenset[Obj], frozenset[Atom]]:
        objects = {Obj(TAXI, "taxi")}
        objects |= {Obj(d, "dir") for d in DIRECTIONS}
        objects |= {Obj(loc_name(c), "location") for c in self.grid.free_cells}
        objects |= {
            Obj(passenger_name(i), "passenger") for i in range(1, self.cfg.num_passengers + 1)
        }
        walls = {
            Atom("wall", (loc_name(cell), d))
            for cell in self.grid.free_cells
            for d in DIRECTIONS
            if self.grid.is_blocked(self.grid.neighbour(cell, d))
        }
        return frozenset(objects), frozenset(walls)

    # ------------------------------------------------------------------ Domain API
    def reset(self, rng: np.random.Generator) -> State:
        depots = [self.grid.depots[k] for k in sorted(self.grid.depots)]
        starts = sorted(self.grid.free_cells - set(depots))
        taxi_cell = starts[int(rng.integers(len(starts)))]
        atoms = set(self._static_atoms)
        atoms.add(Atom("at", (TAXI, loc_name(taxi_cell))))
        if self.cfg.distinct_pickups:
            # every passenger waits at a depot of its own; the destination is another depot
            # A random order of the depot indices, cut to one per passenger: sampling
            # without replacement, so no depot is used for two pickups.
            picks = rng.permutation(len(depots))[: self.cfg.num_passengers]
            for i, pick in enumerate(picks, start=1):
                # The destination is drawn uniformly from the depots other than the pickup
                # depot. Destinations may coincide between passengers; only pickups differ.
                others = [k for k in range(len(depots)) if k != int(pick)]
                dest = others[int(rng.integers(len(others)))]
                # Passenger i (numbered from 1) waits at its pickup depot and wants to go
                # to the destination depot.
                atoms.add(Atom("at", (passenger_name(i), loc_name(depots[int(pick)]))))
                atoms.add(Atom("dest", (passenger_name(i), loc_name(depots[dest]))))
            # Return here: the loop below is the default placement and must not run too.
            return State(frozenset(atoms), self._objects)
        for i in range(1, self.cfg.num_passengers + 1):
            pick, dest = rng.choice(len(depots), size=2, replace=False)
            atoms.add(Atom("at", (passenger_name(i), loc_name(depots[pick]))))
            atoms.add(Atom("dest", (passenger_name(i), loc_name(depots[dest]))))
        return State(frozenset(atoms), self._objects)

    def step(self, state: State, action: Action, rng: np.random.Generator) -> Transition:
        self.validate_action(action)
        taxi_loc = self._taxi_location(state)
        reward = self.cfg.step_reward
        if action in DIRECTIONS:
            next_state = self._move(state, taxi_loc, self._actual_direction(action, rng))
            if self.fickle:
                next_state = self._maybe_change_mind(next_state, taxi_loc, rng)
        elif action == "pickup":
            next_state, reward = self._pickup(state, taxi_loc, reward)
        else:
            next_state, reward = self._dropoff(state, taxi_loc, reward)
        done = self.is_success(next_state)
        return Transition(next_state, reward, done, {"success": done})

    def goal(self, state: State) -> frozenset[Literal]:
        passengers = state.objects_of_type("passenger")
        return frozenset(Literal(Atom("delivered", (p,))) for p in passengers)

    def is_success(self, state: State) -> bool:
        return all(state.holds(Atom("delivered", (p,))) for p in state.objects_of_type("passenger"))

    # ------------------------------------------------------------------ dynamics
    @staticmethod
    def _taxi_location(state: State) -> str:
        for atom in state.atoms_with("at"):
            if atom.args[0] == TAXI:
                return atom.args[1]
        raise ValueError("state has no taxi location")

    def _actual_direction(self, direction: str, rng: np.random.Generator) -> str:
        """The direction a move really takes: ``direction``, or a perpendicular one on a slip.

        Draws from ``rng`` only when slipping is possible, so a deterministic taxi consumes
        no random numbers.
        """
        p = self.cfg.slip_prob
        if p <= 0.0:
            return direction
        u = rng.random()
        if u >= p:
            return direction
        left, right = PERPENDICULAR[direction]
        return left if u < p / 2 else right

    def _move(self, state: State, taxi_loc: str, direction: str) -> State:
        if state.holds(Atom("wall", (taxi_loc, direction))):
            return state
        r, c = (int(x) for x in taxi_loc.split("_")[1:])
        target = loc_name(self.grid.neighbour((r, c), direction))
        return state.with_atoms(
            add=[Atom("at", (TAXI, target))], remove=[Atom("at", (TAXI, taxi_loc))]
        )

    def _maybe_change_mind(self, state: State, old_loc: str, rng: np.random.Generator) -> State:
        """The rider's one chance to change destination, when the taxi has left its cell.

        A rider without ``dest-fixed`` was picked up on the cell the taxi just stood on
        (pickup happens on the passenger's cell, and the first move away fixes the
        destination), so leaving that cell is "moved one square away from the source".
        """
        p = self._carried(state)
        if p is None or state.holds(Atom(FIXED, (p,))) or self._taxi_location(state) == old_loc:
            return state
        add = [Atom(FIXED, (p,))]
        remove: list[Atom] = []
        if rng.random() < self.cfg.fickle_prob:
            (current,) = [a for a in state.atoms_with("dest") if a.args[0] == p]
            # Depots in label order, as in reset.
            depots = [loc_name(self.grid.depots[k]) for k in sorted(self.grid.depots)]
            others = [d for d in depots if d != current.args[1]]
            add.append(Atom("dest", (p, others[int(rng.integers(len(others)))])))
            remove.append(current)
        return state.with_atoms(add=add, remove=remove)

    def _carried(self, state: State) -> str | None:
        for atom in state.atoms_with("in"):
            return atom.args[0]
        return None

    def _pickup(self, state: State, taxi_loc: str, reward: float) -> tuple[State, float]:
        if self._carried(state) is not None:
            return state, reward + self.cfg.illegal_reward
        waiting = sorted(
            (
                a.args[0]
                for a in state.atoms_with("at")
                if a.args[1] == taxi_loc
                and a.args[0] != TAXI
                and not state.holds(Atom("delivered", (a.args[0],)))
            ),
            key=passenger_order,
        )
        if not waiting:
            return state, reward + self.cfg.illegal_reward
        p = waiting[0]
        next_state = state.with_atoms(
            add=[Atom("in", (p, TAXI))], remove=[Atom("at", (p, taxi_loc))]
        )
        return next_state, reward + self.cfg.pickup_reward

    def _dropoff(self, state: State, taxi_loc: str, reward: float) -> tuple[State, float]:
        p = self._carried(state)
        if p is None or not state.holds(Atom("dest", (p, taxi_loc))):
            return state, reward + self.cfg.illegal_reward
        next_state = state.with_atoms(
            add=[Atom("delivered", (p,)), Atom("at", (p, taxi_loc))],
            remove=[Atom("in", (p, TAXI))],
        )
        return next_state, reward + self.cfg.drop_reward
