"""Small made-up domains with known answers, used to test the domain-free core.

``Switches``: one grounded action per object; a hidden variable that matters is planted.
``Grabber``: one ungrounded action that takes the lowest-numbered item in reach.
``Noisy``: ``Switches`` with a random transition, which exact checks must refuse.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, ClassVar

import numpy as np

from reprel.core.atoms import Atom, Literal, Obj
from reprel.core.domain import Action, Domain, Transition
from reprel.core.state import State
from reprel.planning.operators import Goal, OperatorInstance, OperatorSpec
from reprel.planning.planner import Planner


def _lits(*texts: str) -> tuple[Literal, ...]:
    return tuple(Literal.parse(t) for t in texts)


def _atoms(*texts: str) -> tuple[Atom, ...]:
    return tuple(Atom.parse(t) for t in texts)


def index_of(name: str) -> int:
    return int(name[1:])


# ---------------------------------------------------------------------------- Switches
@dataclass(frozen=True)
class SwitchesConfig:
    n: int = 3
    max_steps: int = 50
    step_reward: float = -1.0


class Switches(Domain):
    """``flip_<s>`` toggles ``on(s)`` unless the switch is blocked; ``dust_<s>`` toggles ``dusty``.

    Planted answer for ``turn_on(S)``: ``on(S)`` and ``locked(S)`` matter, ``dusty(S)`` and
    everything about other switches do not.
    """

    name: ClassVar[str] = "switches"
    types: ClassVar[dict[str, str | None]] = {"switch": None}
    predicates: ClassVar[dict[str, tuple[str, ...]]] = {
        "on": ("switch",),
        "locked": ("switch",),
        "dusty": ("switch",),
    }
    actions: ClassVar[tuple[Action, ...]] = (
        "noop", "flip_s1", "flip_s2", "flip_s3", "dust_s1", "dust_s2", "dust_s3",
    )  # fmt: skip
    random_bits: ClassVar[tuple[tuple[str, float], ...]] = (("locked", 0.3), ("dusty", 0.5))

    def __init__(self, config: SwitchesConfig | None = None, **overrides: Any) -> None:
        self.cfg = replace(config or SwitchesConfig(), **overrides)
        if not 1 <= self.cfg.n <= 3:
            raise ValueError("n must be 1, 2 or 3")
        self.max_steps = self.cfg.max_steps
        self.switches = tuple(f"s{i}" for i in range(1, self.cfg.n + 1))
        self._objects = frozenset(Obj(s, "switch") for s in self.switches)

    def reset(self, rng: np.random.Generator) -> State:
        atoms: set[Atom] = set()
        for s in self.switches:
            for pred, prob in self.random_bits:
                if rng.random() < prob:
                    atoms.add(Atom(pred, (s,)))
        return self.close(State(frozenset(atoms), self._objects))

    def close(self, state: State) -> State:
        """Hook for variants that maintain an invariant between predicates."""
        return state

    def blocked(self, state: State, s: str) -> bool:
        return state.holds(Atom("locked", (s,)))

    def step(self, state: State, action: Action, rng: np.random.Generator) -> Transition:
        self.validate_action(action)
        next_state = state
        kind, _, target = action.partition("_")
        if target in self.switches:
            if kind == "flip" and not self.blocked(state, target):
                next_state = _toggle(state, Atom("on", (target,)))
            elif kind == "dust":
                next_state = _toggle(state, Atom("dusty", (target,)))
        done = self.is_success(next_state)
        return Transition(next_state, self.cfg.step_reward, done, {"success": done})

    def goal(self, state: State) -> Goal:
        return frozenset(Literal(Atom("on", (s,))) for s in self.switches)

    def is_success(self, state: State) -> bool:
        return all(state.holds(Atom("on", (s,))) for s in self.switches)


class SwitchesJoint(Switches):
    """A switch is blocked only when it is both locked and jammed (a joint cause)."""

    name: ClassVar[str] = "switches_joint"
    predicates: ClassVar[dict[str, tuple[str, ...]]] = {
        **Switches.predicates,
        "jammed": ("switch",),
    }
    random_bits: ClassVar[tuple[tuple[str, float], ...]] = (
        ("locked", 0.5), ("jammed", 0.5), ("dusty", 0.5),
    )  # fmt: skip

    def blocked(self, state: State, s: str) -> bool:
        return state.holds(Atom("locked", (s,))) and state.holds(Atom("jammed", (s,)))


class SwitchesMirror(Switches):
    """``sealed(s)`` always equals ``locked(s)``: two interchangeable variables."""

    name: ClassVar[str] = "switches_mirror"
    predicates: ClassVar[dict[str, tuple[str, ...]]] = {
        **Switches.predicates,
        "sealed": ("switch",),
    }

    def close(self, state: State) -> State:
        keep = {a for a in state.atoms if a.pred != "sealed"}
        keep |= {Atom("sealed", a.args) for a in keep if a.pred == "locked"}
        return State(frozenset(keep), state.objects)


class Noisy(Switches):
    """``flip`` succeeds with probability one half."""

    name: ClassVar[str] = "noisy"

    def step(self, state: State, action: Action, rng: np.random.Generator) -> Transition:
        if action.startswith("flip") and rng.random() < 0.5:
            action = "noop"
        return super().step(state, action, rng)


def _toggle(state: State, atom: Atom) -> State:
    if state.holds(atom):
        return state.with_atoms(remove=[atom])
    return state.with_atoms(add=[atom])


TURN_ON = OperatorSpec(
    name="turn_on",
    params=(("S", "switch"),),
    preconditions=_lits("not on(S)"),
    add=_atoms("on(S)"),
    delete=(),
    termination=_lits("on(S)"),
    terminal_reward=10.0,
)


class SwitchesPlanner(Planner):
    """Turn on the switches that are off, in index order."""

    operators: tuple[OperatorSpec, ...] = (TURN_ON,)

    def __init__(self, terminal_reward: float = 10.0) -> None:
        self.spec = replace(TURN_ON, terminal_reward=terminal_reward)
        self.operators = (self.spec,)

    def plan(self, state: State, goal: Goal) -> list[OperatorInstance]:
        off = sorted(
            (lit.atom.args[0] for lit in goal if not state.holds(lit.atom)), key=index_of
        )
        return [self.spec.instantiate((s,)) for s in off]


# ----------------------------------------------------------------------------- Grabber
HAND = "hand"
MARKER = "m1"
BIN = "x0"
POSITIONS = tuple(f"x{i}" for i in range(5))


@dataclass(frozen=True)
class GrabberConfig:
    n_items: int = 2
    max_steps: int = 60
    step_reward: float = -1.0
    grab_reward: float = 5.0
    store_reward: float = 10.0
    illegal_reward: float = -2.0
    distinct: bool = False

    def __post_init__(self) -> None:
        if not 1 <= self.n_items <= 4:
            raise ValueError("n_items must be between 1 and 4")


class Grabber(Domain):
    """A hand on a line of five positions. ``grab`` takes the lowest-numbered item under the
    hand, whichever item the current subtask is about; ``release`` stores the held item at
    the bin. ``at`` is typed ``(object, pos)``: it changes for the hand and for items and
    never for the marker.
    """

    name: ClassVar[str] = "grabber"
    types: ClassVar[dict[str, str | None]] = {
        "hand": None,
        "item": None,
        "marker": None,
        "pos": None,
    }
    predicates: ClassVar[dict[str, tuple[str, ...]]] = {
        "at": ("object", "pos"),
        "held": ("item",),
        "stored": ("item",),
    }
    actions: ClassVar[tuple[Action, ...]] = ("left", "right", "grab", "release")

    def __init__(self, config: GrabberConfig | None = None, **overrides: Any) -> None:
        self.cfg = replace(config or GrabberConfig(), **overrides)
        self.max_steps = self.cfg.max_steps
        self.items = tuple(f"i{k}" for k in range(1, self.cfg.n_items + 1))
        objects = {Obj(HAND, "hand"), Obj(MARKER, "marker")}
        objects |= {Obj(p, "pos") for p in POSITIONS}
        objects |= {Obj(i, "item") for i in self.items}
        self._objects = frozenset(objects)

    def reset(self, rng: np.random.Generator) -> State:
        atoms = {Atom("at", (MARKER, POSITIONS[-1]))}
        atoms.add(Atom("at", (HAND, POSITIONS[int(rng.integers(len(POSITIONS)))])))
        spots = POSITIONS[1:]
        if self.cfg.distinct:
            picks = [int(k) for k in rng.choice(len(spots), size=len(self.items), replace=False)]
        else:
            picks = [int(rng.integers(len(spots))) for _ in self.items]
        for item, k in zip(self.items, picks, strict=True):
            atoms.add(Atom("at", (item, spots[k])))
        return State(frozenset(atoms), self._objects)

    def step(self, state: State, action: Action, rng: np.random.Generator) -> Transition:
        self.validate_action(action)
        here = hand_position(state)
        reward = self.cfg.step_reward
        next_state = state
        if action in ("left", "right"):
            k = POSITIONS.index(here) + (-1 if action == "left" else 1)
            if 0 <= k < len(POSITIONS):
                next_state = state.with_atoms(
                    add=[Atom("at", (HAND, POSITIONS[k]))], remove=[Atom("at", (HAND, here))]
                )
        elif action == "grab":
            under = sorted(
                (a.args[0] for a in state.atoms_with("at") if a.args[1] == here
                 and a.args[0] in self.items),
                key=index_of,
            )
            if state.atoms_with("held") or not under:
                reward += self.cfg.illegal_reward
            else:
                next_state = state.with_atoms(
                    add=[Atom("held", (under[0],))], remove=[Atom("at", (under[0], here))]
                )
                reward += self.cfg.grab_reward
        else:
            held = sorted(a.args[0] for a in state.atoms_with("held"))
            if held and here == BIN:
                next_state = state.with_atoms(
                    add=[Atom("stored", (held[0],))], remove=[Atom("held", (held[0],))]
                )
                reward += self.cfg.store_reward
            else:
                reward += self.cfg.illegal_reward
        done = self.is_success(next_state)
        return Transition(next_state, reward, done, {"success": done})

    def goal(self, state: State) -> Goal:
        return frozenset(Literal(Atom("stored", (i,))) for i in self.items)

    def is_success(self, state: State) -> bool:
        return all(state.holds(Atom("stored", (i,))) for i in self.items)


def hand_position(state: State) -> str:
    for atom in state.atoms_with("at"):
        if atom.args[0] == HAND:
            return atom.args[1]
    raise ValueError("state has no hand position")


GET = OperatorSpec(
    name="get",
    params=(("X", "item"),),
    preconditions=_lits(f"at({HAND},P0)", "at(X,P)", "not held(Y)"),
    add=_atoms("held(X)", f"at({HAND},P)"),
    delete=_atoms("at(X,P)", f"at({HAND},P0)"),
    termination=_lits("held(X)"),
    terminal_reward=10.0,
)

PUT = OperatorSpec(
    name="put",
    params=(("X", "item"),),
    preconditions=_lits(f"at({HAND},P0)", "held(X)"),
    add=_atoms("stored(X)", f"at({HAND},{BIN})"),
    delete=_atoms("held(X)", f"at({HAND},P0)"),
    termination=_lits("stored(X)"),
    terminal_reward=10.0,
)


class GrabberPlanner(Planner):
    """Store whatever is held, then fetch and store the remaining items in index order."""

    def __init__(self, terminal_reward: float = 10.0) -> None:
        self.get = replace(GET, terminal_reward=terminal_reward)
        self.put = replace(PUT, terminal_reward=terminal_reward)
        self.operators: tuple[OperatorSpec, ...] = (self.get, self.put)

    def plan(self, state: State, goal: Goal) -> list[OperatorInstance]:
        plan: list[OperatorInstance] = []
        held = sorted(a.args[0] for a in state.atoms_with("held"))
        for item in held:
            plan.append(self.put.instantiate((item,)))
        pending = sorted(
            (lit.atom.args[0] for lit in goal
             if not state.holds(lit.atom) and lit.atom.args[0] not in held),
            key=index_of,
        )
        for item in pending:
            plan += [self.get.instantiate((item,)), self.put.instantiate((item,))]
        return plan


# A correct hand-written DBN for turn_on(S) in Switches: Next node -> Now parents.
SWITCHES_DBN: dict[str, list[str]] = {
    "on(S)": ["on(S)", "locked(S)", "action"],
    "locked(S)": ["locked(S)"],
    "dusty(S)": ["dusty(S)", "action"],
    "on(Q)": ["on(Q)", "locked(Q)", "action"],
    "locked(Q)": ["locked(Q)"],
    "dusty(Q)": ["dusty(Q)", "action"],
    "reward": ["on(S)", "locked(S)", "action"],
    "terminated": ["on(S)", "locked(S)", "action"],
}
