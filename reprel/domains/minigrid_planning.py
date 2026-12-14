"""HTN model of the MiniGrid tasks: ``pickup(X)``, ``unlock(D)``, ``open(D)``, ``drop(X)``.

Plan for "pick up the target T": if a door is locked, fetch its key (dropping whatever is
held first), unlock the door, drop the key, then pick up T. Walking, turning, and opening
the closed doors on the way are left to the learners (``open(D)`` is there for plans that
need a door opened on its own). Operators are subtasks for the RL agents, as in Box World.
"""

from __future__ import annotations

from dataclasses import replace

from reprel.core.atoms import Atom, Literal
from reprel.core.state import State
from reprel.planning.htn_gtpyhop import GTPyhopPlanner, Method, Task
from reprel.planning.operators import Goal, OperatorSpec

from .minigrid_domain import MiniGridDomain


def _lits(*texts: str) -> tuple[Literal, ...]:
    return tuple(Literal.parse(t) for t in texts)


def _atoms(*texts: str) -> tuple[Atom, ...]:
    return tuple(Atom.parse(t) for t in texts)


PICKUP = OperatorSpec(
    name="pickup",
    params=(("X", "item"),),
    preconditions=_lits("at(X,L)", "not carrying(Y)"),
    add=_atoms("carrying(X)"),
    delete=_atoms("at(X,L)"),
    termination=_lits("carrying(X)"),
)

# MiniGrid opens a locked door only for a held key of the door's colour.
UNLOCK = OperatorSpec(
    name="unlock",
    params=(("D", "door"),),
    preconditions=_lits("locked(D)", "color(D,C)", "carrying(K)", "shape(K,key)", "color(K,C)"),
    add=_atoms("open(D)"),
    delete=_atoms("locked(D)"),
    termination=_lits("open(D)"),
)

OPEN = OperatorSpec(
    name="open",
    params=(("D", "door"),),
    preconditions=_lits("at(D,L)", "not open(D)", "not locked(D)"),
    add=_atoms("open(D)"),
    delete=(),
    termination=_lits("open(D)"),
)

# Where the object lands is the learner's choice, so the planner-level effect only frees
# the hand.
DROP = OperatorSpec(
    name="drop",
    params=(("X", "item"),),
    preconditions=_lits("carrying(X)"),
    add=(),
    delete=_atoms("carrying(X)"),
    termination=_lits("not carrying(X)"),
)

MINIGRID_OPERATORS: tuple[OperatorSpec, ...] = (PICKUP, UNLOCK, OPEN, DROP)


def _held(state: State) -> str | None:
    return next((a.args[0] for a in state.atoms_with("carrying")), None)


def _key_for(state: State, door: str) -> str | None:
    colour = MiniGridDomain.colour(state, door)
    keys = sorted(
        o.name
        for o in state.objects
        if state.holds(Atom("shape", (o.name, "key")))
        and state.holds(Atom("color", (o.name, colour)))
    )
    return keys[0] if keys else None


def m_achieve(state: State, goal: Goal) -> list[Task] | None:
    target = MiniGridDomain.target(state)
    return [("get", target)]


def m_get(state: State, target: str) -> list[Task] | None:
    """Hold ``target``: unlock the locked door first (with its key), then pick it up."""
    held = _held(state)
    if held == target:
        return []
    locked = sorted(a.args[0] for a in state.atoms_with("locked"))
    if locked:
        door = locked[0]
        key = _key_for(state, door)
        if key is None:
            return None
        tasks: list[Task] = []
        if held is not None and held != key:
            tasks.append(("drop", held))
        if held != key:
            tasks.append(("pickup", key))
        return [*tasks, ("unlock", door), ("get", target)]
    if held is not None:
        return [("drop", held), ("pickup", target)]
    return [("pickup", target)]


MINIGRID_METHODS: dict[str, list[Method]] = {"achieve": [m_achieve], "get": [m_get]}


def make_minigrid_planner(terminal_reward: float = 1.0) -> GTPyhopPlanner:
    operators = tuple(replace(op, terminal_reward=terminal_reward) for op in MINIGRID_OPERATORS)
    return GTPyhopPlanner(
        operators,
        MINIGRID_METHODS,
        root_task=lambda goal: [("achieve", goal)],
        signature=MiniGridDomain.predicates,
        name="minigrid",
    )
