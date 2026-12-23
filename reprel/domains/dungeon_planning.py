"""HTN model of Dungeon World: ``attack_enemy(E)`` and ``get_key_in_door(K)``.

The operators are MaRePReL's ``attackEnemy`` and ``getKeyInDoor`` for one agent. The planner
deals with the enemies nearest-first (Manhattan distance from the agent): kill it, then put its
key in the door. Walking, facing, defending and picking the key up are left to the learners.
"""

from __future__ import annotations

from dataclasses import replace

from reprel.core.atoms import Atom, Literal
from reprel.core.state import State
from reprel.planning.htn_gtpyhop import GTPyhopPlanner, Method, Task
from reprel.planning.operators import Goal, OperatorSpec

from .dungeon import AGENT, DungeonDomain, cell_of, key_name


def _lits(*texts: str) -> tuple[Literal, ...]:
    return tuple(Literal.parse(t) for t in texts)


def _atoms(*texts: str) -> tuple[Atom, ...]:
    return tuple(Atom.parse(t) for t in texts)


ATTACK_ENEMY = OperatorSpec(
    name="attack_enemy",
    params=(("E", "enemy"),),
    preconditions=_lits("at(E,L)", "key_of(K,E)", "not dead(E)"),
    add=_atoms("dead(E)", "at(K,L)"),
    delete=_atoms("at(E,L)"),
    termination=_lits("dead(E)"),
)

GET_KEY_IN_DOOR = OperatorSpec(
    name="get_key_in_door",
    params=(("K", "key"),),
    preconditions=_lits("key_of(K,E)", "dead(E)", "not in_door(K)"),
    add=_atoms("in_door(K)"),
    delete=_atoms("holding(K)"),
    termination=_lits("in_door(K)"),
)

DUNGEON_OPERATORS: tuple[OperatorSpec, ...] = (ATTACK_ENEMY, GET_KEY_IN_DOOR)


def _distance(state: State, obj: str) -> int:
    r0, c0 = cell_of(DungeonDomain.where(state, AGENT) or "")
    cell = DungeonDomain.where(state, obj)
    if cell is None:  # a held key
        return 0
    r, c = cell_of(cell)
    return abs(r - r0) + abs(c - c0)


def m_achieve(state: State, goal: Goal) -> list[Task] | None:
    keys_left = [
        a.args[0]
        for a in state.atoms_with("key_of")
        if not state.holds(Atom("in_door", (a.args[0],)))
    ]
    if not keys_left:
        return []
    # Finish a key whose enemy is dead before starting on a live one.
    dead = [
        k for k in keys_left if DungeonDomain.where(state, k) or state.holds(Atom("holding", (k,)))
    ]
    if dead:
        k = min(dead, key=lambda k: (_distance(state, k), k))
        return [("get_key_in_door", k), ("achieve", goal)]
    enemies = [a.args[1] for a in state.atoms_with("key_of") if a.args[0] in keys_left]
    e = min(enemies, key=lambda e: (_distance(state, e), e))
    return [("attack_enemy", e), ("get_key_in_door", key_name(e)), ("achieve", goal)]


DUNGEON_METHODS: dict[str, list[Method]] = {"achieve": [m_achieve]}


def make_dungeon_planner(terminal_reward: float = 1.0) -> GTPyhopPlanner:
    operators = tuple(replace(op, terminal_reward=terminal_reward) for op in DUNGEON_OPERATORS)
    return GTPyhopPlanner(
        operators,
        DUNGEON_METHODS,
        root_task=lambda goal: [("achieve", goal)],
        signature=DungeonDomain.predicates,
        name="dungeon",
    )
