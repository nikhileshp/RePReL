"""A 3-cell corridor used by the structure-learning tests.

Cells c0 - c1 - c2 (type cell), one agent ``a`` (singleton type agent), one key ``k``
(singleton type key) at some cell or held, a wall east of c2 and west of c0.
Actions: move(east), move(west), pick. Rewards: -1 per step, -3 for bumping a wall,
+4 when the key is picked.
"""

from __future__ import annotations

from reprel.core.atoms import Atom, Obj
from reprel.core.state import State
from reprel.logging.transitions import TransitionRecord

CELLS = ("c0", "c1", "c2")
SIGNATURE: dict[str, tuple[str, ...]] = {
    "at": ("object", "cell"),
    "wall": ("cell", "dir"),
    "hold": ("key",),
}
OBJECTS = frozenset(
    [Obj("a", "agent"), Obj("k", "key"), Obj("east", "dir"), Obj("west", "dir")]
    + [Obj(c, "cell") for c in CELLS]
)
STATIC = frozenset([Atom("wall", ("c2", "east")), Atom("wall", ("c0", "west"))])


def chain_state(agent_cell: str, key_cell: str | None) -> State:
    atoms = {Atom("at", ("a", agent_cell))} | STATIC
    if key_cell is None:
        atoms.add(Atom("hold", ("k",)))
    else:
        atoms.add(Atom("at", ("k", key_cell)))
    return State(frozenset(atoms), OBJECTS)


def chain_action_atom(action: str) -> Atom:
    return Atom("move", (action,)) if action in ("east", "west") else Atom(action, ())


def chain_step(state: State, action: str) -> tuple[State, float]:
    cell = next(a.args[1] for a in state.atoms_with("at") if a.args[0] == "a")
    if action in ("east", "west"):
        if state.holds(Atom("wall", (cell, action))):
            return state, -3.0
        i = CELLS.index(cell) + (1 if action == "east" else -1)
        moved = state.with_atoms(
            add=[Atom("at", ("a", CELLS[i]))], remove=[Atom("at", ("a", cell))]
        )
        return moved, -1.0
    if state.holds(Atom("at", ("k", cell))) and not state.holds(Atom("hold", ("k",))):
        picked = state.with_atoms(add=[Atom("hold", ("k",))], remove=[Atom("at", ("k", cell))])
        return picked, 4.0
    return state, -1.0


def chain_records(
    operator: str = "get", args: tuple[str, ...] = ("k",)
) -> list[TransitionRecord]:
    """Every (state, action) pair of the corridor, as logged transitions under one operator."""
    records = []
    t = 0
    for agent_cell in CELLS:
        for key_cell in (*CELLS, None):
            s = chain_state(agent_cell, key_cell)
            for action in ("east", "west", "pick"):
                s2, r = chain_step(s, action)
                records.append(
                    TransitionRecord(0, t, operator, args, s, action, r, False, s2, False)
                )
                t += 1
    return records
