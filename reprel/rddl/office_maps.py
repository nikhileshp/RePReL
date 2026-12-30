"""Office maps of any number of rooms, drawn by the rules of the original 12 x 9 map.

A room has 3 x 3 cells. Two neighboring rooms can have one door, in the middle of their wall. The
original map has 12 rooms, 17 walls between rooms, 12 doors and 6 plants, each in the middle of a
room. Here the doors are a random spanning tree of the rooms, so that every room can be reached, and
every other wall has a door with probability 1/6 (the original: 11 doors would do, 1 of the 6 other
walls has one). Half of the rooms, drawn at random, have a plant in the middle.
"""

from __future__ import annotations

import numpy as np

from reprel.core.atoms import Atom, Obj
from reprel.core.state import State
from reprel.domains import office as of

ROOM, EXTRA_DOOR = 3, 1 / 6
Cell = tuple[int, int]


def layout(rooms: tuple[int, int], items: tuple[str, ...], seed: int) -> State:
    """A map of ``rooms`` = (across, up) with ``items`` and the office on random cells without a
    plant (coffee on two cells, as in the original), and the agent not placed."""
    w, h = rooms
    rng = np.random.default_rng([w, h, seed])
    links = [((x, y), (x + 1, y)) for x in range(w - 1) for y in range(h)]
    links += [((x, y), (x, y + 1)) for x in range(w) for y in range(h - 1)]
    group = {(x, y): (x, y) for x in range(w) for y in range(h)}
    doors = set()
    for k in rng.permutation(len(links)):
        a, b = (group[r] for r in links[k])
        if a != b:
            group = {r: a if g == b else g for r, g in group.items()}
        if a != b or rng.random() < EXTRA_DOOR:
            doors.add(links[k])
    cells = [(x, y) for x in range(w * ROOM) for y in range(h * ROOM)]
    room = sorted(group)
    plants = {(ROOM * room[k][0] + 1, ROOM * room[k][1] + 1)
              for k in rng.choice(len(room), len(room) // 2, replace=False)}

    def wall(c: Cell, d: str) -> bool:
        u, v = of.DIRECTIONS[d]
        n = (c[0] + u, c[1] + v)
        if n not in inside:
            return True
        r, q = ((x // ROOM, y // ROOM) for x, y in (c, n))
        if r == q:
            return False
        along = c[1] if u else c[0]
        return along % ROOM != 1 or tuple(sorted((r, q))) not in doors

    inside = set(cells)
    atoms = {Atom("wall", (of.loc_name(c), d)) for c in cells for d in of.DIRECTIONS if wall(c, d)}
    atoms |= {Atom("plant", (of.loc_name(c),)) for c in plants}
    free = [c for c in cells if c not in plants]
    names = [i for i in (*items, "office") for _ in range(2 if i == "coffee" else 1)]
    at = [of.loc_name(free[k]) for k in rng.choice(len(free), len(names), replace=False)]
    atoms |= {Atom("at", x) for x in zip(names, at, strict=True)}
    atoms.add(Atom("office", (at[-1],)))
    objects = {Obj(of.AGENT, "agent"), *(Obj(d, "dir") for d in of.DIRECTIONS),
               *(Obj(of.loc_name(c), "location") for c in cells),
               *(Obj(i, "item") for i in (*items, "office"))}
    return State(frozenset(atoms), frozenset(objects))
