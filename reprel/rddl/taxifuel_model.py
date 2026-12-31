"""Taxi with fuel (``taxifuel/domain.rddl``): the maps, the operators and the plan.

After Dietterich (2000, Section 6): a move uses one unit of fuel, a filling station fills the tank,
and a taxi without fuel ends the task. The rest is our Taxi: wall cells, a depot in each corner, two
passengers, one in the taxi at a time. Two changes:

* the task ends as soon as the taxi can no longer drive to the station, instead of when the tank is
  empty. So pickup(P) cannot end in a state from which drop(P) is lost;
* pickup(P) and drop(P) include refueling. Dietterich has a subtask Refuel. There the amount of fuel
  matters only to the planner, here it matters to the abstraction of each operator.
"""

from __future__ import annotations

import random
from functools import lru_cache

from reprel.core.atoms import Atom, Literal, Obj
from reprel.core.state import State
from reprel.planning.operators import OperatorInstance, OperatorSpec

AGENT, TANK = "agent", 12  # the tank of every training map
MOVES = {"north": (-1, 0), "south": (1, 0), "west": (0, -1), "east": (0, 1)}
PREDICATES = {
    "at": ("object", "location"), "dest": ("passenger", "location"), "carried": ("passenger",),
    "delivered": ("passenger",), "station": ("location",), "fuel": ("level",), "tank": ("level",)}
STATIC = frozenset({"dest", "station", "tank"})
Cell = tuple[int, int]


def loc(c: Cell) -> str:
    return f"l_{c[0]}_{c[1]}"


def cell(name: str) -> Cell:
    _, a, b = name.split("_")
    return int(a), int(b)


def _lits(*texts: str) -> tuple[Literal, ...]:
    return tuple(Literal.parse(t) for t in texts)


OPERATORS = {o.name: o for o in (
    OperatorSpec("pickup", (("P", "passenger"),),
                 _lits("at(P,L)", "not carried(Q)", "not delivered(P)"),
                 (Atom.parse("carried(P)"),), (Atom.parse("at(P,L)"),), _lits("carried(P)")),
    OperatorSpec("drop", (("P", "passenger"),), _lits("carried(P)", "dest(P,L)"),
                 (Atom.parse("delivered(P)"),), (Atom.parse("carried(P)"),),
                 _lits("delivered(P)")),
)}


def plan(s: State) -> list[OperatorInstance]:
    """Finish the passenger in the taxi, then the others in the order of their names."""
    inside = {a.args[0] for a in s.atoms_with("carried")}
    done = {a.args[0] for a in s.atoms_with("delivered")}
    todo = sorted(set(s.objects_of_type("passenger")) - done - inside)
    return [OPERATORS["drop"].instantiate((p,)) for p in inside] + [
        OPERATORS[o].instantiate((p,)) for p in todo for o in ("pickup", "drop")]


# ------------------------------------------------------------------------------- fuel, distances
def level(s: State, pred: str) -> int:
    return int(next(iter(s.atoms_with(pred))).args[0][1:])


@lru_cache(None)
def steps(cells: frozenset[Cell], start: Cell) -> dict[Cell, int]:
    n, todo = {start: 0}, [start]
    for r, c in todo:
        for u, v in MOVES.values():
            x = (r + u, c + v)
            if x in cells and x not in n:
                n[x] = n[r, c] + 1
                todo.append(x)
    return n


@lru_cache(None)
def _home(objects: frozenset[Obj], station: str) -> dict[Cell, int]:
    return steps(frozenset(cell(o.name) for o in objects if o.type == "location"), cell(station))


def home(s: State) -> dict[Cell, int]:
    """Cell -> steps to the station."""
    return _home(s.objects, next(iter(s.atoms_with("station"))).args[0])


def lost(s: State) -> bool:
    """The taxi can no longer drive to the station."""
    me = next(a.args[1] for a in s.atoms_with("at") if a.args[0] == AGENT)
    return level(s, "fuel") < home(s)[cell(me)]


# ------------------------------------------------------------------------------------- maps
def layout(n: int, seed: int, tank: int | None = TANK,
           passengers: int = 2, places: int = 4) -> State:
    """An n x n map without the taxi and with a full tank. The passengers wait at, and want to go to,
    ``places`` depots: the corners and random cells. 8 of 36 cells are walls, as in the plain
    Taxi's maps; the station is on a random cell from which one tank is enough to every depot and
    back. ``tank`` None: the smallest such tank plus 0 to 50%, drawn at random."""
    rng = random.Random(f"{n}:{places}:{passengers}:{seed}:fuel")
    corners = [(0, 0), (0, n - 1), (n - 1, 0), (n - 1, n - 1)]
    inner = [(r, c) for r in range(n) for c in range(n) if (r, c) not in corners]
    while True:
        walls = set(rng.sample(inner, round(n * n * 8 / 36)))
        rest = [c for c in inner if c not in walls]
        station, *more = rng.sample(rest, places - 3)
        depots, free = corners + more, frozenset(corners + rest)
        far = steps(free, station)
        need = 2 * max(far.get(c, n * n) for c in depots)
        if len(far) == len(free) and (tank is None or need <= tank):
            break
    size = tank or need + rng.randrange(need // 2 + 1)
    names = [f"p{k + 1}" for k in range(passengers)]
    atoms = {Atom("station", (loc(station),)), Atom("fuel", (f"f{size}",)),
             Atom("tank", (f"f{size}",))}
    for p in names:
        a, b = rng.sample(depots, 2)
        atoms |= {Atom("at", (p, loc(a))), Atom("dest", (p, loc(b)))}
    objects = {Obj(AGENT, "agent"), *(Obj(loc(c), "location") for c in free),
               *(Obj(p, "passenger") for p in names), *(Obj(d, "dir") for d in MOVES),
               *(Obj(f"f{k}", "level") for k in range(size + 1))}
    return State(frozenset(atoms), frozenset(objects))


def place(s: State, c: Cell, fuel: int) -> State:
    """The taxi on cell ``c`` with ``fuel`` units."""
    return s.with_atoms(add=[Atom("at", (AGENT, loc(c))), Atom("fuel", (f"f{fuel}",))],
                        remove=[a for a in s.atoms_with("fuel") if a.args[0] != f"f{fuel}"])
