"""Gold Miner (``goldminer/domain.rddl``): the map generator, the operators and the plan.

The maps are those of the PDDL generator (``gold-miner-generator.cpp``, A. Fern): the robot and the
supply of laser and bombs in the first column, soft or hard rock with equal chance on every other
cell, a random path of soft rock from the first column to the gold in the last one.

Operators, all with an object as argument. The plan is the strategy of the generator's README:

  get(X)     hold the tool X, the laser or a bomb
  reach(G)   with the laser, stand next to the gold's cell (digging through the rocks between)
  mine(G)    hold the gold G: blast the rock around it with the bomb, step in, pick it up

The task: get(laser), reach(G), get(bomb), mine(G). The laser destroys gold, so the last rock is
left to the bomb. Gold that is destroyed ends any operator as a broken precondition does.
"""

from __future__ import annotations

import heapq
import random
from dataclasses import replace
from functools import lru_cache

from reprel.core.atoms import Atom, Literal, Obj
from reprel.core.state import State
from reprel.planning.htn_gtpyhop import GTPyhopPlanner, Task
from reprel.planning.operators import Goal, OperatorSpec

AGENT, LASER, BOMB, GOLD = "agent", "laser_0", "bomb_0", "gold_0"
TOOLS = (LASER, BOMB)
MOVES = {"north": (-1, 0), "south": (1, 0), "west": (0, -1), "east": (0, 1)}
PREDICATES = {
    "at": ("object", "location"), "holding": ("object",), "laser": ("tool",), "bomb": ("tool",),
    "soft_rock": ("location",), "hard_rock": ("location",)}
STATIC = frozenset({"laser", "bomb"})
Cell = tuple[int, int]


def kind(name: str) -> str:
    return "gold" if name.startswith("gold") else "tool"


def loc(c: Cell) -> str:
    return f"l_{c[0]}_{c[1]}"


def cell(name: str) -> Cell:
    _, a, b = name.split("_")
    return int(a), int(b)


def beside(c: Cell) -> list[Cell]:
    return [(c[0] + u, c[1] + v) for u, v in MOVES.values()]


def _lits(*texts: str) -> tuple[Literal, ...]:
    return tuple(Literal.parse(t) for t in texts)


# connected(L,C) is a relation of the map, not an atom of the states: ``ended`` reads it
OPERATORS = {o.name: o for o in (
    OperatorSpec("get", (("X", "tool"),), _lits("at(X,C)", "not holding(X)"),
                 (Atom.parse("holding(X)"),), (), _lits("holding(X)")),
    OperatorSpec("reach", (("G", "gold"),),
                 _lits("at(G,C)", "holding(T)", "laser(T)", "connected(L,C)"),
                 (Atom.parse("at(agent,L)"),), (),
                 _lits("at(agent,L)", "at(G,C)", "connected(L,C)")),
    OperatorSpec("mine", (("G", "gold"),), _lits("at(G,C)"), (Atom.parse("holding(G)"),),
                 (Atom.parse("at(G,C)"),), _lits("holding(G)")),
)}


def place(s: State, x: str) -> Cell | None:
    return next((cell(a.args[1]) for a in s.atoms_with("at") if a.args[0] == x), None)


def held(s: State) -> str | None:
    return next((a.args[0] for a in s.atoms_with("holding")), None)


def ended(op: str, s: State, b: dict[str, str]) -> bool | None:
    """True if ``op``'s termination holds in ``s``, False if its precondition is broken, the gold is
    destroyed, or the robot took the gold during get(X) (it cannot put the gold down, so it can
    never hold X), None if it goes on."""
    x = held(s)
    if op != "reach" and x == next(iter(b.values())):
        return True
    gold = place(s, GOLD)
    if gold is None or (op == "reach" and x != LASER):
        return False
    return True if op == "reach" and place(s, AGENT) in beside(gold) else None


# ------------------------------------------------------------------------------------- maps
def layout(rows: int, cols: int, seed: int) -> tuple[State, Cell]:
    """(the map without the robot, the robot's cell) as the PDDL generator draws them."""
    rng = random.Random(f"{rows}x{cols}:{seed}")
    robot, supply = rng.sample(range(rows), 2)
    rock = {(r, c): rng.choice(("soft_rock", "hard_rock")) for r in range(rows)
            for c in range(1, cols)}
    gold = r, c = rng.randrange(rows), cols - 1
    rock[gold] = "soft_rock"
    move = rng.choice(("up", "left", "down"))
    while c > 1:  # a path of soft rock back to the first column
        if move == "left":
            for _ in range(min(2, c - 1)):
                c -= 1
                rock[r, c] = "soft_rock"
            move = rng.choice(("up", "left", "down"))
            continue
        d = -1 if move == "up" else 1
        for _ in range(rng.randrange(r + 1 if d < 0 else rows - r) + 1):
            if 0 <= r + d < rows:
                r += d
                rock[r, c] = "soft_rock"
        move = rng.choice((move, "left"))
    atoms = {Atom("at", (x, loc((supply, 0)))) for x in TOOLS}
    atoms |= {Atom("at", (GOLD, loc(gold))), Atom("laser", (LASER,)), Atom("bomb", (BOMB,))}
    atoms |= {Atom(p, (loc(x),)) for x, p in rock.items()}
    objects = {Obj(AGENT, "agent"), *(Obj(x, kind(x)) for x in (*TOOLS, GOLD)),
               *(Obj(d, "dir") for d in MOVES),
               *(Obj(loc((i, j)), "location") for i in range(rows) for j in range(cols))}
    return State(frozenset(atoms), frozenset(objects)), (robot, 0)


# ---------------------------------------------------------------- scoring: fewest steps (A*)
@lru_cache(maxsize=200_000)
def _digging(rocks: frozenset[Cell], cells: frozenset[Cell], targets: frozenset[Cell]
             ) -> dict[Cell, int]:
    """Steps from every cell to ``targets`` if entering a rock's cell takes two actions."""
    dist = dict.fromkeys(targets, 0)
    queue = [(0, c) for c in targets]
    while queue:
        d, c = heapq.heappop(queue)
        if d > dist[c]:
            continue
        d += 2 if c in rocks else 1
        for n in beside(c):
            if n in cells and d < dist.get(n, 10**9):
                dist[n] = d
                heapq.heappush(queue, (d, n))
    return dist


def bound(op: str, s: State, b: dict[str, str]) -> int:
    """Lower bound on the steps to finish: a rock costs an action even if its tool is not at hand.
    Used only to count the fewest steps with which rollouts are scored."""
    cells = frozenset(cell(x) for x in s.objects_of_type("location"))
    rocks = frozenset(cell(a.args[0]) for p in ("soft_rock", "hard_rock") for a in s.atoms_with(p))
    goal = place(s, next(iter(b.values())))
    me, laser = place(s, AGENT), held(s) == LASER
    if op == "reach":
        return _digging(rocks, cells, frozenset(c for c in beside(goal) if c in cells))[me]
    return _digging(rocks, cells, frozenset({goal}))[me] + 1 + laser


# ------------------------------------------------------------------------------------- plan
def _mine_gold(state: State, goal: Goal) -> list[Task] | None:
    gold = place(state, GOLD)
    x = held(state)
    if x == GOLD:
        return []
    if gold is None:
        return None
    todo = [("get", LASER), ("reach", GOLD), ("get", BOMB), ("mine", GOLD)]
    if x == BOMB:
        return todo[3:]
    if place(state, AGENT) in beside(gold):
        return todo[2:]
    return todo[1:] if x == LASER else todo


def connected(s: State) -> list[Atom]:
    """The cells next to the gold, which the plan's reach(G) asks for."""
    gold = place(s, GOLD)
    cells = set(s.objects_of_type("location"))
    return [Atom("connected", (loc(c), loc(gold))) for c in beside(gold) if loc(c) in cells
            ] if gold else []


def make_goldminer_planner(terminal_reward: float = 1.0) -> GTPyhopPlanner:
    return GTPyhopPlanner(
        tuple(replace(o, terminal_reward=terminal_reward) for o in OPERATORS.values()),
        {"get_gold": [_mine_gold]}, root_task=lambda goal: [("get_gold", goal)],
        signature=PREDICATES, name="goldminer")
