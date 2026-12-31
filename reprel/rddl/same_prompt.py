"""The proposal loop on the shared facts (``same_facts``): cells are names without row and column,
and a distance says only whether it is zero and whether an action lowers it.

    export GRID_SAMPLED=1 PYTHONHASHSEED=0
    python -m reprel.rddl.same_prompt show DOMAIN OP VERSION          # the first prompt
    python -m reprel.rddl.same_prompt run OUT [--ops goldminer/reach] [--runs 0-4] [--jobs 8]

3 rounds of 4 candidates, the refined abstraction in the prompt, scores and counterexamples as in
``prompt_ablation`` (results/studies/same_facts/PLAN.md).
"""

from __future__ import annotations

import argparse
import functools
import json
import multiprocessing as mp
import random
import re
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from reprel.core.state import State

from . import grid_domains as gd
from . import grid_methods as gm
from . import grid_propose as gp
from . import grid_run as gr
from . import prompt_ablation as pa
from . import same_facts as sf
from .prompt_larger import swap
from .taxi_v1_propose import SAFE_BUILTINS

ABSTRACTIONS = Path("results/studies/action_predicates/abstractions.json")
ONE_SIZE = {"dungeon"}  # one training map size: no share of new states
ROUNDS, NEAR, MOST = 3, 2, 10**6
_WAYS = {"north": (-1, 0), "south": (1, 0), "west": (0, -1), "east": (0, 1)}
PLANAR = {"taxi": _WAYS, "boxworld": _WAYS}


# ------------------------------------------------------------------ the state given to the code
class View(dict):
    """The state as a dict; ``graph`` and ``shut`` are for ``dist``, ``fuel`` for ``enough``. In the
    version "both", ``shut`` is for ``dist_around`` only."""

    graph: tuple
    shut: frozenset
    fuel: int | None = None


class Distance:
    """Zero, positive or infinite. The number itself is not given."""

    __slots__ = ("_n",)

    def __init__(self, n: int | None) -> None:
        self._n = n

    zero = property(lambda self: self._n == 0)
    infinite = property(lambda self: self._n is None)

    def __repr__(self) -> str:
        return "zero" if self._n == 0 else "infinite" if self._n is None else "positive"

    def __eq__(self, other: object) -> bool:
        raise TypeError("a distance has only .zero and .infinite; use change() for an action")

    __lt__ = __le__ = __gt__ = __ge__ = __add__ = __sub__ = __int__ = __eq__  # type: ignore
    __hash__ = None  # type: ignore[assignment]


@functools.lru_cache(4096)
def _names(cells: frozenset) -> dict:
    """Cell -> a name that does not show where it is."""
    order = sorted(cells)
    random.Random(len(order)).shuffle(order)
    return {c: f"c{k}" for k, c in enumerate(order)}


@functools.lru_cache(4096)
def _graph(name: str, cells: frozenset, walls: frozenset) -> tuple[dict, dict]:
    """(cell -> direction -> cell, cell -> cells from which one step leads to it). For Taxi and Box
    World (``same_planar``) ``cells`` are (row, column) pairs without the walls."""
    if name in PLANAR:
        call = _names(cells)
        pairs = [(d, c, (c[0] + u, c[1] + v)) for c in sorted(cells)
                 for d, (u, v) in PLANAR[name].items() if (c[0] + u, c[1] + v) in cells]
    else:
        call = _names(frozenset(gd.cell(o.name) for o in cells))
        pairs = sf.neighbors(gd.grid(name), State(walls, cells))
    to: dict = {n: {} for n in call.values()}
    back: dict = {}
    for d, c, n in pairs:
        to[call[c]][d] = call[n]
        back.setdefault(call[n], []).append(call[c])
    return to, back


def _key(dom: str, s: State) -> tuple:
    return (dom, frozenset(o for o in s.objects if o.type == "location"),
            frozenset(s.atoms_with("wall")) | frozenset(
                a for a in s.atoms_with("at") if dom == "dungeon" and a.args[0] == "door"))


@functools.lru_cache(200_000)
def _steps(key: tuple, shut: frozenset, goal: frozenset) -> dict:
    """Cell -> steps to the nearest cell of ``goal``, never leaving a cell of ``shut``."""
    back = _graph(*key)[1]
    n = dict.fromkeys(goal, 0)
    queue = list(goal)
    for c in queue:
        for b in back.get(c, ()):
            if b not in n and b not in shut:
                n[b] = n[c] + 1
                queue.append(b)
    return n


def _cells(x: object) -> frozenset:
    return frozenset() if x is None else frozenset([x] if isinstance(x, str) else x)  # type: ignore


def dist(s: View, start: str | Iterable | None, goal: str | Iterable | None) -> Distance:
    """The fewest steps from a cell of ``start`` to a cell of ``goal``."""
    if not isinstance(s, View):
        raise TypeError("dist: the first argument must be the given state, not one you built")
    n = _steps(s.graph, s.shut, _cells(goal))
    found = [n[c] for c in _cells(start) if c in n]
    return Distance(min(found) if found else None)


def dist_through(s: View, start: str | Iterable | None, goal: str | Iterable | None) -> Distance:
    """``dist`` of the version "through"."""
    if not isinstance(s, View):
        raise TypeError("dist_through: the first argument must be the given state, not one you "
                        "built")
    n = _steps(s.graph, frozenset(), _cells(goal))
    found = [n[c] for c in _cells(start) if c in n]
    return Distance(min(found) if found else None)


def enough(s: View, *stops: str | Iterable | None) -> bool:
    """Whether the fuel covers the steps from the first stop to the second, from there to the third
    and so on."""
    if not isinstance(s, View) or s.fuel is None:
        raise TypeError("enough: the first argument must be the given state, not one you built")
    if len(stops) < 2:
        raise TypeError("enough: give at least two stops, each a cell or a collection of cells")
    legs = [dist(s, a, b)._n for a, b in zip(stops, stops[1:], strict=False)]  # noqa: SLF001
    return None not in legs and s.fuel >= sum(legs)


class Action(dict):
    """The action as a dict; ``after`` is for ``change`` only."""

    after: View


def change(f, s: View, a: Action) -> str:  # noqa: ANN001
    """Whether the action lowers or raises the distance or count f."""
    if not isinstance(s, View) or not hasattr(a, "after"):
        raise TypeError("change: use it only in an action feature, with the given s and a; an "
                        "action or state that you build yourself is not accepted")
    x, y = f(s), f(a.after)
    if isinstance(x, Distance) != isinstance(y, Distance):
        raise TypeError("change: f must always give a distance or always a count")
    far = lambda v: (sf.FAR if v._n is None else v._n) if isinstance(v, Distance) else int(v)  # noqa: E731,SLF001
    return "same" if far(x) == far(y) else "down" if far(y) < far(x) else "up"


def _rename(v, call: dict):  # noqa: ANN001, ANN202
    if isinstance(v, tuple) and v in call:
        return call[v]
    if isinstance(v, dict):
        return {k: _rename(x, call) for k, x in v.items()}
    return [_rename(x, call) for x in v] if isinstance(v, list) else v


VERSION = "through"
OLD_VIEW, OLD_ACTS = gp.view, gp.acts


def view(dom: gd.Grid, s: State) -> View:
    key = _key(dom.name, s)
    call = _names(frozenset(gd.cell(o.name) for o in key[1]))
    old = {k: v for k, v in OLD_VIEW(dom, s).items() if k not in ("window", "rock", "blocked")}
    out = View(_rename(old, call))
    blocked = sf.blocked(dom.name, s)
    solid, _ = sf.walls(dom.name, s)
    out["next"] = _graph(*key)[0]
    out["free"] = frozenset(n for c, n in call.items() if c not in blocked | solid)
    if dom.name == "goldminer":
        for k in ("soft", "hard"):
            out[k] = frozenset(call[gd.cell(a.args[0])] for a in s.atoms_with(f"{k}_rock"))
    if dom.name == "taxifuel":
        out.fuel = out["fuel"]
        del out["free"]  # nothing but walls blocks the taxi
    here = gd.where(s)[gd.AGENT]
    out.graph = key
    out.shut = frozenset(call[c] for c in blocked if c in call and c != here
                         ) if VERSION in ("around", "both") else frozenset()
    return out


def acts(env: gd.Env, m: int, python_names: bool = False) -> list[Action]:
    s = env.members[m][1]
    call = _names(frozenset(gd.cell(o.name) for o in _key(env.dom.name, s)[1]))
    out = []
    for a, (_, _, t) in zip(OLD_ACTS(env, m, python_names), env.rows(m), strict=True):
        b = Action(_rename(a, call))
        b.after = view(env.dom, t)
        out.append(b)
    return out


def compile_fn(code: str):  # noqa: ANN201
    if re.search(r"\._|__", code):
        raise ValueError("names that start with an underscore are not available")
    if re.search(r"""['"]c\d+['"]""", code):
        raise ValueError("a feature must not name a cell")
    env: dict = {"__builtins__": SAFE_BUILTINS, "dist": dist, "change": change, "enough": enough}
    if VERSION == "both":
        del env["dist"]
        env |= {"dist_through": dist_through, "dist_around": dist}
    known = set(env)
    exec(code, env)  # noqa: S102 - proposer code, restricted builtins
    fns = [v for k, v in env.items() if callable(v) and k not in known]
    if len(fns) != 1:
        raise ValueError("code must define exactly one function")
    return fns[0]


def use(version: str) -> None:
    """From now on ``grid_propose`` works on the shared facts."""
    global VERSION
    VERSION = version
    gp.view, gp.acts, gp.compile_fn = view, acts, compile_fn


# ------------------------------------------------------------------ the prompt
_CELLS = ('"next": {cell: {direction: cell}},   # the neighboring cells; no entry where a wall is')
_FREE = '"free": {cells that the agent can enter now}'
_START = "Cells have names without a meaning, such as 'c7'. "
TEXT = {
    "minigrid": (
        "MiniGrid DoorKey: a wall splits a grid into a left and a right room; the wall has one "
        "locked door, and the goal cell is in a corner of the right room. " + _START +
        "The agent faces one direction. Actions: turn(d) faces d, a quarter turn from the current "
        "direction; move(c) enters the cell c ahead if it is free, the goal or an open door; "
        "pickup(k) takes the key k on the cell ahead (only with an empty hand); drop(k) puts the "
        "held key on the cell ahead if it is empty; toggle(door) opens or closes the door ahead, "
        "a locked door only while holding the key of its color.",
        f'''s = {{"agent": cell, "facing": "east" | "south" | "west" | "north",
     "ahead": "wall" | "empty" | object,       # what is on the cell ahead
     "at": {{object: cell or None}},             # keys, "door", "goal"; None while held
     "color": {{object: str}}, "holding": key or None,
     "open": bool, "locked": bool,             # the door
     {_CELLS}
     {_FREE}}}
a = {{"name": "turn", "to": direction}} | {{"name": "move", "to": cell}}
  | {{"name": "pickup" | "drop" | "toggle", "object": object}}''',
        "larger grids, and grids with more keys"),
    "dungeon": (
        "Dungeon World: an agent in a walled room with pillars, enemies and a locked door in the "
        "wall. " + _START + "Directions: up, down, left, right. "
        "move(c) turns the agent to the adjacent cell c and enters it if it is free. attack(e), "
        "pickup(k) and unlock(door) act on the cell the agent faces. An attack takes 1 hp "
        "off the enemy and agitates it. An enemy that was already agitated at the start of a step "
        "strikes at the end of that step if it is next to the agent (dragon 2 hp, skeleton 1, "
        "wraith 3), then calms down; defend blocks every strike of that step. At 0 hp the agent "
        "dies and the subtask fails. A dead enemy leaves its key in its cell; the cell stays "
        "blocked until the key is picked up. unlock puts every held key in the door.",
        f'''s = {{"agent": cell, "facing": "up" | "down" | "left" | "right", "hp": int,
     "enemy": {{e: {{"at": cell or None, "kind": str, "hp": int, "agitated": bool,
                   "dead": bool}}}},
     "key": {{k: {{"at": cell or None, "enemy": e, "held": bool, "in_door": bool}}}},
     "door": cell,
     {_CELLS}
     {_FREE}}}
a = {{"name": "move", "to": cell}}   # an adjacent cell, free or not
  | {{"name": "attack" | "pickup" | "unlock", "object": object}}
  | {{"name": "defend", "object": None}}''',
        "a larger room, also with more enemies"),
    "office": (
        "Office World: a map with rooms separated by thin walls between cells, with doors in "
        "them, and plants in the middle of some rooms. " + _START +
        "Directions: up, down, left, right. "
        "move(c) enters the adjacent cell c; no move crosses a wall. The agent cannot enter the "
        "cell of a plant: a move onto it leaves the agent where it is and costs 1.1 instead of "
        "0.1. Entering the cell of an item takes it; entering the office delivers the held mail "
        "and coffee. Coffee can be on two cells.",
        f'''s = {{"agent": cell, "item": {{i: [cells where item i is]}},
     "with": [items], "delivered": [items], "office": cell,
     {_CELLS}
     {_FREE}}}   # every cell without a plant
a = {{"name": "move", "to": cell}}   # an adjacent cell with no wall in between, free or not''',
        "larger maps with other walls, doors and plants, also with more items"),
    "craftworld": (
        "CraftWorld: a square grid with rocks, trees, a hammer, an axe, sticks, wheat and bread. " +
        _START + "Directions: north, south, west, east. "
        "move(c) enters the adjacent cell c; pickup(o) takes the hammer, the axe or the sticks o "
        "on the agent's cell (empty hand); drop(o) puts the held object down on an otherwise "
        "empty cell. A tree blocks unless the agent "
        "holds the axe (then moving onto it chops it and it no longer blocks); a rock blocks "
        "unless it holds the hammer (then moving onto it removes it). Moving onto sticks with "
        "the hammer builds a house there.",
        f'''s = {{"agent": cell, "holding": object or None,
     "object": {{o: {{"kind": "hammer" | "axe" | "rock" | "tree" | "sticks" | "wheat" | "bread",
                   "at": cell or None, "used": bool}}}},   # used: chopped tree, built sticks
     {_CELLS}
     {_FREE}}}
a = {{"name": "move", "to": cell}} | {{"name": "pickup" | "drop", "object": object}}''',
        "boards larger than every training board, with more objects"),
    "goldminer": (
        "Gold Miner: a grid whose first column is clear and holds a laser and an endless supply of "
        "bombs; the other cells start as soft or hard rock, and the gold lies in the last column "
        "inside soft rock. " + _START + "Directions: north, south, west, east. "
        "move(c) enters the adjacent cell c, which must have no rock. fire(c), with "
        "the laser in hand, removes any rock from the adjacent cell c, and destroys gold that is "
        "there. detonate(c), with a bomb in hand, removes soft rock from the adjacent cell c, "
        "leaves gold there and uses up the bomb. pickup(o) takes the laser, a bomb or the gold o "
        "on the agent's cell (empty hand); putdown(o) leaves the laser on the agent's cell. A bomb "
        "leaves the hand only by detonate. If the gold is destroyed, the subtask fails. "
        "connected(L,C) means that the cells L and C are next to each other.",
        f'''s = {{"agent": cell, "holding": object or None,
     "object": {{o: {{"kind": "laser" | "bomb" | "gold", "at": cell or None}}}},  # None while held;
                                            # "bomb": the supply, which stays where it is
     "soft": {{cells with soft rock}}, "hard": {{cells with hard rock}},
     {_CELLS}
     {_FREE}}}
a = {{"name": "move" | "fire" | "detonate", "to": cell}}   # an adjacent cell
  | {{"name": "pickup" | "putdown", "object": object}}''',
        "maps larger than every training map"),
    "taxifuel": (
        "Taxi with fuel: a taxi on a grid with walls brings passengers to their destinations, one "
        "at a time. " + _START + "Directions: north, south, west, east. "
        "move(c) enters the adjacent cell c and uses one unit of fuel. refuel, on "
        "the station's cell, fills the tank. pickup(p) takes the passenger p on the taxi's cell "
        "(empty taxi); drop(p) works only on the destination of p. The subtask fails as soon "
        "as the fuel is not enough to drive to the station.",
        f'''s = {{"agent": cell,                            # the taxi
     "passengers": {{p: {{"at": cell or None,     # None while in the taxi
                        "dest": cell, "in_taxi": bool, "delivered": bool}}}},
     "station": cell, "fuel": int, "tank": int,   # units now, and of a full tank
     {_CELLS}}}
a = {{"name": "move", "to": cell}}   # an adjacent cell
  | {{"name": "pickup" | "drop", "object": passenger}} | {{"name": "refuel", "object": None}}''',
        "larger maps, a tank of another size, more passengers and more places where they wait"),
}
COUNTS = {
    "through": "Steps go from a cell to a neighboring cell and never through a wall. Other "
               "obstacles are ignored.",
    "around": "Steps go from a cell to a neighboring cell, never through a wall and never through "
              "a cell that is not in s['free']; only the first and the last cell need not be free."}
RULE = (
    "Features must not compute a plan: no search and no loops over cells to find routes. "
    "Two functions are given. dist(s, X, Y) is the fewest steps from X to Y, each a cell or a "
    "collection of cells. {counts} "
    "Of a distance you can read only .zero and .infinite, not the number, and two distances cannot "
    "be compared. change(f, s, a) says whether the action a makes f(s) go 'down' or 'up' or keeps "
    "it the 'same', where f is a function of the state that returns a dist(...) or a count, for "
    "example change(lambda t: dist(t, t['agent'], goal_cell), s, a). change works only with the "
    "action a that an action feature is given: a state feature cannot use it, and neither function "
    "accepts a state or an action that you build yourself.")
RULE_BOTH = (  # RULE, with both distances in the words of COUNTS
    "Features must not compute a plan: no search and no loops over cells to find routes. "
    "Three functions are given. dist_through(s, X, Y) and dist_around(s, X, Y) are two ways to "
    "count the fewest steps from X to Y, each a cell or a collection of cells. dist_through: "
    f"{COUNTS['through']} dist_around: {COUNTS['around']} You can use either, both or none. "
    "Of a distance you can read only .zero and .infinite, not the number, and two distances cannot "
    "be compared. change(f, s, a) says whether the action a makes f(s) go 'down' or 'up' or keeps "
    "it the 'same', where f is a function of the state that returns a distance or a count, for "
    "example change(lambda t: D(t, t['agent'], goal_cell), s, a), where D is one of the two "
    "distance functions. change works only with the "
    "action a that an action feature is given: a state feature cannot use it, and none of the "
    "functions accepts a state or an action that you build yourself.")
ENOUGH = (
    " A third function is given for the fuel. enough(s, X, Y) says whether s['fuel'] is at least "
    "the steps from X to Y, and enough(s, X, Y, Z) whether it is at least the steps from X to Y "
    "plus those from Y to Z, and so on, each a cell or a collection of cells. It returns True or "
    "False, works in state and action features, and accepts no state that you build yourself.")
FIXED = {"minigrid": "directions, colors, what is ahead, held, open or locked",
         "dungeon": "directions, kinds of enemies, hit points of one enemy, what is held",
         "office": "directions, what is held or delivered",
         "craftworld": 'the kinds of objects, what is held and "used"',
         "goldminer": "the kinds of objects, the kinds of rock and what is held",
         "taxifuel": "directions, whether a passenger is in the taxi or delivered"}


def growing(dom: str) -> str:
    more = {"goldminer": "", "office": "Items lie on other cells, and there can be more of them. ",
            "taxifuel": "The tank has another size, so s['fuel'] and s['tank'] take other values. "
                        "There can be more passengers. "}
    return (
        "What changes in the test. There are more cells. "
        + more.get(dom, "There are more objects. ")
        + f"These do not change: {FIXED[dom]}. The agent has learned nothing for an abstract state "
        "that never occurred in training, so it fails there. That happens when a state feature "
        "takes a new value, and also when values that each occurred in training occur together for "
        "the first time. So prefer few state features, with few values each, whose combinations "
        "already all occur in training.")


def prompt(dom: str, op: str, version: str, run: Path) -> str:
    old, new = gp.TEXT[dom], TEXT[dom]
    text = gp.prompt_text(dom, op, run, 4)
    text = swap(text, old[0], new[0])
    text = swap(text, old[1], new[1])
    text = swap(text, f"Test: {old[3]}. So", f"Test: {new[2]}. So")
    text = swap(text, gp.RULE, RULE_BOTH if version == "both" else RULE.format(
        counts=COUNTS[version]) + ENOUGH * (dom == "taxifuel"))
    text = swap(text, " Coordinate differences are allowed, also capped ones.", "")
    text = swap(text, "exact Q*" if dom != "goldminer" else "learned Q-values",
                "learned Q-values")
    lines = text.split("\n")
    at = next(i for i, x in enumerate(lines) if x.startswith("Training data:"))
    lines[at + 1:at + 1] = [pa.paragraph(dom, op, "with", ABSTRACTIONS), growing(dom)]
    if dom not in ONE_SIZE:
        for h in gp.history(run, f"{dom}_{op}"):
            tag = f"- r{h['round']}c{h['index']}:"
            for i, x in enumerate(lines):
                if x.startswith(tag) and "error" not in h["result"]:
                    lines[i] += (f"; {100 * h['result']['new']:.1f}% of the states on the largest "
                                 "training maps are in an abstract state that never occurs on the "
                                 "smaller training maps")
    return "\n".join(lines)


# ------------------------------------------------------------------ scores
train_of = functools.cache(gr.training)


def score(dom: str, op: str, cand: dict) -> dict:
    train = train_of(dom, op)
    try:
        code = gp.candidate_code(cand)
        cs = [code(train.env, m) for m in range(train.n)]
    except Exception as e:  # noqa: BLE001 - proposer code
        return {"error": f"{type(e).__name__}: {e}"}
    old = gp.candidate_code
    gp.candidate_code = lambda c: lambda e, m: cs[m]  # the values are known already
    examples, gp._examples = gp._examples, _examples  # noqa: SLF001
    try:
        out = gp.score(train, cand)
    finally:
        gp.candidate_code, gp._examples = old, examples  # noqa: SLF001
    if dom not in ONE_SIZE:
        size = np.array([len(train.env.members[m][1].objects_of_type("location"))
                         for m in range(train.n)])
        small = {cs[m][0] for m in np.flatnonzero(size < size.max())}
        big = [cs[m][0] for m in np.flatnonzero(size == size.max())]
        out["new"] = sum(x not in small for x in big) / len(big)
    return out


def _examples(train: gm.Train, cand: dict, cs: list, x: np.ndarray, p: tuple, k: int = 3
              ) -> list[dict]:
    """``grid_propose._examples`` with cell names; of the neighbor cells only those near the agent
    (a whole map would fill the prompt)."""
    good: list[set] = [set() for _ in range(train.n)]
    for m, b, g in zip(*p, strict=True):
        if g:
            good[m].add(b)
    out = []
    for c in np.argsort(-np.bincount(x), kind="stable"):
        ms = np.flatnonzero(x == c)
        pair = next(((ms[0], m) for m in ms[1:] if not good[ms[0]] & good[m]), None)
        if pair is None and not good[ms[0]]:
            pair = (ms[0],)
        if pair is None:
            continue
        out.append({"phi": f"{[f['name'] for f in cand.get('phi', [])]} = {cs[ms[0]][0]}",
                    "states": [_state(train, m) for m in pair]})
        if len(out) == k:
            break
    return out


def _state(train: gm.Train, m: int) -> dict:
    s = train.env.members[m][1]
    v = view(train.env.dom, s)
    call = _names(frozenset(gd.cell(o.name) for o in _key(train.env.dom.name, s)[1]))
    near = {v["agent"]}
    for _ in range(NEAR):
        near |= {n for c in near for n in v["next"][c].values()}
    say = lambda t: re.sub(r"l_(\d+)_(\d+)", lambda k: call[int(k[1]), int(k[2])], t)  # noqa: E731
    shown = {k: (sorted(y) if isinstance(y, frozenset) else y) for k, y in v.items()}
    shown["next"] = {**{c: v["next"][c] for c in sorted(near)}, "...": "cells further away"}
    opt = train.row_opt[train.first[m]:train.first[m + 1]]
    names = [say(str(a)) for a, _, _ in train.env.rows(m)]
    return {"P": train.env.binding(m), "s": shown,
            "optimal": [a for a, o in zip(names, opt, strict=True) if o],
            "not optimal": [a for a, o in zip(names, opt, strict=True) if not o]}


# ------------------------------------------------------------------ the loop
def chain(job: tuple) -> str:
    dom, op, version, n, out = job
    use(version)
    run, name = out / dom / op / version / f"run{n}", f"{dom}_{op}"
    try:
        for r in range(1, ROUNDS + 1):
            rd = run / f"r{r}"
            if (rd / f"scores_{name}.json").exists():
                continue
            rd.mkdir(parents=True, exist_ok=True)
            text = prompt(dom, op, version, run)
            (rd / f"prompt_{name}.txt").write_text(text)
            if len(list(out.glob(f"{dom}/*/*/run*/r*/reply_*.json"))) >= MOST:
                raise RuntimeError(f"{MOST} calls are used in {dom}")
            ans = pa.ask(text, rd, name)
            (rd / f"answer_{name}.json").write_text(json.dumps(ans, indent=1))
            res = [score(dom, op, c) for c in ans["candidates"]]
            (rd / f"scores_{name}.json").write_text(json.dumps(res, indent=1, default=list))
    except Exception as e:  # noqa: BLE001 - the other runs go on
        return f"{run} FAILED: {type(e).__name__}: {str(e)[:300]}"
    return f"{run} ok"


def scored(out: Path, dom: str, op: str, version: str, n: int) -> list[dict]:
    """The scored candidates of a finished run; none if a round is missing."""
    hist = pa.history(out, dom, op, version, n)
    return hist if {h["round"] for h in hist} == set(range(1, ROUNDS + 1)) else []


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("show")
    a.add_argument("dom")
    a.add_argument("op")
    a.add_argument("version", choices=(*sf.VERSIONS, "both"))
    a = sub.add_parser("run")
    a.add_argument("out", type=Path)
    a.add_argument("--ops", nargs="*", default=[
        f"{d}/{o}" for d, o in gd.OPS if d != "taxifuel"])
    a.add_argument("--runs", default="0-4")
    a.add_argument("--jobs", type=int, default=8)
    a.add_argument("--versions", nargs="*", default=list(sf.VERSIONS))
    a.add_argument("--most", type=int, default=10**6, help="stop at this many saved replies")
    a = ap.parse_args(argv)
    if a.cmd == "show":
        use(a.version)
        print(prompt(a.dom, a.op, a.version, Path("/nonexistent")))
        return 0
    if not gr.SAMPLED:
        raise SystemExit("set GRID_SAMPLED=1")
    lo, hi = (int(x) for x in (a.runs.split("-") * 2)[:2])
    ops = [tuple(x.split("/")) for x in a.ops]
    for d, o in ops:
        train_of(d, o)  # before the fork
    jobs = [(d, o, v, n, a.out) for n in range(lo, hi + 1) for d, o in ops
            for v in a.versions]
    global MOST
    MOST = a.most
    with mp.get_context("fork").Pool(a.jobs, maxtasksperchild=1) as pool:
        for line in pool.imap_unordered(chain, jobs):
            print(line, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
