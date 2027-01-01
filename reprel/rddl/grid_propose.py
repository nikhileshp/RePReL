"""Generate for the grid domains: an LLM proposes state and action features as code, with the loop,
answer format and scores of ``planning_propose``.

    R=results/minigrid/proposals/run0
    python -m reprel.rddl.grid_propose prompt --dom minigrid --op unlock --dir $R --round 1
    # the proposer writes $R/r1/answer_minigrid_unlock.json  {"candidates": [...]}
    python -m reprel.rddl.grid_propose eval --dom minigrid --op unlock --dir $R --round 1

Gold Miner's candidates are scored on learned Q-values; collect its data first (seed 0, about two
minutes): ``grid_sampled goldminer get``, ``... reach``, ``... mine 3000000``.

``eval`` uses the training instances only; ``grid_run`` scores the held-out ones. The proposer must
not see ``grid_methods.py`` or results. As for Taxi and Box World, it gets the free cells only
in a 5x5 window around the agent, and features may not search for paths or work out the solution.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Hashable
from pathlib import Path

import numpy as np

from reprel.core.state import State

from . import grid_domains as gd
from . import grid_methods as gm
from . import planning_features as pf
from . import taxifuel_model as tf
from .grid_sim import python_step
from .taxi_exact import TERMINAL_REWARD
from .taxi_v1_propose import compile_fn

WINDOW = 2
RULE = ("Features must not compute the optimal move or a plan: no search, no path planning (no "
        "BFS, no shortest paths, no loops over cells to find routes), and do not work out the "
        "solution step by step. Features describe the state or the action.")
_WINDOW = '"window": {(d1, d2): bool},  # 5x5 patch: True = agent + (d1, d2) can be entered'
TEXT = {
    "minigrid": (
        "MiniGrid DoorKey: a wall splits a grid into a left and a right room; the wall has one "
        "locked door, and the goal cell is in the bottom-right corner. A cell is (x, y), x grows "
        "east and y grows SOUTH (east = (1, 0), south = (0, 1), west = (-1, 0), north = (0, -1)). "
        "The agent faces one direction. Actions: turn(d) faces d, a quarter turn from the current "
        "direction; move(c) enters the cell c ahead if it is free, the goal or an open door; "
        "pickup(k) takes the key k on the cell ahead (only with an empty hand); drop(k) puts the "
        "held key on the cell ahead if it is empty; toggle(door) opens or closes the door ahead, "
        "a locked door only while holding the key of its color.",
        f'''s = {{"agent": (x, y), "facing": "east" | "south" | "west" | "north",
     "ahead": "wall" | "empty" | object,       # what is on the cell ahead
     "at": {{object: (x, y) or None}},           # keys, "door", "goal"; None while held
     "color": {{object: str}}, "holding": key or None,
     "open": bool, "locked": bool,             # the door
     {_WINDOW}}}
a = {{"name": "turn", "to": direction}} | {{"name": "move", "to": (x, y)}}
  | {{"name": "pickup" | "drop" | "toggle", "object": object}}''',
        "layouts from 6x6 to 8x8, with one or two keys",
        "new layouts: 8x8 with 4 keys, and 16x16",
        {"pickup": "hold key X", "unlock": "open the locked door D (its key is in hand)",
         "reach": "step onto the goal G (the door is open)"}),
    "dungeon": (
        "Dungeon World: an agent in a walled room with pillars, enemies and a locked door in the "
        "wall. A cell is (row, col); up = (-1, 0), down = (1, 0), left = (0, -1), right = (0, 1). "
        "move(c) turns the agent to the adjacent cell c and enters it if it is free. attack(e), "
        "pickup(k) and unlock(door) act on the cell the agent faces. An attack takes 1 hp "
        "off the enemy and agitates it. An enemy that was already agitated at the start of a step "
        "strikes at the end of that step if it is next to the agent (dragon 2 hp, skeleton 1, "
        "wraith 3), then calms down; defend blocks every strike of that step. At 0 hp the agent dies and the "
        "subtask fails. A dead enemy leaves its key in its cell; the cell stays blocked until the "
        "key is picked up. unlock puts every held key in the door.",
        f'''s = {{"agent": (r, c), "facing": "up" | "down" | "left" | "right", "hp": int,
     "enemy": {{e: {{"at": (r, c) or None, "kind": str, "hp": int, "agitated": bool,
                   "dead": bool}}}},
     "key": {{k: {{"at": (r, c) or None, "enemy": e, "held": bool, "in_door": bool}}}},
     "door": (r, c),
     {_WINDOW}}}
a = {{"name": "move", "to": (r, c)}}   # an adjacent cell, free or not
  | {{"name": "attack" | "pickup" | "unlock", "object": object}}
  | {{"name": "defend", "object": None}}''',
        "a 4x4 room, one or two enemies", "a 9x6 room, two or three enemies",
        {"attack_enemy": "kill enemy E", "get_key_in_door": "put the key K of a dead enemy in the "
         "door"}),
    "office": (
        "Office World: a map of 12 x 9 cells in rooms separated by thin walls between cells. A "
        "cell is (x, y), y grows UP: up = (0, 1), down = (0, -1), left = (-1, 0), right = (1, 0). "
        "move(c) enters the adjacent cell c; no move crosses a wall. Entering the cell "
        "of an item takes it; entering the office delivers the held mail and coffee. Coffee can be "
        "on two cells.",
        '''s = {"agent": (x, y), "item": {i: [(x, y), ...]},   # cells where item i is
     "with": [items], "delivered": [items], "office": (x, y),
     "blocked": {(d1, d2): [directions]}}   # 5x5 patch: the blocked directions of cell
                                            # agent + (d1, d2); (0, 0) is the agent's own cell
a = {"name": "move", "to": (x, y)}   # an adjacent cell with no wall in between''',
        "12 maps of 4 or 6 rooms with 3 items and the office",
        "larger maps, with 6 items",
        {"pickup": "take item X", "deliver": "bring the held item X to the office"}),
    "craftworld": (
        "CraftWorld: a square grid with rocks, trees, a hammer, an axe, sticks, wheat and bread. A "
        "cell is (row, col); north = (-1, 0), south = (1, 0), west = (0, -1), east = (0, 1). "
        "move(c) enters the adjacent cell c; pickup(o) takes the hammer, the axe or the sticks o "
        "on the agent's cell (empty hand); drop(o) puts the held object down on an otherwise "
        "empty cell. A tree blocks unless the agent "
        "holds the axe (then moving onto it chops it and it no longer blocks); a rock blocks "
        "unless it holds the hammer (then moving onto it removes it). Moving onto sticks with "
        "the hammer builds a house there.",
        f'''s = {{"agent": (r, c), "holding": object or None,
     "object": {{o: {{"kind": "hammer" | "axe" | "rock" | "tree" | "sticks" | "wheat" | "bread",
                   "at": (r, c) or None, "used": bool}}}},   # used: chopped tree, built sticks
     {_WINDOW}}}
a = {{"name": "move", "to": (r, c)}} | {{"name": "pickup" | "drop", "object": object}}''',
        "boards from 4x4 to 6x6 with 6 to 12 objects", "boards of 8x8 (15 to 21 objects) and 10x10 "
        "(22 to 32 objects)",
        {"pick": "hold the hammer P", "go_to": "build a house on the sticks P (hammer in hand)"}),
    "taxifuel": (
        "Taxi with fuel: a taxi on a grid with walls brings passengers to their destinations, one "
        "at a time. A cell is (row, col); north = (-1, 0), south = (1, 0), west = (0, -1), "
        "east = (0, 1). move(c) enters the adjacent cell c and uses one unit of fuel. refuel, on "
        "the station's cell, fills the tank. pickup(p) takes the passenger p on the taxi's cell "
        "(empty taxi); drop(p) works only on the destination of p. The task is lost as soon as "
        "the fuel is not enough to drive to the station.",
        f'''s = {{"agent": (r, c),                          # the taxi
     "passengers": {{p: {{"at": (r, c) or None,   # None while in the taxi
                        "dest": (r, c), "in_taxi": bool, "delivered": bool}}}},
     "station": (r, c), "fuel": int, "tank": int,   # units now, and of a full tank
     {_WINDOW}}}
a = {{"name": "move", "to": (r, c)}} | {{"name": "pickup" | "drop", "object": passenger}}
  | {{"name": "refuel", "object": None}}''',
        "maps from 4x4 to 6x6, two passengers, a tank of 12 units", "larger maps with other tanks",
        {"pickup": "have the passenger P in the taxi",
         "drop": "bring the passenger P, who is in the taxi, to the destination"}),
    "goldminer": (
        "Gold Miner: a grid whose first column is clear and holds a laser and an endless supply of "
        "bombs; the other cells start as soft or hard rock, and the gold lies in the last column "
        "inside soft rock. A cell is (row, col); north = (-1, 0), south = (1, 0), west = (0, -1), "
        "east = (0, 1). move(c) enters the adjacent cell c, which must have no rock. fire(c), with "
        "the laser in hand, removes any rock from the adjacent cell c, and destroys gold that is "
        "there. detonate(c), with a bomb in hand, removes soft rock from the adjacent cell c, "
        "leaves gold there and uses up the bomb. pickup(o) takes the laser, a bomb or the gold o "
        "on the agent's cell (empty hand); putdown(o) leaves the laser on the agent's cell. A bomb "
        "leaves the hand only by detonate. If the gold is destroyed, the subtask fails. "
        "connected(L,C) means that the cells L and C are next to each other.",
        '''s = {"agent": (r, c), "holding": object or None,
     "object": {o: {"kind": "laser" | "bomb" | "gold", "at": (r, c) or None}},  # None while held;
                                            # "bomb": the supply, which stays where it is
     "rock": {(d1, d2): "none" | "soft" | "hard" | "outside"}}   # 5x5 patch: the rock in cell
                                            # agent + (d1, d2); "outside" is off the grid
a = {"name": "move" | "fire" | "detonate", "to": (r, c)}   # an adjacent cell
  | {"name": "pickup" | "putdown", "object": object}''',
        "maps from 3x3 to 4x4", "maps of 6x6 and 8x8",
        {"get": "hold the tool X (the laser, or a bomb)",
         "reach": "with the laser in hand, stand on a cell next to the gold G",
         "mine": "hold the gold G (a bomb is in hand at the start)"}),
}


def view(dom: gd.Grid, s: State) -> dict:
    at = gd.where(s)
    me = at.pop(gd.AGENT)
    one = lambda p: next((a.args[0] for a in s.atoms_with(p)), None)  # noqa: E731
    names = lambda p: sorted(a.args[0] for a in s.atoms_with(p))  # noqa: E731
    cells = {gd.cell(x) for x in s.objects_of_type("location")}
    patch = [(i, j) for i in range(-WINDOW, WINDOW + 1) for j in range(-WINDOW, WINDOW + 1)]

    def window(blocked: set) -> dict:
        return {d: (me[0] + d[0], me[1] + d[1]) in cells
                and (me[0] + d[0], me[1] + d[1]) not in blocked for d in patch}

    if dom.name == "minigrid":
        full = {c for o, c in at.items() if o != "goal" and not (o == "door" and names("open"))}
        full |= {gd.cell(a.args[0]) for a in s.atoms_with("wall")}
        (u, v), wall = dom.moves[one("facing")], {gd.cell(a.args[0]) for a in s.atoms_with("wall")}
        front = (me[0] + u, me[1] + v)
        ahead = "wall" if front in wall else next((o for o, c in at.items() if c == front), "empty")
        return {"agent": me, "facing": one("facing"), "ahead": ahead,
                "at": {o: at.get(o) for o in sorted(
                    [*s.objects_of_type("item"), "door", "goal"])},
                "color": {a.args[0]: a.args[1] for a in sorted(s.atoms_with("color"), key=str)},
                "holding": one("carrying"), "open": bool(names("open")),
                "locked": bool(names("locked")), "window": window(full)}
    if dom.name == "dungeon":
        hp = {a.args[0]: int(a.args[1][2:]) for a in s.atoms_with("hp")}
        kind = {a.args[0]: a.args[1] for a in s.atoms_with("kind")}
        of = {a.args[0]: a.args[1] for a in s.atoms_with("key_of")}
        face = next(a.args[1] for a in s.atoms_with("facing"))
        angry, dead, held, done = (names(p) for p in ("agitated", "dead", "holding", "in_door"))
        return {"agent": me, "facing": face, "hp": hp[gd.AGENT],
                "enemy": {e: {"at": at.get(e), "kind": kind[e], "hp": hp.get(e, 0),
                              "agitated": e in angry, "dead": e in dead}
                          for e in s.objects_of_type("enemy")},
                "key": {k: {"at": at.get(k), "enemy": of[k], "held": k in held,
                            "in_door": k in done} for k in s.objects_of_type("key")},
                "door": at["door"], "window": window(set(at.values()))}
    if dom.name == "office":
        item: dict = {i: [] for i in s.objects_of_type("item")}
        for a in sorted(s.atoms_with("at"), key=str):
            if a.args[0] in item:
                item[a.args[0]].append(gd.cell(a.args[1]))
        walls: dict = {}
        for a in sorted(s.atoms_with("wall"), key=str):
            walls.setdefault(gd.cell(a.args[0]), []).append(a.args[1])
        return {"agent": me, "item": item, "with": names("with"),
                "delivered": names("delivered"), "office": gd.cell(one("office")),
                "blocked": {d: walls.get((me[0] + d[0], me[1] + d[1]), [])
                            if (me[0] + d[0], me[1] + d[1]) in cells
                            else list(dom.moves) for d in patch}}
    if dom.name == "taxifuel":
        dest = {a.args[0]: gd.cell(a.args[1]) for a in s.atoms_with("dest")}
        taken, done = names("carried"), names("delivered")
        return {"agent": me, "passengers": {p: {
            "at": at.get(p), "dest": dest[p], "in_taxi": p in taken, "delivered": p in done}
            for p in sorted(dest)},
            "station": gd.cell(one("station")), "fuel": tf.level(s, "fuel"),
            "tank": tf.level(s, "tank"), "window": window(set())}
    held = one("holding")
    if dom.name == "goldminer":
        rock = {gd.cell(x): k for k in ("soft", "hard") for x in names(f"{k}_rock")}
        near = {d: (me[0] + d[0], me[1] + d[1]) for d in patch}
        return {"agent": me, "holding": held, "object": {
            o: {"kind": o.split("_")[0], "at": at.get(o)}
            for o in sorted([*s.objects_of_type("tool"), *s.objects_of_type("gold")])},
            "rock": {d: rock.get(c, "none") if c in cells else "outside"
                     for d, c in near.items()}}
    used = {*names("chopped"), *names("built"), *names("baked")}
    kinds = {o.name: o.type for o in s.objects if o.type not in (
        "agent", "location", "dir")}
    tool = kinds.get(held)
    full = {c for o, c in at.items() if (kinds[o] == "rock" and tool != "hammer")
            or (kinds[o] == "tree" and tool != "axe" and o not in used)}
    return {"agent": me, "holding": held,
            "object": {o: {"kind": k, "at": at.get(o), "used": o in used}
                       for o, k in sorted(kinds.items())}, "window": window(full)}


def acts(env: gd.Env, m: int, python_names: bool = False) -> list[dict]:
    """The applicable actions as dicts (``python_names``: as the original environment had them)."""
    out = []
    for a, _, _ in env.rows(m):
        to = gd.cell(a.args[0]) if a.name in ("move", "fire", "detonate") else None
        if python_names:
            out.append({"name": python_step(env.dom.name, a),
                        **({} if env.dom.name == "minigrid" else {"to": to})})
        elif to:
            out.append({"name": a.name, "to": to})
        elif a.name == "turn":
            out.append({"name": a.name, "to": a.args[0]})
        else:
            out.append({"name": a.name, "object": a.args[0] if a.args else None})
    return out


def candidate_code(cand: dict) -> gm.CodeFn:
    """``cand["actions"] == "python"``: proposed for the original environments' action names."""
    old = cand.get("actions") == "python"
    phis = [compile_fn(f["code"]) for f in cand.get("phi", [])]
    psis = [compile_fn(f["code"]) for f in cand.get("psi", [])]

    def code(e: gd.Env, m: int) -> gm.Code:
        v, p, bs = view(e.dom, e.members[m][1]), e.binding(m), acts(e, m, old)
        if cand.get("hide"):  # only some of the state is shown (``same_shown``)
            from .same_prompt import limit
            v = limit(v, cand["hide"])
            for b in bs:
                b.after = limit(b.after, cand["hide"])
        x: Hashable = repr(tuple(f(v, p) for f in phis))
        return x, [repr((a["name"], *(g(v, p, a) for g in psis))) for a in bs]

    return code


def score(train: gm.Train, cand: dict, by_cause: bool = False) -> dict:
    try:
        code = candidate_code(cand)
        cs = [code(train.env, m) for m in range(train.n)]
    except Exception as e:  # noqa: BLE001 - proposer code
        return {"error": f"{type(e).__name__}: {e}"}
    ids: dict = {}
    x = np.array([ids.setdefault(c[0], len(ids)) for c in cs])
    ids = {}
    b = np.array([ids.setdefault(k, len(ids)) for c in cs for k in c[1]])
    p = pf.pairs(train, b)
    uncovered, n_x, unsafe = pf.failing(x, p)
    inv = np.unique(x[train.row_m] * len(ids) + b, return_inverse=True)[1]
    dev = np.abs(train.row_q - (np.bincount(inv, weights=train.row_q) / np.bincount(inv))[inv])
    per = np.zeros(train.n)
    np.maximum.at(per, train.row_m, dev)
    return {"abstract_states": n_x, "unsafe": unsafe, "uncovered_share": uncovered / train.n,
            "mean_dev": float(per.mean()), "abstract_actions": len(ids),
            "examples": (_by_cause if by_cause else _examples)(train, cand, cs, x, p)
            if unsafe else []}


def _examples(train: gm.Train, cand: dict, cs: list, x: np.ndarray, p: tuple, k: int = 3
              ) -> list[dict]:
    """As ``planning_propose``: states merged by phi with no optimal abstract action in common."""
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
        states = []
        for m in pair:
            opt = train.row_opt[train.first[m]:train.first[m + 1]]
            names = [str(a) for a, _, _ in train.env.rows(m)]
            seen = view(train.env.dom, train.env.members[m][1])
            states.append({
                "P": train.env.binding(m), "s": {name: _json(v) for name, v in seen.items()},
                "optimal": [a for a, o in zip(names, opt, strict=True) if o],
                "not optimal": [a for a, o in zip(names, opt, strict=True) if not o]})
        out.append({"phi": f"{[f['name'] for f in cand.get('phi', [])]} = {cs[ms[0]][0]}",
                    "states": states})
        if len(out) == k:
            break
    return out


def _by_cause(train: gm.Train, cand: dict, cs: list, x: np.ndarray, p: tuple, k: int = 3
              ) -> list[dict]:
    """As ``_examples``, but a member without any optimal abstract action (one whose ground actions
    are all optimal) is shown alone, with the abstract actions that mix its optimal and other ground
    actions: no state feature can repair it. Only then two members with nothing in common."""
    good: list[set] = [set() for _ in range(train.n)]
    for m, b, g in zip(*p, strict=True):
        if g:
            good[m].add(b)

    def state(m: int) -> dict:
        seen = view(train.env.dom, train.env.members[m][1])
        return {"P": train.env.binding(m), "s": {name: _json(v) for name, v in seen.items()}}

    def moves(m: int) -> dict[str, dict]:
        """Its ground actions by abstract action."""
        opt, out = train.row_opt[train.first[m]:train.first[m + 1]], {}
        for (a, _, _), o, key in zip(train.env.rows(m), opt, cs[m][1], strict=True):
            out.setdefault(key, {"optimal": [], "not optimal": []})[
                "optimal" if o else "not optimal"].append(str(a))
        return out

    out = []
    names = [f["name"] for f in cand.get("phi", [])], ["name"] + [
        f["name"] for f in cand.get("psi", [])]
    for c in np.argsort(-np.bincount(x), kind="stable"):
        ms = np.flatnonzero(x == c)
        phi = {"phi": f"{names[0]} = {cs[ms[0]][0]}"}
        mixed = next((m for m in ms if not good[m]), None)
        if mixed is not None:
            out.append({"cause": "action", **phi, **state(mixed), "mixed abstract actions": [
                {"psi": f"{names[1]} = {key}", **v} for key, v in moves(mixed).items()
                if v["optimal"] and v["not optimal"]]})
        else:
            other = next((m for m in ms[1:] if not good[ms[0]] & good[m]), None)
            if other is None:
                continue
            out.append({"cause": "state", **phi, "states": [
                {**state(m), "optimal abstract actions": [
                    f"{names[1]} = {key}" for key, v in moves(m).items() if not v["not optimal"]],
                 "optimal": [a for v in moves(m).values() for a in v["optimal"]],
                 "not optimal": [a for v in moves(m).values() for a in v["not optimal"]]}
                for m in (ms[0], other)]})
        if len(out) == k:
            break
    return out


CAUSES = {
    "action": "Counterexamples for the action features. In this one state every abstract action "
              "with an optimal ground action also has one that is not optimal, so no state feature "
              "can repair it. An action feature must give the two different values:",
    "state": "Counterexamples for the state features. The state features merge these two states, "
             "but no abstract action is optimal in both. A state feature must give them different "
             "values:"}


def _json(v):  # noqa: ANN001, ANN202
    return {str(k): x for k, x in v.items()} if isinstance(v, dict) else v


def rank(result: dict) -> tuple:
    """Safe candidates by abstract states, then the others by uncovered share, then errors."""
    if "error" in result:
        return (9,)
    return ((0, result["abstract_states"]) if result["unsafe"] == 0
            else (1, result["uncovered_share"]))


def history(run: Path, tag: str) -> list[dict]:
    """Every scored candidate of a run, best first (the rule of ``planning_propose.history``)."""
    out = []
    for f in sorted(run.glob(f"r*/scores_{tag}.json")):
        cands = json.loads((f.parent / f"answer_{tag}.json").read_text())["candidates"]
        for i, r in enumerate(json.loads(f.read_text())):
            out.append({"round": int(f.parent.name[1:]), "index": i, "cand": cands[i], "result": r})
    return sorted(out, key=lambda h: rank(h["result"]))


def prompt_text(dom: str, op: str, run: Path, k: int) -> str:
    text, shape, train, test, goals = TEXT[dom]
    spec = gd.grid(dom).operators[op]
    roles = list(spec.roles)
    pre = ", ".join(map(str, spec.preconditions))
    lines = [
        f"You design a compact abstraction for one subtask, {op}({', '.join(roles)}): {goals[op]}.",
        text,
        f"The subtask ends when {' and '.join(map(str, spec.termination))}; it fails if its "
        f"precondition ({pre}) stops holding before that. Reward -0.1 per step, "
        f"+{TERMINAL_REWARD:g} when it ends, -{TERMINAL_REWARD:g} when it fails; discount 0.99.",
        "",
        f"Training data: {train}. Test: {test}. So features must NOT name cells or objects, except "
        "through P, and must have a fixed number of values whatever the size of the map or the "
        "number of objects.",
        "",
        "State and applicable action given to your code (P is a dict from the subtask's parameters "
        f"{roles} to objects):",
        shape,
        "",
        "Write state features f(s, P) and action features g(s, P, a). The abstract state is the "
        "tuple of state features; the abstract action is (a['name'],) + the tuple of action "
        f"features. Rules: {RULE} Coordinate differences are allowed, also capped ones. Only the "
        "given builtins (abs, min, max, len, sum, sorted, set, tuple, range, any, all, ...); no "
        "imports; small hashable return values.",
        "Goal: in every abstract state some abstract action must be optimal for all states in it "
        f"(checked against {'learned Q-values' if dom == 'goldminer' else 'exact Q*'}), "
        "with as few abstract states as possible.",
        "",
        f'Answer with JSON only: {{"candidates": [ ... {k} candidates ... ]}}, each '
        '{"phi": [{"name": ..., "code": "def f(s, P):\\n    ..."}], '
        '"psi": [{"name": ..., "code": "def g(s, P, a):\\n    ..."}]}.',
    ]
    hist = history(run, f"{dom}_{op}")
    if hist:
        lines += ["", "Earlier candidates, best first (unsafe = abstract states with no action "
                  "optimal for all members):"]
        for h in hist[:8]:
            r, tag = h["result"], f"- r{h['round']}c{h['index']}"
            if "error" in r:
                lines.append(f"{tag}: ERROR {r['error']}")
                continue
            lines.append(f"{tag}: state {[f['name'] for f in h['cand'].get('phi', [])]}, action "
                         f"{[f['name'] for f in h['cand'].get('psi', [])]}: "
                         f"{r['abstract_states']} states, unsafe {r['unsafe']}, "
                         f"{100 * r['uncovered_share']:.1f}% of the training states without a "
                         f"shared optimal action, mean dev {r['mean_dev']:.3g}")
        top = next((h for h in hist if h["result"].get("unsafe")), None)
        shown = top["result"]["examples"] if top else []
        if any("cause" in e for e in shown):
            lines += ["", "Failures of the best unsafe candidate:"]
            for cause, text in CAUSES.items():
                some = [{k: v for k, v in e.items() if k != "cause"} for e in shown
                        if e["cause"] == cause]
                lines += [text, *map(json.dumps, some)] if some else []
        elif top:
            lines += ["", "Failures of the best unsafe candidate (states merged by its state "
                      "features; no abstract action has only optimal ground actions in all):"]
            lines += [json.dumps(ex) for ex in shown]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["prompt", "eval"])
    ap.add_argument("--dom", required=True, choices=gd.NAMES)
    ap.add_argument("--op", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--by-cause", action="store_true",
                    help="say whether the action or the state features cause a failure")
    a = ap.parse_args(argv)
    run, tag = Path(a.dir), f"{a.dom}_{a.op}"
    rd = run / f"r{a.round}"
    if a.cmd == "prompt":
        rd.mkdir(parents=True, exist_ok=True)
        (rd / f"prompt_{tag}.txt").write_text(prompt_text(a.dom, a.op, run, a.k))
        print(rd / f"prompt_{tag}.txt")
        return 0
    if a.dom == "goldminer":  # its proposer sees learned Q-values only
        from .grid_sampled import saved
        train = saved(a.dom, a.op)
    else:
        g = gd.grid(a.dom)
        train = gm.Train(gd.Env(g, a.op, g.instances(a.op, "train")))
    cands = json.loads((rd / f"answer_{tag}.json").read_text())["candidates"]
    res = [score(train, c, a.by_cause) for c in cands]
    (rd / f"scores_{tag}.json").write_text(json.dumps(res, indent=1))
    for i, r in enumerate(res):
        print(i, {k: v for k, v in r.items() if k != "examples"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
