"""MiniGrid DoorKey, Dungeon World, Office World, CraftWorld and Gold Miner for the comparison.

The RDDL versions (``grid_sim``), stepped with their Python successor functions; the layouts are
drawn with the original environments. An instance is (operator, its objects, a layout, the start
states). Its state space is what the operator can reach from the starts while its precondition
holds and it is not finished:

  minigrid    pickup(X), unlock(D), reach(G)       train 6x6 to 8x8     test 16x16, 3 extra keys
  dungeon     attack_enemy(E), get_key_in_door(K)  train small room     test large room, 3 enemies
  office      pickup(X), deliver(X)                train 6x6 and 9x6    test 15x12 to 21x18, 6 items
  craftworld  pick(P), go_to(P)                    train 4x4 to 6x6     test 8x8, 10x10
  goldminer   get(X), reach(G), mine(G)            train 3x3 to 4x4     test 6x6, 8x8
  taxifuel    pickup(P), drop(P)                   train 4x4 to 6x6     test 10x10 to 20x20; the tank
              holds 12 units in training and another number in every other map

``Env`` explores an instance step by step, so a test instance is never enumerated (an 8x8
CraftWorld has millions of states); training instances are explored completely and solved exactly
with the reward of ``planning_exact``. The death of the Dungeon's agent and the loss of the gold
end an operator as a broken precondition does. The fewest steps from a test start come from an
exact A* search, used only to score rollouts.

    python -m reprel.rddl.grid_domains        # sizes
"""

from __future__ import annotations

import heapq
import itertools
import random
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import cache

import numpy as np

from reprel.core.atoms import Atom, Obj
from reprel.core.state import State
from reprel.domains import craftworld as cw
from reprel.domains import dungeon as du
from reprel.domains import office as of
from reprel.domains.craftworld_planning import OPERATORS as CW_OPS
from reprel.domains.dungeon_planning import DUNGEON_OPERATORS
from reprel.domains.office_planning import OFFICE_OPERATORS
from reprel.planning.operators import OperatorInstance, OperatorSpec

from . import goldminer_model as gold
from . import office_maps
from . import taxifuel_model as tf
from .grid_sim import SENSORS, SIMS, Act, Sim, convert
from .taxi_exact import GAMMA, TERMINAL_REWARD

STEP_REWARD = -0.1
SUCCESS, FAILURE = -1, -2
AGENT = "agent"


@dataclass(frozen=True)
class Instance:
    """One operator grounding on one layout."""

    key: str
    sim: Sim  # the layout's successor function
    op: OperatorInstance
    starts: tuple[State, ...]


@dataclass(frozen=True)
class Grid:
    name: str
    predicates: dict[str, tuple[str, ...]]
    static_predicates: frozenset[str]
    constants: frozenset[str]  # types whose objects are the same in every instance
    moves: dict[str, tuple[int, int]]  # direction -> change of the two cell coordinates
    operators: dict[str, OperatorSpec]
    instances: Callable[[str, str], list[Instance]]  # (operator, set name)
    tests: tuple[str, ...]
    bound: Callable[[str, State, dict], int]  # lower bound on the steps to finish
    max_steps: int
    # types whose objects differ between instances: predicates never name these objects
    things: frozenset[str] = frozenset()


def instance(name: str, key: str, op: OperatorInstance, starts: Iterable[State]) -> Instance:
    """The starts of one layout, given as states of the original environment."""
    states = tuple(convert(name, s) for s in starts)
    return Instance(key, SIMS[name](states[0]), op, states)


def _facts(predicates: dict[str, tuple[str, ...]]) -> dict[str, tuple[str, ...]]:
    """The predicates that RDDL keeps: no sensors."""
    return {p: k for p, k in predicates.items() if p not in SENSORS}


def cell(name: str) -> tuple[int, int]:
    _, a, b = name.split("_")
    return int(a), int(b)


def where(s: State) -> dict[str, tuple[int, int]]:
    """Object -> its cell (an object with several cells, Office's coffee, keeps one)."""
    return {a.args[0]: cell(a.args[1]) for a in s.atoms_with("at")}


def _dist(p: tuple[int, int], q: tuple[int, int]) -> int:
    return abs(p[0] - q[0]) + abs(p[1] - q[1])


# ---------------------------------------------------------------------------- MiniGrid DoorKey
def _mg():  # noqa: ANN202 - the minigrid package is imported only when used
    from reprel.domains import minigrid_domain, minigrid_planning

    return minigrid_domain, minigrid_planning


def _mg_starts(op: str, s: State) -> tuple[tuple[str, ...], list[State]]:
    """Agent on every free cell left of the door, facing every way, with the key where the plan
    has it (pickup: on the floor; unlock and reach: in hand) and, for reach, the door open."""
    md, _ = _mg()
    color = {a.args[0]: a.args[1] for a in s.atoms_with("color")}
    key = next(o for o in s.objects_of_type("item") if color[o] == color["door"])
    at = where(s)
    base = s.with_atoms(remove=[*s.atoms_with("front"), *s.atoms_with("facing"),
                                Atom("at", (AGENT, md.loc_name(*at[AGENT])))])
    if op != "pickup":
        base = base.with_atoms(add=[Atom("carrying", (key,))],
                               remove=[Atom("at", (key, md.loc_name(*at[key])))])
    if op == "reach":
        base = base.with_atoms(add=[Atom("open", ("door",))], remove=[Atom("locked", ("door",))])
    taken = {c for o, c in where(base).items()} | {cell(a.args[0]) for a in s.atoms_with("wall")}
    out = []
    for loc in sorted(s.objects_of_type("location")):
        c = cell(loc)
        if c in taken or c[0] >= at["door"][0]:
            continue
        for d in md.DIRS:
            out.append(base.with_atoms(add=[Atom("at", (AGENT, loc)), Atom("facing", (d,))]))
    return {"pickup": (key,), "unlock": ("door",), "reach": (md.GOAL,)}[op], out


# set -> (grid size, extra keys, seeds); reach may put the key down anywhere, so it trains on
# fewer layouts
MG_SETS = {
    "train": [(6, 0, 4), (6, 1, 4), (8, 0, 12), (8, 1, 12)],
    "16x16": [(16, 0, 4)], "3 extra keys": [(8, 3, 4)], "10x10 few": [(10, 1, 4)],
    "12x12 new": [(12, 1, 8)], "16x16 new": [(16, 1, 8)], "20x20 new": [(20, 1, 8)],
}
MG_SETS |= {k.replace("new", "fresh"): [(*x[:-1], 32) for x in v] for k, v in MG_SETS.items()
            if k.endswith("new")}
MG_REACH = [(6, 0, 3), (6, 1, 1), (7, 0, 1), (8, 0, 1)]


def mg_instances(op: str, set_name: str, layouts_of: str | None = None) -> list[Instance]:
    md, mp = _mg()
    spec = next(o for o in mp.DOOR_KEY_OPERATORS if o.name == op)
    first = first_seed(set_name)
    out = []
    for size, extra, n in (MG_REACH if (layouts_of or op, set_name) == ("reach", "train")
                           else MG_SETS[set_name]):
        dom = md.MiniGridDomain(task="door_key", size=size, num_distractors=extra)
        for seed in range(first, first + n):
            args, starts = _mg_starts(op, dom.reset(np.random.default_rng(seed)))
            out.append(instance("minigrid", f"{size}x{size}_k{extra}_s{seed}",
                                spec.instantiate(args), starts))
    return out


def mg_bound(op: str, s: State, b: dict) -> int:
    at = where(s)
    return _dist(at[AGENT], at[next(iter(b.values()))])


def minigrid() -> Grid:
    md, mp = _mg()
    d = md.MiniGridDomain
    return Grid("minigrid", _facts(d.predicates), d.static_predicates - {"target"},
                frozenset({"dir", "shape"}), md.DIR_VEC,
                {o.name: o for o in mp.DOOR_KEY_OPERATORS if o.name != "drop"},
                mg_instances, ("3 extra keys", "16x16"), mg_bound, 200, frozenset({"item"}))


# ---------------------------------------------------------------------------- Dungeon World
# set -> (layout, enemy counts, seeds)
DU_SETS = {
    "train": [("small", (1, 0, 0), 3), ("small", (0, 1, 0), 3), ("small", (0, 0, 1), 3),
              ("small", (1, 1, 0), 1), ("small", (0, 1, 1), 1), ("small", (1, 0, 1), 1)],
    "large room": [("large", (1, 1, 0), 2), ("large", (0, 1, 1), 2)],
    "3 enemies": [("large", (1, 1, 1), 4)],
    "large room new": [("large", (1, 1, 0), 3), ("large", (0, 1, 1), 3), ("large", (1, 0, 1), 2)],
    "3 enemies new": [("large", (1, 1, 1), 8)],
}
DU_SETS |= {k.replace("new", "fresh"): [(*x[:-1], 32) for x in v] for k, v in DU_SETS.items()
            if k.endswith("new")}


def du_instances(op: str, set_name: str) -> list[Instance]:
    first = first_seed(set_name)
    out = []
    for layout, (d, k, w), n in DU_SETS[set_name]:
        dom = du.DungeonDomain(layout=layout, dragons=d, skeletons=k, wraiths=w)
        spec = next(o for o in DUNGEON_OPERATORS if o.name == op)
        for seed in range(first, first + n):
            s = dom.reset(np.random.default_rng(seed))
            for e in dom.enemies:
                base, at = s, where(s)
                if op == "get_key_in_door":  # the enemy is dead, its key lies in its cell
                    loc = du.loc_name(at[e])
                    base = s.with_atoms(
                        add=[Atom("dead", (e,)), Atom("at", (du.key_name(e), loc)),
                             Atom("hp", (e, "hp0"))],
                        remove=[Atom("at", (e, loc)),
                                *(a for a in s.atoms_with("hp") if a.args[0] == e)])
                    base = base.with_atoms(remove=[Atom("hp", (e, "hp0"))])
                base = base.with_atoms(remove=[Atom("at", (AGENT, du.loc_name(at[AGENT]))),
                                               *s.atoms_with("facing")])
                taken = set(where(base).values())
                starts = [base.with_atoms(add=[Atom("at", (AGENT, du.loc_name(c))),
                                               Atom("facing", (AGENT, f))])
                          for c in dom.floor if c not in taken and dom._solvable(
                              c, [x for o, x in at.items() if o in dom.enemies])
                          for f in du.MOVES]
                arg = e if op == "attack_enemy" else du.key_name(e)
                out.append(instance("dungeon", f"{layout}_{d}{k}{w}_s{seed}_{arg}",
                                    spec.instantiate((arg,)), starts))
    return out


def du_bound(op: str, s: State, b: dict) -> int:
    at = where(s)
    x = next(iter(b.values()))
    if op == "attack_enemy":
        return _dist(at[AGENT], at[x]) - 1 + du.DungeonDomain.hp_of(s, x)
    if x in at:
        return _dist(at[AGENT], at[x]) - 1 + 1 + max(_dist(at[x], at["door"]) - 2, 0) + 1
    return _dist(at[AGENT], at["door"])


DUNGEON = Grid(
    "dungeon", du.DungeonDomain.predicates, du.DungeonDomain.static_predicates,
    frozenset({"dir", "kind", "level"}), du.MOVES, {o.name: o for o in DUNGEON_OPERATORS},
    du_instances, ("large room", "3 enemies"), du_bound, 100,
    frozenset({"enemy", "key"}))


# ---------------------------------------------------------------------------- Office World
# set -> (rooms across and up, seeds, items). The maps follow the rules of the original 12 x 9 map
# (``office_maps``); its size is the held-out validation's.
OF_ITEMS = {3: ("a", "mail", "coffee"), 6: ("a", "b", "c", "d", "mail", "coffee")}
OF_SETS = {
    "train": [((2, 2), 6, 3), ((3, 2), 6, 3)], "12x9": [((4, 3), 4, 3)],
    "15x12 new": [((5, 4), 8, 6)], "18x15 new": [((6, 5), 8, 6)], "21x18 new": [((7, 6), 8, 6)]}
OF_SETS |= {k.replace("new", "fresh"): [(r, 32, n) for r, _, n in v] for k, v in OF_SETS.items()
            if k.endswith("new")}


def of_instances(op: str, set_name: str) -> list[Instance]:
    spec = next(o for o in OFFICE_OPERATORS if o.name == op)
    first = first_seed(set_name)
    out = []
    for rooms, n, k in OF_SETS[set_name]:
        for seed in range(first, first + n):
            base = office_maps.layout(rooms, OF_ITEMS[k], seed)
            plants = {a.args[0] for a in base.atoms_with("plant")}
            size = "x".join(str(office_maps.ROOM * r) for r in rooms)
            for x in OF_ITEMS[k] if op == "pickup" else of.DELIVERABLE:
                mine = {a.args[1] for a in base.atoms_with("at")
                        if a.args[0] == (x if op == "pickup" else "office")}
                extra = [] if op == "pickup" else [Atom("with", (x,))]
                starts = [base.with_atoms(add=[Atom("at", (AGENT, loc)), *extra])
                          for loc in sorted(base.objects_of_type("location"))
                          if loc not in mine | plants]
                out.append(instance("office", f"{size}_s{seed}_{x}", spec.instantiate((x,)),
                                    starts))
    return out


def of_bound(op: str, s: State, b: dict) -> int:
    here = where(s)[AGENT]
    goals = ([a.args[1] for a in s.atoms_with("at") if a.args[0] == b["X"]] if op == "pickup"
             else [a.args[0] for a in s.atoms_with("office")])
    return min(_dist(here, cell(c)) for c in goals)


OFFICE = Grid(
    "office", of.OfficeDomain.predicates, of.OfficeDomain.static_predicates, frozenset({"dir"}),
    of.DIRECTIONS, {o.name: o for o in OFFICE_OPERATORS}, of_instances, ("12x9",),
    of_bound, 100, frozenset({"item"}))


# ---------------------------------------------------------------------------- CraftWorld
# Small boards for exact Q*: size and object kinds after the hammer. Every board has rocks, trees,
# wheat and bread, as the original's. An object that can be carried (axe, sticks) multiplies the
# states of pick, so only its 4x4 boards have both.
CW_PICK = [(4, "axe sticks rock tree wheat bread"), (4, "sticks rock tree tree wheat bread"),
           (4, "axe rock tree wheat bread"), (5, "sticks rock rock tree wheat bread"),
           (5, "axe rock tree tree wheat bread bread"),
           (6, "sticks rock rock tree tree wheat wheat bread"),
           (6, "sticks rock rock rock tree tree tree wheat bread")]
CW_GOTO = [(4, "axe sticks rock tree wheat bread"), (5, "axe sticks rock tree wheat bread"),
           (5, "axe sticks sticks rock tree wheat bread"),
           (5, "axe sticks rock rock tree tree wheat bread"),
           (6, "axe sticks sticks rock rock tree tree wheat bread"),
           (6, "axe sticks rock tree tree tree wheat bread bread"),
           (6, "axe sticks sticks rock rock rock tree tree wheat wheat bread")]
CW_TESTS = {"8x8": (8, 8, 14), "10x10": (10, 15, 25),  # size, extra objects (the original's 15-25)
            "10x10 new": (10, 15, 25), "12x12 new": (12, 22, 36), "14x14 new": (14, 30, 49)}
CW_TESTS |= {k.replace("new", "fresh"): v for k, v in CW_TESTS.items() if k.endswith("new")}
# Sets of held-out validation (``same_validate``): 8 maps that no other study has used. A set named
# "... fresh" is drawn like "... new" with other seeds and has 32 maps (``same_no_feedback``).
NEW_SEEDS = range(200, 208)
FRESH_SEEDS = range(600, 632)


def first_seed(set_name: str) -> int:
    return (0 if set_name == "train" else NEW_SEEDS[0] if set_name.endswith("new")
            else FRESH_SEEDS[0] if set_name.endswith("fresh") else 100)


def cw_layout(size: int, kinds: str, seed: int) -> tuple[cw.CraftWorldDomain, State]:
    dom = cw.CraftWorldDomain(size=size)
    count: dict[str, int] = {}
    names = [cw.HAMMER]
    for k in kinds.split():
        count[k] = count.get(k, 0) + 1
        names.append(f"{k}_{count[k]}")
    cells = np.random.default_rng(seed).permutation(size * size)[: len(names)]
    objects = {Obj(AGENT, "agent")}
    objects |= {Obj(cw.loc_name((r, c)), "location") for r in range(size) for c in range(size)}
    objects |= {Obj(n, cw.kind(n)) for n in names}
    atoms = {Atom("at", (n, cw.loc_name(divmod(int(k), size))))
             for n, k in zip(names, cells, strict=True)}
    return dom, State(frozenset(atoms), frozenset(objects))


def cw_instances(op: str, set_name: str, layouts_of: str | None = None) -> list[Instance]:
    if set_name == "train":
        board = layouts_of or op
        layouts = [(f"{n}x{n}_{i}_s{seed}", *cw_layout(n, kinds, seed))
                   for i, (n, kinds) in enumerate(CW_PICK if board == "pick" else CW_GOTO)
                   for seed in range(1 if board == "pick" and "axe sticks" in kinds else 3)]
    else:
        n, lo, hi = CW_TESTS[set_name]
        dom = cw.CraftWorldDomain(size=n, min_extra=lo, max_extra=hi)
        layouts = []
        first = first_seed(set_name)
        for seed in range(first, first + (
                4 if first == 100 else len(FRESH_SEEDS) if first == FRESH_SEEDS[0] else 8)):
            s = dom.reset(np.random.default_rng(seed))
            s = s.with_atoms(remove=[Atom("at", (AGENT, cw.loc_name(where(s)[AGENT]))), *(
                a for a in s.atoms if a.pred in cw.DYNAMIC_PREDS)])
            layouts.append((f"{n}x{n}_s{seed}", dom, s))
    spec = CW_OPS["build_house"][0 if op == "pick" else 1]
    out = []
    for key, dom, base in layouts:
        at = where(base)
        targets = [cw.HAMMER]
        if op == "go_to":  # hammer in hand (it is carried on the agent's cell)
            base = base.with_atoms(add=[Atom("holding", (cw.HAMMER,))], remove=[
                Atom("at", (cw.HAMMER, cw.loc_name(at.pop(cw.HAMMER))))])
            targets = sorted(o for o in base.objects_of_type("sticks"))
        full = set(at.values())
        # the agent may stand on the hammer; every other start cell is empty
        free = [(r, c) for r in range(dom.size) for c in range(dom.size)
                if (r, c) not in full or (op == "pick" and (r, c) == at[cw.HAMMER])]
        starts = []
        for c in free:
            loc = cw.loc_name(c)
            s = base.with_atoms(add=[Atom("at", (AGENT, loc))] + (
                [Atom("at", (cw.HAMMER, loc))] if op == "go_to" else []))
            starts.append(s)
        for t in targets if set_name == "train" else targets[:2]:
            out.append(instance("craftworld", f"{key}_{t}", spec.instantiate((t,)), starts))
    return out


def cw_bound(op: str, s: State, b: dict) -> int:
    at = where(s)
    return _dist(at[AGENT], at[next(iter(b.values()))]) + (op == "pick")


CRAFTWORLD = Grid(
    "craftworld", _facts(cw.CraftWorldDomain.predicates), frozenset(), frozenset({"dir"}),
    cw.MOVES, {o.name: o for o in CW_OPS["build_house"]}, cw_instances, ("8x8", "10x10"), cw_bound,
    100, frozenset({"hammer", "axe", "sticks", "rock", "tree", "wheat", "bread"}))


# ---------------------------------------------------------------------------- Gold Miner
# set -> (rows, columns, seeds)
GM_SETS = {"train": [(3, 3, 4), (3, 4, 4), (4, 3, 4), (4, 4, 2)],
           "6x6": [(6, 6, 20)], "8x8": [(8, 8, 20)], "6x6 few": [(6, 6, 4)],
           "6x6 40": [(6, 6, 40)],
           "8x8 new": [(8, 8, 8)], "10x10 new": [(10, 10, 8)], "12x12 new": [(12, 12, 8)]}
GM_SETS |= {k.replace("new", "fresh"): [(*x[:-1], 32) for x in v] for k, v in GM_SETS.items()
            if k.endswith("new")}
GM_PLAN = (("get", gold.LASER), ("reach", gold.GOLD), ("get", gold.BOMB), ("mine", gold.GOLD))


def gm_layouts(set_name: str) -> list[tuple[str, State, tuple[int, int]]]:
    """(key, map without the robot, the generator's cell of the robot)."""
    first = first_seed(set_name)
    return [(f"{r}x{c}_s{seed}", *gold.layout(r, c, seed)) for r, c, n in GM_SETS[set_name]
            for seed in range(first, first + n)]


@cache
def _gm_chain(set_name: str) -> list[tuple[str, int, OperatorInstance, State]]:
    """(map, place in the plan, operator, the state in which it starts) when every operator before
    it was done in its fewest steps."""
    out = []
    for key, base, robot in gm_layouts(set_name):
        s = base.with_atoms(add=[Atom("at", (AGENT, gold.loc(robot)))])
        for k, (op, x) in enumerate(GM_PLAN):
            inst = instance("goldminer", key, gold.OPERATORS[op].instantiate((x,)), [s])
            out.append((key, k, inst.op, s))
            env = Env(GOLDMINER, op, [inst])
            if op != "mine":
                s = shortest(env, 0)[1]
    return out


def gm_instances(op: str, set_name: str) -> list[Instance]:
    return [instance("goldminer", f"{key}_{k}", o, [s]) for key, k, o, s in _gm_chain(set_name)
            if o.spec.name == op]


def gm_resets(set_name: str) -> list[Instance]:
    """Every map with the robot on any cell of the first column but the supply's."""
    out = []
    for key, base, _ in gm_layouts(set_name):
        supply = gold.place(base, gold.LASER)
        starts = [base.with_atoms(add=[Atom("at", (AGENT, x))])
                  for x in sorted(base.objects_of_type("location"))
                  if cell(x)[1] == 0 and cell(x) != supply]
        out.append(instance("goldminer", key, gold.OPERATORS["get"].instantiate((gold.LASER,)),
                            starts))
    return out


GOLDMINER = Grid(
    "goldminer", gold.PREDICATES, gold.STATIC, frozenset({"dir"}), gold.MOVES, gold.OPERATORS,
    gm_instances, ("6x6", "8x8"), gold.bound, 100)  # the laser, the bomb and the gold are constants


# ---------------------------------------------------------------------------- Taxi with fuel
# set -> (size, seeds, passengers, places to wait at and to go to, tank); tank None: drawn per map
TF_SETS = {
    "train": [(4, 6, 2, 4, tf.TANK), (5, 6, 2, 4, tf.TANK), (6, 6, 2, 4, tf.TANK)],
    "8x8": [(8, 8, 2, 4, None)],
    "10x10 new": [(10, 8, 2, 4, None)], "12x12 new": [(12, 8, 2, 4, None)],
    "10x10 8 places new": [(10, 8, 2, 8, None)],
    "20x20 4 passengers new": [(20, 8, 4, 4, None)]}
TF_SETS |= {k.replace("new", "fresh"): [(n, 32, *x) for n, _, *x in v] for k, v in TF_SETS.items()
            if k.endswith("new")}
TF_STARTS = 200  # per map outside of training; there: every cell with every amount of fuel


def tf_instances(op: str, set_name: str) -> list[Instance]:
    """The passengers before P are delivered already, as in the plan."""
    first, out = first_seed(set_name), []
    for n, seeds, k, places, tank in TF_SETS[set_name]:
        for seed in range(first, first + seeds):
            base = tf.layout(n, seed, tank, k, places)
            goal = {a.args[0]: a.args[1] for a in base.atoms_with("dest")}
            wait = {a.args[0]: a.args[1] for a in base.atoms_with("at")}
            pairs = [(c, f) for c, far in sorted(tf.home(base).items())
                     for f in range(far, tf.level(base, "tank") + 1)]
            if set_name != "train":
                pairs = random.Random(seed).sample(pairs, min(TF_STARTS, len(pairs)))
            for p in sorted(wait):
                mine = [Atom("at", (p, wait[p]))]
                s = base if op == "pickup" else base.with_atoms(
                    add=[Atom("carried", (p,))], remove=mine)
                before = [q for q in wait if q < p]
                s = s.with_atoms(remove=[Atom("at", (q, wait[q])) for q in before]).with_atoms(
                    add=[x for q in before for x in (
                        Atom("at", (q, goal[q])), Atom("delivered", (q,)))])
                out.append(instance("taxifuel", f"{n}x{n}_{places}_{k}_s{seed}_{p}",
                                    tf.OPERATORS[op].instantiate((p,)),
                                    [tf.place(s, c, f) for c, f in pairs]))
    return out


def tf_bound(op: str, s: State, b: dict) -> int:
    pred = "at" if op == "pickup" else "dest"
    goal = next(cell(a.args[1]) for a in s.atoms_with(pred) if a.args[0] == b["P"])
    return _dist(where(s)[AGENT], goal) + 1


TAXIFUEL = Grid(
    "taxifuel", tf.PREDICATES, tf.STATIC, frozenset({"dir", "level"}), tf.MOVES, tf.OPERATORS,
    tf_instances, ("10x10 new", "12x12 new"), tf_bound, 100, frozenset({"passenger"}))


def resets(name: str, op: str) -> list[Instance]:
    """The training layouts of ``op`` after a normal reset: the states in which the plan's first
    operator starts, with the agent on any free cell."""
    if name == "minigrid":
        return mg_instances("pickup", "train", op)
    if name == "craftworld":
        return cw_instances("pick", "train", op)
    if name == "goldminer":
        return gm_resets("train")
    g = grid(name)
    return g.instances(next(iter(g.operators)), "train")


@cache
def grid(name: str) -> Grid:
    return minigrid() if name == "minigrid" else {
        g.name: g for g in (DUNGEON, OFFICE, CRAFTWORLD, GOLDMINER, TAXIFUEL)}[name]


NAMES = ("minigrid", "dungeon", "office", "craftworld", "goldminer", "taxifuel")
OPS = [(n, op) for n, ops in (
    ("minigrid", ("pickup", "unlock", "reach")), ("dungeon", ("attack_enemy", "get_key_in_door")),
    ("office", ("pickup", "deliver")), ("craftworld", ("pick", "go_to")),
    ("goldminer", ("get", "reach", "mine")),
    ("taxifuel", ("pickup", "drop"))) for op in ops]


def lost(name: str, s: State) -> bool:
    """The task can no longer be done: the Dungeon's agent is dead, the gold destroyed, or the
    taxi without the fuel to drive to the station."""
    if name == "dungeon":
        return s.holds(Atom("hp", (AGENT, "hp0")))
    if name == "taxifuel":
        return tf.lost(s)
    return name == "goldminer" and gold.place(s, gold.GOLD) is None and gold.held(s) != gold.GOLD


# ---------------------------------------------------------------------------- exploration
class Env:
    """The members (instance, state with the operator unfinished) of some instances, numbered as
    they are met; ``rows(m)`` has the applicable actions of a member and what each leads to."""

    def __init__(self, dom: Grid, op: str, instances: list[Instance]) -> None:
        self.dom, self.op, self.instances = dom, op, instances
        self.members: list[tuple[int, State]] = []
        self._index: dict[tuple[int, State], int] = {}
        self._rows: list[list[tuple[Act, int, State]] | None] = []
        self._ends: dict[State, State] = {}  # one copy of every state in which the operator ended
        self.starts = [self._add(i, s) for i, inst in enumerate(instances) for s in inst.starts]

    def _add(self, i: int, s: State) -> int:
        m = self._index.setdefault((i, s), len(self.members))
        if m == len(self.members):
            self.members.append((i, s))
            self._rows.append(None)
        return m

    def binding(self, m: int) -> dict[str, str]:
        op = self.instances[self.members[m][0]].op
        return dict(zip(op.spec.roles, op.args, strict=True))

    def end(self, i: int, t: State) -> int | None:
        """SUCCESS or FAILURE if instance ``i``'s operator ends in ``t``."""
        op = self.instances[i].op
        if self.dom.name == "goldminer":
            done = gold.ended(self.op, t, dict(zip(op.spec.roles, op.args, strict=True)))
            return None if done is None else SUCCESS if done else FAILURE
        if op.is_terminated(t, signature=self.dom.predicates):
            return SUCCESS
        if lost(self.dom.name, t) or not op.precondition_holds(t, signature=self.dom.predicates):
            return FAILURE
        return None

    def rows(self, m: int) -> list[tuple[Act, int, State]]:
        """(action, next member or SUCCESS or FAILURE, next state) of every applicable action."""
        r = self._rows[m]
        if r is None:
            i, s = self.members[m]
            r = []
            for a, t in self.instances[i].sim.successors(s):
                end = self.end(i, t)
                j = self._add(i, t) if end is None else end
                r.append((a, j, self.members[j][1] if j >= 0 else self._ends.setdefault(t, t)))
            self._rows[m] = r
        return r

    def reward(self, m: int, r: int) -> float:
        """The environment's reward of row ``r`` of member ``m``."""
        return self.instances[self.members[m][0]].sim.reward(self.rows(m)[r][0])

    def outcome(self, j: int) -> int:
        """``j``, or FAILURE if no action applies in member ``j``: CraftWorld's agent can hold a
        tool that opens none of its neighbour cells, on a cell where it cannot be dropped."""
        return FAILURE if j >= 0 and not self.rows(j) else j

    def lifted(self, m: int, a: Act) -> tuple[str, str | None, str | None]:
        """``a`` without names: the action's name, its object as the operator's role or "other",
        and the direction or side of its cell or direction argument."""
        if a.way is not None or not a.args:
            return a.name, None, a.way
        roles = {x: r for r, x in self.binding(m).items()}
        return a.name, roles.get(a.args[0], "other"), None

    def lifted_rows(self, m: int) -> list[tuple[str, str | None, str | None]]:
        return [self.lifted(m, a) for a, _, _ in self.rows(m)]

    def explore(self) -> None:
        for m in itertools.count():
            if m >= len(self.members):
                return
            self.rows(m)


def solve(env: Env) -> np.ndarray:
    """Exact Q* of every row of a completely explored ``env`` (rows in member order)."""
    m = np.array([m for m in range(len(env.members)) for _ in env.rows(m)])
    j = np.array([j for m in range(len(env.members)) for _, j, _ in env.rows(m)])
    r = np.array([env.reward(m, r) for m in range(len(env.members)) for r in range(
        len(env.rows(m)))]) + TERMINAL_REWARD * ((j == SUCCESS) * 1.0 - (j == FAILURE))
    v = np.zeros(len(env.members))
    while True:
        q = r + GAMMA * np.where(j >= 0, v[np.maximum(j, 0)], 0.0)
        new = np.full(len(v), -np.inf)
        np.maximum.at(new, m, q)
        if np.abs(new - v).max() < 1e-10:
            return q
        v = new


def fewest_steps(env: Env, m: int, cap: int = 60_000) -> int | None:
    """Exact fewest steps from member ``m`` to the operator's end; None as in ``shortest``."""
    found = shortest(env, m, cap)
    return None if found is None else found[0]


def shortest(env: Env, m: int, cap: int = 60_000) -> tuple[int, State] | None:
    """Exact fewest steps from member ``m`` to the operator's end (A*) and a state in which they
    end it; None if it cannot be reached, or if ``cap`` states were not enough."""
    i, s0 = env.members[m]
    b = env.binding(m)
    best = {s0: 0}
    ends: set[State] = set()
    tick = itertools.count()
    queue = [(env.dom.bound(env.op, s0, b), next(tick), 0, s0)]
    while queue and len(best) < cap:
        f, _, g, s = heapq.heappop(queue)
        if f == g and s in ends:
            return g, s
        if g > best[s]:
            continue
        for _, t in env.instances[i].sim.successors(s):
            end = env.end(i, t)
            if end == SUCCESS:
                ends.add(t)
                heapq.heappush(queue, (g + 1, -1 - next(tick), g + 1, t))
            elif end is None and g + 1 < best.get(t, 10**9):
                best[t] = g + 1
                heapq.heappush(queue, (g + 1 + env.dom.bound(env.op, t, b), next(tick), g + 1, t))
    return None


def main() -> int:
    import time

    for name, op in OPS:
        t0 = time.time()
        for inst in grid(name).instances(op, "train"):
            env = Env(grid(name), op, [inst])
            env.explore()
            print(name, op, inst.key, len(inst.starts), len(env.members), flush=True)
        print("  test starts", {t: sum(len(x.starts) for x in grid(name).instances(op, t))
                                for t in grid(name).tests}, f"{time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
