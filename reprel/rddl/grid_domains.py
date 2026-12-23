"""MiniGrid DoorKey, Dungeon World, Office World and CraftWorld for the abstraction comparison.

The planning domains (``planning_domains``) are RDDL; these four use the repository's own
simulators (``reprel/domains``): same predicates, same actions, same step rules, nothing
re-encoded. An instance is (operator, its objects, a layout, the start states). Its state space is
what the operator can reach from the starts while its precondition holds and it is not finished:

  minigrid    pickup(X), unlock(D), reach(G)       train 6x6 to 8x8     test 16x16, 3 extra keys
  dungeon     attack_enemy(E), get_key_in_door(K)  train small room     test large room, 3 enemies
  office      pickup(X), deliver(X)                train 3 items        test new places, 6 items
  craftworld  pick(P), go_to(P)                    train 4x4 to 6x6     test 8x8, 10x10

``Env`` explores an instance step by step, so a test instance is never enumerated (an 8x8
CraftWorld has millions of states); training instances are explored completely and solved exactly
with the reward of ``planning_exact``. The death of the Dungeon's agent ends an operator as a
broken precondition does. The fewest steps from a test start come from an exact A* search, used
only to score rollouts.

    python -m reprel.rddl.grid_domains        # sizes
"""

from __future__ import annotations

import heapq
import itertools
from collections.abc import Callable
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

from .taxi_exact import GAMMA, TERMINAL_REWARD

STEP_REWARD = -0.1
SUCCESS, FAILURE = -1, -2
AGENT = "agent"


@dataclass(frozen=True)
class Instance:
    """One operator grounding on one layout."""

    key: str
    domain: object  # the simulator; its ``step`` holds for every state of the layout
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
    dom = md.MiniGridDomain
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
            t = base.with_atoms(add=[Atom("at", (AGENT, loc)), Atom("facing", (d,))])
            out.append(t.with_atoms(add=[dom._front(t)]))
    return {"pickup": (key,), "unlock": ("door",), "reach": (md.GOAL,)}[op], out


# set -> (grid size, extra keys, seeds); reach may put the key down anywhere, so it trains on
# fewer layouts
MG_SETS = {
    "train": [(6, 0, 4), (6, 1, 4), (8, 0, 12), (8, 1, 12)],
    "16x16": [(16, 0, 4)], "3 extra keys": [(8, 3, 4)],
}
MG_REACH = [(6, 0, 3), (6, 1, 1), (7, 0, 1), (8, 0, 1)]


def mg_instances(op: str, set_name: str) -> list[Instance]:
    md, mp = _mg()
    spec = next(o for o in mp.DOOR_KEY_OPERATORS if o.name == op)
    first = 0 if set_name == "train" else 100
    out = []
    for size, extra, n in MG_REACH if (op, set_name) == ("reach", "train") else MG_SETS[set_name]:
        dom = md.MiniGridDomain(task="door_key", size=size, num_distractors=extra)
        for seed in range(first, first + n):
            args, starts = _mg_starts(op, dom.reset(np.random.default_rng(seed)))
            out.append(Instance(f"{size}x{size}_k{extra}_s{seed}", dom, spec.instantiate(args),
                                tuple(starts)))
    return out


def mg_bound(op: str, s: State, b: dict) -> int:
    at = where(s)
    return _dist(at[AGENT], at[next(iter(b.values()))])


def minigrid() -> Grid:
    md, mp = _mg()
    d = md.MiniGridDomain
    return Grid("minigrid", d.predicates, d.static_predicates,
                frozenset({"dir", "shape", "sensed"}), md.DIR_VEC,
                {o.name: o for o in mp.DOOR_KEY_OPERATORS if o.name != "drop"},
                mg_instances, ("3 extra keys", "16x16"), mg_bound, 200)


# ---------------------------------------------------------------------------- Dungeon World
# set -> (layout, enemy counts, seeds)
DU_SETS = {
    "train": [("small", (1, 0, 0), 3), ("small", (0, 1, 0), 3), ("small", (0, 0, 1), 3),
              ("small", (1, 1, 0), 1), ("small", (0, 1, 1), 1), ("small", (1, 0, 1), 1)],
    "large room": [("large", (1, 1, 0), 2), ("large", (0, 1, 1), 2)],
    "3 enemies": [("large", (1, 1, 1), 4)],
}


def du_instances(op: str, set_name: str) -> list[Instance]:
    first = 0 if set_name == "train" else 100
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
                out.append(Instance(f"{layout}_{d}{k}{w}_s{seed}_{arg}", dom,
                                    spec.instantiate((arg,)), tuple(starts)))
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
    du_instances, ("large room", "3 enemies"), du_bound, 100)


# ---------------------------------------------------------------------------- Office World
OF_ITEMS = {"train": ("a", "mail", "coffee"), "new places": ("a", "mail", "coffee"),
            "6 items": ("a", "b", "c", "d", "mail", "coffee")}
OF_SEEDS = {"train": range(4), "new places": range(100, 104), "6 items": range(200, 204)}


def of_layout(items: tuple[str, ...], seed: int) -> tuple[of.OfficeDomain, State]:
    """The Office map with ``items`` and the office on cells drawn with ``seed`` (coffee on two,
    as in the original; none on a plant), and the agent not placed."""
    dom = of.OfficeDomain(random_items=True, random_office=True)
    cells = [(x, y) for x in range(of.WIDTH) for y in range(of.HEIGHT) if (x, y) not in of.PLANTS]
    names = [i for i in (*items, "office") for _ in range(2 if i == "coffee" else 1)]
    pick = np.random.default_rng(seed).choice(len(cells), len(names), replace=False)
    atoms = {Atom("at", (n, of.loc_name(cells[k]))) for n, k in zip(names, pick, strict=True)}
    atoms.add(Atom("office", (of.loc_name(cells[pick[-1]]),)))
    objects = frozenset(o for o in dom._objects if o.type != "item" or o.name in names)
    return dom, State(dom._static | atoms, objects)


def of_instances(op: str, set_name: str) -> list[Instance]:
    spec = next(o for o in OFFICE_OPERATORS if o.name == op)
    items = OF_ITEMS[set_name]
    out = []
    for seed in OF_SEEDS[set_name]:
        dom, base = of_layout(items, seed)
        for x in items if op == "pickup" else of.DELIVERABLE:
            mine = {a.args[1] for a in base.atoms_with("at")
                    if a.args[0] == (x if op == "pickup" else "office")}
            extra = [] if op == "pickup" else [Atom("with", (x,))]
            starts = [base.with_atoms(add=[Atom("at", (AGENT, loc)), *extra])
                      for loc in sorted(base.objects_of_type("location")) if loc not in mine]
            out.append(Instance(f"{len(items)}i_s{seed}_{x}", dom, spec.instantiate((x,)),
                                tuple(starts)))
    return out


def of_bound(op: str, s: State, b: dict) -> int:
    x = next(iter(b.values())) if op == "pickup" else "office"
    here = where(s)[AGENT]
    return min(_dist(here, cell(a.args[1])) for a in s.atoms_with("at") if a.args[0] == x)


OFFICE = Grid(
    "office", of.OfficeDomain.predicates, of.OfficeDomain.static_predicates, frozenset({"dir"}),
    of.DIRECTIONS, {o.name: o for o in OFFICE_OPERATORS}, of_instances, ("new places", "6 items"),
    of_bound, 100)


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
CW_TESTS = {"8x8": (8, 8, 14), "10x10": (10, 15, 25)}  # size, extra objects (the original's 15-25)


def cw_layout(size: int, kinds: str, seed: int) -> tuple[cw.CraftWorldDomain, State]:
    dom = cw.CraftWorldDomain(size=size)
    count: dict[str, int] = {}
    names = [cw.HAMMER]
    for k in kinds.split():
        count[k] = count.get(k, 0) + 1
        names.append(f"{k}_{count[k]}")
    cells = np.random.default_rng(seed).permutation(size * size)[: len(names)]
    objects = {Obj(AGENT, "agent"), Obj("wall", "sensed"), Obj("cell", "sensed")}
    objects |= {Obj(d, "dir") for d in cw.SENSOR_DIRS}
    objects |= {Obj(cw.loc_name((r, c)), "location") for r in range(size) for c in range(size)}
    objects |= {Obj(n, cw.kind(n)) for n in names}
    atoms = {Atom("at", (n, cw.loc_name(divmod(int(k), size))))
             for n, k in zip(names, cells, strict=True)}
    return dom, State(frozenset(atoms), frozenset(objects))


def cw_instances(op: str, set_name: str) -> list[Instance]:
    if set_name == "train":
        layouts = [(f"{n}x{n}_{i}_s{seed}", *cw_layout(n, kinds, seed))
                   for i, (n, kinds) in enumerate(CW_PICK if op == "pick" else CW_GOTO)
                   for seed in range(1 if op == "pick" and "axe sticks" in kinds else 3)]
    else:
        n, lo, hi = CW_TESTS[set_name]
        dom = cw.CraftWorldDomain(size=n, min_extra=lo, max_extra=hi)
        layouts = []
        for seed in range(100, 104):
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
            starts.append(s.with_atoms(add=dom._sensors(s, loc, dom.size)))
        for t in targets if set_name == "train" else targets[:2]:
            out.append(Instance(f"{key}_{t}", dom, spec.instantiate((t,)), tuple(starts)))
    return out


def cw_bound(op: str, s: State, b: dict) -> int:
    at = where(s)
    return _dist(at[AGENT], at[next(iter(b.values()))]) + (op == "pick")


CRAFTWORLD = Grid(
    "craftworld", cw.CraftWorldDomain.predicates, frozenset(), frozenset({"dir", "sensed"}),
    cw.MOVES, {o.name: o for o in CW_OPS["build_house"]}, cw_instances, ("8x8", "10x10"), cw_bound,
    100)


@cache
def grid(name: str) -> Grid:
    return minigrid() if name == "minigrid" else {
        g.name: g for g in (DUNGEON, OFFICE, CRAFTWORLD)}[name]


NAMES = ("minigrid", "dungeon", "office", "craftworld")
OPS = [(n, op) for n, ops in (
    ("minigrid", ("pickup", "unlock", "reach")), ("dungeon", ("attack_enemy", "get_key_in_door")),
    ("office", ("pickup", "deliver")), ("craftworld", ("pick", "go_to"))) for op in ops]


# ---------------------------------------------------------------------------- exploration
class Env:
    """The members (instance, state with the operator unfinished) of some instances, numbered as
    they are met; ``rows(m)`` steps every action once."""

    def __init__(self, dom: Grid, op: str, instances: list[Instance]) -> None:
        self.dom, self.op, self.instances = dom, op, instances
        self.members: list[tuple[int, State]] = []
        self._index: dict[tuple[int, State], int] = {}
        self._rows: list[list[tuple[str, int, State]] | None] = []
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

    def step(self, i: int, s: State, a: str) -> tuple[State, int | None]:
        """Next state, and SUCCESS, FAILURE or None (the operator goes on)."""
        inst = self.instances[i]
        tr = inst.domain.step(s, a, None)
        t = tr.next_state
        if inst.op.is_terminated(t, signature=self.dom.predicates):
            return t, SUCCESS
        dead = self.dom.name == "dungeon" and t.holds(Atom("hp", (AGENT, "hp0")))
        if dead or not inst.op.precondition_holds(t, signature=self.dom.predicates):
            return t, FAILURE
        return t, None

    def rows(self, m: int) -> list[tuple[str, int, State]]:
        r = self._rows[m]
        if r is None:
            i, s = self.members[m]
            r = []
            for a in self.instances[i].domain.actions:
                t, end = self.step(i, s, a)
                j = self._add(i, t) if end is None else end
                r.append((a, j, self.members[j][1] if j >= 0 else self._ends.setdefault(t, t)))
            self._rows[m] = r
        return r

    def explore(self) -> None:
        for m in itertools.count():
            if m >= len(self.members):
                return
            self.rows(m)


def solve(env: Env) -> np.ndarray:
    """Exact Q* of every row of a completely explored ``env`` (rows in member order)."""
    m = np.array([m for m in range(len(env.members)) for _ in env.rows(m)])
    j = np.array([j for m in range(len(env.members)) for _, j, _ in env.rows(m)])
    r = STEP_REWARD + TERMINAL_REWARD * ((j == SUCCESS) * 1.0 - (j == FAILURE))
    v = np.zeros(len(env.members))
    while True:
        q = r + GAMMA * np.where(j >= 0, v[np.maximum(j, 0)], 0.0)
        new = np.full(len(v), -np.inf)
        np.maximum.at(new, m, q)
        if np.abs(new - v).max() < 1e-10:
            return q
        v = new


def fewest_steps(env: Env, m: int, cap: int = 60_000) -> int | None:
    """Exact fewest steps from member ``m`` to the operator's end (A*); None if it cannot be
    reached, or if ``cap`` states were not enough."""
    i, s0 = env.members[m]
    inst = env.instances[i]
    b = env.binding(m)
    best = {s0: 0}
    tick = itertools.count()
    queue = [(env.dom.bound(env.op, s0, b), next(tick), 0, s0)]
    while queue and len(best) < cap:
        f, _, g, s = heapq.heappop(queue)
        if s is None:
            return g
        if g > best[s]:
            continue
        for a in inst.domain.actions:
            t, end = env.step(i, s, a)
            if end == SUCCESS:
                heapq.heappush(queue, (g + 1, -1, g + 1, None))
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
