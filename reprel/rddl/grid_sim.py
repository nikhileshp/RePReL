"""MiniGrid DoorKey, Dungeon World, Office World, CraftWorld and Gold Miner in RDDL, with actions
that name what they act on: ``move(l_2_3)``, ``pickup(hammer_1)``, ``attack(dragon_0)``.

Each domain (``<name>/domain.rddl``) has an adapter, an instance writer and a ``Sim``: a Python
successor function over the same atoms. The comparison explores millions of transitions, so it uses
the successor function; ``tests/test_rddl_grid.py`` checks it against the RDDL simulator (the
applicable actions and every next state) and against the original Python environment (Gold Miner has
none: its original is a PDDL domain).

Layouts (``layout_*``) are those of the original environments' resets.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from reprel.core.atoms import Atom, Obj
from reprel.core.state import State
from reprel.domains import craftworld as cw
from reprel.domains import dungeon as du
from reprel.domains import office as of

from . import goldminer_model as gold
from . import taxifuel_model as tf
from .bridge import Adapter, AtomMap, RDDLEnv, write_instance

AGENT, GOAL, DOOR = "agent", "goal", "door"
STEP_REWARD, PLANT_REWARD = -0.1, -1.0  # Office: added when the agent moves against a plant
MG_DIRS = ("east", "south", "west", "north")  # clockwise
MG_VEC = {"east": (1, 0), "south": (0, 1), "west": (-1, 0), "north": (0, -1)}
VEC = {"craftworld": cw.MOVES, "minigrid": MG_VEC, "office": of.DIRECTIONS, "dungeon": du.MOVES,
       "goldminer": gold.MOVES, "taxifuel": tf.MOVES}
Cell = tuple[int, int]


def cell(name: str) -> Cell:
    _, a, b = name.split("_")
    return int(a), int(b)


def loc(c: Cell) -> str:
    return f"l_{c[0]}_{c[1]}"


@dataclass(frozen=True)
class Act:
    """A ground action. ``way`` relates a cell or direction argument to the agent: the direction of
    the cell from the agent's, or the side (left, right) of a turn."""

    name: str
    args: tuple[str, ...] = ()
    way: str | None = None

    def __str__(self) -> str:
        return f"{self.name}({','.join(self.args)})" if self.args else f"{self.name}()"


def _at(x: str, c: Cell) -> Atom:
    return Atom("at", (x, loc(c)))


class Sim:
    """The successor function of one layout (its static atoms are read from ``s0``)."""

    name: str

    def __init__(self, s0: State) -> None:
        self.kind = dict(s0.types())
        self.cells = {cell(x) for x in s0.objects_of_type("location")}
        self.vec = VEC[self.name]

    def around(self, c: Cell) -> list[tuple[str, Cell]]:
        return [(d, n) for d, (u, v) in self.vec.items()
                if (n := (c[0] + u, c[1] + v)) in self.cells]

    def successors(self, s: State) -> list[tuple[Act, State]]:
        """The applicable actions, in a fixed order, with their next states."""
        raise NotImplementedError

    def reward(self, a: Act) -> float:  # noqa: ARG002
        """The environment's reward of an action."""
        return STEP_REWARD

    @staticmethod
    def positions(s: State) -> dict[str, Cell]:
        return {a.args[0]: cell(a.args[1]) for a in s.atoms_with("at")}


class CraftWorld(Sim):
    name = "craftworld"

    def successors(self, s: State) -> list[tuple[Act, State]]:
        at, kind = self.positions(s), self.kind
        me = at.pop(AGENT)
        held = next((a.args[0] for a in s.atoms_with("holding")), None)
        at.pop(held, None)
        on = {c: x for x, c in at.items()}  # at most one thing that is not held per cell
        tool = kind[held] if held else None
        out = []
        for d, c in self.around(me):
            x = on.get(c)
            k = kind[x] if x else None
            add = [_at(AGENT, c)]
            remove = [_at(AGENT, me)]
            if k == "tree" and not s.holds(Atom("chopped", (x,))):
                if tool != "axe":
                    continue
                add.append(Atom("chopped", (x,)))
            elif k == "rock":
                if tool != "hammer":
                    continue
                remove.append(_at(x, c))
            elif k == "sticks" and tool == "hammer":
                add.append(Atom("built", (x,)))
            elif k == "wheat" and tool == "axe":
                add.append(Atom("baked", (x,)))
            if held:
                add.append(_at(held, c))
                remove.append(_at(held, me))
            out.append((Act("move", (loc(c),), d), s.with_atoms(add=add, remove=remove)))
        x = on.get(me)
        if held is None:
            if x and kind[x] in cw.PICKUPABLE and not s.holds(Atom("built", (x,))):
                out.append((Act("pickup", (x,)), s.with_atoms(add=[Atom("holding", (x,))])))
        elif x is None:
            out.append((Act("drop", (held,)), s.with_atoms(remove=[Atom("holding", (held,))])))
        return out


class MiniGrid(Sim):
    name = "minigrid"

    def __init__(self, s0: State) -> None:
        super().__init__(s0)
        self.walls = {cell(a.args[0]) for a in s0.atoms_with("wall")}
        self.color = {a.args[0]: a.args[1] for a in s0.atoms_with("color")}

    def successors(self, s: State) -> list[tuple[Act, State]]:
        at = self.positions(s)
        me = at.pop(AGENT)
        face = next(a.args[0] for a in s.atoms_with("facing"))
        held = next((a.args[0] for a in s.atoms_with("carrying")), None)
        i = MG_DIRS.index(face)
        out = [(Act("turn", (d,), side), s.with_atoms(
            add=[Atom("facing", (d,))], remove=[Atom("facing", (face,))]))
            for side, d in (("left", MG_DIRS[i - 1]), ("right", MG_DIRS[(i + 1) % 4]))]
        u, v = MG_VEC[face]
        c = (me[0] + u, me[1] + v)
        if c in self.walls:
            return out
        x = next((o for o, p in at.items() if p == c), None)
        opened = Atom("open", (DOOR,))
        if x in (None, GOAL) or (x == DOOR and s.holds(opened)):
            out.append((Act("move", (loc(c),), "ahead"), s.with_atoms(
                add=[_at(AGENT, c)], remove=[_at(AGENT, me)])))
        if x is None and held:
            out.append((Act("drop", (held,)), s.with_atoms(
                add=[_at(held, c)], remove=[Atom("carrying", (held,))])))
        if x == DOOR:
            locked = Atom("locked", (DOOR,))
            if s.holds(opened):
                out.append((Act("toggle", (DOOR,)), s.with_atoms(remove=[opened])))
            elif not s.holds(locked) or (held and self.color[held] == self.color[DOOR]):
                out.append((Act("toggle", (DOOR,)), s.with_atoms(add=[opened], remove=[locked])))
        elif x not in (None, GOAL) and not held:
            out.append((Act("pickup", (x,)), s.with_atoms(
                add=[Atom("carrying", (x,))], remove=[_at(x, c)])))
        return out


class Office(Sim):
    name = "office"

    def __init__(self, s0: State) -> None:
        super().__init__(s0)
        walls = {(cell(a.args[0]), a.args[1]) for a in s0.atoms_with("wall")}
        self.next = {c: [(d, n) for d, n in self.around(c) if (c, d) not in walls]
                     for c in self.cells}
        self.items: dict[Cell, list[str]] = {}
        for a in s0.atoms_with("at"):
            if a.args[0] != AGENT:
                self.items.setdefault(cell(a.args[1]), []).append(a.args[0])
        self.office = {cell(a.args[0]) for a in s0.atoms_with("office")}
        self.plants = {cell(a.args[0]) for a in s0.atoms_with("plant")}

    def successors(self, s: State) -> list[tuple[Act, State]]:
        me = next(cell(a.args[1]) for a in s.atoms_with("at") if a.args[0] == AGENT)
        out = []
        for d, c in self.next[me]:
            if c in self.plants:  # prevented: the agent stays
                out.append((Act("move", (loc(c),), d), s))
                continue
            add = [_at(AGENT, c), *(Atom("with", (x,)) for x in self.items.get(c, ()))]
            remove = [_at(AGENT, me)]
            if c in self.office:
                for x in of.DELIVERABLE:
                    if s.holds(Atom("with", (x,))):
                        remove.append(Atom("with", (x,)))
                        add.append(Atom("delivered", (x,)))
            out.append((Act("move", (loc(c),), d), s.with_atoms(add=add, remove=remove)))
        return out

    def reward(self, a: Act) -> float:
        return STEP_REWARD + PLANT_REWARD * (cell(a.args[0]) in self.plants)


class Dungeon(Sim):
    name = "dungeon"

    def __init__(self, s0: State) -> None:
        super().__init__(s0)
        self.damage = {a.args[0]: du.DEFAULT_STATS[a.args[1]][1] for a in s0.atoms_with("kind")}
        self.key = {a.args[1]: a.args[0] for a in s0.atoms_with("key_of")}

    def successors(self, s: State) -> list[tuple[Act, State]]:
        at = self.positions(s)
        me = at.pop(AGENT)
        face = next(a.args[1] for a in s.atoms_with("facing"))
        hp = {a.args[0]: int(a.args[1][2:]) for a in s.atoms_with("hp")}
        angry = [a.args[0] for a in s.atoms_with("agitated")]
        on = {c: x for x, c in at.items()}

        def after(act: Act, add: list[Atom], remove: list[Atom], me: Cell,
                  killed: str | None = None) -> tuple[Act, State]:
            """The enemies' part of the step: those agitated before it strike, then calm down."""
            hurt = 0
            for e in angry:
                remove.append(Atom("agitated", (e,)))
                if e != killed and act.name != "defend" and (
                        abs(at[e][0] - me[0]) + abs(at[e][1] - me[1]) == 1):
                    hurt += self.damage[e]
            if hurt:
                remove.append(Atom("hp", (AGENT, f"hp{hp[AGENT]}")))
                add.append(Atom("hp", (AGENT, f"hp{max(hp[AGENT] - hurt, 0)}")))
            return act, s.with_atoms(add=add, remove=remove)

        out = []
        for d, c in self.around(me):
            add, remove = [Atom("facing", (AGENT, d))], [Atom("facing", (AGENT, face))]
            free = c not in on
            if free:
                add.append(_at(AGENT, c))
                remove.append(_at(AGENT, me))
            out.append(after(Act("move", (loc(c),), d), add, remove, c if free else me))
        u, v = self.vec[face]
        c = (me[0] + u, me[1] + v)
        x = on.get(c)
        kind = self.kind[x] if x else None
        if kind == "enemy":
            remove = [Atom("hp", (x, f"hp{hp[x]}"))]
            if hp[x] == 1:
                out.append(after(Act("attack", (x,)), [Atom("dead", (x,)), _at(self.key[x], c)],
                                 [*remove, _at(x, c)], me, killed=x))
            else:
                add = [Atom("hp", (x, f"hp{hp[x] - 1}"))]
                if x not in angry:
                    add.append(Atom("agitated", (x,)))
                out.append(after(Act("attack", (x,)), add, remove, me))
        elif kind == "key":
            out.append(after(Act("pickup", (x,)), [Atom("holding", (x,))], [_at(x, c)], me))
        elif kind == "door" and (held := list(s.atoms_with("holding"))):
            out.append(after(Act("unlock", (x,)), [Atom("in_door", a.args) for a in held], held,
                             me))
        out.append(after(Act("defend"), [], [], me))
        return out


class GoldMiner(Sim):
    name = "goldminer"

    def successors(self, s: State) -> list[tuple[Act, State]]:
        at = self.positions(s)
        me = at.pop(AGENT)
        held = next((a.args[0] for a in s.atoms_with("holding")), None)
        out = []
        for d, c in self.around(me):
            soft, hard = Atom("soft_rock", (loc(c),)), Atom("hard_rock", (loc(c),))
            rock = soft if s.holds(soft) else hard if s.holds(hard) else None
            if rock is None:
                out.append((Act("move", (loc(c),), d), s.with_atoms(
                    add=[_at(AGENT, c)], remove=[_at(AGENT, me)])))
            hit = [rock] if rock else []
            if at.get(gold.GOLD) == c:
                hit.append(_at(gold.GOLD, c))
            if held == gold.LASER and hit:
                out.append((Act("fire", (loc(c),), d), s.with_atoms(remove=hit)))
            if held == gold.BOMB and rock == soft:
                out.append((Act("detonate", (loc(c),), d), s.with_atoms(
                    remove=[soft, Atom("holding", (held,))])))
        if held is None:
            for x in sorted(x for x, c in at.items() if c == me):
                out.append((Act("pickup", (x,)), s.with_atoms(
                    add=[Atom("holding", (x,))], remove=[] if x == gold.BOMB else [_at(x, me)])))
        elif held == gold.LASER:
            out.append((Act("putdown", (held,)), s.with_atoms(
                add=[_at(held, me)], remove=[Atom("holding", (held,))])))
        return out


class TaxiFuel(Sim):
    name = "taxifuel"

    def successors(self, s: State) -> list[tuple[Act, State]]:
        at = self.positions(s)
        me = at.pop(AGENT)
        fuel, tank = tf.level(s, "fuel"), tf.level(s, "tank")
        inside = next((a.args[0] for a in s.atoms_with("carried")), None)
        done = {a.args[0] for a in s.atoms_with("delivered")}
        out, before = [], Atom("fuel", (f"f{fuel}",))
        for d, c in self.around(me) if fuel else ():
            out.append((Act("move", (loc(c),), d), s.with_atoms(
                add=[_at(AGENT, c), Atom("fuel", (f"f{fuel - 1}",))],
                remove=[_at(AGENT, me), before])))
        if inside is None:
            for p in sorted(p for p, c in at.items() if c == me and p not in done):
                out.append((Act("pickup", (p,)), s.with_atoms(
                    add=[Atom("carried", (p,))], remove=[_at(p, me)])))
        elif s.holds(Atom("dest", (inside, loc(me)))):
            out.append((Act("drop", (inside,)), s.with_atoms(
                add=[Atom("delivered", (inside,)), _at(inside, me)],
                remove=[Atom("carried", (inside,))])))
        if fuel < tank and s.holds(Atom("station", (loc(me),))):
            out.append((Act("refuel"), s.with_atoms(
                add=[Atom("fuel", (f"f{tank}",))], remove=[before])))
        return out


SIMS = {c.name: c for c in (CraftWorld, MiniGrid, Office, Dungeon, GoldMiner, TaxiFuel)}


# --------------------------------------------------------------------------------- RDDL side
_AGENT = (Obj(AGENT, "agent"),)
_LOC = {"loc": "location"}
ADAPTERS = {
    "craftworld": Adapter("craftworld", {
        "agent-at": AtomMap("at", (AGENT, 0)), "at": AtomMap("at", (0, 1)),
        **{p: AtomMap(p, (0,)) for p in ("holding", "chopped", "built", "baked")},
    }, types={**_LOC, "thing": cw.kind}, extra_objects=_AGENT),
    "minigrid": Adapter("minigrid", {
        "agent-at": AtomMap("at", (AGENT, 0)), "at": AtomMap("at", (0, 1)),
        "DOOR-AT": AtomMap("at", (0, 1)), "GOAL-AT": AtomMap("at", (GOAL, 0)),
        "WALL": AtomMap("wall", (0,)), "ICOL": AtomMap("color", (0, 1)),
        "DCOL": AtomMap("color", (0, 1)), "KEY": AtomMap("shape", (0, "key")),
        **{p: AtomMap(p, (0,)) for p in ("facing", "carrying", "open", "locked")},
    }, types=_LOC, extra_objects=(*_AGENT, Obj(GOAL, "goal"), Obj("key", "shape"))),
    "office": Adapter("office", {
        "agent-at": AtomMap("at", (AGENT, 0)), "AT": AtomMap("at", (0, 1)),
        "OFFICE": AtomMap("office", (0,)), "PLANT": AtomMap("plant", (0,)),
        "WALL": AtomMap("wall", (0, 1)),
        **{p: AtomMap(p, (0,)) for p in ("with", "delivered")},
    }, types=_LOC, extra_objects=_AGENT),
    "dungeon": Adapter("dungeon", {
        "agent-at": AtomMap("at", (AGENT, 0)), "enemy-at": AtomMap("at", (0, 1)),
        "key-at": AtomMap("at", (0, 1)), "DOOR-AT": AtomMap("at", (0, 1)),
        "facing": AtomMap("facing", (AGENT, 0)), "KIND": AtomMap("kind", (0, 1)),
        "agent-hp": AtomMap("hp", (AGENT,), level="hp", zero=True),
        "enemy-hp": AtomMap("hp", (0,), level="hp"), "KEY-OF": AtomMap("key_of", (0, 1)),
        "WALL": AtomMap("wall", (0, 1)), "in-door": AtomMap("in_door", (0,)),
        **{p: AtomMap(p, (0,)) for p in ("agitated", "dead", "holding")},
    }, types=_LOC, extra_objects=(*_AGENT, *(Obj(f"hp{v}", "level") for v in range(6)))),
    "goldminer": Adapter("goldminer", {
        "agent-at": AtomMap("at", (AGENT, 0)), "at": AtomMap("at", (0, 1)),
        "holding": AtomMap("holding", (0,)), "LASER": AtomMap("laser", (0,)),
        "BOMB": AtomMap("bomb", (0,)), "soft-rock": AtomMap("soft_rock", (0,)),
        "hard-rock": AtomMap("hard_rock", (0,)),
    }, types={**_LOC, "thing": gold.kind}, extra_objects=_AGENT),
    "taxifuel": Adapter("taxifuel", {
        "taxi-at": AtomMap("at", (AGENT, 0)), "at": AtomMap("at", (0, 1)),
        "DEST": AtomMap("dest", (0, 1)), "STATION": AtomMap("station", (0,)),
        "fuel": AtomMap("fuel", (), level="f", zero=True), "TANK": AtomMap("tank", (), level="f"),
        **{p: AtomMap(p, (0,)) for p in ("carried", "delivered")},
    }, types=_LOC, extra_objects=_AGENT),  # and the levels of the tank (``rddl_env``)
}


def write(name: str, s: State, path: str | Path, goal: Iterable[Atom] = (), ends: bool = False
          ) -> Path:
    """The RDDL instance that starts in ``s``. ``goal`` (Office): the with / delivered atoms."""
    sim = SIMS[name](s)
    names = lambda t: sorted(s.objects_of_type(t))  # noqa: E731
    nf = [f"NBR({loc(c)}, {d}, {loc(n)})" for c in sorted(sim.cells) for d, n in (
        sim.next[c] if name == "office" else sim.around(c))]
    nf += [f"STEP-REWARD = {STEP_REWARD}", *(["EPISODE-ENDS"] if ends else [])]
    objects = {"loc": names("location"), "dir": list(sim.vec)}
    if name == "craftworld":
        objects["thing"] = sorted(o for o, k in sim.kind.items()
                                  if k not in ("agent", "location", "dir"))
        nf += [f"{sim.kind[x].upper()}({x})" for x in objects["thing"] if sim.kind[x] != "bread"]
    elif name == "minigrid":
        objects |= {"item": names("item"), "door": names("door"), "color": names("color")}
        nf += [f"CW({d}, {MG_DIRS[(i + 1) % 4]})" for i, d in enumerate(MG_DIRS)]
    elif name == "office":
        objects["item"] = names("item")
        nf += [f"DELIVERABLE({x})" for x in of.DELIVERABLE if x in objects["item"]]
        nf += [f"GOAL-{a.pred.upper()}({a.args[0]})" for a in goal]
    elif name == "goldminer":
        objects["thing"] = sorted(names("tool") + names("gold"))
        nf += [f"GOLD({x})" for x in names("gold")]
    elif name == "taxifuel":
        objects["passenger"] = names("passenger")
        nf += [f"HOME-DIST({loc(c)}) = {n}" for c, n in sorted(tf.home(s).items())]
    else:
        objects |= {"enemy": names("enemy"), "key": names("key"), "door": names("door"),
                    "kind": names("kind")}
        nf += [f"DAMAGE({e}) = {n}" for e, n in sim.damage.items()]
    init = []
    for a in sorted(s.atoms, key=str):
        for fluent, m in ADAPTERS[name].atoms.items():
            args = _fluent_args(m, a, sim.kind, fluent, name)
            if args is None:
                continue
            text = f"{fluent}({', '.join(args)})" if args else fluent
            if m.level:
                text += f" = {a.args[-1].removeprefix(m.level)}"
            (nf if fluent.isupper() else init).append(text)
    return write_instance(path, name, "inst", objects, nf, init, horizon=300)


_FLUENT_KIND = {  # the type of the object in fluents that share the atom at(X, L) or color(X, C)
    ("minigrid", "at"): "item", ("minigrid", "DOOR-AT"): "door", ("minigrid", "ICOL"): "item",
    ("minigrid", "DCOL"): "door", ("dungeon", "enemy-at"): "enemy", ("dungeon", "key-at"): "key",
    ("dungeon", "DOOR-AT"): "door", ("dungeon", "enemy-hp"): "enemy"}


def _fluent_args(m: AtomMap, a: Atom, kind: dict[str, str], fluent: str, name: str
                 ) -> tuple[str, ...] | None:
    """The fluent's arguments if atom ``a`` is written by ``fluent``."""
    if a.pred != m.pred or len(a.args) != len(m.args) + (m.level is not None):
        return None
    out: dict[int, str] = {}
    for spec, x in zip(m.args, a.args, strict=False):
        if isinstance(spec, int):
            out[spec] = x
        elif spec != x:
            return None
    want = _FLUENT_KIND.get((name, fluent))
    first = out.get(0)
    if (want and kind[first] != want) or (first in (AGENT, GOAL)):
        return None
    return tuple(out[i] for i in sorted(out))


def rddl_env(name: str, s: State, path: str | Path, goal: Iterable[Atom] = (), ends: bool = False
             ) -> RDDLEnv:
    adapter = ADAPTERS[name]
    if name == "taxifuel":
        adapter = replace(adapter, extra_objects=(*adapter.extra_objects, *(
            o for o in s.objects if o.type == "level")))
    return RDDLEnv(adapter, write(name, s, path, goal, ends))


# ------------------------------------------------------------------------------ from Python states
SENSORS = {"neighbor", "direction", "agent-at", "front", "target"}


def convert(name: str, s: State) -> State:
    """A state of the original Python environment as a state of the RDDL domain: no sensor atoms,
    no object that only they use, and the office as a cell property only."""
    atoms = [a for a in s.atoms if a.pred not in SENSORS and not (
        name == "office" and "office" in a.args)]
    drop = {"sensed"} | ({"dir"} if name == "craftworld" else set())
    objects = {o for o in s.objects if o.type not in drop and not (
        name == "minigrid" and o.name in ("ball", "box")) and o.name != "office"}
    if name == "craftworld":
        objects |= {Obj(d, "dir") for d in cw.MOVES}
    return State(frozenset(atoms), frozenset(objects))


def python_step(name: str, act: Act) -> str:
    """The original environment's name of ``act``."""
    if act.name == "move":
        return "forward" if name == "minigrid" else str(act.way)
    return str(act.way) if act.name == "turn" else act.name


def random_layout(name: str, seed: int, **config: object) -> tuple[object, State]:
    """The original environment and its reset state for ``seed``."""
    if name == "minigrid":
        from reprel.domains.minigrid_domain import MiniGridDomain
        dom: object = MiniGridDomain(task="door_key", **config)
    else:
        dom = {"craftworld": cw.CraftWorldDomain, "office": of.OfficeDomain,
               "dungeon": du.DungeonDomain}[name](**config)
    return dom, dom.reset(np.random.default_rng(seed))
