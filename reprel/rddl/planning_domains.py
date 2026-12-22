"""Blocksworld, Tower of Hanoi and one-truck Logistics: RDDL domains that are not grid navigation.

Each domain is a ``Dom``: the RDDL adapter, a Python successor function over the same atoms, the
instances (training and held-out sets, all reachable states of each) and the operators. The
exact models are enumerated with the Python successor function because the larger instances have
tens of thousands of states; ``tests/test_rddl_planning.py`` checks it against the RDDL simulator
state by state (every state and action of the small instances, a sample of the large ones).

Operators:
  blocksworld  clear(X): nothing on X.            put_on(X, Y): X sits on Y.
  hanoi        move_disk(D, R): disk D on rod R, whatever the smaller disks do.
  logistics    load(B): box B in the truck.       deliver(B): the loaded B at its destination.

Preconditions name only what stays true during the subtask (a broken one ends it as a failure).
"""

from __future__ import annotations

import itertools
import random
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from reprel.core.atoms import Atom, Literal, Obj
from reprel.core.state import State
from reprel.planning.htn_gtpyhop import GTPyhopPlanner
from reprel.planning.operators import OperatorSpec

from .bridge import RDDL_DIR, Adapter, AtomMap, RDDLEnv, write_instance

STEP_REWARD = -0.1
TRUCK = "truck"


def _lits(*texts: str) -> tuple[Literal, ...]:
    return tuple(Literal.parse(t) for t in texts)


def _atoms(*texts: str) -> tuple[Atom, ...]:
    return tuple(Atom.parse(t) for t in texts)


def _act(name: str, *args: str) -> str:
    return f"{name}({','.join(args)})"


@dataclass(frozen=True)
class Dom:
    name: str
    adapter: Adapter
    predicates: dict[str, tuple[str, ...]]
    static_predicates: frozenset[str]
    operators: tuple[OperatorSpec, ...]
    successors: Callable[[State], list[tuple[str, State]]]
    starts: Callable[[str], list[State]]  # instance name -> states every other one is reachable from
    write: Callable[..., Path]  # (state, path, name, goal, ends)
    sets: dict[str, list[str]]  # set name -> instance names
    planner: Callable[[], GTPyhopPlanner]
    domain_text: str  # what the proposer is told about the domain

    def env(self, state: State, path: str | Path, goal: Iterable[Atom] = (),
            ends: bool = False) -> RDDLEnv:
        self.write(state, path, "inst", goal=goal, ends=ends)
        return RDDLEnv(self.adapter, path)


# ---------------------------------------------------------------------------- Blocksworld
def bw_successors(s: State) -> list[tuple[str, State]]:
    clear = sorted(a.args[0] for a in s.atoms_with("clear"))
    held = [a.args[0] for a in s.atoms_with("holding")]
    out = []
    if held:
        x = held[0]
        h = Atom("holding", (x,))
        out.append((_act("putdown", x), s.with_atoms(
            add=[Atom("on-table", (x,)), Atom("clear", (x,))], remove=[h])))
        for y in clear:
            out.append((_act("stack", x, y), s.with_atoms(
                add=[Atom("on", (x, y)), Atom("clear", (x,))], remove=[h, Atom("clear", (y,))])))
        return out
    below = {a.args[0]: a.args[1] for a in s.atoms_with("on")}
    for x in clear:
        h, c = Atom("holding", (x,)), Atom("clear", (x,))
        if x in below:
            y = below[x]
            out.append((_act("unstack", x, y), s.with_atoms(
                add=[h, Atom("clear", (y,))], remove=[c, Atom("on", (x, y))])))
        else:
            out.append((_act("pickup", x), s.with_atoms(
                add=[h], remove=[c, Atom("on-table", (x,))])))
    return out


def bw_starts(name: str) -> list[State]:
    n = int(name.removeprefix("blocks_"))
    blocks = [f"b{i}" for i in range(1, n + 1)]
    atoms = [Atom(p, (b,)) for b in blocks for p in ("on-table", "clear")]
    return [State(frozenset(atoms), frozenset(Obj(b, "block") for b in blocks))]


def bw_write(s: State, path: str | Path, name: str = "inst", goal: Iterable[Atom] = (),
             ends: bool = False) -> Path:
    return write_instance(
        path, "blocksworld", name, {"block": sorted(s.objects_of_type("block"))},
        [f"STEP-REWARD = {STEP_REWARD}", *(["EPISODE-ENDS = true"] if ends else []),
         *(f"GOAL-ON({a.args[0]}, {a.args[1]})" for a in goal)],
        [str(a) for a in sorted(s.atoms, key=str) if a.pred != "goal-on"], horizon=200)


CLEAR = OperatorSpec(
    "clear", (("X", "block"),), _lits("on(Q,X)"), _atoms("clear(X)"), _atoms("on(Q,X)"),
    _lits("clear(X)"))
# A held block is not clear in PDDL, so clear(X) is only defined while something sits on X.
PUT_ON = OperatorSpec(
    "put_on", (("X", "block"), ("Y", "block")), _lits("not on(X,Y)"),
    _atoms("on(X,Y)", "clear(X)"), _atoms("clear(Y)"), _lits("on(X,Y)"))


def _bw_achieve(state: State, goal):  # noqa: ANN001, ANN202
    """Build the goal towers bottom-up, one block at a time."""
    want = {g.atom.args[0]: g.atom.args[1] for g in goal}

    def right(b: str) -> bool:
        return b not in want or (state.holds(Atom("on", (b, want[b]))) and right(want[b]))

    # bottom-up: a misplaced block whose support is already right (or not constrained)
    ready = sorted(b for b in want if not right(b) and right(want[b]))
    if not ready:
        return []
    x, y = ready[0], want[ready[0]]
    steps = [("put_on", x, y), ("achieve", goal)]
    if any(a.args[1] == x for a in state.atoms_with("on")):
        steps.insert(0, ("clear", x))
    return steps


BW_PREDS = {"on": ("block", "block"), "on-table": ("block",), "clear": ("block",),
            "holding": ("block",)}
BLOCKSWORLD = Dom(
    "blocksworld",
    Adapter("blocksworld", {"on": AtomMap("on", (0, 1)), "on-table": AtomMap("on-table", (0,)),
                            "clear": AtomMap("clear", (0,)), "holding": AtomMap("holding", (0,))}),
    BW_PREDS, frozenset(), (CLEAR, PUT_ON), bw_successors, bw_starts, bw_write,
    {"train": ["blocks_4", "blocks_5"], "blocks6": ["blocks_6"], "blocks7": ["blocks_7"]},
    lambda: GTPyhopPlanner((CLEAR, PUT_ON), {"achieve": [_bw_achieve]},
                           root_task=lambda goal: [("achieve", goal)], signature=BW_PREDS,
                           name="blocksworld_rddl"),
    "",
)


# ---------------------------------------------------------------------------- Tower of Hanoi
RODS = ("r1", "r2", "r3")


def hanoi_successors(s: State) -> list[tuple[str, State]]:
    at = {a.args[0]: a.args[1] for a in s.atoms_with("on-rod")}
    top: dict[str, str] = {}
    for d in sorted(at, key=lambda d: -int(d[1:])):  # d1 is the smallest
        top[at[d]] = d
    out = []
    for r, d in sorted(top.items(), key=lambda x: x[1]):
        for q in RODS:
            if q != r and (q not in top or int(top[q][1:]) > int(d[1:])):
                out.append((_act("move", d, q), s.with_atoms(
                    add=[Atom("on-rod", (d, q))], remove=[Atom("on-rod", (d, r))])))
    return out


def hanoi_starts(name: str) -> list[State]:
    disks = [f"d{i}" for i in range(1, int(name.removeprefix("disks_")) + 1)]
    atoms = [Atom("on-rod", (d, "r1")) for d in disks]
    atoms += [Atom("smaller", (d, e)) for i, d in enumerate(disks) for e in disks[i + 1:]]
    return [State(frozenset(atoms), frozenset([Obj(d, "disk") for d in disks]
                                              + [Obj(r, "rod") for r in RODS]))]


def hanoi_write(s: State, path: str | Path, name: str = "inst", goal: Iterable[Atom] = (),
                ends: bool = False) -> Path:
    targets = sorted({a.args[1] for a in goal})
    return write_instance(
        path, "hanoi", name,
        {"disk": sorted(s.objects_of_type("disk")), "rod": sorted(s.objects_of_type("rod"))},
        [f"STEP-REWARD = {STEP_REWARD}", *(["EPISODE-ENDS = true"] if ends else []),
         *(f"TARGET({r})" for r in targets),
         *(f"SMALLER({a.args[0]}, {a.args[1]})" for a in sorted(s.atoms_with("smaller"), key=str))],
        [str(a) for a in sorted(s.atoms_with("on-rod"), key=str)], horizon=2000)


MOVE_DISK = OperatorSpec(
    "move_disk", (("D", "disk"), ("R", "rod")), _lits("on-rod(D,R0)", "not on-rod(D,R)"),
    _atoms("on-rod(D,R)"), _atoms("on-rod(D,R0)"), _lits("on-rod(D,R)"))


def _hanoi_achieve(state: State, goal):  # noqa: ANN001, ANN202
    """Place the largest misplaced disk first."""
    bad = [g.atom.args for g in goal if not state.holds(g.atom)]
    if not bad:
        return []
    d, r = max(bad, key=lambda x: int(x[0][1:]))
    return [("move_disk", d, r), ("achieve", goal)]


HANOI_PREDS = {"on-rod": ("disk", "rod"), "smaller": ("disk", "disk")}
HANOI = Dom(
    "hanoi",
    Adapter("hanoi", {"on-rod": AtomMap("on-rod", (0, 1)), "SMALLER": AtomMap("smaller", (0, 1))}),
    HANOI_PREDS, frozenset({"smaller"}), (MOVE_DISK,), hanoi_successors, hanoi_starts, hanoi_write,
    {"train": ["disks_3", "disks_4", "disks_5"], "disks6": ["disks_6"], "disks7": ["disks_7"],
     "disks8": ["disks_8"]},
    lambda: GTPyhopPlanner((MOVE_DISK,), {"achieve": [_hanoi_achieve]},
                           root_task=lambda goal: [("achieve", goal)], signature=HANOI_PREDS,
                           name="hanoi_rddl"),
    "",
)


# ---------------------------------------------------------------------------- Logistics
def log_successors(s: State) -> list[tuple[str, State]]:
    here = next(a.args[1] for a in s.atoms_with("at") if a.args[0] == TRUCK)
    docked = Atom("docked", (TRUCK,))
    out = []
    if not s.holds(docked):
        for c in sorted(s.objects_of_type("city")):
            if c != here:
                out.append((_act("drive", c), s.with_atoms(
                    add=[Atom("at", (TRUCK, c))], remove=[Atom("at", (TRUCK, here))])))
        return [*out, (_act("dock", here), s.with_atoms(add=[docked]))]
    inside = [a.args[0] for a in s.atoms_with("in")]
    for b in sorted(s.objects_of_type("box")):
        if not inside and s.holds(Atom("at", (b, here))):
            out.append((_act("load", b), s.with_atoms(
                add=[Atom("in", (b, TRUCK))], remove=[Atom("at", (b, here))])))
        if b in inside:
            out.append((_act("unload", b), s.with_atoms(
                add=[Atom("at", (b, here))], remove=[Atom("in", (b, TRUCK))])))
    return [*out, (_act("undock", here), s.with_atoms(remove=[docked]))]


def log_starts(name: str) -> list[State]:
    """``c3_b2``: every destination assignment; ``c6_b4_d0``: one drawn with seed 0."""
    parts = name.split("_")
    cities = [f"c{i}" for i in range(1, int(parts[0][1:]) + 1)]
    boxes = [f"b{i}" for i in range(1, int(parts[1][1:]) + 1)]
    if len(parts) > 2:
        rng = random.Random(int(parts[2][1:]))
        dests = [tuple(rng.choice(cities) for _ in boxes)]
    else:
        dests = list(itertools.product(cities, repeat=len(boxes)))
    objs = frozenset([Obj(TRUCK, "truck")] + [Obj(c, "city") for c in cities]
                     + [Obj(b, "box") for b in boxes])
    base = [Atom("at", (TRUCK, "c1"))] + [Atom("at", (b, "c1")) for b in boxes]
    return [State(frozenset(base + [Atom("dest", (b, c)) for b, c in zip(boxes, d, strict=True)]),
                  objs) for d in dests]


def log_write(s: State, path: str | Path, name: str = "inst", goal: Iterable[Atom] = (),
              ends: bool = False) -> Path:
    init = []
    for a in sorted(s.atoms, key=str):
        if a.pred == "at":
            init.append(f"truck-at({a.args[1]})" if a.args[0] == TRUCK
                        else f"box-at({a.args[0]}, {a.args[1]})")
        elif a.pred == "in":
            init.append(f"in-truck({a.args[0]})")
        elif a.pred == "docked":
            init.append("docked")
    return write_instance(
        path, "logistics", name,
        {"box": sorted(s.objects_of_type("box")), "city": sorted(s.objects_of_type("city"))},
        [f"STEP-REWARD = {STEP_REWARD}", *(["EPISODE-ENDS = true"] if ends else []),
         *(f"DESTINATION({a.args[0]}, {a.args[1]})" for a in sorted(s.atoms_with("dest"), key=str))],
        init, horizon=200)


LOAD = OperatorSpec(
    "load", (("B", "box"),), _lits("at(B,C)", "at(truck,C0)", "not in(B,truck)"),
    _atoms("in(B,truck)", "at(truck,C)"), _atoms("at(B,C)", "at(truck,C0)"), _lits("in(B,truck)"))
DELIVER = OperatorSpec(
    "deliver", (("B", "box"),), _lits("in(B,truck)", "at(truck,C0)", "dest(B,C)"),
    _atoms("at(B,C)", "at(truck,C)"), _atoms("in(B,truck)", "at(truck,C0)"),
    _lits("at(B,C)", "dest(B,C)"))


def _log_achieve(state: State, goal):  # noqa: ANN001, ANN202
    todo = sorted(g.atom.args[0] for g in goal if not state.holds(g.atom))
    if not todo:
        return []
    inside = [a.args[0] for a in state.atoms_with("in")]
    if inside:
        return [("deliver", inside[0]), ("achieve", goal)]
    return [("load", todo[0]), ("deliver", todo[0]), ("achieve", goal)]


LOG_PREDS = {"at": ("object", "city"), "in": ("box", "truck"), "docked": ("truck",),
             "dest": ("box", "city")}
LOGISTICS = Dom(
    "logistics",
    Adapter("logistics",
            {"truck-at": AtomMap("at", (TRUCK, 0)), "box-at": AtomMap("at", (0, 1)),
             "in-truck": AtomMap("in", (0, TRUCK)), "docked": AtomMap("docked", (TRUCK,)),
             "DESTINATION": AtomMap("dest", (0, 1))},
            extra_objects=(Obj(TRUCK, "truck"),)),
    LOG_PREDS, frozenset({"dest"}), (LOAD, DELIVER), log_successors, log_starts, log_write,
    {"train": ["c3_b2"], "c4b3": ["c4_b3_d0", "c4_b3_d1", "c4_b3_d2"], "c6b4": ["c6_b4_d0"]},
    lambda: GTPyhopPlanner((LOAD, DELIVER), {"achieve": [_log_achieve]},
                           root_task=lambda goal: [("achieve", goal)], signature=LOG_PREDS,
                           name="logistics_rddl"),
    "",
)

DOMS = {d.name: d for d in (BLOCKSWORLD, HANOI, LOGISTICS)}
