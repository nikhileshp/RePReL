"""The different tasks of the transfer study, on which nothing is trained, generated or selected
(results/studies/sample_efficiency/PLAN.md). The operators that training has keep their names and
form, so what was learned for them can be used.

  craftworld  ``make_bread``: take the axe to the wheat. Training: the hammer to the sticks. The axe
              cuts trees and is stopped by rocks, the hammer the reverse.
  minigrid    ``unlock_pickup``: fetch the key, unlock the door, put the key down, pick up the
              target in the other room. Training (``door_key``): fetch the key, unlock the door,
              walk to the goal. The operator ``drop`` is not in training, so every method learns it
              from nothing.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from reprel.core.atoms import Atom
from reprel.core.state import State
from reprel.domains import craftworld as cw
from reprel.domains.craftworld_planning import OPERATORS, make_craftworld_planner

from . import grid_domains as gd
from . import grid_task as gt

SIZES = {"8x8 bread": (8, 8, 14), "10x10 bread": (10, 15, 25)}  # as the test maps of build_house
SEEDS = range(300, 308)
BREAD = replace(gd.CRAFTWORLD, operators={o.name: o for o in OPERATORS["make_bread"]})


def maps(set_name: str) -> list[gd.Instance]:
    """One instance per map, starting from every cell that is empty or has the axe."""
    n, lo, hi = SIZES[set_name]
    dom, out = cw.CraftWorldDomain(size=n, min_extra=lo, max_extra=hi, task="make_bread"), []
    for seed in SEEDS:
        s = dom.reset(np.random.default_rng(seed))
        s = s.with_atoms(remove=[a for a in s.atoms if a.pred in cw.DYNAMIC_PREDS or (
            a.pred == "at" and a.args[0] == cw.AGENT)])
        at = gd.where(s)
        full = set(at.values()) - {at[cw.AXE]}
        starts = tuple(s.with_atoms(add=[Atom("at", (cw.AGENT, cw.loc_name((r, c))))])
                       for r in range(n) for c in range(n) if (r, c) not in full)
        out.append(gd.instance("craftworld", f"{n}x{n}_s{seed}",
                               BREAD.operators["pick"].instantiate((cw.AXE,)), starts))
    return out


class Bread(gt.Task):
    """CraftWorld's other task on one set of maps."""

    def __init__(self, set_name: str) -> None:
        super().__init__("craftworld", set_name, maps(set_name))
        planner = make_craftworld_planner(task="make_bread")
        self.plan = lambda s: planner.plan(s, frozenset())
        self.envs = {op: gd.Env(BREAD, op, []) for op in self.ops}


OBJECTS = {"1 extra object": 1, "3 extra objects": 3}  # MiniGrid's rooms have one size here
FIXED = ("color", "shape", "wall")


def pickup_grid() -> gd.Grid:
    from reprel.domains.minigrid_planning import MINIGRID_OPERATORS
    return replace(gd.grid("minigrid"),
                   bound=lambda op, s, b: 0 if op == "drop" else gd.mg_bound(op, s, b),
                   operators={o.name: o for o in MINIGRID_OPERATORS if o.name != "open"})


def fixed(s: State) -> frozenset:
    """What no action changes; it tells the layouts apart."""
    return frozenset(a for a in s.atoms if a.pred in FIXED or (
        a.pred == "at" and a.args[0] == "door"))


class DropEnv(gd.Env):
    """``drop(X)`` fails if X is put down next to the door, where it can block the way."""

    def end(self, i: int, t: State) -> int | None:
        x, at = self.instances[i].op.args[0], gd.where(t)
        if x in at and gd._dist(at[x], at["door"]) == 1:  # noqa: SLF001
            return gd.FAILURE
        return super().end(i, t)


class Pickup(gt.Task):
    """MiniGrid's other task on one set of maps; the agent starts on any free cell of the first
    room, facing any way."""

    def __init__(self, set_name: str) -> None:
        from reprel.domains import minigrid_domain as md
        from reprel.domains.minigrid_planning import make_minigrid_planner
        grid, target, maps_ = pickup_grid(), {}, []
        dom = md.MiniGridDomain(task="unlock_pickup", num_distractors=OBJECTS[set_name])
        for seed in SEEDS:
            s = dom.reset(np.random.default_rng(seed))
            goal = next(a for a in s.atoms if a.pred == "target")
            (key,), starts = gd._mg_starts("pickup", s)  # noqa: SLF001
            maps_.append(gd.instance("minigrid", f"s{seed}_s{seed}",
                                     grid.operators["pickup"].instantiate((key,)), starts))
            if target.setdefault(fixed(maps_[-1].starts[0]), goal) != goal:
                raise ValueError("two layouts cannot be told apart")
        super().__init__("minigrid", set_name, maps_)
        self.target, planner = target, make_minigrid_planner(task="unlock_pickup")
        self.plan = lambda s: planner.plan(s.with_atoms(add=[target[fixed(s)]]), frozenset())
        self.ops = [*self.ops[:2], "drop"]
        self.envs = {op: (DropEnv if op == "drop" else gd.Env)(grid, op, []) for op in self.ops}
        self.layout = {op: [] for op in self.ops}
