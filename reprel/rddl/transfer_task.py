"""The different task of the transfer study: CraftWorld's ``make_bread``, take the axe to the
wheat (results/studies/sample_efficiency/PLAN.md). Training only ever has ``build_house``, take the
hammer to the sticks. The operators have the same names and form, so what was learned for
``build_house`` can be used, but the axe cuts trees and is stopped by rocks, the hammer the reverse.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from reprel.core.atoms import Atom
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
    def __init__(self, set_name: str) -> None:
        super().__init__("craftworld", set_name, maps(set_name))
        planner = make_craftworld_planner(task="make_bread")
        self.plan = lambda s: planner.plan(s, frozenset())
        self.envs = {op: gd.Env(BREAD, op, []) for op in self.ops}
