"""Gold Miner and CraftWorld for the original LESR (results/studies/lesr/PLAN.md, "Original
version"): the whole task as a gymnasium environment with a flat numeric state and one score per
ground action, as LESR's TD3 needs it. No operators, abstractions or distances of ours.

``gymnasium.make("reprel.rddl.lesr_env:GoldMinerMap-v0")`` works after an import of this module by
gymnasium itself. LESR_SEED seeds the draw of the maps.
"""

from __future__ import annotations

import os
from functools import cache

import gymnasium as gym
import numpy as np

from reprel.core.atoms import Atom
from reprel.core.state import State
from reprel.domains import craftworld as cf

from . import goldminer_model as gold
from . import grid_domains as gd
from .taxi_exact import TERMINAL_REWARD

IDS = {"goldminer": "GoldMinerMap-v0", "craftworld": "CraftWorldMap-v0"}
HORIZON = 300
SIDE = {"goldminer": 4, "craftworld": 6}  # of the largest training map
FIRST = 900  # seeds of the test maps; every other set uses 0 to 39, 100 to 139, 200s, 300s, 600s
WAYS = ("north", "south", "west", "east")
ACTIONS = {
    "goldminer": (*(("move", w) for w in WAYS), *(("fire", w) for w in WAYS),
                  *(("detonate", w) for w in WAYS), ("pickup", gold.LASER), ("pickup", gold.BOMB),
                  ("pickup", gold.GOLD), ("putdown", gold.LASER)),
    "craftworld": (*(("move", w) for w in WAYS), ("pickup", None), ("drop", None))}
GRIDS = {"goldminer": ("soft_rock", "hard_rock"),
         "craftworld": ("rock", "tree", "chopped_tree", "sticks", "wheat", "bread")}
TASK = {
    "goldminer": (
        "Control a robot on a grid map to dig out the gold and pick it up in as few steps as "
        "possible. The first column (column 0) is free and holds a laser and an endless supply of "
        "bombs. All other cells start as soft or hard rock, and the gold lies in the last column "
        "inside soft rock. The robot moves north (row - 1), south (row + 1), west (column - 1) or "
        "east (column + 1) into cells without rock. With the laser in hand it can fire at an "
        "adjacent cell: this removes any rock, but destroys the gold if it is there. With a bomb "
        "in hand it can detonate at an adjacent cell: this removes soft rock, leaves the gold and "
        "uses up the bomb. It can hold one thing, and picks up the laser, a bomb or the gold on "
        "its own cell with an empty hand; it can put down the laser. Every step costs 0.1. "
        "Holding the gold ends the episode with +11, destroying the gold ends it with -11."),
    "craftworld": (
        "Control an agent on a square grid to build a house: take the hammer and step with it onto "
        "a cell with sticks, in as few steps as possible. The agent moves north (row - 1), south "
        "(row + 1), west (column - 1) or east (column + 1). It can hold one thing: it picks up the "
        "hammer, the axe or the sticks on its own cell with an empty hand, and drops it on an "
        "otherwise empty cell. A tree blocks the way unless the agent holds the axe, which chops "
        "it. A rock blocks the way unless the agent holds the hammer, which removes it. Every step "
        "costs 0.1. The house ends the episode with +11.")}


# ------------------------------------------------------------------ the state as numbers
def cells(dom: str) -> list[tuple[int, int]]:
    return [(r, c) for r in range(SIDE[dom]) for c in range(SIDE[dom])]


def _thing(me: str, name: str, text: str) -> list[tuple[str, str]]:
    return [(f"row of {text} (-1 if it does not exist)", "row index"),
            (f"column of {text} (-1 if it does not exist)", "column index"),
            (f"1 if the {me} holds {name}, else 0", "0 or 1")]


@cache
def lines(dom: str) -> tuple[tuple[str, str], ...]:
    """(text, unit) of every entry of the state, in the way of LESR's table of observations."""
    side, me = SIDE[dom], "robot" if dom == "goldminer" else "agent"
    out = [(f"number of rows of the map (at most {side})", "count"),
           (f"number of columns of the map (at most {side})", "count"),
           (f"row of the {me}", "row index"), (f"column of the {me}", "column index")]
    if dom == "goldminer":
        out += _thing(me, "the gold", "the gold") + _thing(me, "the laser", "the laser")
        out += _thing(me, "a bomb", "the bomb supply")
    else:
        out += _thing(me, "the hammer", "the hammer") + _thing(me, "the axe", "the axe")
        out += [("1 if the agent holds sticks, else 0", "0 or 1")]
    return tuple(out + [(f"1 if there is {kind.replace('_', ' ')} on the cell in row {r}, column "
                         f"{c}, else 0", "0 or 1") for kind in GRIDS[dom] for r, c in cells(dom)])


def _place(s: State, x: str) -> tuple[int, int]:
    return gold.place(s, x) or (-1, -1)


def observe(dom: str, s: State) -> np.ndarray:
    held = next((a.args[0] for a in s.atoms_with("holding")), None)
    size = np.max([gd.cell(x) for x in s.objects_of_type("location")], 0) + 1
    out = [*size, *_place(s, gd.AGENT)]
    if dom == "goldminer":
        # the gold and the laser have no cell of their own while they are held
        own = lambda x: _place(s, gd.AGENT if held == x else x)  # noqa: E731
        out += [*own(gold.GOLD), held == gold.GOLD, *own(gold.LASER), held == gold.LASER,
                *_place(s, gold.BOMB), held == gold.BOMB]
        on = {k: {gd.cell(a.args[0]) for a in s.atoms_with(k)} for k in GRIDS[dom]}
    else:
        kinds = {o.name: o.type for o in s.objects}
        axe = next((x for x, k in kinds.items() if k == "axe"), None)
        out += [*_place(s, cf.HAMMER), held == cf.HAMMER,
                *(_place(s, axe) if axe else (-1, -1)), axe is not None and held == axe,
                held is not None and kinds[held] == "sticks"]
        chopped = {a.args[0] for a in s.atoms_with("chopped")}
        on = {k: set() for k in GRIDS[dom]}
        for x, c in gd.where(s).items():
            k = "chopped_tree" if x in chopped else kinds[x]
            if k in on:
                on[k].add(c)
    return np.array(out + [c in on[k] for k in GRIDS[dom] for c in cells(dom)], np.float64)


def end(dom: str, s: State) -> str | None:
    """"done" or "failed" if the whole task is over."""
    if dom == "goldminer":
        return "done" if gold.held(s) == gold.GOLD else "failed" if gd.lost(dom, s) else None
    return "done" if s.atoms_with("built") else None


def slot(dom: str, act: object) -> int:
    """The number of the score that stands for a ground action."""
    what = act.way if act.way else act.args[0] if dom == "goldminer" else None
    return ACTIONS[dom].index((act.name, what))


# ------------------------------------------------------------------ maps
@cache
def training(dom: str) -> tuple[gd.Instance, ...]:
    """Our training maps, each once. CraftWorld's maps without sticks train only the operator that
    fetches the hammer; the whole task does not exist there, so LESR does not get them. Nor does it
    get the three starts from which the task cannot be solved (in one no action applies)."""
    from . import grid_task as gt
    from . import sample_efficiency as se

    out = []
    for i in se.training_maps(dom):
        if dom == "goldminer" or i.starts[0].objects_of_type("sticks"):
            task = gt.Task(dom, "train", [i])
            out.append(gd.Instance(i.key, i.sim, i.op, tuple(
                s for s in i.starts if task.plan_steps(task.enter(0, s)) is not None)))
    return tuple(out)


@cache
def testing(dom: str) -> tuple[gd.Instance, ...]:
    """32 maps of the training sizes with other seeds and up to 3 starts, all solvable."""
    from . import grid_task as gt

    out, k = [], 0
    kinds = [x for x in gd.CW_PICK + gd.CW_GOTO if "sticks" in x[1]]
    while len(out) < 32:
        if dom == "goldminer":
            r, c, _ = gd.GM_SETS["train"][k % 4]
            seed = FIRST + k // 4
            base, key = gold.layout(r, c, seed)[0], f"test{k}_{r}x{c}_s{seed}"
            supply = gold.place(base, gold.LASER)
            free = [x for x in sorted(base.objects_of_type("location"))
                    if gd.cell(x)[1] == 0 and gd.cell(x) != supply]
            op = gold.OPERATORS["get"].instantiate((gold.LASER,))
        else:
            n, things = kinds[k % len(kinds)]
            seed = FIRST + k // len(kinds)
            base, key = gd.cw_layout(n, things, seed)[1], f"test{k}_{n}x{n}_s{seed}"
            at = gd.where(base)
            free = [x for x in sorted(base.objects_of_type("location"))
                    if gd.cell(x) not in at.values() or gd.cell(x) == at[cf.HAMMER]]
            op = gd.grid(dom).operators["pick"].instantiate((cf.HAMMER,))
        k += 1
        order = np.random.default_rng(seed).permutation(len(free))
        i = gd.instance(dom, key, op, [base.with_atoms(add=[Atom("at", (gd.AGENT, free[j]))])
                                       for j in order])
        task = gt.Task(dom, "train", [i])
        good = [s for s in i.starts if task.plan_steps(task.enter(0, s)) is not None][:3]
        if good:
            out.append(gd.Instance(key, i.sim, i.op, tuple(good)))
    return tuple(out)


# ------------------------------------------------------------------ the environment
class MapEnv(gym.Env):
    """An episode is the whole task on one of our training maps, drawn at the reset. The
    applicable action with the highest score is taken."""

    metadata = {"render_modes": []}

    def __init__(self, dom: str, maps: tuple[gd.Instance, ...] | None = None,
                 seed: int | None = None) -> None:
        self.dom, self.maps = dom, maps or training(dom)
        self.rng = np.random.default_rng(
            int(os.environ.get("LESR_SEED", 0)) if seed is None else seed)
        self.observation_space = gym.spaces.Box(-1.0, 6.0, (len(lines(dom)),), np.float64)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (len(ACTIONS[dom]),), np.float32)
        self.sim, self.state = None, None

    def start(self, i: gd.Instance, s: State) -> np.ndarray:
        self.sim, self.state = i.sim, s
        return observe(self.dom, s)

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple:
        super().reset(seed=seed)
        i = self.maps[self.rng.integers(len(self.maps))]
        return self.start(i, i.starts[self.rng.integers(len(i.starts))]), {}

    def applicable(self) -> dict[int, State]:
        """Score number -> the next state, for every action that applies now."""
        return {slot(self.dom, a): t for a, t in self.sim.successors(self.state)}

    def step(self, action: np.ndarray) -> tuple:
        can = self.applicable()
        k = max(can, key=lambda i: float(np.asarray(action).ravel()[i]))
        self.state = can[k]
        how = end(self.dom, self.state)
        reward = gd.STEP_REWARD + {None: 0.0, "done": TERMINAL_REWARD,
                                   "failed": -TERMINAL_REWARD}[how]
        return observe(self.dom, self.state), reward, how is not None, False, {"end": how, "act": k}


for _dom, _id in IDS.items():
    if _id not in gym.registry:
        gym.register(_id, entry_point="reprel.rddl.lesr_env:MapEnv", kwargs={"dom": _dom},
                     max_episode_steps=HORIZON)
