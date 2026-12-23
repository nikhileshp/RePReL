"""RDDL Box World: adapter, instance writer and Python <-> RDDL name maps.

RDDL objects carry no colour: keys k1..kn in chain order (k1 is the free key, k2 is in box 1,
...), the gem ``gem``, locks l1..ln (lock i opens the box holding k(i+1), the last one holds the
gem), colours c1..cn (key i and lock i have colour ci). Colours reach atoms only through
color(object, colour), as in the Python domain.

Layouts are drawn with the Python domain (``fixed_colours=True``) from a seed; an instance type
is a layout (grid size and box cells). Start states vary the agent cell and the free key's cell.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from reprel.core.atoms import Atom, Obj
from reprel.core.state import State
from reprel.domains.boxworld import AGENT, COLORS, GEM, MOVES, BoxWorldDomain, cell_of, loc_name

from .bridge import RDDL_DIR, Adapter, AtomMap, RDDLEnv, write_instance

ADAPTER = Adapter(
    name="boxworld",
    atoms={
        "agent-at": AtomMap("at", (AGENT, 0)),
        "kat": AtomMap("at", (0, 1)),
        "lat": AtomMap("at", (0, 1)),
        "locked": AtomMap("locked", (0,)),
        "own": AtomMap("own", (0,)),
        "open": AtomMap("open", (0,)),
        "INSIDE": AtomMap("inside", (0, 1)),
        "KCOL": AtomMap("color", (0, 1)),
        "LCOL": AtomMap("color", (0, 1)),
    },
    types={"loc": "location"},
    extra_objects=(Obj(AGENT, "agent"),),
)
INSTANCE_DIR = RDDL_DIR / "boxworld" / "instances"


def name_map(goal_length: int) -> dict[str, str]:
    """Python object names (fixed colours) -> RDDL names."""
    m = {GEM: GEM}
    for i, col in enumerate(COLORS[:goal_length], start=1):
        m[f"key_{col}"] = f"k{i}"
        m[f"lock_{col}"] = f"l{i}"
        m[col] = f"c{i}"
    return m


def to_rddl_state(state: State, goal_length: int) -> State:
    """A Python Box World state (fixed colours) in RDDL names, without sensor atoms."""
    m = name_map(goal_length)
    keep = ("at", "locked", "own", "open", "inside", "color")
    atoms = {Atom(a.pred, tuple(m.get(x, x) for x in a.args)) for a in state.atoms
             if a.pred in keep}
    objs = {Obj(m.get(o.name, o.name), o.type) for o in state.objects
            if o.type in ("agent", "key", "lock", "location")}
    objs |= {Obj(f"c{i}", "colour") for i in range(1, goal_length + 1)}
    return State(frozenset(atoms), frozenset(objs))


def write_boxworld_instance(state: State, size: int, path: str | Path, name: str = "bw_inst",
                            horizon: int = 200, step_reward: float = -0.1,
                            bump_reward: float = -0.2) -> Path:
    """RDDL instance on a size x size grid starting in ``state`` (RDDL names)."""
    keys = sorted(o.name for o in state.objects if o.type == "key")
    locks = sorted(o.name for o in state.objects if o.type == "lock")
    colours = sorted(o.name for o in state.objects if o.type == "colour")
    cells = [(r, c) for r in range(size) for c in range(size)]
    nf: list[str] = []
    for r, c in cells:
        nf += [f"ROW({loc_name((r, c))}) = {r}", f"COL({loc_name((r, c))}) = {c}"]
        for d, (dr, dc) in MOVES.items():
            if 0 <= r + dr < size and 0 <= c + dc < size:
                nf.append(f"NBR({loc_name((r, c))}, {d}, {loc_name((r + dr, c + dc))})")
    for a in sorted(state.atoms, key=str):
        if a.pred == "inside":
            nf.append(f"INSIDE({a.args[0]}, {a.args[1]})")
        elif a.pred == "color":
            nf.append(f"{'KCOL' if a.args[0] in keys else 'LCOL'}({a.args[0]}, {a.args[1]})")
    nf += [f"GEM({GEM})", f"STEP-REWARD = {step_reward}", f"BUMP-REWARD = {bump_reward}"]
    init: list[str] = []
    for a in sorted(state.atoms, key=str):
        if a.pred == "at" and a.args[0] == AGENT:
            init.append(f"agent-at({a.args[1]})")
        elif a.pred == "at":
            init.append(f"{'kat' if a.args[0] in keys else 'lat'}({a.args[0]}, {a.args[1]})")
        elif a.pred in ("locked", "own", "open"):
            init.append(f"{a.pred}({a.args[0]})")
    return write_instance(
        path, domain="boxworld", name=name,
        objects={"key": keys, "lock": locks, "loc": [loc_name(x) for x in cells],
                 "dir": list(MOVES), "colour": colours},
        non_fluents=nf, init_state=init, horizon=horizon,
    )


def layout_state(seed: int, size: int = 6, goal_length: int = 2) -> State:
    """The Python reset with fixed colours for ``seed``, in RDDL names."""
    dom = BoxWorldDomain(size=size, goal_length=goal_length, fixed_colours=True)
    return to_rddl_state(dom.reset(np.random.default_rng(seed)), goal_length)


def make_env(state: State, size: int, path: str | Path, seed: int | None = None) -> RDDLEnv:
    write_boxworld_instance(state, size, path)
    return RDDLEnv(ADAPTER, path, seed=seed)


def grounded_action(state: State, size: int, action: str) -> str | None:
    """RDDL move(c) for a Python direction, None when it leaves the grid (inapplicable)."""
    here = next(a.args[1] for a in state.atoms_with("at") if a.args[0] == AGENT)
    r, c = cell_of(here)
    dr, dc = MOVES[action]
    if not (0 <= r + dr < size and 0 <= c + dc < size):
        return None
    return f"move({loc_name((r + dr, c + dc))})"
