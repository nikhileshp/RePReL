"""RDDL Taxi (env reward = step cost + illegal-action cost only; the HTN wrapper gives operator rewards): atom map, instance writer, and conversion of Python Taxi actions.

``reprel/rddl/taxi/domain.rddl`` is the lifted domain. An instance is written from a
``TaxiDomain`` (layout, rewards, noise) and an initial ``State`` (usually ``TaxiDomain.reset``),
so random initial states come from the existing Python generator with the same draws.
"""

from __future__ import annotations

from pathlib import Path

from reprel.core.atoms import Atom, Obj
from reprel.core.state import State
from reprel.domains.taxi import TAXI, TaxiDomain, loc_name
from reprel.domains.taxi_layouts import DIRECTIONS

from .bridge import RDDL_DIR, Adapter, AtomMap, RDDLEnv, write_instance

PERPENDICULAR = {  # same as reprel.domains.taxi.PERPENDICULAR: (left, right) of a slip
    "north": ("west", "east"),
    "south": ("east", "west"),
    "west": ("south", "north"),
    "east": ("north", "south"),
}

ADAPTER = Adapter(
    name="taxi",
    atoms={
        "taxi-at": AtomMap("at", (TAXI, 0)),
        "at": AtomMap("at", (0, 1)),
        "in-taxi": AtomMap("in", (0, TAXI)),
        "dest": AtomMap("dest", (0, 1)),
        "delivered": AtomMap("delivered", (0,)),
        "WALL": AtomMap("wall", (0, 1)),
    },
    types={"loc": "location"},
    extra_objects=(Obj(TAXI, "taxi"),),
)
# A fickle instance also reads dest-fixed(p), as the Python fickle domain declares it.
FICKLE_ADAPTER = Adapter(
    name="taxi",
    atoms={**ADAPTER.atoms, "dest-fixed": AtomMap("dest-fixed", (0,))},
    types=ADAPTER.types,
    extra_objects=ADAPTER.extra_objects,
)

INSTANCE_DIR = RDDL_DIR / "taxi" / "instances"


def adapter_for(domain: TaxiDomain) -> Adapter:
    return FICKLE_ADAPTER if domain.fickle else ADAPTER


def write_taxi_instance(
    domain: TaxiDomain,
    state: State,
    path: str | Path,
    name: str = "taxi_inst",
) -> Path:
    """RDDL instance with ``domain``'s layout and parameters, starting in ``state``."""
    grid, cfg = domain.grid, domain.cfg
    cells = sorted(grid.free_cells)
    passengers = sorted(state.objects_of_type("passenger"), key=lambda p: int(p[1:]))
    nf: list[str] = []
    for cell in cells:
        # grid embedding, declared so features may use coordinates (not the object names)
        nf += [f"ROW({loc_name(cell)}) = {cell[0]}", f"COL({loc_name(cell)}) = {cell[1]}"]
        for d in DIRECTIONS:
            nxt = grid.neighbour(cell, d)
            if grid.is_blocked(nxt):
                nf.append(f"WALL({loc_name(cell)}, {d})")
            else:
                nf.append(f"NBR({loc_name(cell)}, {d}, {loc_name(nxt)})")
    for d, (left, right) in PERPENDICULAR.items():
        nf += [f"PERP-L({d}, {left})", f"PERP-R({d}, {right})"]
    for idx, label in enumerate(sorted(grid.depots)):
        cell = loc_name(grid.depots[label])
        nf += [f"DEPOT({cell})", f"DEPOT-IDX({cell}) = {idx}"]
    nf += [
        f"NUM-DEPOTS = {len(grid.depots)}",
        f"STEP-REWARD = {cfg.step_reward}",
        f"ILLEGAL-REWARD = {cfg.illegal_reward}",
        f"SLIP-PROB = {cfg.slip_prob}",
        f"FICKLE-PROB = {cfg.fickle_prob}",
    ]
    init: list[str] = []
    for a in sorted(state.atoms, key=str):
        if a.pred == "at" and a.args[0] == TAXI:
            init.append(f"taxi-at({a.args[1]})")
        elif a.pred == "at":
            init.append(f"at({a.args[0]}, {a.args[1]})")
        elif a.pred == "in":
            init.append(f"in-taxi({a.args[0]})")
        elif a.pred in ("dest", "delivered", "dest-fixed"):
            init.append(f"{a.pred}({', '.join(a.args)})")
    return write_instance(
        path,
        domain="taxi",
        name=name,
        objects={
            "passenger": passengers,
            "loc": [loc_name(c) for c in cells],
            "dir": list(DIRECTIONS),
        },
        non_fluents=nf,
        init_state=init,
        horizon=cfg.max_steps,
    )


def make_env(domain: TaxiDomain, state: State, path: str | Path, seed: int | None = None) -> RDDLEnv:
    write_taxi_instance(domain, state, path)
    return RDDLEnv(adapter_for(domain), path, seed=seed)


# ------------------------------------------------------------------ Python <-> grounded actions
def grounded_action(domain: TaxiDomain, state: State, action: str) -> str | None:
    """The grounded RDDL action doing what Python ``action`` does in ``state``.

    ``None`` when the Python action changes nothing: a wall move (inapplicable in RDDL) or an
    illegal pickup/dropoff (in RDDL any pickup(p)/drop(p) that is illegal does the same: no
    change, step + illegal reward).
    """
    taxi = TaxiDomain._taxi_location(state)
    if action in DIRECTIONS:
        if state.holds(Atom("wall", (taxi, action))):
            return None
        r, c = (int(x) for x in taxi.split("_")[1:])
        return f"move({loc_name(domain.grid.neighbour((r, c), action))})"
    carried = domain._carried(state)
    if action == "pickup":
        if carried is not None:
            return None
        waiting = sorted(
            (
                a.args[0]
                for a in state.atoms_with("at")
                if a.args[1] == taxi and a.args[0] != TAXI
                and not state.holds(Atom("delivered", (a.args[0],)))
            ),
            key=lambda p: int(p[1:]),
        )
        return f"pickup({waiting[0]})" if waiting else None
    if carried is None or not state.holds(Atom("dest", (carried, taxi))):
        return None
    return f"drop({carried})"
