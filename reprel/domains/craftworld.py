"""Relational CraftWorld, ported from nikhileshp/RePReL-domains ``craftworld/crafting_base.py``.

A grid with rocks, trees, a hammer, an axe, sticks, wheat and bread. The agent moves in four
directions, ``pickup`` takes the hammer, axe or sticks on its cell (one held object, carried
along), ``drop`` puts it down on an otherwise empty cell. Moving onto a cell acts on what is
there, as in the original: a tree blocks unless the agent holds the axe (then it is chopped and
stays as a passable stump), a rock blocks unless it holds the hammer (then it is broken and
removed), sticks walked onto with the hammer become a house (``built``), wheat walked onto with
the axe becomes bread (``baked``). Tasks: build a house (the original ``eval_buildhouse``) or
make bread (``eval_makebread``). ``min_extra = max_extra = 0`` is the original ``few_obj``.

Departures from the original, all for a fixed object set within an episode: a chopped tree,
built sticks and baked wheat keep their object and get a flag instead of being replaced by a
new object; no house is placed at reset; hunger is not modelled (no task uses it here).

The state carries exact positions (``at``), ``holding``, the flags, and the agent's sensors as
in our Box World: ``neighbor(dir, what)`` for the 8 surrounding cells (``wall``, ``cell`` or the
object there), ``direction(obj, dir)`` for every placed object and ``agent-at(what)``.
Rewards: step -0.1, bump -0.2 extra, house +1 and done.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, ClassVar

import numpy as np

from reprel.core.atoms import Atom, Literal, Obj
from reprel.core.domain import Action, Domain, Goal, Transition, register_domain
from reprel.core.state import State

AGENT = "agent"
HAMMER, AXE = "hammer_1", "axe_1"
MOVES: dict[str, tuple[int, int]] = {
    "north": (-1, 0), "south": (1, 0), "west": (0, -1), "east": (0, 1),
}  # fmt: skip
SENSOR_DIRS: dict[str, tuple[int, int]] = {
    "n": (-1, 0), "ne": (-1, 1), "e": (0, 1), "se": (1, 1),
    "s": (1, 0), "sw": (1, -1), "w": (0, -1), "nw": (-1, -1),
}  # fmt: skip
DYNAMIC_PREDS = ("neighbor", "direction", "agent-at")
# Extra objects drawn at reset (the original's OBJECT_PROBS without hammer, axe and house).
EXTRA_KINDS = ("rock", "tree", "bread", "sticks", "wheat")
EXTRA_PROBS = (0.25, 0.25, 0.1, 0.2, 0.2)
PICKUPABLE = ("hammer", "axe", "sticks")
# task -> (tool object, material type, product flag)
TASKS: dict[str, tuple[str, str, str]] = {
    "build_house": (HAMMER, "sticks", "built"),
    "make_bread": (AXE, "wheat", "baked"),
}


@dataclass(frozen=True)
class CraftWorldConfig:
    size: int = 8
    # Extra objects on top of one of each kind; the original draws 15-25 on 10 x 10.
    min_extra: int = 8
    max_extra: int = 14
    max_steps: int = 300
    step_reward: float = -0.1
    no_move_reward: float = -0.2
    house_reward: float = 1.0
    # "build_house" (hammer onto sticks) or "make_bread" (axe onto wheat).
    task: str = "build_house"


def loc_name(cell: tuple[int, int]) -> str:
    return f"l_{cell[0]}_{cell[1]}"


def cell_of(name: str) -> tuple[int, int]:
    _, r, c = name.split("_")
    return int(r), int(c)


def kind(obj: str) -> str:
    return obj.split("_")[0]


@register_domain("craftworld")
class CraftWorldDomain(Domain):
    name: ClassVar[str] = "craftworld"
    types: ClassVar[dict[str, str | None]] = {
        "agent": None, "hammer": None, "axe": None, "rock": None, "tree": None,
        "sticks": None, "wheat": None, "bread": None,
        "location": None, "dir": None, "sensed": None,
    }  # fmt: skip
    predicates: ClassVar[dict[str, tuple[str, ...]]] = {
        "at": ("object", "location"),
        "holding": ("object",),
        "chopped": ("tree",),
        "built": ("sticks",),
        "baked": ("wheat",),
        "neighbor": ("dir", "object"),
        "direction": ("object", "dir"),
        "agent-at": ("object",),
    }
    actions: ClassVar[tuple[Action, ...]] = ("north", "south", "west", "east", "pickup", "drop")

    def __init__(self, config: CraftWorldConfig | None = None, **overrides: Any) -> None:
        self.cfg = replace(config or CraftWorldConfig(), **overrides)
        self.max_steps = self.cfg.max_steps
        self.size = self.cfg.size

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def cell_of_object(state: State, obj: str) -> str | None:
        return next((a.args[1] for a in state.atoms_with("at") if a.args[0] == obj), None)

    @staticmethod
    def held(state: State) -> str | None:
        return next((a.args[0] for a in state.atoms_with("holding")), None)

    # ------------------------------------------------------------------ Domain API
    def reset(self, rng: np.random.Generator) -> State:
        n = self.size
        kinds = ["rock", "tree", "bread", "sticks", "wheat"]
        n_extra = int(rng.integers(self.cfg.min_extra, self.cfg.max_extra + 1))
        kinds += [EXTRA_KINDS[i] for i in rng.choice(len(EXTRA_KINDS), n_extra, p=EXTRA_PROBS)]
        count: dict[str, int] = {}
        names = [HAMMER, AXE]
        for k in kinds:
            count[k] = count.get(k, 0) + 1
            names.append(f"{k}_{count[k]}")
        cells = rng.permutation(n * n)[: len(names) + 1]
        agent_cell = loc_name(divmod(int(cells[0]), n))
        objects = {Obj(AGENT, "agent")}
        objects |= {Obj(d, "dir") for d in SENSOR_DIRS}
        objects |= {Obj("wall", "sensed"), Obj("cell", "sensed")}
        objects |= {Obj(loc_name((r, c)), "location") for r in range(n) for c in range(n)}
        atoms = {Atom("at", (AGENT, agent_cell))}
        for name, s in zip(names, cells[1:], strict=True):
            objects.add(Obj(name, kind(name)))
            atoms.add(Atom("at", (name, loc_name(divmod(int(s), n)))))
        base = State(frozenset(atoms), frozenset(objects))
        return base.with_atoms(add=self._sensors(base, agent_cell, n))

    def step(self, state: State, action: Action, rng: np.random.Generator) -> Transition:
        self.validate_action(action)
        here = self.cell_of_object(state, AGENT)
        assert here is not None
        held = self.held(state)
        reward = self.cfg.step_reward
        add: set[Atom] = set()
        remove: set[Atom] = {a for a in state.atoms if a.pred in DYNAMIC_PREDS}
        new_cell, done = here, False
        on_here = [a.args[0] for a in state.atoms_with("at") if a.args[1] == here
                   and a.args[0] not in (AGENT, held)]  # fmt: skip
        if action == "pickup":
            if held is None:
                pick = next((o for o in sorted(on_here) if kind(o) in PICKUPABLE
                             and not state.holds(Atom("built", (o,)))), None)  # fmt: skip
                if pick is not None:
                    add.add(Atom("holding", (pick,)))
        elif action == "drop":
            if held is not None and not on_here:
                remove.add(Atom("holding", (held,)))
        else:
            r, c = cell_of(here)
            dr, dc = MOVES[action]
            nr, nc = r + dr, c + dc
            blocked = not (0 <= nr < self.size and 0 <= nc < self.size)
            if not blocked:
                target = loc_name((nr, nc))
                there = [a.args[0] for a in state.atoms_with("at") if a.args[1] == target]
                tool = kind(held) if held else ""
                for obj in there:
                    k = kind(obj)
                    if k == "tree" and not state.holds(Atom("chopped", (obj,))):
                        if tool == "axe":
                            add.add(Atom("chopped", (obj,)))
                        else:
                            blocked = True
                    elif k == "rock":
                        if tool == "hammer":
                            remove.add(Atom("at", (obj, target)))
                        else:
                            blocked = True
                    elif k == "sticks" and tool == "hammer" and not state.holds(
                        Atom("built", (obj,))
                    ):
                        add.add(Atom("built", (obj,)))
                        if self.cfg.task == "build_house":
                            reward += self.cfg.house_reward
                            done = True
                    elif k == "wheat" and tool == "axe" and not state.holds(
                        Atom("baked", (obj,))
                    ):
                        add.add(Atom("baked", (obj,)))
                        if self.cfg.task == "make_bread":
                            reward += self.cfg.house_reward
                            done = True
                if not blocked:
                    new_cell = target
                    remove.add(Atom("at", (AGENT, here)))
                    add.add(Atom("at", (AGENT, target)))
                    if held is not None:
                        remove.add(Atom("at", (held, here)))
                        add.add(Atom("at", (held, target)))
            if blocked:
                reward += self.cfg.no_move_reward
        base = state.with_atoms(add=add, remove=remove)
        next_state = base.with_atoms(add=self._sensors(base, new_cell, self.size))
        return Transition(next_state, reward, done, {"success": done})

    def goal(self, state: State) -> Goal:
        # Any house (any bread); the planner picks which sticks (wheat).
        pred, typ = TASKS[self.cfg.task][2], TASKS[self.cfg.task][1]
        objs = sorted(o.name for o in state.objects if o.type == typ)
        return frozenset({Literal.parse(f"{pred}({objs[0]})")}) if objs else frozenset()

    def is_success(self, state: State) -> bool:
        return any(True for _ in state.atoms_with(TASKS[self.cfg.task][2]))

    # ------------------------------------------------------------------ sensors
    @staticmethod
    def _sensors(state: State, agent_cell: str, size: int) -> set[Atom]:
        r, c = cell_of(agent_cell)
        held = next((a.args[0] for a in state.atoms_with("holding")), None)
        where: dict[str, str] = {}
        for a in sorted(state.atoms_with("at"), key=str):
            if a.args[0] not in (AGENT, held):
                where.setdefault(a.args[1], a.args[0])
        atoms: set[Atom] = set()
        for d, (dr, dc) in SENSOR_DIRS.items():
            rr, cc = r + dr, c + dc
            if not (0 <= rr < size and 0 <= cc < size):
                atoms.add(Atom("neighbor", (d, "wall")))
            else:
                atoms.add(Atom("neighbor", (d, where.get(loc_name((rr, cc)), "cell"))))
        atoms.add(Atom("agent-at", (where.get(agent_cell, "cell"),)))
        for cell, obj in where.items():
            orow, ocol = cell_of(cell)
            if (orow, ocol) == (r, c):
                continue
            vert = "n" if orow < r else "s" if orow > r else ""
            horiz = "w" if ocol < c else "e" if ocol > c else ""
            atoms.add(Atom("direction", (obj, vert + horiz)))
        return atoms
