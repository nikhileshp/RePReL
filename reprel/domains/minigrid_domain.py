"""MiniGrid (Farama ``minigrid`` package) as a relational domain, fully observed.

Layouts come from the real MiniGrid task generators; this module turns the whole grid (not
the agent's 7x7 egocentric view) into ground atoms and steps those atoms with MiniGrid's own
rules, so ``step`` stays a pure function of ``(state, action)``. ``tests/test_minigrid.py``
checks the atoms against the real package on random play, step by step.

Tasks (more distractors = more objects, same task):

* ``unlock_pickup``: MiniGrid-UnlockPickup (two 6x6 rooms joined by a locked door, the key
  in the left room, the target box in the right one) plus ``num_distractors`` random
  keys/balls/boxes (all type+colour pairs distinct), as in BabyAI's UnlockPickupDist.
* ``key_corridor``: MiniGrid-KeyCorridor S{room_size}R{num_rows} (a corridor of rooms behind
  closed doors, the target ball behind a locked door, its key in another room), plus
  ``num_distractors``. More rows means more rooms and doors.
* ``door_key``: MiniGrid-DoorKey-{size}x{size} (a wall splits the grid; the agent and the
  key are left of it, a locked door in it, the green goal square in the bottom-right
  corner: reach the goal). Two changes: the door (and its key) gets a random colour instead
  of always yellow, and ``num_distractors`` extra keys of other colours lie in the left
  room (Veronese et al., AAMAS 2026, test DoorKey with 2 and 4 keys). The target is the
  goal square, ``goal``, which the agent can walk onto.

Coordinates follow MiniGrid: ``l_x_y`` is column x, row y (y grows downwards).
Objects: ``agent``; items ``key_<colour>``, ``ball_<colour>``, ``box_<colour>`` (type
``item``) and doors ``door_<colour>`` (a suffix ``_2``, ``_3`` only when a kind and colour
repeat); locations, directions, colours and the shapes ``key``, ``ball``, ``box``. Keys,
balls and boxes share one type, as Box World's objects share colours, so one ``pickup(X)``
operator covers them all; what an item is shows in ``shape(X, S)``.

Predicates (ground state):

* ``at(X, L)``: object or agent X is on cell L. A carried object has no ``at`` atom.
  An open door shares its cell with the agent when the agent stands in the doorway.
* ``wall(L)``, ``color(X, C)``, ``shape(X, S)`` and ``target(X)`` (the mission object, or
  ``goal`` in DoorKey): static.
* ``facing(D)``: the agent's direction, one of east/south/west/north.
* ``carrying(X)``, ``open(D)``, ``locked(D)`` (a locked door is closed).
* ``front(X)``: what is on the cell in front of the agent: an object, ``wall`` or ``empty``
  (a sensor, like Box World's ``neighbor``; recomputed every step).

Actions are MiniGrid's own: ``left`` and ``right`` turn, ``forward`` moves one cell, and
``pickup``, ``drop``, ``toggle`` act on the cell in front (``done`` is left out). Toggling a
locked door opens it only while carrying the key of its colour; toggling a box replaces it
by its content, and these tasks' boxes are empty, so the box is gone. Rewards: MiniGrid
gives ``1 - 0.9 t / T`` on success, which depends on the step count and not on the state,
so this domain uses Box World's values instead: -0.1 per step, +1 and done when the
target is picked up (DoorKey: when the agent steps onto the goal).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, ClassVar

import numpy as np

from reprel.core.atoms import Atom, Literal, Obj
from reprel.core.domain import Action, Domain, Goal, Transition, register_domain
from reprel.core.state import State

AGENT = "agent"
TASKS = ("unlock_pickup", "key_corridor", "door_key")
GOAL = "goal"
COLOURS = ("red", "green", "blue", "purple", "yellow", "grey")  # minigrid.core.constants
# MiniGrid's agent_dir 0..3 and the step each one takes, as (dx, dy).
DIRS: tuple[str, ...] = ("east", "south", "west", "north")
DIR_VEC: dict[str, tuple[int, int]] = {
    "east": (1, 0), "south": (0, 1), "west": (-1, 0), "north": (0, -1),
}  # fmt: skip
SHAPES = ("key", "ball", "box")
DYNAMIC_PREDS = ("front",)


@dataclass(frozen=True)
class MiniGridConfig:
    task: str = "unlock_pickup"
    num_distractors: int = 0
    room_size: int = 4  # key_corridor only (UnlockPickup's rooms are always 6x6)
    size: int = 8  # door_key only: the grid is size x size, walls included
    num_rows: int = 3  # key_corridor only
    max_steps: int | None = None  # default: MiniGrid's own budget for the task
    step_reward: float = -0.1
    success_reward: float = 1.0

    def __post_init__(self) -> None:
        if self.task not in TASKS:
            raise ValueError(f"unknown task {self.task!r}; known: {TASKS}")
        if self.task == "door_key" and self.num_distractors:
            # The widest left room has (size - 4) * (size - 2) cells; it must hold the agent,
            # all keys and two free cells (see make_env), and colours are 6.
            most = max(min((self.size - 4) * (self.size - 2) - 4, 5), 0)
            most = most if self.size >= 6 else 0
            if self.num_distractors > most:
                raise ValueError(f"DoorKey {self.size}x{self.size} fits {most} extra keys")
        if self.max_steps is None:
            budget = {
                "unlock_pickup": 8 * 6**2,
                "key_corridor": 30 * self.room_size**2,
                "door_key": 10 * self.size**2,
            }[self.task]
            object.__setattr__(self, "max_steps", budget)


def loc_name(x: int, y: int) -> str:
    return f"l_{x}_{y}"


def cell_of(name: str) -> tuple[int, int]:
    _, x, y = name.split("_")
    return int(x), int(y)


# ---------------------------------------------------------------------- MiniGrid side
def make_env(cfg: MiniGridConfig, render_mode: str | None = None) -> Any:
    """The real MiniGrid environment of ``cfg`` (distractors added after the task's own
    objects, so the task's layout draw is MiniGrid's own)."""
    from minigrid.core.constants import COLOR_NAMES
    from minigrid.core.grid import Grid
    from minigrid.core.world_object import Door, Goal, Key
    from minigrid.envs import DoorKeyEnv, KeyCorridorEnv, UnlockPickupEnv

    n = cfg.num_distractors

    def doorway_blocked(env: Any) -> bool:
        """True if a distractor lies on a cell next to a locked door: the locked door's own
        key or the target there is fine (the plan picks them up anyway), anything else must
        be carried away while the key is in hand, which no operator allows."""
        for x in range(env.grid.width):
            for y in range(env.grid.height):
                door = env.grid.get(x, y)
                if door is None or door.type != "door" or not door.is_locked:
                    continue
                for dx, dy in DIR_VEC.values():
                    obj = env.grid.get(x + dx, y + dy)
                    if obj is None or obj.type not in SHAPES or obj is env.obj:
                        continue
                    if not (obj.type == "key" and obj.color == door.color):
                        return True
        return False

    class _WithDistractors:
        """Adds ``n`` distractors after the task's own objects, and draws the whole layout
        again while a distractor blocks a locked door (MiniGrid itself does not check)."""

        def _gen_grid(self, width: int, height: int) -> None:
            for _ in range(1000):
                super()._gen_grid(width, height)  # type: ignore[misc]
                if n:
                    try:
                        self.add_distractors(num_distractors=n, all_unique=True)  # type: ignore[attr-defined]
                    except RecursionError as err:  # rejection sampling found no free cell
                        raise ValueError(f"no room for {n} distractors in this layout") from err
                if not doorway_blocked(self):
                    return
            raise RuntimeError("could not draw a layout with clear doorways")

    class _UnlockPickup(_WithDistractors, UnlockPickupEnv):  # type: ignore[misc]
        pass

    class _KeyCorridor(_WithDistractors, KeyCorridorEnv):  # type: ignore[misc]
        pass

    class _DoorKey(DoorKeyEnv):  # type: ignore[misc]
        """DoorKeyEnv._gen_grid with a random door colour and ``n`` extra keys."""

        def _gen_grid(self, width: int, height: int) -> None:
            self.grid = Grid(width, height)
            self.grid.wall_rect(0, 0, width, height)
            self.put_obj(Goal(), width - 2, height - 2)
            # With extra keys, the left room keeps two free cells beyond the agent and all
            # keys, so that keys can be moved out of the way; stock DoorKey when n == 0.
            # In a one-column room keys cannot pass each other, so a key between the agent
            # and the door's key can end up stuck in front of the door: with extra keys the
            # room is two columns wide or more.
            splits = [
                s
                for s in range(2, width - 2)
                if n == 0 or (s >= 3 and (s - 1) * (height - 2) >= n + 4)
            ]
            split = self._rand_elem(splits)
            self.grid.vert_wall(split, 0)
            self.place_agent(size=(split, height))
            colours = list(COLOR_NAMES)
            colour = self._rand_elem(colours)
            door_y = self._rand_int(1, height - 2)
            self.put_obj(Door(colour, is_locked=True), split, door_y)
            self.place_obj(obj=Key(colour), top=(0, 0), size=(split, height))
            others = [c for c in colours if c != colour]
            # Never in front of the door: moving it away would need the key put down.
            for c in self._rand_subset(others, n):
                self.place_obj(
                    obj=Key(c), top=(0, 0), size=(split, height),
                    reject_fn=lambda _env, pos, y=door_y, x=split - 1: tuple(pos) == (x, y),
                )  # fmt: skip
            self.obj = None
            self.mission = "use the key to open the door and then get to the goal"

    if cfg.task == "door_key":
        return _DoorKey(size=cfg.size, max_steps=cfg.max_steps, render_mode=render_mode)
    if cfg.task == "unlock_pickup":
        return _UnlockPickup(max_steps=cfg.max_steps, render_mode=render_mode)
    return _KeyCorridor(
        room_size=cfg.room_size, num_rows=cfg.num_rows, max_steps=cfg.max_steps,
        render_mode=render_mode,
    )  # fmt: skip


def name_objects(env: Any) -> dict[int, str]:
    """Name every object of a freshly reset env (``id(obj) -> name``), in row-major order."""
    found: list[Any] = []
    for y in range(env.grid.height):
        for x in range(env.grid.width):
            obj = env.grid.get(x, y)
            if obj is None or obj.type == "wall":
                continue
            if obj.type == "goal":
                continue
            if obj.type not in (*SHAPES, "door"):
                raise NotImplementedError(f"MiniGrid tile {obj.type!r} is not modelled")
            if obj.type == "box" and obj.contains is not None:
                raise NotImplementedError("boxes with content are not modelled")
            found.append(obj)
    if env.carrying is not None:
        found.append(env.carrying)
    names: dict[int, str] = {}
    seen: dict[str, int] = {}
    # A lone door is named ``door``: its colour changes between episodes, and a lifted
    # abstraction reads a type's only object as a constant, so its name must not change.
    lone_door = sum(o.type == "door" for o in found) == 1
    for obj in found:
        if obj.type == "door" and lone_door:
            names[id(obj)] = "door"
            continue
        base = f"{obj.type}_{obj.color}"
        seen[base] = seen.get(base, 0) + 1
        names[id(obj)] = base if seen[base] == 1 else f"{base}_{seen[base]}"
    return names


def env_atoms(env: Any, names: Mapping[int, str], target: str) -> set[Atom]:
    """Ground atoms of the env's full state (sensor ``front`` excluded)."""
    atoms: set[Atom] = {Atom("target", (target,))}
    for y in range(env.grid.height):
        for x in range(env.grid.width):
            obj = env.grid.get(x, y)
            if obj is None:
                continue
            here = loc_name(x, y)
            if obj.type == "wall":
                atoms.add(Atom("wall", (here,)))
                continue
            if obj.type == "goal":
                atoms.add(Atom("at", (GOAL, here)))
                continue
            name = names[id(obj)]
            atoms.add(Atom("at", (name, here)))
            if obj.type == "door":
                if obj.is_open:
                    atoms.add(Atom("open", (name,)))
                if obj.is_locked:
                    atoms.add(Atom("locked", (name,)))
    x, y = (int(v) for v in env.agent_pos)
    atoms.add(Atom("at", (AGENT, loc_name(x, y))))
    atoms.add(Atom("facing", (DIRS[env.agent_dir],)))
    if env.carrying is not None:
        atoms.add(Atom("carrying", (names[id(env.carrying)],)))
    return atoms


# ---------------------------------------------------------------------- domain
@register_domain("minigrid")
class MiniGridDomain(Domain):
    name: ClassVar[str] = "minigrid"
    types: ClassVar[dict[str, str | None]] = {
        "agent": None, "item": None, "door": None, "goal": None, "location": None, "dir": None,
        "color": None, "shape": None, "sensed": None,
    }  # fmt: skip
    predicates: ClassVar[dict[str, tuple[str, ...]]] = {
        "at": ("object", "location"),
        "wall": ("location",),
        "color": ("object", "color"),
        "shape": ("item", "shape"),
        "target": ("object",),
        "facing": ("dir",),
        "carrying": ("item",),
        "open": ("door",),
        "locked": ("door",),
        "front": ("object",),
    }
    static_predicates: ClassVar[frozenset[str]] = frozenset({"wall", "color", "shape", "target"})
    actions: ClassVar[tuple[Action, ...]] = ("left", "right", "forward", "pickup", "drop", "toggle")

    def __init__(self, config: MiniGridConfig | None = None, **overrides: Any) -> None:
        self.cfg = replace(config or MiniGridConfig(), **overrides)
        assert self.cfg.max_steps is not None
        self.max_steps = self.cfg.max_steps

    # ------------------------------------------------------------------ conversion
    @classmethod
    def state_from_env(cls, env: Any, names: Mapping[int, str]) -> State:
        """Relational state of a reset (or stepped) MiniGrid env under the naming ``names``."""
        target = GOAL if env.obj is None else names[id(env.obj)]
        atoms = env_atoms(env, names, target)
        if not hasattr(env, "_reprel_colours"):  # colours never change: read them once
            grid = [
                env.grid.get(x, y) for x in range(env.grid.width) for y in range(env.grid.height)
            ]
            objs = [o for o in [*grid, env.carrying] if o is not None and id(o) in names]
            env._reprel_colours = {names[id(o)]: o.color for o in objs}
        colours = env._reprel_colours
        objects = {Obj(AGENT, "agent")}
        if target == GOAL:
            objects.add(Obj(GOAL, "goal"))
        objects |= {Obj(d, "dir") for d in DIRS}
        objects |= {Obj(c, "color") for c in COLOURS}
        objects |= {Obj(s, "shape") for s in SHAPES}
        objects |= {Obj("wall", "sensed"), Obj("empty", "sensed")}
        objects |= {
            Obj(loc_name(x, y), "location")
            for x in range(env.grid.width)
            for y in range(env.grid.height)
        }
        for name in names.values():
            kind = name.split("_")[0]
            objects.add(Obj(name, "door" if kind == "door" else "item"))
            atoms.add(Atom("color", (name, colours[name])))
            if kind != "door":
                atoms.add(Atom("shape", (name, kind)))
        base = State(frozenset(atoms), frozenset(objects))
        return base.with_atoms(add=[cls._front(base)])

    # ------------------------------------------------------------------ Domain API
    def reset(self, rng: np.random.Generator) -> State:
        env = make_env(self.cfg)
        env.reset(seed=int(rng.integers(2**31 - 1)))
        return self.state_from_env(env, name_objects(env))

    def step(self, state: State, action: Action, rng: np.random.Generator) -> Transition:
        self.validate_action(action)
        here = self.agent_cell(state)
        facing = next(a.args[0] for a in state.atoms_with("facing"))
        fx, fy = self.front_cell(here, facing)
        front = loc_name(fx, fy)
        occupant = self.object_at(state, front)
        held = next((a.args[0] for a in state.atoms_with("carrying")), None)
        add: set[Atom] = set()
        remove: set[Atom] = set(state.atoms_with("front"))
        blocked = state.holds(Atom("wall", (front,)))
        if action in ("left", "right"):
            turn = -1 if action == "left" else 1
            new_dir = DIRS[(DIRS.index(facing) + turn) % 4]
            remove.add(Atom("facing", (facing,)))
            add.add(Atom("facing", (new_dir,)))
        elif action == "forward":
            passable = (
                occupant is None
                or occupant == GOAL
                or (state.type_of(occupant) == "door" and state.holds(Atom("open", (occupant,))))
            )
            if not blocked and passable:
                remove.add(Atom("at", (AGENT, here)))
                add.add(Atom("at", (AGENT, front)))
        elif action == "pickup":
            if occupant is not None and state.type_of(occupant) == "item" and held is None:
                remove.add(Atom("at", (occupant, front)))
                add.add(Atom("carrying", (occupant,)))
        elif action == "drop":
            if held is not None and occupant is None and not blocked:
                remove.add(Atom("carrying", (held,)))
                add.add(Atom("at", (held, front)))
        elif action == "toggle" and occupant is not None:
            if state.type_of(occupant) == "door":
                is_open = Atom("open", (occupant,))
                if state.holds(Atom("locked", (occupant,))):
                    if (
                        held is not None
                        and self.shape(state, held) == "key"
                        and (self.colour(state, held) == self.colour(state, occupant))
                    ):
                        remove.add(Atom("locked", (occupant,)))
                        add.add(is_open)
                elif state.holds(is_open):
                    remove.add(is_open)
                else:
                    add.add(is_open)
            elif (
                state.type_of(occupant) == "item" and self.shape(state, occupant) == "box"
            ):  # an empty box: toggling it removes it
                remove.add(Atom("at", (occupant, front)))
        base = state.with_atoms(add=add, remove=remove)
        next_state = base.with_atoms(add=[self._front(base)])
        done = self.is_success(next_state)
        reward = self.cfg.step_reward + (self.cfg.success_reward if done else 0.0)
        return Transition(next_state, reward, done, {"success": done})

    def goal(self, state: State) -> Goal:
        target = self.target(state)
        if target == GOAL:
            cell = next(a.args[1] for a in state.atoms_with("at") if a.args[0] == GOAL)
            return frozenset({Literal(Atom("at", (AGENT, cell)), True)})
        return frozenset({Literal.parse(f"carrying({target})")})

    def is_success(self, state: State) -> bool:
        target = self.target(state)
        if target == GOAL:
            here = self.agent_cell(state)
            return state.holds(Atom("at", (GOAL, here)))
        return state.holds(Atom("carrying", (target,)))

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def target(state: State) -> str:
        return next(a.args[0] for a in state.atoms_with("target"))

    @staticmethod
    def agent_cell(state: State) -> str:
        return next(a.args[1] for a in state.atoms_with("at") if a.args[0] == AGENT)

    @staticmethod
    def object_at(state: State, cell: str) -> str | None:
        return next(
            (a.args[0] for a in state.atoms_with("at") if a.args[1] == cell and a.args[0] != AGENT),
            None,
        )

    @staticmethod
    def colour(state: State, obj: str) -> str:
        return next(a.args[1] for a in state.atoms_with("color") if a.args[0] == obj)

    @staticmethod
    def shape(state: State, obj: str) -> str:
        return next(a.args[1] for a in state.atoms_with("shape") if a.args[0] == obj)

    @staticmethod
    def front_cell(cell: str, facing: str) -> tuple[int, int]:
        x, y = cell_of(cell)
        dx, dy = DIR_VEC[facing]
        return x + dx, y + dy

    @classmethod
    def _front(cls, state: State) -> Atom:
        facing = next(a.args[0] for a in state.atoms_with("facing"))
        fx, fy = cls.front_cell(cls.agent_cell(state), facing)
        front = loc_name(fx, fy)
        if state.holds(Atom("wall", (front,))):
            return Atom("front", ("wall",))
        return Atom("front", (cls.object_at(state, front) or "empty",))

    # ------------------------------------------------------------------ text view
    @classmethod
    def render(cls, state: State) -> str:
        """The grid as text, two characters per cell, as MiniGrid's ``pprint_grid``:
        ``##`` wall, ``K``/``A``/``B`` key/ball/box and ``D``/``L``/``__`` closed/locked/open
        door followed by the colour initial (``y`` yellow, ``G`` grey), ``>v<^`` the agent."""
        cells = [cell_of(o.name) for o in state.objects if o.type == "location"]
        width = max(x for x, _ in cells) + 1
        height = max(y for _, y in cells) + 1
        letter = {"key": "K", "ball": "A", "box": "B"}
        initial = {c: c[0] for c in COLOURS} | {"grey": "G"}
        grid = [["  "] * width for _ in range(height)]
        for atom in state.atoms_with("wall"):
            x, y = cell_of(atom.args[0])
            grid[y][x] = "##"
        for atom in state.atoms_with("at"):
            obj, cell = atom.args
            if obj == AGENT:
                continue
            if obj == GOAL:
                x, y = cell_of(cell)
                grid[y][x] = "GG"
                continue
            x, y = cell_of(cell)
            col = initial[cls.colour(state, obj)]
            if state.type_of(obj) == "door":
                if state.holds(Atom("open", (obj,))):
                    grid[y][x] = "__"
                else:
                    grid[y][x] = ("L" if state.holds(Atom("locked", (obj,))) else "D") + col
            else:
                grid[y][x] = letter[cls.shape(state, obj)] + col
        x, y = cell_of(cls.agent_cell(state))
        arrow = {"east": ">", "south": "v", "west": "<", "north": "^"}
        grid[y][x] = arrow[next(a.args[0] for a in state.atoms_with("facing"))] * 2
        return "\n".join("".join(row) for row in grid)
