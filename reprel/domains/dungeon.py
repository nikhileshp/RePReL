"""Dungeon World (single agent), ported from MaRePReL (s-ranveer/MaRePReL, multiagent_envs/dungeon).

The agent is in a walled room with pillars and a locked door in the outer wall. Every enemy
(dragon, skeleton, wraith) carries a key; the door opens once every key is in it. The agent
attacks, picks up and unlocks in the cell it faces; moving (even into an obstacle) turns it
to face that way. A killed enemy leaves its key in its cell, which stays blocked until the
key is picked up. Enemies do not move.

Combat, as in MaRePReL: an attack takes ``player_attack`` hp off the faced enemy and agitates
it. An enemy that was already agitated at the start of a step strikes at the end of that step
if it is next to the agent (taking its ``attack`` off the agent's hp), then calms down. So
attacking every step takes one strike every second step.

Changes for a single, deterministic agent:
- One agent; no agent ordering shuffle, friendly fire or key dropping on death.
- ``defend`` blocks every strike at the end of the step it is taken in (MaRePReL's defend flag
  only guarded against friendly fire, so it did nothing for one agent). Alternating attack and
  defend kills an enemy without damage, at twice the steps.
- Integer hp and attack values; the agent dies at hp 0 (episode ends, failure).

Relational state (ground atoms, as Taxi and Office):
``at(agent|enemy|key|door, L)``, ``facing(agent, D)``, ``hp(agent|enemy, hpN)``,
``agitated(E)``, ``dead(E)``, ``holding(K)``, ``in_door(K)``; static: ``key_of(K, E)``,
``kind(E, dragon|skeleton|wraith)``, ``wall(L, D)`` (cannot move from L towards D because of a
wall, pillar or the door). Objects: ``agent``, enemies ``dragon_0, skeleton_0, ...``, keys
``key_dragon_0, ...``, ``door``, locations ``l_r_c`` (floor and door cells), directions, kinds
and hp levels ``hp0..hpN``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar

import numpy as np

from reprel.core.atoms import Atom, Literal, Obj
from reprel.core.domain import Action, Domain, Goal, Transition, register_domain
from reprel.core.state import State

AGENT, DOOR = "agent", "door"
KINDS = ("dragon", "skeleton", "wraith")
MOVES: dict[str, tuple[int, int]] = {
    "up": (-1, 0),
    "down": (1, 0),
    "left": (0, -1),
    "right": (0, 1),
}

# Layouts from MaRePReL: X wall, P pillar, D door, " " floor.
LAYOUTS: dict[str, tuple[str, ...]] = {
    # dungeon_configs.py (all 3-agent configs)
    "small": (
        "XXXDXX",
        "XP  PX",
        "X    X",
        "X    X",
        "XP  PX",
        "XXXXXX",
    ),
    # dungeon_env.py game_config
    "large": (
        "XXXDXXXX",
        "X      X",
        "X      X",
        "X P  P X",
        "X      X",
        "X      X",
        "X      X",
        "X P  P X",
        "X      X",
        "X      X",
        "XXXXXXXX",
    ),
}

# (hp, attack) per kind; MaRePReL's game_config values (skeleton hp 10 -> 5 as in its configs).
DEFAULT_STATS: dict[str, tuple[int, int]] = {"dragon": (5, 2), "skeleton": (5, 1), "wraith": (3, 3)}


@dataclass(frozen=True)
class DungeonConfig:
    layout: str = "small"
    dragons: int = 1
    skeletons: int = 1
    wraiths: int = 0
    player_hp: int = 3
    player_attack: int = 1
    stats: dict[str, tuple[int, int]] = field(default_factory=lambda: dict(DEFAULT_STATS))
    max_steps: int = 300
    step_reward: float = -0.1
    door_reward: float = 50.0
    death_reward: float = -30.0

    def __post_init__(self) -> None:
        if self.layout not in LAYOUTS:
            raise ValueError(f"unknown layout {self.layout!r}; known: {sorted(LAYOUTS)}")
        if self.n_enemies < 1:
            raise ValueError("need at least one enemy (the door needs a key)")

    @property
    def counts(self) -> dict[str, int]:
        return {"dragon": self.dragons, "skeleton": self.skeletons, "wraith": self.wraiths}

    @property
    def n_enemies(self) -> int:
        return self.dragons + self.skeletons + self.wraiths


def loc_name(cell: tuple[int, int]) -> str:
    return f"l_{cell[0]}_{cell[1]}"


def cell_of(name: str) -> tuple[int, int]:
    _, r, c = name.split("_")
    return int(r), int(c)


def key_name(enemy: str) -> str:
    return f"key_{enemy}"


def hp_name(value: int) -> str:
    return f"hp{value}"


def hp_value(name: str) -> int:
    return int(name[2:])


@register_domain("dungeon")
class DungeonDomain(Domain):
    name: ClassVar[str] = "dungeon"
    types: ClassVar[dict[str, str | None]] = {
        "agent": None,
        "enemy": None,
        "key": None,
        "door": None,
        "location": None,
        "dir": None,
        "kind": None,
        "level": None,
    }
    predicates: ClassVar[dict[str, tuple[str, ...]]] = {
        "at": ("object", "location"),
        "facing": ("agent", "dir"),
        "hp": ("object", "level"),
        "agitated": ("enemy",),
        "dead": ("enemy",),
        "holding": ("key",),
        "in_door": ("key",),
        "key_of": ("key", "enemy"),
        "kind": ("enemy", "kind"),
        "wall": ("location", "dir"),
    }
    actions: ClassVar[tuple[Action, ...]] = (
        "up", "down", "left", "right", "attack", "defend", "pickup", "unlock",
    )  # fmt: skip
    static_predicates: ClassVar[frozenset[str]] = frozenset({"key_of", "kind", "wall"})

    def __init__(self, config: DungeonConfig | None = None, **overrides: Any) -> None:
        self.cfg = replace(config or DungeonConfig(), **overrides)
        self.max_steps = self.cfg.max_steps
        self.grid = LAYOUTS[self.cfg.layout]
        self.rows, self.cols = len(self.grid), len(self.grid[0])
        self.floor = [
            (r, c) for r in range(self.rows) for c in range(self.cols) if self.grid[r][c] == " "
        ]
        self.door_cell = next(
            (r, c) for r in range(self.rows) for c in range(self.cols) if self.grid[r][c] == "D"
        )
        if self.cfg.n_enemies + 1 > len(self.floor):
            raise ValueError("more enemies than free cells; use layout='large'")
        self.enemies = [f"{k}_{i}" for k in KINDS for i in range(self.cfg.counts[k])]
        self._objects, self._static = self._build_static()

    # ------------------------------------------------------------------ static parts
    def _build_static(self) -> tuple[frozenset[Obj], frozenset[Atom]]:
        top = max([self.cfg.player_hp] + [hp for hp, _ in self.cfg.stats.values()])
        objects = {Obj(AGENT, "agent"), Obj(DOOR, "door")}
        objects |= {Obj(d, "dir") for d in MOVES}
        objects |= {Obj(k, "kind") for k in KINDS}
        objects |= {Obj(hp_name(v), "level") for v in range(top + 1)}
        objects |= {Obj(loc_name(c), "location") for c in [*self.floor, self.door_cell]}
        atoms: set[Atom] = {Atom("at", (DOOR, loc_name(self.door_cell)))}
        for e in self.enemies:
            objects |= {Obj(e, "enemy"), Obj(key_name(e), "key")}
            atoms |= {Atom("key_of", (key_name(e), e)), Atom("kind", (e, e.rsplit("_", 1)[0]))}
        for r, c in self.floor:
            for d, (dr, dc) in MOVES.items():
                if self.grid[r + dr][c + dc] != " ":
                    atoms.add(Atom("wall", (loc_name((r, c)), d)))
        return frozenset(objects), frozenset(atoms)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def where(state: State, obj: str) -> str | None:
        return next((a.args[1] for a in state.atoms_with("at") if a.args[0] == obj), None)

    @staticmethod
    def hp_of(state: State, obj: str) -> int:
        return next(hp_value(a.args[1]) for a in state.atoms_with("hp") if a.args[0] == obj)

    @staticmethod
    def facing_of(state: State) -> str:
        return next(a.args[1] for a in state.atoms_with("facing"))

    def faced_cell(self, state: State) -> str:
        r, c = cell_of(self.where(state, AGENT) or "")
        dr, dc = MOVES[self.facing_of(state)]
        return loc_name((r + dr, c + dc))

    def _solvable(self, agent: tuple[int, int], enemies: list[tuple[int, int]]) -> bool:
        """Every enemy is next to a floor cell the agent can reach, and so is the door."""
        free = set(self.floor) - set(enemies)
        seen, todo = {agent}, deque([agent])
        while todo:
            r, c = todo.popleft()
            for dr, dc in MOVES.values():
                nxt = (r + dr, c + dc)
                if nxt in free and nxt not in seen:
                    seen.add(nxt)
                    todo.append(nxt)

        def touches(cell: tuple[int, int]) -> bool:
            return any((cell[0] + dr, cell[1] + dc) in seen for dr, dc in MOVES.values())

        # An enemy next to the door is fine: killing it and taking its key frees the cell.
        return all(touches(e) for e in enemies) and (
            touches(self.door_cell) or any(touches(e) for e in enemies)
        )

    # ------------------------------------------------------------------ Domain API
    def reset(self, rng: np.random.Generator) -> State:
        n = len(self.enemies) + 1
        for _ in range(10_000):
            idx = rng.choice(len(self.floor), size=n, replace=False)
            cells = [self.floor[int(i)] for i in idx]
            if self._solvable(cells[0], cells[1:]):
                break
        else:
            raise RuntimeError("could not place a solvable dungeon")
        atoms = set(self._static)
        atoms |= {
            Atom("at", (AGENT, loc_name(cells[0]))),
            Atom("facing", (AGENT, "up")),
            Atom("hp", (AGENT, hp_name(self.cfg.player_hp))),
        }
        for e, cell in zip(self.enemies, cells[1:], strict=True):
            hp = self.cfg.stats[e.rsplit("_", 1)[0]][0]
            atoms |= {Atom("at", (e, loc_name(cell))), Atom("hp", (e, hp_name(hp)))}
        return State(frozenset(atoms), self._objects)

    def step(self, state: State, action: Action, rng: np.random.Generator) -> Transition:
        self.validate_action(action)
        add: set[Atom] = set()
        remove: set[Atom] = set()
        reward = self.cfg.step_reward
        here = self.where(state, AGENT)
        assert here is not None
        occupied = {a.args[1]: a.args[0] for a in state.atoms_with("at") if a.args[0] != AGENT}
        already = {a.args[0] for a in state.atoms_with("agitated")}
        newly: set[str] = set()

        if action in MOVES:
            remove.add(Atom("facing", (AGENT, self.facing_of(state))))
            add.add(Atom("facing", (AGENT, action)))
            r, c = cell_of(here)
            dr, dc = MOVES[action]
            target = loc_name((r + dr, c + dc))
            if not state.holds(Atom("wall", (here, action))) and target not in occupied:
                remove.add(Atom("at", (AGENT, here)))
                add.add(Atom("at", (AGENT, target)))
        else:
            faced = self.faced_cell(state)
            thing = occupied.get(faced)
            if action == "attack" and thing in self.enemies:
                hp = self.hp_of(state, thing) - self.cfg.player_attack
                remove.add(Atom("hp", (thing, hp_name(self.hp_of(state, thing)))))
                if hp <= 0:  # dead: the key lies in its cell
                    remove |= {Atom("at", (thing, faced)), Atom("agitated", (thing,))}
                    add |= {Atom("dead", (thing,)), Atom("at", (key_name(thing), faced))}
                    already.discard(thing)
                else:
                    add.add(Atom("hp", (thing, hp_name(hp))))
                    if thing not in already:
                        newly.add(thing)
            elif action == "pickup" and thing is not None and state.type_of(thing) == "key":
                remove.add(Atom("at", (thing, faced)))
                add.add(Atom("holding", (thing,)))
            elif action == "unlock" and thing == DOOR:
                for a in state.atoms_with("holding"):
                    remove.add(a)
                    add.add(Atom("in_door", a.args))

        nxt = state.with_atoms(add=add, remove=remove)
        if self.is_success(nxt):
            return Transition(nxt, reward + self.cfg.door_reward, True, {"success": True})

        # Enemy phase: enemies agitated before this step strike if adjacent, then calm down.
        agent_cell = cell_of(self.where(nxt, AGENT) or here)
        hp = self.hp_of(nxt, AGENT)
        calm = set()
        for e in sorted(already):
            calm.add(Atom("agitated", (e,)))
            er, ec = cell_of(self.where(nxt, e) or "")
            if abs(er - agent_cell[0]) + abs(ec - agent_cell[1]) == 1 and action != "defend":
                hp -= self.cfg.stats[e.rsplit("_", 1)[0]][1]
        hp = max(hp, 0)
        nxt = nxt.with_atoms(
            add={Atom("agitated", (e,)) for e in newly} | {Atom("hp", (AGENT, hp_name(hp)))},
            remove=calm | {Atom("hp", (AGENT, hp_name(self.hp_of(nxt, AGENT))))},
        )
        if hp == 0:
            return Transition(nxt, reward + self.cfg.death_reward, True, {"success": False})
        return Transition(nxt, reward, False, {"success": False})

    def goal(self, state: State) -> Goal:
        return frozenset(Literal(Atom("in_door", (key_name(e),))) for e in self.enemies)

    def is_success(self, state: State) -> bool:
        return all(state.holds(Atom("in_door", (key_name(e),))) for e in self.enemies)

    # ------------------------------------------------------------------ display
    def render(self, state: State) -> str:
        """ASCII map: # wall, O pillar, D door (locked), A agent with ^v<> facing,
        d/s/w enemies (upper case when agitated), k a key on the floor."""
        grid = [list(row.replace("X", "#").replace("P", "O")) for row in self.grid]
        arrow = {"up": "^", "down": "v", "left": "<", "right": ">"}
        for a in state.atoms_with("at"):
            obj, (r, c) = a.args[0], cell_of(a.args[1])
            if obj == AGENT:
                grid[r][c] = arrow[self.facing_of(state)]
            elif obj in self.enemies:
                ch = obj[0]
                grid[r][c] = ch.upper() if state.holds(Atom("agitated", (obj,))) else ch
            elif obj != DOOR:
                grid[r][c] = "k"
        return "\n".join(" ".join(row) for row in grid)
