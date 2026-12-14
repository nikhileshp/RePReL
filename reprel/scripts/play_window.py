"""Play a domain in a window (pygame): the map on the left, atoms and plan on the right.

    uv sync --extra dev --extra gui
    uv run python -m reprel.scripts.play_window dungeon
    uv run python -m reprel.scripts.play_window dungeon --dragons 2 --wraiths 1 --layout large
    uv run python -m reprel.scripts.play_window boxworld     # any domain: its text map

Dungeon keys: arrows or W A S D move (or turn, when blocked), F or Space attack, G defend,
E pick up, U unlock. Every domain: the number keys 1..9 play its actions in order, Z undoes a
step, R restarts the episode, N draws a new one, Esc quits. ``--screenshot FILE`` saves the
first frame (after ``--keys``, a string of keys to play first) and exits.

Dungeon sprites: MaRePReL (s-ranveer/MaRePReL, multiagent_envs/dungeon/sprites), scaled down.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import numpy as np

from reprel.core.atoms import Atom
from reprel.core.state import State
from reprel.problems import DOMAINS, DungeonSetup, Problem, dungeon_problem, make_problem

ASSETS = Path(__file__).resolve().parent.parent / "assets"
CELL = 88
PANEL = 520
BG, INK, DIM = (24, 24, 30), (230, 230, 230), (140, 140, 150)
GREEN, RED, GOLD = (110, 220, 120), (235, 100, 100), (240, 200, 80)
DUNGEON_KEYS = {
    "w": "up", "up": "up", "s": "down", "down": "down", "a": "left", "left": "left",
    "d": "right", "right": "right", "f": "attack", "space": "attack", "g": "defend",
    "e": "pickup", "u": "unlock",
}  # fmt: skip


def build_problem(args: argparse.Namespace) -> Problem:
    if args.domain == "dungeon":
        return dungeon_problem(
            DungeonSetup(args.dragons, args.skeletons, args.wraiths, args.layout, args.hp)
        )
    return make_problem(args.domain, passengers=args.passengers, variant=args.variant)


class Window:
    def __init__(self, problem: Problem, seed: int) -> None:
        import pygame

        self.pg = pygame
        self.problem, self.domain = problem, problem.domain
        self.is_dungeon = problem.name == "dungeon"
        self.seed = seed - 1  # new_episode() moves to ``seed``
        pygame.display.init()
        pygame.font.init()
        pygame.display.set_caption(f"RePReL: {problem.name}")
        self.font = pygame.font.SysFont("dejavusansmono,menlo,consolas,monospace", 15)
        self.big = pygame.font.SysFont("dejavusans,helvetica,arial", 20, bold=True)
        if self.is_dungeon:
            rows, cols = self.domain.rows, self.domain.cols  # type: ignore[attr-defined]
            self.sprites = {
                p.stem: pygame.transform.smoothscale(pygame.image.load(str(p)), (CELL, CELL))
                for p in (ASSETS / "dungeon").glob("*.png")
            }
            width, height = cols * CELL, rows * CELL
        else:
            width, height = 560, 560
        self.map_w = width
        self.screen = pygame.display.set_mode((width + PANEL, max(height, 640)))
        self.new_episode()

    # ------------------------------------------------------------------ episode
    def new_episode(self, same: bool = False) -> None:
        if not same:
            self.seed += 1
        self.rng = np.random.default_rng(self.seed)
        self.history: list[tuple[State, float]] = []
        self.state = self.domain.reset(self.rng)
        self.total, self.done, self.message = 0.0, False, ""
        self.added: set[str] = set()
        self.removed: set[str] = set()

    def act(self, action: str) -> None:
        if self.done:
            return
        before = self.state
        self.history.append((before, self.total))
        t = self.domain.step(before, action, self.rng)
        self.state, self.total = t.next_state, self.total + t.reward
        static = self.domain.static_predicates
        self.added = {str(a) for a in self.state.atoms - before.atoms if a.pred not in static}
        self.removed = {str(a) for a in before.atoms - self.state.atoms if a.pred not in static}
        self.message = f"{action}: reward {t.reward:+.1f}"
        if t.done or len(self.history) >= self.domain.max_steps:
            self.done = True
            ok = self.domain.is_success(self.state)
            self.message += "   SOLVED!" if ok else ("   DEAD" if t.done else "   out of steps")

    def undo(self) -> None:
        if self.history:
            self.state, self.total = self.history.pop()
            self.done, self.message = False, "undo"
            self.added, self.removed = set(), set()

    # ------------------------------------------------------------------ drawing
    def text(self, s: str, x: int, y: int, color: Any = INK, font: Any = None) -> int:
        surf = (font or self.font).render(s, True, color)
        self.screen.blit(surf, (x, y))
        return y + surf.get_height() + 2

    def draw_dungeon(self) -> None:
        pg, dom, st = self.pg, self.domain, self.state
        grid = dom.grid  # type: ignore[attr-defined]
        for r, row in enumerate(grid):
            for c, ch in enumerate(row):
                pos = (c * CELL, r * CELL)
                self.screen.blit(self.sprites["tile"], pos)
                if ch == "X":
                    self.screen.blit(self.sprites["wall"], pos)
                elif ch == "P":
                    self.screen.blit(self.sprites["pillar"], pos)
                elif ch == "D":
                    self.screen.blit(self.sprites["wall"], pos)
                    if not dom.is_success(st):
                        self.screen.blit(self.sprites["door"], pos)
        for a in st.atoms_with("at"):
            obj, cell = a.args
            r, c = (int(v) for v in cell.split("_")[1:])
            x, y = c * CELL, r * CELL
            if obj == "agent":
                facing = dom.facing_of(st)  # type: ignore[attr-defined]
                img = self.sprites["agent"]
                if facing == "left":
                    img = pg.transform.flip(img, True, False)
                self.screen.blit(img, (x, y))
                dx, dy = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}[facing]
                cx, cy = x + CELL // 2, y + CELL // 2
                tip = (cx + dx * CELL // 2 - dx * 4, cy + dy * CELL // 2 - dy * 4)
                pg.draw.line(self.screen, GOLD, (cx + dx * 20, cy + dy * 20), tip, 5)
                self._hp_bar(x, y, dom.hp_of(st, "agent"), dom.cfg.player_hp, GREEN)  # type: ignore[attr-defined]
            elif obj.startswith("key_"):
                self.screen.blit(self.sprites["key"], (x, y))
                self._label(obj, x, y)
            elif obj != "door":
                self.screen.blit(self.sprites[obj.rsplit("_", 1)[0]], (x, y))
                kind = obj.rsplit("_", 1)[0]
                top = dom.cfg.stats[kind][0]  # type: ignore[attr-defined]
                self._hp_bar(x, y, dom.hp_of(st, obj), top, RED)  # type: ignore[attr-defined]
                self._label(obj, x, y)
                if st.holds(Atom("agitated", (obj,))):
                    pg.draw.rect(self.screen, RED, (x + 1, y + 1, CELL - 2, CELL - 2), 4)
                    self._label("strikes next", x, y + 12, RED)

    def _label(self, s: str, x: int, y: int, color: Any = INK) -> None:
        surf = self.font.render(s, True, color)
        w, h = surf.get_size()
        box = (x + (CELL - w) // 2 - 2, y + CELL - h - 4, w + 4, h + 2)
        self.pg.draw.rect(self.screen, (20, 20, 25), box)
        self.screen.blit(surf, (box[0] + 2, box[1] + 1))

    def _hp_bar(self, x: int, y: int, hp: int, top: int, color: Any) -> None:
        pg = self.pg
        pg.draw.rect(self.screen, (40, 40, 40), (x + 6, y + 3, CELL - 12, 7))
        pg.draw.rect(self.screen, color, (x + 6, y + 3, (CELL - 12) * hp // max(top, 1), 7))
        self.text(f"{hp}/{top}", x + 6, y + 11, (20, 20, 25))

    def draw_text_map(self) -> None:
        render = getattr(self.domain, "render", None)
        lines = render(self.state).splitlines() if render else ["(no map for this domain)"]
        y = 10
        for line in lines:
            y = self.text(line, 10, y, INK, self.big)

    def draw_panel(self) -> None:
        x, y = self.map_w + 16, 12
        dom, st = self.domain, self.state
        y = self.text(f"{self.problem.name}   episode seed {self.seed}", x, y, GOLD, self.big)
        y = self.text(f"step {len(self.history)}   return {self.total:+.1f}", x, y, INK, self.big)
        if self.message:
            color = GREEN if "SOLVED" in self.message else RED if "DEAD" in self.message else INK
            y = self.text(self.message, x, y, color, self.big)
        y += 6
        try:
            plan = self.problem.planner.plan(st, dom.goal(st))
            plan_text = [str(op) for op in plan] or ["(goal holds)"]
        except Exception as err:  # noqa: BLE001 - shown, never raised
            plan_text = [f"no plan ({err})"]
        y = self.text("plan:", x, y, GOLD)
        for i, op in enumerate(plan_text[:6]):
            y = self.text(("> " if i == 0 else "  ") + op, x, y, INK if i == 0 else DIM)
        y += 6
        y = self.text("atoms (green = just added, red = just removed):", x, y, GOLD)
        static = dom.static_predicates
        atoms = sorted(str(a) for a in st.atoms if a.pred not in static)
        for s in atoms:
            y = self.text(s, x, y, GREEN if s in self.added else INK)
        for s in sorted(self.removed):
            y = self.text(f"- {s}", x, y, RED)
        y = max(y + 8, self.screen.get_height() - 120)
        if self.is_dungeon:
            help_lines = [
                "arrows/WASD move or turn   F/Space attack",
                "G defend   E pick up   U unlock (faced cell)",
                "Z undo   R restart   N new episode   Esc quit",
            ]
        else:
            acts = "  ".join(f"{i + 1}={a}" for i, a in enumerate(dom.actions[:9]))
            help_lines = [acts, "Z undo   R restart   N new episode   Esc quit"]
        for line in help_lines:
            y = self.text(line, x, y, DIM)

    def draw(self) -> None:
        self.screen.fill(BG)
        if self.is_dungeon:
            self.draw_dungeon()
        else:
            self.draw_text_map()
        self.draw_panel()
        self.pg.display.flip()

    # ------------------------------------------------------------------ input
    def handle_key(self, name: str) -> bool:
        """Apply one key (pygame key name); False to quit."""
        acts = self.domain.actions
        if name in ("escape", "q"):
            return False
        if name == "z":
            self.undo()
        elif name == "r":
            self.new_episode(same=True)
        elif name == "n":
            self.new_episode()
        elif name.isdigit() and 1 <= int(name) <= min(9, len(acts)):
            self.act(acts[int(name) - 1])
        elif self.is_dungeon and name in DUNGEON_KEYS:
            self.act(DUNGEON_KEYS[name])
        return True

    def run(self, keys: str = "", screenshot: str | None = None) -> None:
        for ch in keys.replace(" ", ""):
            self.handle_key(ch)
        self.draw()
        if screenshot:
            self.pg.image.save(self.screen, screenshot)
            return
        clock = self.pg.time.Clock()
        while True:
            for event in self.pg.event.get():
                if event.type == self.pg.QUIT:
                    return
                if event.type == self.pg.KEYDOWN and not self.handle_key(
                    self.pg.key.name(event.key)
                ):
                    return
            self.draw()
            clock.tick(30)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("domain", choices=DOMAINS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--variant", default="")
    p.add_argument("--passengers", type=int, default=2, help="Taxi")
    p.add_argument("--dragons", type=int, default=1, help="Dungeon")
    p.add_argument("--skeletons", type=int, default=1, help="Dungeon")
    p.add_argument("--wraiths", type=int, default=0, help="Dungeon")
    p.add_argument("--layout", default="small", choices=("small", "large"), help="Dungeon")
    p.add_argument("--hp", type=int, default=3, help="Dungeon: the agent's hp")
    p.add_argument("--keys", default="", help="keys to play before showing the window")
    p.add_argument("--screenshot", default=None, help="save the first frame here and exit")
    args = p.parse_args(argv)
    if args.screenshot:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    Window(build_problem(args), args.seed).run(args.keys, args.screenshot)


if __name__ == "__main__":
    main()
