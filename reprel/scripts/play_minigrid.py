"""Play MiniGrid in a window: MiniGrid's own graphics on the left, the ground atoms on the right.

python -m reprel.scripts.play_minigrid
python -m reprel.scripts.play_minigrid --task key_corridor --distractors 4 --seed 3
python -m reprel.scripts.play_minigrid --task door_key --size 16 --distractors 3

Keys (as MiniGrid's manual_control): arrows turn and move, Tab or PageUp pick up, Shift or
PageDown drop, Space toggle (open doors and boxes), Backspace restarts the episode, N draws a
new one, Esc quits. The panel lists the changing atoms (green: just added; the removed ones
are listed under it), the static ones, the HTN plan and the reward. Every step is also taken
in the real MiniGrid env, and a red banner appears if the two ever disagree.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

from reprel.core.state import State
from reprel.domains.minigrid_domain import MiniGridConfig, MiniGridDomain, make_env, name_objects
from reprel.domains.minigrid_planning import make_minigrid_planner

KEYS = {
    "left": "left", "right": "right", "up": "forward",
    "tab": "pickup", "page up": "pickup", "left shift": "drop", "right shift": "drop",
    "page down": "drop", "space": "toggle",
}  # fmt: skip
BG, FG, DIM = (30, 30, 36), (225, 225, 225), (140, 140, 150)
GREEN, RED, YELLOW = (110, 220, 120), (240, 110, 110), (240, 210, 100)


class Game:
    def __init__(self, cfg: MiniGridConfig, seed: int, tile: int) -> None:
        self.cfg, self.seed, self.tile = cfg, seed, tile
        self.domain = MiniGridDomain(cfg)
        self.planner = make_minigrid_planner(task=cfg.task)
        self.rng = np.random.default_rng(0)
        self.reset()

    def reset(self) -> None:
        self.env = make_env(self.cfg)
        self.env.reset(seed=self.seed)
        self.names = name_objects(self.env)
        self.state: State = self.domain.state_from_env(self.env, self.names)
        self.added: list[str] = []
        self.removed: list[str] = []
        self.steps, self.total, self.done, self.mismatch = 0, 0.0, False, False
        self.last = "-"

    def act(self, action: str) -> None:
        if self.done:
            return
        tr = self.domain.step(self.state, action, self.rng)
        self.env.step(self.domain.actions.index(action))
        before = self.state.atoms
        self.state = tr.next_state
        self.added = sorted(str(a) for a in self.state.atoms - before)
        self.removed = sorted(str(a) for a in before - self.state.atoms)
        self.steps, self.total, self.done = self.steps + 1, self.total + tr.reward, tr.done
        self.last = f"{action}  reward {tr.reward:+.2f}"
        real = self.domain.state_from_env(self.env, self.names).atoms
        self.mismatch = self.mismatch or real != self.state.atoms

    def plan(self) -> str:
        try:
            ops = self.planner.plan(self.state, self.domain.goal(self.state))
        except Exception as err:  # noqa: BLE001 - shown in the panel
            return f"no plan ({err})"
        return " -> ".join(str(op) for op in ops) or "(goal holds)"

    def frame(self) -> np.ndarray:
        return self.env.get_frame(highlight=False, tile_size=self.tile)


def _wrap(text: str, width: int) -> list[str]:
    words, lines, line = text.split(" "), [], ""
    for w in words:
        if line and len(line) + 1 + len(w) > width:
            lines.append(line)
            line = w
        else:
            line = f"{line} {w}".strip()
    return [*lines, line]


def run(args: argparse.Namespace) -> int:
    os.environ.setdefault("SDL_VIDEO_CENTERED", "1")
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame

    cfg = MiniGridConfig(
        task=args.task, num_distractors=args.distractors, room_size=args.room_size,
        num_rows=args.rows, size=args.size,
    )  # fmt: skip
    game = Game(cfg, args.seed, args.tile)
    print("opening the MiniGrid window (it may open behind this terminal) ...", flush=True)
    pygame.display.init()
    pygame.font.init()
    # pygame's bundled font: SysFont scans the system fonts, which can hang for minutes on
    # a first run on macOS.
    font = pygame.font.Font(None, 20)
    big = pygame.font.Font(None, 24)
    big.set_bold(True)
    line_h = font.get_linesize()
    panel_w = 470

    def draw() -> pygame.Surface:
        img = game.frame()
        grid = pygame.surfarray.make_surface(np.transpose(img, (1, 0, 2)))
        static_preds = game.domain.static_predicates
        dynamic = sorted(str(a) for a in game.state.atoms if a.pred not in static_preds)
        static = sorted(
            str(a) for a in game.state.atoms if a.pred in static_preds and a.pred != "wall"
        )
        rows: list[tuple[str, tuple[int, int, int], pygame.font.Font]] = []
        rows += [(line, YELLOW, big) for line in _wrap(game.env.mission, 40)]
        status = "SOLVED - press N for a new episode" if game.done else game.last
        rows.append((f"seed {game.seed}   step {game.steps}   total {game.total:+.2f}", DIM, font))
        rows.append((status, GREEN if game.done else FG, font))
        rows.append(("", FG, font))
        rows.append(("plan", YELLOW, big))
        rows += [(line, FG, font) for line in _wrap(game.plan(), 52)]
        rows.append(("", FG, font))
        rows.append(("state (changing atoms)", YELLOW, big))
        rows += [(a, GREEN if a in game.added else FG, font) for a in dynamic]
        if game.removed:
            rows.append(("removed: " + ", ".join(game.removed), RED, font))
        rows.append(("", FG, font))
        rows.append(("static (walls not listed)", YELLOW, big))
        rows += [(line, DIM, font) for line in _wrap(", ".join(static), 52)]
        rows.append(("", FG, font))
        keys = "arrows move | Tab pick up | Shift drop | Space toggle | Bksp restart | N new | Esc"
        rows += [(line, DIM, font) for line in _wrap(keys, 52)]
        height = max(grid.get_height(), 20 + sum(f.get_linesize() + 2 for _, _, f in rows))
        surf = pygame.Surface((grid.get_width() + panel_w, height))
        surf.fill(BG)
        surf.blit(grid, (0, 0))
        y = 10
        for text, colour, f in rows:
            surf.blit(f.render(text, True, colour), (grid.get_width() + 16, y))
            y += f.get_linesize() + 2
        if game.mismatch:
            banner = big.render("atoms differ from the real MiniGrid env!", True, (255, 255, 255))
            pygame.draw.rect(surf, RED, (0, 0, grid.get_width(), line_h + 12))
            surf.blit(banner, (8, 6))
        return surf

    surf = draw()
    screen = pygame.display.set_mode(surf.get_size())
    pygame.display.set_caption("RePReL MiniGrid")
    print("window open: click it, then use the arrow keys (Esc quits)", flush=True)
    if args.screenshot:
        pygame.image.save(surf, args.screenshot)
        for action in args.actions.split(",") if args.actions else []:
            game.act(action)
        if args.actions:
            pygame.image.save(draw(), args.screenshot.replace(".png", "_after.png"))
        return 0
    while True:
        if surf.get_size() != screen.get_size():
            screen = pygame.display.set_mode(surf.get_size())
        screen.blit(surf, (0, 0))
        pygame.display.flip()
        event = pygame.event.wait()
        if event.type == pygame.QUIT:
            return 0
        if event.type != pygame.KEYDOWN:
            continue
        key = pygame.key.name(event.key)
        if key == "escape":
            return 0
        if key == "backspace":
            game.reset()
        elif key == "n":
            game.seed += 1
            game.reset()
        elif key in KEYS:
            game.act(KEYS[key])
        surf = draw()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--task", default="unlock_pickup", choices=("unlock_pickup", "key_corridor", "door_key")
    )
    parser.add_argument("--distractors", type=int, default=0)
    parser.add_argument("--room-size", type=int, default=4, help="key_corridor")
    parser.add_argument("--rows", type=int, default=3, help="key_corridor")
    parser.add_argument("--size", type=int, default=8, help="door_key: grid size")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tile", type=int, default=48, help="pixels per grid cell")
    parser.add_argument("--screenshot", default="", help=argparse.SUPPRESS)
    parser.add_argument("--actions", default="", help=argparse.SUPPRESS)
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
