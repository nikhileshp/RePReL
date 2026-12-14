"""Play a domain by hand in the terminal and watch its ground atoms change.

python -m reprel.scripts.play minigrid                       # window (play_minigrid.py)
python -m reprel.scripts.play minigrid --task key_corridor --distractors 4 --seed 3
python -m reprel.scripts.play minigrid --task door_key --size 16 --distractors 3
python -m reprel.scripts.play minigrid --text                # terminal instead
python -m reprel.scripts.play dungeon --dragons 2 --wraiths 1 --layout large   # window
python -m reprel.scripts.play boxworld                       # any domain of reprel.problems

In the terminal, type an action by name, by its number, or (MiniGrid) by key: a/d turn
left/right, w forward, p pick up, x drop, t toggle; (Dungeon) w/a/s/d move or turn, f attack,
g defend, e pick up, u unlock. A line of Dungeon keys (``fgfgf``) plays them in order. Other
commands: ``plan`` (the HTN plan from here), ``atoms`` (all atoms, static ones too), ``r``
(new episode), ``q`` (quit).
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

import numpy as np

from reprel.core.state import State
from reprel.problems import DOMAINS, DungeonSetup, Problem, dungeon_problem, make_problem

MINIGRID_KEYS = {
    "a": "left",
    "d": "right",
    "w": "forward",
    "p": "pickup",
    "x": "drop",
    "t": "toggle",
}
DUNGEON_KEYS = {
    "w": "up",
    "s": "down",
    "a": "left",
    "d": "right",
    "f": "attack",
    "g": "defend",
    "e": "pickup",
    "u": "unlock",
}


def _atoms_text(state: State, static: frozenset[str], show_static: bool) -> str:
    atoms = sorted(
        str(a) for a in state.atoms if show_static or (a.pred not in static and a.pred != "wall")
    )
    return "  " + "\n  ".join(atoms)


def _show(problem: Problem, state: State, show_static: bool = False) -> None:
    domain = problem.domain
    render = getattr(domain, "render", None)
    if callable(render):
        print(render(state))
    print(_atoms_text(state, domain.static_predicates, show_static))


def _plan_text(problem: Problem, state: State) -> str:
    try:
        plan = problem.planner.plan(state, problem.domain.goal(state))
    except Exception as err:  # noqa: BLE001 - shown to the player, never raised
        return f"no plan ({err})"
    return " -> ".join(str(op) for op in plan) or "(goal holds)"


def _parse(text: str, actions: tuple[str, ...], keys: dict[str, str]) -> str | None:
    if text in actions:
        return text
    if text in keys:
        return keys[text]
    if text.isdigit() and int(text) < len(actions):
        return actions[int(text)]
    return None


def play(args: argparse.Namespace) -> int:
    if args.domain == "minigrid" and not args.text:
        from reprel.scripts.play_minigrid import run

        return run(args)
    if args.domain == "dungeon" and not args.text:
        from reprel.scripts.play_window import main as window

        window(
            ["dungeon", "--seed", str(args.seed), "--dragons", str(args.dragons),
             "--skeletons", str(args.skeletons), "--wraiths", str(args.wraiths),
             "--layout", args.layout, "--hp", str(args.hp)]
            + (["--screenshot", args.screenshot] if args.screenshot else [])
        )  # fmt: skip
        return 0
    if args.domain == "minigrid":
        from reprel.problems import minigrid_problem

        problem = minigrid_problem(
            args.task, args.distractors, args.room_size, args.rows, size=args.size
        )
    elif args.domain == "dungeon":
        problem = dungeon_problem(
            DungeonSetup(args.dragons, args.skeletons, args.wraiths, args.layout, args.hp)
        )
    else:
        problem = make_problem(args.domain, passengers=args.passengers, variant=args.variant)
    domain = problem.domain
    keys = {"minigrid": MINIGRID_KEYS, "dungeon": DUNGEON_KEYS}.get(args.domain, {})
    rng = np.random.default_rng(args.seed)
    menu = ", ".join(
        f"{i}={a}" + (f" ({k})" if (k := {v: k for k, v in keys.items()}.get(a)) else "")
        for i, a in enumerate(domain.actions)
    )
    episode_seed = args.seed

    def new_episode() -> tuple[State, Any]:
        nonlocal episode_seed
        env = None
        if args.domain == "minigrid":
            from reprel.domains.minigrid_domain import make_env, name_objects

            env = make_env(domain.cfg, render_mode="human" if args.gui else None)  # type: ignore[attr-defined]
            env.reset(seed=episode_seed)
            env.names = name_objects(env)
            state = domain.state_from_env(env, env.names)  # type: ignore[attr-defined]
            print(f"\nepisode seed {episode_seed}: {env.mission}")
            episode_seed += 1
            if not args.gui:
                env = None  # the real env is only kept to draw the window
            else:
                env.render()
        else:
            state = domain.reset(rng)
        print("goal:", ", ".join(str(lit) for lit in sorted(domain.goal(state), key=str)))
        static = sorted(
            str(a) for a in state.atoms if a.pred in domain.static_predicates and a.pred != "wall"
        )
        if static:
            print("static:", ", ".join(static))
        return state, env

    state, env = new_episode()
    steps, total = 0, 0.0
    _show(problem, state)
    print("plan:", _plan_text(problem, state))
    queue: list[str] = []
    while True:
        if queue:
            text = queue.pop(0)
        else:
            try:
                text = input(f"[{steps}] action ({menu}; plan, atoms, r, q)> ").strip()
            except EOFError:
                return 0
            if (
                len(text) > 1
                and _parse(text, domain.actions, keys) is None
                and all(ch in keys for ch in text.replace(" ", ""))
            ):
                queue = list(text.replace(" ", ""))
                continue
        if text in ("q", "quit"):
            return 0
        if text in ("r", "reset"):
            state, env = new_episode()
            steps, total = 0, 0.0
            _show(problem, state)
            continue
        if text == "plan":
            print("plan:", _plan_text(problem, state))
            continue
        if text == "atoms":
            print(_atoms_text(state, domain.static_predicates, True))
            continue
        action = _parse(text, domain.actions, keys)
        if action is None:
            print(f"unknown input {text!r}")
            continue
        before = state.atoms
        tr = domain.step(state, action, rng)
        state, steps, total = tr.next_state, steps + 1, total + tr.reward
        if env is not None:
            env.step(domain.actions.index(action))
            if domain.state_from_env(env, env.names).atoms != state.atoms:  # type: ignore[attr-defined]
                print("WARNING: atoms differ from the real MiniGrid env")
        _show(problem, state)
        added = sorted(str(a) for a in state.atoms - before)
        removed = sorted(str(a) for a in before - state.atoms)
        print(f"{action}: reward {tr.reward:+.2f} (total {total:+.2f})")
        print("  added:  ", ", ".join(added) or "-")
        print("  removed:", ", ".join(removed) or "-")
        print("plan:", _plan_text(problem, state))
        if tr.done or steps >= domain.max_steps:
            verdict = "out of steps"
            if tr.done:
                verdict = "SOLVED" if domain.is_success(state) else "FAILED"
            print(verdict, f"(return {total:+.2f}) - starting a new episode")
            queue.clear()
            state, env = new_episode()
            steps, total = 0, 0.0
            _show(problem, state)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("domain", choices=DOMAINS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--variant", default="", help="make_problem variant (not MiniGrid)")
    parser.add_argument("--passengers", type=int, default=2, help="Taxi")
    parser.add_argument(
        "--task", default="unlock_pickup", choices=("unlock_pickup", "key_corridor", "door_key")
    )
    parser.add_argument("--distractors", type=int, default=0, help="MiniGrid extra objects")
    parser.add_argument("--room-size", type=int, default=4, help="MiniGrid key_corridor")
    parser.add_argument("--rows", type=int, default=3, help="MiniGrid key_corridor")
    parser.add_argument("--size", type=int, default=8, help="MiniGrid door_key: grid size")
    parser.add_argument("--dragons", type=int, default=1, help="Dungeon")
    parser.add_argument("--skeletons", type=int, default=1, help="Dungeon")
    parser.add_argument("--wraiths", type=int, default=0, help="Dungeon")
    parser.add_argument("--layout", default="small", choices=("small", "large"), help="Dungeon")
    parser.add_argument("--hp", type=int, default=3, help="Dungeon: the agent's hp")
    parser.add_argument("--gui", action="store_true", help="MiniGrid --text: also open its window")
    parser.add_argument("--text", action="store_true", help="MiniGrid, Dungeon: use the terminal")
    parser.add_argument("--tile", type=int, default=48, help="MiniGrid window: pixels per cell")
    parser.add_argument("--screenshot", default="", help=argparse.SUPPRESS)
    parser.add_argument("--actions", default="", help=argparse.SUPPRESS)
    return play(parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
