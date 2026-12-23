"""Dungeon World: dynamics, solvability for several enemy counts, planner and play script."""

from __future__ import annotations

from collections import deque

import numpy as np
import pytest

from reprel.core.atoms import Atom
from reprel.domains.dungeon import DungeonDomain
from reprel.domains.dungeon_planning import make_dungeon_planner
from reprel.scripts.play import main as play_main

SOLVE_SEED0 = "a fgfgfgfgf e d fgfgfgfgf e w w d w u"


def _shortest_success(dom: DungeonDomain, seed: int, limit: int = 200_000) -> int | None:
    rng = np.random.default_rng(seed)
    start = dom.reset(rng)
    seen, todo = {start}, deque([(start, 0)])
    while todo and len(seen) < limit:
        state, depth = todo.popleft()
        for action in dom.actions:
            t = dom.step(state, action, rng)
            if t.done and t.info["success"]:
                return depth + 1
            if not t.done and t.next_state not in seen:
                seen.add(t.next_state)
                todo.append((t.next_state, depth + 1))
    return None


@pytest.mark.parametrize(
    ("dragons", "skeletons", "wraiths", "layout"),
    [(1, 0, 0, "small"), (1, 1, 0, "small"), (0, 0, 2, "small"), (1, 1, 1, "large")],
)
def test_every_start_is_solvable(dragons: int, skeletons: int, wraiths: int, layout: str) -> None:
    dom = DungeonDomain(dragons=dragons, skeletons=skeletons, wraiths=wraiths, layout=layout)
    for seed in range(3):
        assert _shortest_success(dom, seed) is not None


def test_dynamics_are_deterministic() -> None:
    dom = DungeonDomain()
    state = dom.reset(np.random.default_rng(0))
    for action in dom.actions:
        a = dom.step(state, action, np.random.default_rng(1))
        b = dom.step(state, action, np.random.default_rng(2))
        assert a.next_state == b.next_state and a.reward == b.reward


def test_agitated_enemy_strikes_unless_defended() -> None:
    dom = DungeonDomain()  # seed 0: dragon left of the agent
    rng = np.random.default_rng(0)
    s = dom.reset(rng)
    s = dom.step(s, "left", rng).next_state
    s = dom.step(s, "attack", rng).next_state
    assert s.holds(Atom("agitated", ("dragon_0",)))
    hit = dom.step(s, "attack", rng).next_state
    assert dom.hp_of(hit, "agent") == 1 and not hit.holds(Atom("agitated", ("dragon_0",)))
    guarded = dom.step(s, "defend", rng).next_state
    assert dom.hp_of(guarded, "agent") == 3


def test_planner_and_scripted_play(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    dom = DungeonDomain(dragons=2, skeletons=1, wraiths=1, layout="large")
    state = dom.reset(np.random.default_rng(3))
    plan = make_dungeon_planner().plan(state, dom.goal(state))
    assert [op.spec.name for op in plan].count("attack_enemy") == 4
    assert [op.spec.name for op in plan].count("get_key_in_door") == 4
    lines = iter([SOLVE_SEED0, "q"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(lines))
    play_main(["dungeon", "--text"])
    assert "SOLVED" in capsys.readouterr().out


def test_window_draws(tmp_path) -> None:  # type: ignore[no-untyped-def]
    pytest.importorskip("pygame")
    from reprel.scripts.play_window import main as window_main

    shot = tmp_path / "frame.png"
    window_main(["dungeon", "--keys", "afgf", "--screenshot", str(shot)])
    assert shot.stat().st_size > 10_000
