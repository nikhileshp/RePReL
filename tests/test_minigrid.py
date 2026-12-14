"""MiniGrid domain: the relational step must match the real ``minigrid`` package."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("minigrid")

from reprel.core.atoms import Atom  # noqa: E402
from reprel.domains.minigrid_domain import (  # noqa: E402
    MiniGridConfig,
    MiniGridDomain,
    make_env,
    name_objects,
)
from reprel.problems import make_problem  # noqa: E402

SETUPS = [
    MiniGridConfig(task="unlock_pickup"),
    MiniGridConfig(task="unlock_pickup", num_distractors=6),
    MiniGridConfig(task="key_corridor", room_size=3, num_rows=3),
    MiniGridConfig(task="key_corridor", room_size=4, num_rows=3, num_distractors=4),
    MiniGridConfig(task="door_key", size=5),
    MiniGridConfig(task="door_key", size=8, num_distractors=3),
    MiniGridConfig(task="door_key", size=16, num_distractors=3),
]


@pytest.mark.parametrize("cfg", SETUPS, ids=lambda c: f"{c.task}-d{c.num_distractors}")
def test_step_matches_minigrid(cfg: MiniGridConfig) -> None:
    domain = MiniGridDomain(cfg)
    rng = np.random.default_rng(0)
    for episode in range(15):
        env = make_env(cfg)
        env.reset(seed=episode)
        names = name_objects(env)
        state = MiniGridDomain.state_from_env(env, names)
        # Bias play towards acting on the cell in front, so doors, keys and boxes get used.
        probs = np.array([0.15, 0.15, 0.3, 0.15, 0.1, 0.15])
        for _ in range(300):
            action = domain.actions[int(rng.choice(6, p=probs))]
            _, reward, terminated, _, _ = env.step(domain.actions.index(action))
            tr = domain.step(state, action, rng)
            assert tr.next_state.atoms == MiniGridDomain.state_from_env(env, names).atoms
            assert tr.done == terminated
            state = tr.next_state
            if terminated:
                break


def test_reset_objects_grow_with_distractors() -> None:
    rng = np.random.default_rng(1)
    few = MiniGridDomain(task="unlock_pickup").reset(rng)
    many = MiniGridDomain(task="unlock_pickup", num_distractors=8).reset(rng)

    def carriable(s):  # noqa: ANN001, ANN202
        return [o for o in s.objects if o.type == "item"]

    assert len(carriable(few)) == 2
    assert len(carriable(many)) == 10
    target = MiniGridDomain.target(many)
    assert many.holds(Atom("target", (target,))) and target.startswith("box_")


@pytest.mark.parametrize("variant", ["unlock_pickup", "key_corridor"])
def test_plan(variant: str) -> None:
    problem = make_problem("minigrid", variant=variant, distractors=3)
    state = problem.domain.reset(np.random.default_rng(2))
    plan = [str(op) for op in problem.planner.plan(state, problem.domain.goal(state))]
    target = MiniGridDomain.target(state)
    assert plan[0].startswith("pickup(key_") and plan[1].startswith("unlock(door_")
    assert plan[2:] == [plan[0].replace("pickup", "drop"), f"pickup({target})"]


def _face(domain: MiniGridDomain, state, what: str, rng):  # noqa: ANN001, ANN202
    """Shortest action list (turn, move, open closed doors) until ``front(what)`` holds."""
    from collections import deque

    goal = Atom("front", (what,))
    seen, queue = {state.atoms}, deque([(state, [])])
    while queue:
        s, path = queue.popleft()
        if s.holds(goal):
            return path
        for a in ("left", "right", "forward", "toggle"):
            if a == "toggle" and not any(
                s.holds(Atom("front", (d,)))
                and not s.holds(Atom("locked", (d,)))
                and not s.holds(Atom("open", (d,)))
                for d in s.objects_of_type("door")
            ):
                continue
            nxt = domain.step(s, a, rng).next_state
            if nxt.atoms not in seen:
                seen.add(nxt.atoms)
                queue.append((nxt, [*path, a]))
    return None  # walled in by other objects: needs moving them, beyond this controller


@pytest.mark.parametrize("cfg", SETUPS, ids=lambda c: f"{c.task}-d{c.num_distractors}")
def test_planned_episodes_match_minigrid(cfg: MiniGridConfig) -> None:
    """Follow the HTN plan with a BFS controller in both simulators: covers unlock, drop and
    success, which random play rarely reaches."""
    problem = make_problem("minigrid", variant=cfg.task)
    domain = MiniGridDomain(cfg)
    rng = np.random.default_rng(0)
    solved = 0
    for episode in range(8):
        env = make_env(cfg)
        env.reset(seed=100 + episode)
        names = name_objects(env)
        state = MiniGridDomain.state_from_env(env, names)
        done = False
        while not done:
            op = problem.planner.plan(state, domain.goal(state))[0]
            obj = op.args[0]
            what = "empty" if op.name == "drop" else obj
            last = {
                "pickup": "pickup", "unlock": "toggle", "open": "toggle", "drop": "drop",
                "reach": "forward",
            }  # fmt: skip
            path = _face(domain, state, what, rng)
            if path is None:
                break
            for action in [*path, last[op.name]]:
                _, _, terminated, _, _ = env.step(domain.actions.index(action))
                tr = domain.step(state, action, rng)
                assert tr.next_state.atoms == MiniGridDomain.state_from_env(env, names).atoms
                assert tr.done == terminated
                state, done = tr.next_state, tr.done
            assert op.is_terminated(state, signature=MiniGridDomain.predicates)
        solved += domain.is_success(state)
    assert solved >= 4


@pytest.mark.parametrize(("size", "keys"), [(6, 1), (8, 3), (16, 3)])
def test_door_key(size: int, keys: int) -> None:
    problem = make_problem("minigrid", variant="door_key", distractors=keys)
    domain = MiniGridDomain(task="door_key", size=size, num_distractors=keys)
    state = domain.reset(np.random.default_rng(3))
    items = [o.name for o in state.objects if o.type == "item"]
    assert len(items) == keys + 1 and all(i.startswith("key_") for i in items)
    door = next(o.name for o in state.objects if o.type == "door")
    key = "key_" + MiniGridDomain.colour(state, door)
    plan = [str(op) for op in problem.planner.plan(state, domain.goal(state))]
    assert plan == [f"pickup({key})", f"unlock({door})", "reach(goal)"]


def test_door_key_too_many_keys() -> None:
    with pytest.raises(ValueError):
        MiniGridConfig(task="door_key", size=5, num_distractors=1)
