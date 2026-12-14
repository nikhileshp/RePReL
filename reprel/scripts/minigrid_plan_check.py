"""Check the MiniGrid HTN planner on every task and size: plan, run each operator with a
breadth-first controller (turn/move/open first, all actions if needed), replan, repeat.

python -m reprel.scripts.minigrid_plan_check [seeds] [task]
"""

import sys
import time
from collections import Counter, deque

import numpy as np

from reprel.domains.minigrid_domain import MiniGridDomain
from reprel.problems import minigrid_problem

SIG = MiniGridDomain.predicates


def bfs(domain, state, op, rng, actions, cap):
    if op.is_terminated(state, signature=SIG):
        return []
    seen = {state.atoms}
    q = deque([(state, [])])
    while q:
        s, path = q.popleft()
        for a in actions:
            tr = domain.step(s, a, rng)
            n = tr.next_state
            if n.atoms in seen:
                continue
            if op.is_terminated(n, signature=SIG):
                return [*path, a]
            if tr.done:
                continue
            seen.add(n.atoms)
            if len(seen) > cap:
                return None
            q.append((n, [*path, a]))
    return None


def run(task, size, rows, room, d, seeds):
    p = minigrid_problem(task, d, room_size=room, num_rows=rows, size=size)
    dom = p.domain
    rng = np.random.default_rng(0)
    out = Counter()
    lens = []
    for seed in range(seeds):
        state = dom.reset(np.random.default_rng(seed))
        ops_done = 0
        ok = None
        for _ in range(12):
            try:
                plan = p.planner.plan(state, dom.goal(state))
            except Exception as e:
                ok = f"planner error {type(e).__name__}"
                break
            if dom.is_success(state):
                ok = "success"
                break
            if not plan:
                ok = "empty plan, goal not reached"
                break
            op = plan[0]
            if not op.precondition_holds(state, signature=SIG):
                ok = f"precondition false: {op}"
                break
            final = {"pickup": "pickup", "unlock": "toggle", "reach": "forward", "drop": "drop"}[
                op.name
            ]
            path = bfs(
                dom,
                state,
                op,
                rng,
                tuple(dict.fromkeys(("left", "right", "forward", "toggle", final))),
                200_000,
            )
            if path is None:
                path = bfs(dom, state, op, rng, dom.actions, 400_000)
                if path is not None:
                    out["op had to move other objects"] += 1
            if path is None:
                ok = f"no low-level path for {op.name}"
                break
            for a in path:
                tr = dom.step(state, a, rng)
                state = tr.next_state
            ops_done += 1
            if tr.done:
                ok = "success" if dom.is_success(state) else "done w/o success"
                break
        out[ok or "too many replans"] += 1
        if ok == "success":
            lens.append(ops_done)
    return out, (min(lens), max(lens)) if lens else None


cases = [
    ("key_corridor", 0, 2, 4, [0, 4]),
    ("door_key", 5, 0, 0, [0]),
    ("door_key", 6, 0, 0, [0, 1, 3]),
    ("door_key", 8, 0, 0, [0, 1, 3]),
    ("door_key", 16, 0, 0, [0, 1, 3, 5]),
    ("unlock_pickup", 0, 0, 0, [0, 4, 8]),
    ("key_corridor", 0, 1, 3, [0]),
    ("key_corridor", 0, 3, 3, [0]),
    ("key_corridor", 0, 3, 4, [0, 4]),
    ("key_corridor", 0, 3, 5, [0, 4]),
    ("key_corridor", 0, 3, 6, [0, 4]),
]

if len(sys.argv) > 2:
    cases = [c for c in cases if c[0] == sys.argv[2]]
seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 30
for task, size, rows, room, ds in cases:
    for d in ds:
        t = time.time()
        out, lens = run(task, size, rows, room, d, seeds)
        name = {
            "door_key": f"DoorKey {size}x{size}",
            "unlock_pickup": "UnlockPickup",
            "key_corridor": f"KeyCorridor S{room}R{rows}",
        }[task]
        print(
            f"{name:20s} extra={d}: {dict(out)} ops/plan={lens} ({time.time() - t:.0f}s)",
            flush=True,
        )
