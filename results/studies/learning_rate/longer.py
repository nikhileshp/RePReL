"""Few-shot learning with any number of steps and any checkpoints, which can be stopped and resumed
(PLAN.md, fourth addendum).

``learn`` is ``grid_task.learn`` and ``same_exact.learn`` for tables, which have no ``refit``.
After every checkpoint it saves what the rest of the run depends on: the random state, the position,
the Q-values and update counts, the ids of the abstract pairs and the members of the environments,
both in the order in which they were met. Rows and codes are computed again when they are needed.
"""

from __future__ import annotations

import logging
import pickle
import random
import resource
import time
from collections.abc import Callable
from pathlib import Path

from reprel.rddl import grid_domains as gd
from reprel.rddl import grid_run as gr
from reprel.rddl import grid_task as gt
from reprel.rddl import same_exact as se

logger = logging.getLogger(__name__)
OLD = tuple(range(0, 50_001, 5_000))
LONG = (0, 5_000, 10_000, 25_000, 50_000, 100_000, 200_000, 300_000, 500_000, 750_000, 1_000_000)


def marks(text: str) -> tuple[int, ...]:
    """"0,5000,10000" as checkpoints; the last one is the number of steps."""
    out = tuple(int(x) for x in text.split(","))
    if out[0] != 0 or list(out) != sorted(set(out)):
        raise ValueError(f"checkpoints must start at 0 and increase: {text}")
    return out


class Grid:
    """The whole task in one of the five grid domains."""

    def __init__(self, task: gt.Task) -> None:
        self.task = task

    def first(self, rng: random.Random) -> tuple:
        while True:  # a start in which nothing can be done is drawn again
            k = rng.randrange(len(self.task.layouts))
            node = self.task.enter(k, rng.choice(self.task.layouts[k]))
            if node not in (gt.DONE, gt.FAILED) and self.task.envs[node[0]].rows(node[1]):
                return node, gt.HORIZON

    def step(self, agents: dict, node: gt.Node, rng: random.Random) -> gt.Node | None:
        op, m = node
        env, agent = self.task.envs[op], agents[op]
        r = agent.act(env, m, rng)
        j, node = self.task.step(node, r)
        agent.learn(env, m, r, gd.STEP_REWARD + (
            gt.TERMINAL_REWARD if j == gd.SUCCESS else
            -gt.TERMINAL_REWARD if j == gd.FAILURE else gt.GAMMA * max(agent.values(env, j))))
        return None if node in (gt.DONE, gt.FAILED) else node

    def state(self) -> dict:
        envs = self.task.envs
        return {"inst": list(self.task._inst),  # noqa: SLF001
                "starts": {op: [i.starts for i in e.instances] for op, e in envs.items()},
                "members": {op: e.members for op, e in envs.items()}}

    def restore(self, s: dict) -> None:
        """Instances and members get the numbers that they had."""
        t = self.task
        t._inst, t.layout = {}, {op: [] for op in t.ops}  # noqa: SLF001
        for op, layout, args in s["inst"]:
            env, spec = t.envs[op], gd.grid(t.envs[op].dom.name).operators[op]
            n = t._inst[op, layout, args] = len(t.layout[op])  # noqa: SLF001
            t.layout[op].append(layout)
            if n == 0:
                env.instances, env.members, env._index, env._rows = [], [], {}, []  # noqa: SLF001
            env.instances.append(gd.Instance(f"{layout}_{args}", t.sims[layout],
                                             spec.instantiate(args), s["starts"][op][n]))
        for op, ms in s["members"].items():
            for i, x in ms:
                t.envs[op]._add(i, x)  # noqa: SLF001


class Exact:
    """The whole task in Taxi or Box World; its environments are complete from the start."""

    def __init__(self, task: se.Task) -> None:
        self.task = task

    def first(self, rng: random.Random) -> tuple:
        return rng.choice(self.task.starts), self.task.horizon

    def step(self, agents: dict, i: int, rng: random.Random) -> int | None:
        task = self.task
        op, m = task.at[i]
        env = task.env[op]
        r = agents[op].act(env, m, rng)
        j, rew, term = task.rows[i][r]
        if not term:
            op2, m2 = task.at[j]
            rew += gr.GAMMA * max(agents[op2].values(task.env[op2], m2))
        agents[op].learn(env, m, r, rew)
        return None if j in task.goal else j

    def state(self) -> dict:
        return {}

    def restore(self, s: dict) -> None:
        pass


def _save(f: Path, at: tuple, out: list, rng: random.Random, world: Grid | Exact, agents: dict
          ) -> None:
    x = {"at": at, "out": out, "rng": rng.getstate(), "world": world.state(),
         "agents": {op: (a.q, a.n, getattr(a.v, "ids", None)) for op, a in agents.items()}}
    f.parent.mkdir(parents=True, exist_ok=True)
    new = f.with_suffix(".new")
    with new.open("wb") as h:
        pickle.dump(x, h, protocol=pickle.HIGHEST_PROTOCOL)
    new.replace(f)  # a job killed while saving keeps the checkpoint before


def learn(world: Grid | Exact, agents: dict, success: Callable[[], object], seed: int,
          steps: tuple[int, ...], f: Path | None = None) -> list:
    """The success at every checkpoint in ``steps``; resumes from ``f`` if it exists."""
    rng, name = random.Random(seed), f.stem if f else ""
    if f and f.exists():
        x = pickle.loads(f.read_bytes())  # noqa: S301 - written by this module
        world.restore(x["world"])
        for op, (q, n, ids) in x["agents"].items():
            agents[op].q, agents[op].n = q, n
            if ids is not None:
                agents[op].v.ids = ids
        rng.setstate(x["rng"])
        (done, node, left), out = x["at"], x["out"]
        if done != steps[len(out) - 1]:
            raise ValueError(f"{f} was saved with other checkpoints")
    else:
        out, done = [success()], 0
        node, left = world.first(rng)
    for end in steps[len(out):]:
        t0 = time.time()
        for _ in range(done, end):
            node, left = world.step(agents, node, rng), left - 1
            if node is None or not left:
                node, left = world.first(rng)
        t1 = time.time()
        out.append(success())
        t2, done = time.time(), end
        if f:
            _save(f, (done, node, left), out, rng, world, agents)
        logger.info("%s step %d: learn %.1f s, score %.1f s, save %.1f s, %d entries, %.2f GB, %s",
                    name, end, t1 - t0, t2 - t1, time.time() - t2,
                    sum(len(a.q) for a in agents.values()),
                    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, out[-1])
    return out
