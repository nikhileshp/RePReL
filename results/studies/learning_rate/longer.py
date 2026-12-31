"""Few-shot learning with any number of steps and any checkpoints, which can be stopped and resumed
(PLAN.md, fourth addendum).

``learn`` is ``grid_task.learn`` and ``same_exact.learn`` for tables, which have no ``refit``.
After every checkpoint it saves what the rest of the run depends on: the random state, the position,
the Q-values and update counts, and the ids of the abstract pairs in the order they were met in.

A grid environment keeps every state that was visited, several GB in 1M steps. From ``EXACT_UNTIL``
on it forgets them every ``FORGET`` steps, except the starts of the scoring and the current state;
rows and codes are computed again when needed. The rows of such a state can come in another order,
which changes only how ties are broken, so the first 50,000 steps are exactly those of the older
runs. Nothing is saved before; a job that was stopped earlier starts again.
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
FORGET, EXACT_UNTIL = 20_000, 50_000
OLD = tuple(range(0, 50_001, 5_000))
LONG = (0, 5_000, 10_000, 25_000, 50_000, 100_000, 200_000, 300_000, 500_000, 750_000, 1_000_000)
MORE = (*LONG, 1_500_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000)


def marks(text: str) -> tuple[int, ...]:
    """"0,5000,10000" as checkpoints; the last one is the number of steps."""
    out = tuple(int(x) for x in text.split(","))
    if out[0] != 0 or list(out) != sorted(set(out)):
        raise ValueError(f"checkpoints must start at 0 and increase: {text}")
    return out


def empty(code: Callable) -> None:
    """Empties what a code of D2L's features (``grid_methods.dl_code``) keeps for every state."""
    if code.__qualname__.startswith("dl_code."):
        cells = dict(zip(code.__code__.co_freevars, code.__closure__, strict=True))
        val = cells["val"].cell_contents
        cells = dict(zip(val.__code__.co_freevars, val.__closure__, strict=True))
        dl = cells["dl"].cell_contents
        cells["memo"].cell_contents.clear()
        dl._inst, dl._state, dl.cache = {}, {}, dl.dc.DenotationsCaches()  # noqa: SLF001


class Ground(gt.Ground):
    """``grid_task.Ground`` for environments that forget: 16 * number of the state + number of the
    action in the order of the first visit. Keeps a hash per state (needs a fixed PYTHONHASHSEED to
    be resumed; the odds that two of 1M states share one are 1e-7)."""

    def __init__(self) -> None:
        self.ids: dict[tuple[int, int], tuple[int, tuple[gd.Act, ...]]] = {}
        self._acts: dict = {}  # one copy of every action
        self._pairs: dict[tuple[int, int], list[int]] = {}

    def pairs(self, env: gd.Env, m: int) -> list[int]:
        key = id(env), m
        if key not in self._pairs:
            i, s = env.members[m]
            acts = tuple(self._acts.setdefault(a, a) for a, _, _ in env.rows(m))
            n, first = self.ids.setdefault((i, hash(s)), (len(self.ids), acts))
            if len(set(first)) != len(first) or set(first) != set(acts):
                raise RuntimeError(f"the actions of a state are not the same: {first}, {acts}")
            self._pairs[key] = [16 * n + first.index(a) for a in acts]
        return self._pairs[key]


class Grid:
    """The whole task in one of the five grid domains. The members that ``task`` has already are the
    starts of the scoring; they keep their numbers."""

    def __init__(self, task: gt.Task) -> None:
        self.task = task
        self.keep = {op: len(e.members) for op, e in task.envs.items()}
        if not any(self.keep.values()):
            raise ValueError("enter the starts of the scoring first, or they are forgotten")

    def forget(self, agents: dict, node: gt.Node) -> gt.Node:
        """Drops the other members and what was computed from them; ``node`` gets a new number."""
        op, (i, s) = node[0], self.task.envs[node[0]].members[node[1]]
        s = pickle.loads(pickle.dumps(s))  # noqa: S301 - the same order as in a resumed job
        for o, e in self.task.envs.items():
            old, e._ends = e.members[:self.keep[o]], {}  # noqa: SLF001
            e.members, e._index, e._rows = [], {}, []  # noqa: SLF001
            for x in old:
                e._add(*x)  # noqa: SLF001
            if hasattr(agents[o].v, "_pairs"):
                agents[o].v._pairs = {}  # noqa: SLF001
            if hasattr(agents[o].v, "code"):
                empty(agents[o].v.code)
        return op, self.task.envs[op]._add(i, s)  # noqa: SLF001

    def first(self, rng: random.Random) -> tuple:
        while True:  # a start in which nothing can be done is drawn again
            k = rng.randrange(len(self.task.layouts))
            node = self.task.enter(k, rng.choice(self.task.layouts[k]))
            if node not in (gt.DONE, gt.FAILED) and self.task.envs[node[0]].rows(node[1]):
                return node, self.task.limit

    def step(self, agents: dict, node: gt.Node, rng: random.Random) -> gt.Node | None:
        op, m = node
        env, agent = self.task.envs[op], agents[op]
        r = agent.act(env, m, rng)
        j, node = self.task.step(node, r)
        agent.learn(env, m, r, env.reward(m, r) + (
            gt.TERMINAL_REWARD if j == gd.SUCCESS else
            -gt.TERMINAL_REWARD if j == gd.FAILURE else gt.GAMMA * max(agent.values(env, j))))
        return None if node in (gt.DONE, gt.FAILED) else node

    def state(self, node: gt.Node) -> dict:
        envs = self.task.envs
        return {"inst": list(self.task._inst),  # noqa: SLF001
                "starts": {op: [i.starts for i in e.instances] for op, e in envs.items()},
                "node": (node[0], *envs[node[0]].members[node[1]])}

    def restore(self, s: dict) -> gt.Node:
        """Instances get the numbers that they had; returns the node."""
        t = self.task
        for op, layout, args in s["inst"][len(t._inst):]:  # noqa: SLF001
            env = t.envs[op]
            n = t._inst[op, layout, args] = len(env.instances)  # noqa: SLF001
            t.layout[op].append(layout)
            env.instances.append(gd.Instance(
                f"{layout}_{args}", t.sims[layout],
                gd.grid(env.dom.name).operators[op].instantiate(args), s["starts"][op][n]))
        if list(t._inst) != s["inst"]:  # noqa: SLF001
            raise ValueError("the saved run began with other starts")
        op, i, x = s["node"]
        return op, t.envs[op]._add(i, x)  # noqa: SLF001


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

    def forget(self, agents: dict, i: int) -> int:  # noqa: ARG002
        return i

    def state(self, i: int) -> dict:
        return {"node": i}

    def restore(self, s: dict) -> int:
        return s["node"]


def _save(f: Path, at: tuple, node: gt.Node | int, out: list, rng: random.Random,
          world: Grid | Exact, agents: dict) -> None:
    x = {"at": at, "out": out, "rng": rng.getstate(), "world": world.state(node),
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
        node = world.restore(x["world"])
        for op, (q, n, ids) in x["agents"].items():
            agents[op].q, agents[op].n = q, n
            if ids is not None:
                agents[op].v.ids = ids
        rng.setstate(x["rng"])
        (done, left), out = x["at"], x["out"]
        if done != steps[len(out) - 1]:
            raise ValueError(f"{f} was saved with other checkpoints")
    else:
        out, done = [success()], 0
        node, left = world.first(rng)
    for end in steps[len(out):]:
        t0 = time.time()
        for step in range(done, end):
            if step >= EXACT_UNTIL and (step == done or step % FORGET == 0):
                node = world.forget(agents, node)
            node, left = world.step(agents, node, rng), left - 1
            if node is None or not left:
                node, left = world.first(rng)
        t1 = time.time()
        out.append(success())
        t2, done = time.time(), end
        if f and end >= EXACT_UNTIL:
            _save(f, (done, left), node, out, rng, world, agents)
        logger.info("%s step %d: learn %.1f s, score %.1f s, save %.1f s, %d entries, %.2f GB, %s",
                    name, end, t1 - t0, t2 - t1, time.time() - t2,
                    sum(len(a.q) for a in agents.values()),
                    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, out[-1])
    return out
