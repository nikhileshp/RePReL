"""Taxi and Box World for ``grl_authors``: the exact models of ``same_exact``, whose transitions
are read only along episodes (act and reset). The same facts, starts and measure as there: the
share of 400 start states from which the greedy policy completes the task within the horizon."""

from __future__ import annotations

import functools
import pickle
import random

import numpy as np

from reprel.domains.boxworld import GEM

from . import bw_eval as be
from . import bw_overall as bo
from . import grid_domains as gd
from . import grid_task as gt
from . import grl_authors as g
from . import same_exact as se
from . import same_planar as sl
from . import taxi_exact as tx
from . import taxi_generalize as tg
from . import taxi_overall as to

STATES = 3000  # states that give the vocabulary (each training layout has a share)


class Facts(g.Facts):
    of = se.Facts.of


@functools.cache
def model(dom: str, set_name: str):  # noqa: ANN201
    if set_name == "train":
        return sl.data(dom, next(iter(se.OPS[dom])))[1]["model"]
    if dom == "boxworld":
        return be.load(set_name).model
    from . import taxi_new_maps  # noqa: F401 - adds the new maps to TEST_SETS
    tg.TEST_SETS[set_name][0]()  # registers the layouts before unpickling
    with open(tx.OUT / f"models/gen_{set_name}/model.pkl", "rb") as f:
        return pickle.load(f)["model"]  # noqa: S301 - written by taxi_generalize


class Env:
    """The states in which one operator (or the whole task) runs."""

    def __init__(self, task: Exact, op: str) -> None:
        self.task, self.op, self.dom = task, op, task.grid
        self.instances: list[gd.Instance] = []
        self.members: list[tuple[int, object]] = []
        self.ids: list[int] = []  # the model's number of a member's state
        self._rows: dict[int, list] = {}

    def rows(self, m: int) -> list:
        if m not in self._rows:
            i, s = self.ids[m], self.members[m][1]
            op, out = self.instances[self.members[m][0]].op, []
            for a, j, _, _ in self.task.model.moves[i]:
                t = self.task.model.states[j]
                if j in self.task.goal or self.op != "task" and op.is_terminated(
                        t, signature=self.dom.predicates):
                    k = gd.SUCCESS
                elif self.op != "task" and not op.precondition_holds(
                        t, signature=self.dom.predicates):
                    k = gd.FAILURE
                else:
                    o, k = self.task.at[j]
                    if o != self.op or self.instances[self.members[k][0]].op != op:
                        raise RuntimeError("the plan changed while its operator was running")
                out.append((se.act(self.dom.name, s, a), k, t))
            self._rows[m] = out
        return self._rows[m]


class Exact:
    """The task on one set of layouts, with the interface that ``grl_authors.episodes`` uses."""

    def __init__(self, dom: str, set_name: str, mode: str) -> None:
        self.model, self.grid = model(dom, set_name), se.grid(dom)
        states = self.model.states
        if dom == "taxi":
            whole = tx.WholeTask()
            self.goal = {i for i, s in enumerate(states) if whole.is_terminated(s)}
            plan, start, self.horizon = to.next_operator, to.tf.is_start, to.tf.task_horizon(
                self.model)
        else:
            self.goal = {i for i, s in enumerate(states) if s.holds(gd.Atom("own", (GEM,)))}
            plan, start, self.horizon = bo.next_operator, bo.is_start, bo.task_horizon(self.model)
        self.ops = g.ops(dom, mode)
        self.envs = {op: Env(self, op) for op in self.ops}
        self.at: dict[int, tuple[str, int]] = {}
        where: dict = {}
        maps: dict = {}
        self.layouts: list[list[int]] = []
        none = g.SimpleNamespace(spec=g.SimpleNamespace(roles=(), name="task"), args=())
        for i, s in enumerate(states):
            if i in self.goal or not self.model.moves[i]:
                continue
            key = "task()" if mode == "whole" else plan(s)
            op, arg = key[:key.index("(")], key[key.index("(") + 1:-1]
            env = self.envs[op]
            board = (frozenset(o for o in s.objects if o.type != "dir"),
                     frozenset(s.atoms_with("wall")))
            part = next((n for lo, hi, n in getattr(self.model, "bounds", ()) if lo <= i < hi),
                        board)  # Box World's training layouts differ only in where things lie
            if part not in maps:
                maps[part] = len(self.layouts)
                self.layouts.append([])
            if (key, board) not in where:
                where[key, board] = len(env.instances)
                env.instances.append(gd.Instance(
                    str(len(env.instances)), None,
                    none if mode == "whole" else se.OPS[dom][op].instantiate((arg,)), (s,)))
            self.at[i] = op, len(env.members)
            env.members.append((where[key, board], s))
            env.ids.append(i)
            if start(s):
                self.layouts[maps[part]].append(i)

    def enter(self, layout: int, i: int) -> tuple[str, int]:  # noqa: ARG002
        return self.at[i]

    def step(self, node: tuple[str, int], r: int) -> tuple[int, object]:
        op, m = node
        j = self.envs[op].rows(m)[r][1]
        i = self.model.moves[self.envs[op].ids[m]][r][1]
        if j == gd.SUCCESS:
            return j, gt.DONE if i in self.goal else self.at[i]
        return j, gt.FAILED if j == gd.FAILURE else (op, j)

    def reward(self, node: tuple[str, int], r: int, j: int) -> float:
        """The simulator's reward and the terminal reward, as in ``same_exact.Task``."""
        op, m = node
        return self.model.moves[self.envs[op].ids[m]][r][2] + tx.TERMINAL_REWARD * (
            (j == gd.SUCCESS) - (j == gd.FAILURE))


class Planar:
    def __init__(self, dom: str) -> None:
        self.dom, self.sets = dom, se.SETS[dom]
        self.limit = 10**9  # the task's horizon is set by ``test``

    def train(self, mode: str) -> Exact:
        return Exact(self.dom, "train", mode)

    def test(self, mode: str, set_name: str) -> Exact:
        out = Exact(self.dom, set_name, mode)
        self.limit = out.horizon
        return out

    def starts(self, set_name: str) -> list[tuple[int, int, int]]:
        """(layout, state, horizon) of the starts that ``same_exact.success`` draws."""
        t = Exact(self.dom, set_name, "whole")
        where = {i: k for k, x in enumerate(t.layouts) for i in x}
        every = sorted(where)
        n = min(se.N_STARTS, len(every))
        return [(where[every[k]], every[k], t.horizon) for k in
                np.random.default_rng(0).choice(len(every), n, replace=False)]

    @staticmethod
    def score(task: Exact, learners: dict, starts: list, seed: int) -> dict:
        rng, how = random.Random(seed), {gt.DONE: 0, gt.FAILED: 0, "slow": 0}
        for k, i, horizon in starts:
            node = task.enter(k, i)
            for _ in range(horizon):
                op, m = node
                node = task.step(node, rng.choice(learners[op].best(task.envs[op], m)))[1]
                if node in (gt.DONE, gt.FAILED):
                    break
            how[node if node in how else "slow"] += 1
        return {h: round(n / len(starts), 4) for h, n in how.items()}


def vocabulary(dom: str, op: str, version: str) -> tuple:
    """(grid, facts, (state, action) pairs, starts of ``op``) of the training layouts."""
    task = Exact(dom, "train", "whole" if op == "task" else "operators")
    env = task.envs[op]
    some = range(0, len(env.members), max(1, len(env.members) // STATES))
    facts = Facts(task.grid, op, [(env, *env.members[m]) for m in some], version)
    facts.types = [t for t in facts.types if t not in se.CONST]
    facts.arity = {p: n for p, n in facts.arity.items()
                   if not p.startswith("t-") or p[2:] in facts.types}
    shown = [(env.members[m][1], a) for m in some for a, _, _ in env.rows(m)]
    first = {i for x in task.layouts for i in x if task.at[i][0] == op}
    for e in task.envs.values():  # and where another operator's success starts this one
        for m in range(len(e.members)):
            for r, (_, j, _) in enumerate(e.rows(m)):
                if j == gd.SUCCESS:
                    i = task.model.moves[e.ids[m]][r][1]
                    if i in task.at and task.at[i][0] == op:
                        first.add(i)
    return task.grid, facts, shown, [(env, task.at[i][1]) for i in sorted(first)]
