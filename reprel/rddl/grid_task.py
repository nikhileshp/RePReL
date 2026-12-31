"""Success on the whole task of the grid domains: the planner picks the operator, each operator
acts with its own abstraction.

    python -m reprel.rddl.grid_task nets <domain> [jobs]   # GRL's networks, trained per operator
    python -m reprel.rddl.grid_task eval <domain> [jobs]   # every method, zero-shot and few-shot
    python -m reprel.rddl.grid_task grl <domain> [jobs]    # GRL with operators

Tasks (test layouts of ``grid_domains``, agent on any free cell):

  minigrid    fetch the door's key, unlock the door, walk to the goal
  dungeon     kill every enemy and put its key in the door
  office      deliver the mail and the coffee and visit a (test: also b, c, d)
  craftworld  fetch the hammer, build a house at the sticks nearest to it
  goldminer   fetch the laser, dig to the gold, fetch a bomb, blast and take the gold
  taxifuel    drive every passenger to the destination without running out of fuel

The planner (``*_planning``) is asked for the next operator when one ends; an operator whose
precondition breaks, and the death of the Dungeon's agent, end the episode as a failure. Measure:
the share of 100 starts (25 per layout) from which the task is done within twice the steps of the
plan with every operator done in its fewest steps. Zero-shot and few-shot as in ``grid_run``; the
50,000 steps are shared by the operators, each of which learns from its own terminal reward.
"No operators": one table over ground states that is rewarded only when the task ends.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import pickle
import random
import re
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

from reprel.core.atoms import Atom, Literal
from reprel.core.state import State
from reprel.domains import craftworld_planning, dungeon_planning, office_planning

from . import goldminer_model as gold
from . import grid_domains as gd
from . import grid_run as gr
from . import planning_grl as grl
from . import taxifuel_model as tf
from .paths import RESULTS, WHOLE_TASK, place
from .taxi_exact import GAMMA, TERMINAL_REWARD

NETWORKS = f"{WHOLE_TASK}/nets{'' if gr.SAMPLED else '_exact_q'}"
SEEDS, N_STARTS, HORIZON = gr.SEEDS, 100, 300
LIMITS = {"office": 600, "taxifuel 20x20": 900}  # the whole task's step limit where twice the longest plan > 300
OPS = {n: [op for d, op in gd.OPS if d == n] for n in gd.NAMES}
DONE, FAILED = "done", "failed"
Node = tuple[str, int]  # operator, member of the operator's environment


def planner(name: str) -> Callable[[State], list]:
    """state -> the operators still to do."""
    if name == "minigrid":
        from reprel.domains.minigrid_planning import make_minigrid_planner
        p = make_minigrid_planner(task="door_key")
    elif name == "dungeon":
        p = dungeon_planning.make_dungeon_planner()
    elif name == "office":
        p = office_planning.make_office_planner()
    elif name == "goldminer":
        p = gold.make_goldminer_planner()
        return lambda s: p.plan(s.with_atoms(add=gold.connected(s)), frozenset())
    elif name == "taxifuel":
        return tf.plan
    else:
        p = craftworld_planning.make_craftworld_planner()

    def goal(s: State) -> frozenset[Literal]:
        """Office's goal; the other planners read theirs from the state."""
        return frozenset(Literal.parse(f"{'delivered' if i in gd.of.DELIVERABLE else 'with'}({i})")
                         for i in s.objects_of_type("item") if name == "office")

    target = [Atom("target", ("goal",))] if name == "minigrid" else []  # the planner asks for it
    return lambda s: p.plan(s.with_atoms(add=target), goal(s))


class Task:
    """The task on the layouts of one test set, explored as it is visited."""

    ops: list[str]

    def __init__(self, name: str, set_name: str,
                 resets: list[gd.Instance] | None = None) -> None:
        g = gd.grid(name)
        self.ops, self.plan, self.limit = OPS[name], planner(name), LIMITS.get(
            name, LIMITS.get(f"{name} {set_name.split()[0]}", HORIZON))
        layouts: dict[str, gd.Instance] = {}
        for inst in resets or (
                gd.gm_resets(set_name) if name == "goldminer" else
                g.instances(self.ops[0], set_name)):
            layouts.setdefault(re.match(r".*_s\d+", inst.key).group(), inst)
        self.sims = [i.sim for i in layouts.values()]
        self.layouts = [i.starts for i in layouts.values()]
        self.envs = {op: gd.Env(g, op, []) for op in self.ops}
        self._inst: dict[tuple, int] = {}
        self.layout: dict[str, list[int]] = {op: [] for op in self.ops}

    def enter(self, layout: int, s: State) -> Node | str:
        """The node in which the plan's next operator starts in ``s``."""
        plan = self.plan(s)
        if not plan:
            return DONE
        o = plan[0]
        op = o.spec.name
        if op not in self.envs:  # a held object the plan would first put down
            return FAILED
        env, key = self.envs[op], (op, layout, o.args)
        if key not in self._inst:
            self._inst[key] = len(env.instances)
            self.layout[op].append(layout)
            spec = env.dom.operators[op]
            env.instances.append(gd.Instance(f"{layout}_{o.args}", self.sims[layout],
                                             spec.instantiate(o.args), (s,)))
        m = env._add(self._inst[key], s)
        return (op, m) if env.rows(m) else FAILED

    def step(self, node: Node, r: int) -> tuple[int, Node | str]:
        """The operator's outcome (a member, SUCCESS or FAILURE) and the next node."""
        op, m = node
        env = self.envs[op]
        _, j, t = env.rows(m)[r]
        j = env.outcome(j)
        if j >= 0:
            return j, (op, j)
        if j == gd.FAILURE:  # Gold Miner's get(X) also ends when the robot takes the gold
            return j, DONE if gold.held(t) == gold.GOLD else FAILED
        return j, self.enter(self.layout[op][env.members[m][0]], t)

    def remaining(self, node: Node) -> int:
        """The number of operators in the plan from ``node``."""
        op, m = node
        return len(self.plan(self.envs[op].members[m][1]))

    def plan_steps(self, node: Node) -> int | None:
        """Steps of the plan with every operator done in its fewest steps."""
        total = 0
        while node != DONE:
            if node == FAILED:
                return None
            op, m = node
            env = self.envs[op]
            found = gd.shortest(env, m)
            if found is None:
                return None
            total += found[0]
            node = self.enter(self.layout[op][env.members[m][0]], found[1])
        return total


class Flat(Task):
    """The same task without operators: one environment, rewarded when the task ends."""

    def __init__(self, name: str, set_name: str) -> None:
        super().__init__(name, set_name)
        self.name = name
        self.ops, self.envs = ["task"], {"task": self}
        self.members: list[tuple[int, State]] = []
        self._index: dict[tuple[int, State], int] = {}
        self._rows: dict[int, list[tuple[gd.Act, int, State]]] = {}

    def enter(self, layout: int, s: State) -> Node | str:
        m = self._index.setdefault((layout, s), len(self.members))
        if m == len(self.members):
            self.members.append((layout, s))
        return "task", m

    def rows(self, m: int) -> list[tuple[gd.Act, int, State]]:
        if m not in self._rows:
            i, s = self.members[m]
            self._rows[m] = out = []
            for a, t in self.sims[i].successors(s):
                if gd.lost(self.name, t):
                    j = gd.FAILURE
                else:
                    j = gd.SUCCESS if self.finished(s, t) else self.enter(i, t)[1]
                # the member's own state, not an equal copy: long runs would not fit in memory
                out.append((a, j, self.members[j][1] if j >= 0 else t))
        return self._rows[m]

    outcome = gd.Env.outcome

    def reward(self, m: int, r: int) -> float:
        return self.sims[self.members[m][0]].reward(self.rows(m)[r][0])

    def finished(self, s: State, t: State) -> bool:
        """The plan is asked only when something other than the agent's place changed."""
        moved = {"at", "facing", "hp", "agitated", "fuel"}
        if all(a.pred in moved for a in s.atoms ^ t.atoms) and "goal" not in {
                o.type for o in t.objects}:
            return False
        return not self.plan(t)

    def step(self, node: Node, r: int) -> tuple[int, Node | str]:
        j = self.outcome(self.rows(node[1])[r][1])
        return j, DONE if j == gd.SUCCESS else FAILED if j == gd.FAILURE else ("task", j)


# ------------------------------------------------------------------------------------- agents
class Table:
    """Q-values over one operator's abstract pairs. ``strict``: the zero-shot rule (an unseen pair
    is not available, an unseen state fails)."""

    def __init__(self, v: gr.Values, mode: str) -> None:
        self.v, self.strict = v, mode == "zero"
        self.q = {} if mode == "cold" else dict(enumerate(v.q0.tolist()))

    def values(self, env: gd.Env, m: int) -> list[float | None]:
        d = None if self.strict else self.v.default
        return [self.q.get(p, d) for p in self.v.pairs(env, m)]

    def best(self, env: gd.Env, m: int) -> list[int]:
        x = [None if q is None else round(q, 9) for q in self.values(env, m)]
        top = max((q for q in x if q is not None), default=None)
        return [] if top is None else [r for r, q in enumerate(x) if q == top]

    def act(self, env: gd.Env, m: int, rng: random.Random) -> int:
        ps = self.v.pairs(env, m)
        if rng.random() < gr.EPSILON:
            p = rng.choice(sorted(set(ps)))
        else:
            top = max(self.q.get(k, self.v.default) for k in ps)
            p = rng.choice(sorted({k for k in ps if self.q.get(k, self.v.default) == top}))
        return rng.choice([r for r, k in enumerate(ps) if k == p])

    def learn(self, env: gd.Env, m: int, r: int, target: float) -> None:
        p = self.v.pairs(env, m)[r]
        old = self.q.get(p, self.v.default)
        self.q[p] = old + gr.ALPHA * (target - old)

    def refit(self) -> None:
        pass


class Ground:
    """``Values`` of the ground states of a ``Flat`` task (nothing to transfer)."""

    default = 0.0
    q0 = np.zeros(0)

    @staticmethod
    def pairs(env: Flat, m: int) -> list[int]:
        return [16 * m + r for r in range(len(env.rows(m)))]  # at most 8 actions apply


class Net:
    """GRL's learner (``grid_run.grl_learn``) for one operator."""

    def __init__(self, inp: gr.Inputs, net: grl.MLP, seed: int) -> None:
        self.inp, self.net, self.rng = inp, net.copy(), np.random.default_rng(seed)
        self.table: dict[tuple[int, int], float] = {}
        self.cache: dict[int, list[float]] = {}
        self.env: gd.Env | None = None

    def values(self, env: gd.Env, m: int) -> list[float]:
        self.env = env
        if m not in self.cache:
            v = self.net.predict(self.inp.rows(env, m)).tolist()
            self.cache[m] = [self.table.get((m, r), x) for r, x in enumerate(v)]
        return self.cache[m]

    def best(self, env: gd.Env, m: int) -> list[int]:
        v = np.round(self.values(env, m), 9)
        return np.flatnonzero(v == v.max(initial=-np.inf)).tolist()

    def act(self, env: gd.Env, m: int, rng: random.Random) -> int:
        v = self.values(env, m)
        if rng.random() < gr.EPSILON:
            return rng.randrange(len(v))
        return max(range(len(v)), key=v.__getitem__)

    def learn(self, env: gd.Env, m: int, r: int, target: float) -> None:
        v = self.values(env, m)
        v[r] += gr.ALPHA * (target - v[r])
        self.table.pop((m, r), None)
        self.table[m, r] = v[r]

    def refit(self) -> None:
        if self.table:
            keys = list(self.table)[-grl.REPLAY:]
            x = np.stack([self.inp.rows(self.env, m)[k] for m, k in keys])
            self.net.fit(x, np.array([self.table[k] for k in keys]), self.rng)
            self.cache.clear()


class Anything:
    """Random actions."""

    def best(self, env: gd.Env, m: int) -> list[int]:
        return list(range(len(env.rows(m))))


# ------------------------------------------------------------------------- rollouts and learning
def score(task: Task, agents: dict, starts: list[tuple[Node, int]], seeds: tuple[int, ...]
          ) -> dict:
    """Mean over starts and seeds: done within twice the plan's steps; stopped by an unseen
    abstract state; ended by a broken precondition or death; the share of operators done."""
    out, parts = [], []
    for seed in seeds:
        for k, (node, n) in enumerate(starts):
            rng, how = random.Random(1000 * seed + k), "slow"
            last, total = node, task.remaining(node)
            for _ in range(2 * n):
                last = op, m = node
                rows = agents[op].best(task.envs[op], m)
                if not rows:
                    how = "unseen"
                    break
                node = task.step(node, rng.choice(rows))[1]
                if node in (DONE, FAILED):
                    how = node
                    break
            out.append(how)
            parts.append(1.0 if how == DONE else max(1 - task.remaining(last) / total, 0))
    return {**{h: round(out.count(h) / len(out), 4) for h in (DONE, "unseen", FAILED, "slow")},
            "operators": round(float(np.mean(parts)), 4)}


def learn(task: Task, agents: dict, starts: list[tuple[Node, int]], seed: int) -> list[float]:
    """Few-shot: ``grid_run.STEPS`` steps of whole-task episodes; the greedy policy's success every
    ``grid_run.EVERY`` steps."""
    rng = random.Random(seed)

    def first() -> Node:
        while True:  # a start in which nothing can be done is drawn again
            k = rng.randrange(len(task.layouts))
            node = task.enter(k, rng.choice(task.layouts[k]))
            if node not in (DONE, FAILED) and task.envs[node[0]].rows(node[1]):
                return node

    out = [score(task, agents, starts, (seed,))[DONE]]
    node, left = first(), task.limit
    for step in range(1, gr.STEPS + 1):
        op, m = node
        env, agent = task.envs[op], agents[op]
        r = agent.act(env, m, rng)
        j, node = task.step(node, r)
        agent.learn(env, m, r, env.reward(m, r) + (
            TERMINAL_REWARD if j == gd.SUCCESS else -TERMINAL_REWARD if j == gd.FAILURE else
            GAMMA * max(agent.values(env, j))))
        left -= 1
        if node in (DONE, FAILED) or not left:
            node, left = first(), task.limit
        if step % grl.REFIT == 0:
            for a in agents.values():
                a.refit()
        if step % gr.EVERY == 0:
            out.append(score(task, agents, starts, (seed,))[DONE])
    return out


def task_starts(task: Task) -> list[tuple[int, State, int]]:
    """(layout, state, plan steps) of N_STARTS starts, the same number for every layout."""
    rng, out = np.random.default_rng(0), []
    for k, starts in enumerate(task.layouts):
        want = len(out) + N_STARTS // len(task.layouts)
        for i in rng.permutation(len(starts)):
            n = task.plan_steps(task.enter(k, starts[i]))
            if n is not None:
                out.append((k, starts[i], n))
            if len(out) == want:
                break
    return out


def saved_starts(name: str, set_name: str) -> list[tuple[int, State, int]]:
    f = place(name, f"{WHOLE_TASK}/starts", f"{name}_{set_name.replace(' ', '_')}.pkl")
    if not f.exists():
        f.write_bytes(pickle.dumps(task_starts(Task(name, set_name))))
    return pickle.loads(f.read_bytes())  # noqa: S301 - written by this module


STARTS: dict[str, list]  # set before the fork, as are:
VALUES: dict[tuple[str, str], gr.Values]  # (method, operator)
NETS: dict[tuple[str, int], tuple[gr.Inputs, grl.MLP]]  # (operator, seed)


def _agents(method: str, mode: str, name: str, seed: int) -> dict:
    if method == "random":
        return dict.fromkeys(OPS[name], Anything())
    if method == "grl":
        return {op: Net(*NETS[op, seed], seed) for op in OPS[name]}
    if method == "flat":
        return {"task": Table(Ground(), "cold")}
    return {op: Table(VALUES[method, op], mode) for op in OPS[name]}


def _job(j: tuple) -> tuple:
    method, name, t, mode, seed = j
    task = (Flat if method == "flat" else Task)(name, t)
    starts = [(task.enter(k, s), n) for k, s, n in STARTS[t]]
    agents = _agents(method, mode, name, seed)
    if mode == "zero":
        return j, score(task, agents, starts, (seed,))
    return j, learn(task, agents, starts, seed)


def result_file(name: str) -> Path:
    if gr.SAMPLED:
        return place(name, WHOLE_TASK, f"{name}.json")
    return RESULTS / "archive/exact_q/whole_task" / f"{name}.json"


def run(name: str, methods: list[str], jobs: int) -> None:
    f = result_file(name)
    res = json.loads(f.read_text()) if f.exists() else {
        "domain": name, "steps": list(range(0, gr.STEPS + 1, gr.EVERY)), "methods": {}}
    todo = [(n, name, t, mode, sd) for n in methods for t in STARTS for sd in SEEDS
            for mode in (("cold",) if n == "flat" else ("zero",) if n == "random" else
                         ("zero", "warm"))
            if str(sd) not in res["methods"].get(n, {}).get(t, {}).get(mode, {})]
    todo.sort(key=lambda j: (j[3] != "zero", j[4]))
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for (n, _, t, mode, sd), r in pool.imap_unordered(_job, todo):
            res["methods"].setdefault(n, {}).setdefault(t, {}).setdefault(mode, {})[str(sd)] = r
            f.write_text(json.dumps(res))
            print(n, t, mode, sd, r if mode == "zero" else r[-1], flush=True)


def scored(name: str) -> set[str]:
    """The methods whose zero-shot and few-shot results of every seed and test set are saved."""
    f = result_file(name)
    ms = json.loads(f.read_text())["methods"] if f.exists() else {}
    return {n for n, r in ms.items() if all(
        len(r.get(t, {}).get(mode, {})) == len(SEEDS) for t in gd.grid(name).tests
        for mode in ("zero", "warm"))}


def train_values(name: str) -> dict[tuple[str, str], gr.Values]:
    """The training values of every tabular method that is not scored yet."""
    out: dict = {}
    for op in OPS[name]:
        train = gr.training(name, op)
        skip = {"d2l_greedy_k5", "d2l_greedy_k9", "initial"} | scored(name)
        for n, _, code in gr.methods(name, op, train, skip, print):
            if n not in skip:
                out[n, op] = gr.Values(train, code)
                print(op, n, out[n, op].seen, flush=True)
    names = {n for n, _ in out}
    return {k: v for k, v in out.items() if all((k[0], op) in out for op in OPS[name]) and names}


# ----------------------------------------------------------------------------------------- GRL
GRL_TRAIN: tuple


def _net(seed: int) -> tuple[int, list[np.ndarray]]:
    inp, train = GRL_TRAIN
    net = grl.MLP(inp.size, np.random.default_rng(seed))
    gr.grl_learn(inp, train.env, net, seed, None, train.episodes())
    return seed, net.p


def _inputs(name: str, op: str) -> tuple[gr.Inputs, object]:
    train = gr.training(name, op)
    names = json.loads(gr.d2l_file(name, op, 9).read_text())["pool_names"]
    return gr.Inputs(train, names), train


def nets(name: str, op: str, jobs: int) -> None:
    """The networks of ``grid_run grl`` (same seeds), kept on disk."""
    global GRL_TRAIN
    GRL_TRAIN = _inputs(name, op)
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        got = dict(pool.imap_unordered(_net, SEEDS))
    f = place(name, NETWORKS, f"{name}_{op}.pkl")
    f.write_bytes(pickle.dumps((GRL_TRAIN[0].scale, got)))
    print(name, op, "networks saved", flush=True)


def load_nets(name: str) -> dict:
    out = {}
    for op in OPS[name]:
        inp, _ = _inputs(name, op)
        _, got = pickle.loads(place(name, NETWORKS, f"{name}_{op}.pkl").read_bytes())  # noqa: S301
        for seed, p in got.items():
            net = grl.MLP(inp.size, np.random.default_rng(seed))
            net.p = p
            out[op, seed] = (inp, net)
    return out


def main(argv: list[str]) -> int:
    global STARTS, VALUES, NETS
    what, name = argv[:2]
    if what == "nets":
        nets(name, argv[2], int(argv[3]) if len(argv) > 3 else 2)
        return 0
    jobs = int(argv[2]) if len(argv) > 2 else 2
    STARTS = {t: saved_starts(name, t) for t in gd.grid(name).tests}
    print(name, {t: (len(s), float(np.mean([n for *_, n in s]))) for t, s in STARTS.items()},
          flush=True)
    if what == "grl":
        NETS = load_nets(name)
        run(name, ["grl"], jobs)
    elif what == "eval":
        VALUES = train_values(name)
        run(name, ["random", *sorted({n for n, _ in VALUES}), "flat"], jobs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
