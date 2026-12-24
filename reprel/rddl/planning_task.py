"""Success on the whole task of Blocksworld and Logistics, also on instances too large to
enumerate: the planner picks the operator, each operator acts with its own abstraction.

    PYTHONHASHSEED=0 python -m reprel.rddl.planning_task check <domain>
    PYTHONHASHSEED=0 python -m reprel.rddl.planning_task run <domain> [jobs]
    python -m reprel.rddl.planning_task table

(DLPlan must be importable, see ``planning_d2l``.) The abstractions and their training values are
those of ``planning_practice``: nothing is chosen or trained again. Protocol of ``grid_task``: 100
fixed problems per test set, done within twice the steps of the plan with every operator done in
its fewest steps, five seeds; a precondition that breaks ends the episode as a failure. Zero-shot:
an unseen abstract state fails. Few-shot: 50,000 steps of whole-task episodes (up to HORIZON steps)
on freshly drawn problems of the test set, shared by the operators, each learning from its own
terminal reward. "flat" (no operators) is one table over ground states and goals that is rewarded
only when the task ends.

Problems (``planning_starts.reset``): Blocksworld, two configurations drawn uniformly, hand empty,
the goal every on-atom of the second; Logistics, the truck and each box in a random city. States
are generated when they are visited, so the sets can be large. The fewest steps of an operator are
computed in closed form (``fewest``); ``check`` compares them with the exact solver, the planner's
first step with the HTN planner, and the abstractions with ``planning_practice``'s saved counts.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import random
import sys
from collections.abc import Callable, Hashable, Iterator
from pathlib import Path

import numpy as np

from reprel.core.atoms import Atom, Literal, Obj
from reprel.core.state import State
from reprel.planning.operators import OperatorInstance

from . import planning_d2l as d2
from . import planning_domains as pd
from . import planning_eval as pe
from . import planning_features as pf
from . import planning_haiku_table as ht
from . import planning_propose as pp
from . import planning_sampled as sq
from .paths import FEW_SHOT, LEARNED_Q, RESULTS, WHOLE_TASK, ZERO_SHOT, place
from .planning_exact import reachable, solve
from .taxi_exact import GAMMA, TERMINAL_REWARD
from .taxi_v1_propose import compile_fn

SETS = {"blocksworld": {"blocks6": ["blocks_6"], "blocks7": ["blocks_7"],
                        "blocks10": ["blocks_10"], "blocks20": ["blocks_20"]},
        "logistics": {"c4b3": ["c4_b3_d0", "c4_b3_d1", "c4_b3_d2"], "c6b4": ["c6_b4_d0"],
                      "c10b8": ["c10_b8_d0"]}}
ACHIEVE = {"blocksworld": pd._bw_achieve, "logistics": pd._log_achieve}
D2L = {"blocksworld": ("d2l_maxsat_k5", "d2l_maxsat_k9"), "logistics": ("d2l_maxsat_k9",)}
STEPS, EVERY, SEEDS, N_STARTS, HORIZON = 50_000, 5_000, (0, 1, 2, 3, 4), 100, 300
ALPHA, EPSILON = 0.1, 0.1
DONE, UNSEEN, FAILED, SLOW = "done", "unseen", "failed", "slow"
Goal = tuple[Literal, ...]
Codes = Callable[[OperatorInstance, State, list], tuple[Hashable, list[Hashable]]]


# ------------------------------------------------------------------ problems
def configuration(n: int, rng: random.Random) -> State:
    """A uniformly drawn Blocksworld configuration, hand empty: a set of m ordered towers has
    C(n-1, m-1) n!/m! members."""
    ways = [math.comb(n - 1, m - 1) * math.factorial(n) // math.factorial(m)
            for m in range(1, n + 1)]
    m = rng.choices(range(1, n + 1), ways)[0]
    order = [f"b{i}" for i in range(1, n + 1)]
    rng.shuffle(order)
    cuts = [0, *sorted(rng.sample(range(1, n), m - 1)), n]
    atoms = []
    for lo, hi in zip(cuts, cuts[1:], strict=False):
        tower = order[lo:hi]  # bottom first
        atoms += [Atom("on-table", (tower[0],)), Atom("clear", (tower[-1],))]
        atoms += [Atom("on", (x, y)) for y, x in zip(tower, tower[1:], strict=False)]
    return State(frozenset(atoms), frozenset(Obj(b, "block") for b in order))


def reset(name: str, insts: list[str], rng: random.Random) -> tuple[State, Goal]:
    if name == "blocksworld":
        n = int(insts[0].removeprefix("blocks_"))
        s, g = configuration(n, rng), configuration(n, rng)
        goal = g.atoms_with("on")
    else:
        s = pd.log_starts(rng.choice(insts))[0]
        cities = sorted(s.objects_of_type("city"))
        at = [Atom("at", (x, rng.choice(cities)))
              for x in (pd.TRUCK, *sorted(s.objects_of_type("box")))]
        s = s.with_atoms(add=at, remove=s.atoms_with("at") - set(at))
        goal = [Atom("at", a.args) for a in s.atoms_with("dest")]
    return s, tuple(Literal(a) for a in sorted(goal, key=str))


def fewest(op: OperatorInstance, s: State) -> int:
    """Steps to the operator's end."""
    if op.spec.name in ("clear", "put_on"):
        below = {a.args[0]: a.args[1] for a in s.atoms_with("on")}
        above = {y: x for x, y in below.items()}
        held = next((a.args[0] for a in s.atoms_with("holding")), None)

        def over(x: str) -> list[str]:
            return [] if x not in above else [above[x], *over(above[x])]

        if op.spec.name == "clear":  # ends with the last block in the hand
            return 2 * len(over(op.args[0])) - 1 + (held is not None)
        x, y = op.args
        if held == x:
            return 1 if not over(y) else 2 * len(over(y)) + 3
        return 2 * len({*over(x), *over(y)}) + 2 + (held is not None)
    b = op.args[0]
    truck = next(a.args[1] for a in s.atoms_with("at") if a.args[0] == pd.TRUCK)
    docked = bool(s.atoms_with("docked"))
    pred = "at" if op.spec.name == "load" else "dest"
    other = any(a.args[0] != b for a in s.atoms_with("in"))  # to be unloaded first
    if truck == next(a.args[1] for a in s.atoms_with(pred) if a.args[0] == b):
        return (1 if docked else 2) + other
    return (4 if docked else 3) + other


class Task:
    """Problems of one test set; states are expanded when they are first visited."""

    def __init__(self, name: str, set_name: str) -> None:
        self.dom, self.insts = pd.DOMS[name], SETS[name][set_name]
        self.specs = {o.name: o for o in self.dom.operators}
        self._moves: dict[State, list[tuple[str, State]]] = {}

    def moves(self, s: State) -> list[tuple[str, State]]:
        if s not in self._moves:
            self._moves[s] = self.dom.successors(s)
        return self._moves[s]

    def next_operator(self, s: State, goal: Goal) -> OperatorInstance | None:
        """The first operator of the plan (each task has one method, so no search is needed)."""
        plan = ACHIEVE[self.dom.name](s, goal)
        return self.specs[plan[0][0]].instantiate(plan[0][1:]) if plan else None

    def end(self, op: OperatorInstance, s: State) -> str | None:
        if op.is_terminated(s, signature=self.dom.predicates):
            return DONE
        return None if op.precondition_holds(s, signature=self.dom.predicates) else FAILED

    def problem(self, rng: random.Random) -> tuple[State, Goal]:
        while True:
            s, goal = reset(self.dom.name, self.insts, rng)
            if self.next_operator(s, goal):
                return s, goal

    def plan(self, s: State, goal: Goal) -> list[int]:
        """The fewest steps of every operator of the plan (ties: the first action)."""
        out = []
        while op := self.next_operator(s, goal):
            n = fewest(op, s)
            out.append(n)
            while n:
                n -= 1
                s = next(t for _, t in self.moves(s)
                         if (self.end(op, t) == DONE if n == 0 else
                             self.end(op, t) is None and fewest(op, t) == n))
        return out


# ------------------------------------------------------------------ abstractions as functions
def ground(op: OperatorInstance, s: State, moves: list) -> tuple[Hashable, list[Hashable]]:
    return (str(op), s), [a for a, _ in moves]


def llm(name: str, cand: dict) -> Codes:
    phi, psi = ([compile_fn(f["code"]) for f in cand.get(k, [])] for k in ("phi", "psi"))

    def code(op: OperatorInstance, s: State, moves: list) -> tuple[Hashable, list[Hashable]]:
        v, b = pp.view(name, s), dict(zip(op.spec.roles, op.args, strict=True))
        acts = [Atom.parse(a) for a, _ in moves]
        acts = [{"name": a.pred, "args": list(a.args)} for a in acts]
        return (repr(tuple(f(v, b) for f in phi)),
                [repr((a["name"], *(g(v, b, a) for g in psi))) for a in acts])
    return code


def refined(name: str, op_name: str) -> Codes:
    """PDDL with refinement and pruning, as chosen by ``planning_eval``."""
    dom = pd.DOMS[name]
    saved = json.loads(place(name, ZERO_SHOT, f"{name}_{op_name}.json").read_text())
    pick = saved["methods"]["refined"]
    cols = {c.name: c.fn for c in pe.columns(dom, op_name, dom.sets["train"])[0]}

    def code(op: OperatorInstance, s: State, moves: list) -> tuple[Hashable, list[Hashable]]:
        b = dict(zip(op.spec.roles, op.args, strict=True))
        return (tuple(cols[n](s, b) for n in pick["phi"]),
                [tuple(cols[n](s, b, a) for n in pick["psi"])
                 for a in (Atom.parse(a) for a, _ in moves)])
    return code


def d2l(name: str, op_name: str, method: str) -> Codes:
    saved = json.loads(place(name, d2.D2L, f"{name}_{op_name}.json").read_text())
    feats = d2.parse(name, op_name, saved["methods"][method]["features"])
    enc = d2.encoder(name, op_name)
    infos: dict = {}

    def values(op: OperatorInstance, s: State) -> list[int]:
        static = frozenset(a for a in s.atoms if a.pred in enc.static)
        key = op.args, s.objects, static
        if key not in infos:  # as ``Encoder.states``
            info = enc.dc.InstanceInfo(enc.n_inst, enc.vocab)
            enc.n_inst += 1
            for o in s.objects:
                info.add_object(o.name)
            if len(enc.types) > 1:
                for o in s.objects:
                    if o.name != pd.TRUCK:
                        info.add_static_atom(f"t_{o.type}", [o.name])
            for r, a in zip(op.spec.roles, op.args, strict=True):
                info.add_static_atom(f"p_{r}", [a])
            for a in static:
                info.add_static_atom(a.pred, list(a.args))
            infos[key] = info, {}
        info, atoms = infos[key]
        row = []
        for a in s.atoms - static:
            if a not in atoms:
                atoms[a] = info.add_atom(a.pred, list(a.args))
            row.append(atoms[a])
        x = enc.dc.State(enc.n_state, info, row)
        enc.n_state += 1
        return [int(f.evaluate(x)) for f in feats]

    def code(op: OperatorInstance, s: State, moves: list) -> tuple[Hashable, list[Hashable]]:
        here = values(op, s)
        return (tuple(v != 0 for v in here),
                [(a.split("(")[0], *((v > u) - (v < u)
                                     for u, v in zip(here, values(op, t), strict=True)))
                 for a, t in moves])
    return code


def codes(name: str, op_name: str) -> dict[str, Codes]:
    out: dict[str, Codes] = {}
    picks = json.loads(place(name, LEARNED_Q, f"check_{name}_{op_name}.json").read_text())
    for i, d in enumerate(ht.runs(op_name)["named"]):
        want = picks[f"named {d.name}"]["sampled"]["candidate"]
        h = next(h for h in ht.allowed_first(d, op_name, set(ht.EXCLUDED))[1]
                 if ht.name(h) == want)
        out[f"haiku_{i}"] = llm(name, h["cand"])
    out["refined"] = refined(name, op_name)
    for m in D2L[name]:
        out[m] = d2l(name, op_name, m)
    out["none"] = ground
    return out


class Values:
    """Mean training Q-value of every abstract pair of one operator (learned from samples)."""

    def __init__(self, name: str, op_name: str, code: Codes) -> None:
        dom = pd.DOMS[name]
        data = pf.load(name, op_name, dom.sets["train"], pe.FIRST.get(name, lambda op: True))
        learned = sq.saved(name, op_name, data)
        first = np.searchsorted(data.row_m, np.arange(data.n + 1))
        got: dict[tuple, list[float]] = {}
        for m in np.flatnonzero(learned.keep):
            op, inst, i = data.members[m]
            s = reachable(dom, inst)[i]
            x, bs = code(op, s, dom.successors(s))
            for b, q in zip(bs, learned.q[first[m]:first[m + 1]].tolist(), strict=True):
                got.setdefault((x, b), []).append(q)
        self.code, self.q = code, {k: float(np.mean(v)) for k, v in got.items()}
        self.default = float(np.mean(list(self.q.values())))
        self.states = len({x for x, _ in self.q})


# ------------------------------------------------------------------ agents
class Table:
    """Q-values over one operator's abstract pairs, or, without ``v``, over the ground task."""

    def __init__(self, v: Values | None, mode: str) -> None:
        self.code = v.code if v else ground
        self.q = dict(v.q) if v and mode != "cold" else {}
        self.default = None if mode == "zero" else v.default if v else 0.0
        self.cache: dict = {}

    def pairs(self, op: OperatorInstance, s: State, moves: list) -> list[tuple]:
        if (op, s) not in self.cache:
            x, bs = self.code(op, s, moves)
            self.cache[op, s] = [(x, b) for b in bs]
        return self.cache[op, s]

    def value(self, op: OperatorInstance, s: State, moves: list) -> float:
        return max(self.q.get(p, self.default) for p in self.pairs(op, s, moves))

    def best(self, op: OperatorInstance, s: State, moves: list) -> list[int]:
        x = [self.q.get(p, self.default) for p in self.pairs(op, s, moves)]
        x = [None if q is None else round(q, 9) for q in x]
        top = max((q for q in x if q is not None), default=None)
        return [] if top is None else [r for r, q in enumerate(x) if q == top]

    def act(self, op: OperatorInstance, s: State, moves: list, rng: random.Random) -> int:
        ps = self.pairs(op, s, moves)
        if rng.random() < EPSILON:
            p = rng.choice(list(dict.fromkeys(ps)))
        else:
            top = max(self.q.get(k, self.default) for k in ps)
            p = rng.choice([k for k in dict.fromkeys(ps) if self.q.get(k, self.default) == top])
        return rng.choice([r for r, k in enumerate(ps) if k == p])

    def learn(self, p: tuple, target: float) -> None:
        old = self.q.get(p, self.default)
        self.q[p] = old + ALPHA * (target - old)


class Anything:
    def best(self, op: OperatorInstance, s: State, moves: list) -> list[int]:
        return list(range(len(moves)))


class Optimal:
    """Every operator in its fewest steps, ties at random. A reference, not an upper bound: a
    learner that breaks ties in the same helpful way every time can do better."""

    def __init__(self, task: Task) -> None:
        self.task = task

    def best(self, op: OperatorInstance, s: State, moves: list) -> list[int]:
        left = [{DONE: 0, FAILED: math.inf}[e] if (e := self.task.end(op, t)) else fewest(op, t)
                for _, t in moves]
        return [r for r, n in enumerate(left) if n == min(left)]


class Whole:
    """The whole task as one "operator", for the learner without operators."""

    def __init__(self, goal: Goal) -> None:
        self.goal = goal
        self.spec = type("Spec", (), {"name": "task"})

    def __hash__(self) -> int:
        return hash(self.goal)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Whole) and self.goal == other.goal

    def __str__(self) -> str:
        return " ".join(map(str, self.goal))


def enter(task: Task, s: State, goal: Goal, flat: bool):  # noqa: ANN201
    op = task.next_operator(s, goal)
    return Whole(goal) if flat and op else op


def end(task: Task, op, s: State) -> str | None:  # noqa: ANN001
    if isinstance(op, Whole):
        return None if task.next_operator(s, op.goal) else DONE
    return task.end(op, s)


def score(task: Task, agents: dict, starts: list, seed: int) -> dict[str, float]:
    out = []
    for k, (s, goal, plan) in enumerate(starts):
        rng, how, op = random.Random(1000 * seed + k), SLOW, None
        for _ in range(2 * sum(plan)):
            op = op or enter(task, s, goal, "task" in agents)
            moves = task.moves(s)
            rows = agents[op.spec.name].best(op, s, moves)
            if not rows:
                how = UNSEEN
                break
            s = moves[rng.choice(rows)][1]
            e = end(task, op, s)
            if e == FAILED:
                how = FAILED
                break
            if e == DONE:
                op = None
                if task.next_operator(s, goal) is None:
                    how = DONE
                    break
        out.append(how)
    return {h: out.count(h) / len(out) for h in (DONE, UNSEEN, FAILED, SLOW)}


def learn(task: Task, agents: dict, starts: list, seed: int) -> list[float]:
    """The greedy policy's success every EVERY steps of whole-task episodes."""
    rng, flat = random.Random(seed), "task" in agents
    out = [score(task, agents, starts, seed)[DONE]]
    (s, goal), op, left = task.problem(rng), None, HORIZON
    for step in range(1, STEPS + 1):
        op = op or enter(task, s, goal, flat)
        agent, moves = agents[op.spec.name], task.moves(s)
        r = agent.act(op, s, moves, rng)
        t = moves[r][1]
        e = end(task, op, t)
        agent.learn(agent.pairs(op, s, moves)[r], pd.STEP_REWARD + (
            TERMINAL_REWARD if e == DONE else -TERMINAL_REWARD if e == FAILED else
            GAMMA * agent.value(op, t, task.moves(t))))
        s, left = t, left - 1
        if e:
            op = None
        if e == FAILED or not left or (e == DONE and task.next_operator(s, goal) is None):
            (s, goal), op, left = task.problem(rng), None, HORIZON
        if step % EVERY == 0:
            out.append(score(task, agents, starts, seed)[DONE])
    return out


# ------------------------------------------------------------------ runs
VALUES: dict[tuple[str, str], Values]  # (method, operator); set before the fork, as is:
STARTS: dict[str, list]


def _job(j: tuple) -> tuple:
    method, name, t, mode, seed = j
    task = Task(name, t)
    ops = [o.name for o in task.dom.operators]
    if method == "random":
        agents: dict = dict.fromkeys(ops, Anything())
    elif method == "optimal":
        agents = dict.fromkeys(ops, Optimal(task))
    elif method == "flat":
        agents = {"task": Table(None, "cold")}
    else:
        agents = {op: Table(VALUES[method, op], mode) for op in ops}
    return j, (score if mode == "zero" else learn)(task, agents, STARTS[t], seed)


def draw(name: str, t: str) -> list[tuple[State, Goal, list[int]]]:
    task, rng = Task(name, t), random.Random(0)
    return [(s, goal, task.plan(s, goal)) for s, goal in
            (task.problem(rng) for _ in range(N_STARTS))]


def result_file(name: str) -> Path:
    return place(name, WHOLE_TASK, f"{name}.json")


def run(name: str, jobs: int) -> None:
    global VALUES, STARTS
    STARTS = {t: draw(name, t) for t in SETS[name]}
    VALUES = {(m, o.name): Values(name, o.name, c) for o in pd.DOMS[name].operators
              for m, c in codes(name, o.name).items()}
    f = result_file(name)
    res = json.loads(f.read_text()) if f.exists() else {"domain": name, "methods": {}}
    res |= {"steps": list(range(0, STEPS + 1, EVERY)),
            "tasks": {t: {"operators": float(np.mean([len(p) for *_, p in x])),
                          "steps": float(np.mean([sum(p) for *_, p in x])),
                          "longest": max(sum(p) for *_, p in x)} for t, x in STARTS.items()},
            "states": {f"{m} {o}": v.states for (m, o), v in VALUES.items()}}
    print(json.dumps(res["tasks"]), json.dumps(res["states"]), flush=True)
    names = ("random", "optimal", *dict.fromkeys(m for m, _ in VALUES), "flat")
    todo = [(n, name, t, mode, sd) for n in names for t in STARTS for sd in SEEDS
            for mode in (("zero",) if n in ("random", "optimal") else ("cold",) if n == "flat" else
                         ("zero", "warm"))
            if str(sd) not in res["methods"].get(n, {}).get(t, {}).get(mode, {})]
    todo.sort(key=lambda j: (j[3] != "zero", j[4]))
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for (n, _, t, mode, sd), r in pool.imap_unordered(_job, todo):
            res["methods"].setdefault(n, {}).setdefault(t, {}).setdefault(mode, {})[str(sd)] = r
            f.write_text(json.dumps(res))
            print(n, t, mode, sd, r if mode == "zero" else r[-1], flush=True)


# ------------------------------------------------------------------ checks and table
def _visited(name: str, t: str) -> Iterator[tuple[OperatorInstance, str, int]]:
    from .planning_starts import visits
    for inst in SETS[name][t]:
        yield from ((op, inst, i) for op, i in visits(name, inst, 1, 100))


def check(name: str) -> None:
    small = next(iter(SETS[name]))
    task, dom = Task(name, small), pd.DOMS[name]
    # the closed form against the exact solver, in every state of a few groundings
    n = 0
    for op, inst in {(op, inst) for op, inst, _ in _visited(name, small)}:
        live, beta, rows = solve(name, inst, op)
        where = {int(i): k for k, i in enumerate(live)}
        steps = np.full(len(live), np.inf)
        while True:
            new = np.array([1 + min(0 if beta[j] else steps[where[j]] if j in where else np.inf
                                    for _, j, _ in row) for row in rows])
            if (new == steps).all():
                break
            steps = new
        states = reachable(dom, inst)
        wrong = [i for i, k in where.items() if fewest(op, states[i]) != steps[k]]
        if wrong:
            raise ValueError(f"{op}: {len(wrong)} of {len(live)} states, first {states[wrong[0]]}")
        n += len(live)
        if n > 60_000:
            break
    print("fewest steps agree with the exact solver in", n, "states")
    planner, rng = dom.planner(), random.Random(2)
    for _ in range(300):
        s, goal = task.problem(rng)
        if str(planner.plan(s, goal)[0]) != str(task.next_operator(s, goal)):
            raise ValueError("the first operator differs from the HTN planner's")
    print("first operator agrees with the HTN planner in 300 problems")
    for o in dom.operators:
        f = place(name, FEW_SHOT, f"{name}_{o.name}.json")
        saved = json.loads(f.read_text())["methods"]
        for m, c in codes(name, o.name).items():
            old = saved[m.replace("haiku_", "haiku_named_")]
            print(o.name, m, "abstract states", Values(name, o.name, c).states, "saved",
                  next(iter(old.values()))["abstract_states"], flush=True)


LABELS = {"haiku": "Ours", "refined": "PDDL + refine + prune", "d2l_maxsat_k5": "D2L MaxSAT, K=5",
          "d2l_maxsat_k9": "D2L MaxSAT, K=9", "none": "No abstraction, with operators",
          "flat": "No abstraction, no operators", "random": "Random actions",
          "optimal": "Every operator in its fewest steps, ties at random"}


def table() -> str:
    lines = [__doc__.split("\n\n")[0], "", "Share of 100 problems done within twice the plan's "
             "steps, mean of five seeds (Ours: also of five proposal runs, the runs in brackets)."]
    for name in SETS:
        if not result_file(name).exists():
            continue
        d = json.loads(result_file(name).read_text())
        for t, k in d["tasks"].items():
            lines += ["", f"## {t}: {k['operators']:.1f} operators, {k['steps']:.0f} steps on "
                      f"average, {k['longest']} at most", "",
                      "| Method | Zero-shot | Unseen | Few-shot, 10k | Few-shot, 50k |",
                      "|---" * 5 + "|"]
            for m, label in LABELS.items():
                rs = [r[t] for n, r in d["methods"].items()
                      if (n.startswith("haiku") if m == "haiku" else n == m) and t in r]
                if not rs:
                    continue
                zero = [[np.mean([x[h] for x in r["zero"].values()]) for h in (DONE, UNSEEN)]
                        for r in rs if "zero" in r]
                few = [np.mean(list((r.get("warm") or r["cold"]).values()), 0)
                       for r in rs if "warm" in r or "cold" in r]
                at = [d["steps"].index(k) for k in (10_000, 50_000)]
                cells = [[z[i] for z in zero] for i in (0, 1)] + [[c[i] for c in few] for i in at]
                lines.append(f"| {label} | " + " | ".join(
                    "" if not c else f"{np.mean(c):.2f}" + (
                        " (" + " ".join(f"{v:.2f}" for v in c) + ")" if len(c) > 1 else "")
                    for c in cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    if argv[0] == "table":
        out = RESULTS / "studies/planning/whole_task_table.md"
        out.write_text(table())
        print(table())
    elif argv[0] == "check":
        check(argv[1])
    else:
        run(argv[1], int(argv[2]) if len(argv) > 2 else 4)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
