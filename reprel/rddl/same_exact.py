"""D2L and GRL on the shared facts (``same_facts``) in Taxi and Box World, and every method's score
on the whole task (results/studies/same_facts/PLAN.md). The counterpart of ``same_run``: the same
features, selection and networks, on the exact training models that ``same_planar`` shows the LLM.

    export PYTHONHASHSEED=0
    python -m reprel.rddl.same_exact d2l DOMAIN OP VERSION [seconds]   # features of size <= 8
    python -m reprel.rddl.same_exact grl DOMAIN OP VERSION [jobs]      # needs d2l's pool; 5 seeds
    python -m reprel.rddl.same_exact score DOMAIN VERSION SET [jobs] [all|tables|grl]

SET is a test set of ``taxi_generalize`` or ``bw_exact``, whose models must exist. The learners
are the grid domains' (``grid_task``). Among equal ground actions one is drawn at random, before
and after learning; the older ``taxi_overall`` and ``bw_overall`` take the first after learning.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import pickle
import random
import sys

import numpy as np

from reprel.core.state import State
from reprel.domains.boxworld import GEM
from reprel.domains.boxworld_planning import PICK_KEY, UNLOCK
from reprel.domains.taxi_planning import DROP, PICKUP

from . import bw_eval as be
from . import bw_overall as bo
from . import grid_domains as gd
from . import grid_methods as gm
from . import grid_run as gr
from . import grid_task as gt
from . import planning_grl as grl
from . import prompt_larger as pl
from . import same_facts as sf
from . import same_planar as sl
from . import same_prompt as sp
from . import same_run as sr
from . import taxi_exact as tx
from . import taxi_generalize as tg
from . import taxi_overall as to

MOVES = {"north": (-1, 0), "south": (1, 0), "west": (0, -1), "east": (0, 1)}
CONST = frozenset({"dir", "taxi", "agent", "colour", "color"})  # no type predicate for these
OPS = {"taxi": {"pickup": PICKUP, "drop": DROP},
       "boxworld": {"pick_key": PICK_KEY, "unlock": UNLOCK}}
SETS = {"taxi": ("five_2p", "four_open_3p", "six_open_2p", "six_walls_2p"),
        "boxworld": ("eight", "three", "four", "five", "ten", "twelve")}
RULES = ("", "-fewest")  # one training map size, so no share of new abstract states
N_STARTS = 400  # start states of the whole task that every method is scored on


def grid(dom: str) -> gd.Grid:
    names = tx.TaxiDomain.predicates if dom == "taxi" else be.SIG
    return gd.Grid(dom, names, frozenset({"wall"}), frozenset({"dir", "taxi"}), MOVES, OPS[dom],
                   lambda *_: [], (), lambda *_: 0, 50 if dom == "taxi" else be.MAX_STEPS)


class Facts(sf.Facts):
    """The facts of ``same_facts`` for the two domains; the gem is a predicate of its own."""

    def __init__(self, train: gm.Train, version: str) -> None:
        super().__init__(train, version)
        self.types = [t for t in self.types if t not in CONST]

    def of(self, env: Env, i: int, s: State) -> list:
        me = sl.AGENT[self.dom.name]
        out = []
        for a in s.atoms:
            hit = self._cache.get(a)
            if hit is None:
                tail = "".join(f"-{x}" for x in a.args if x in MOVES)
                hit = self._cache[a] = (("agent-" if me in a.args else "") + a.pred + tail,
                                        tuple(x for x in a.args if x != me and x not in MOVES))
            out.append(hit)
        if self.dom.name == "boxworld":
            out.append(("gem", (GEM,)))
        if self.version == "around":
            here, shut = blocked(self.dom.name, s)
            out += [("step", (x, y)) for _, c, x, y in self.pairs(env, i)
                    if c not in shut or c == here]
        return out


def blocked(dom: str, s: State) -> tuple:
    """(the agent's cell, cells that cannot be entered now), as ``same_planar.view``."""
    at = {a.args[0]: gd.cell(a.args[1]) for a in s.atoms_with("at")}
    here = at[sl.AGENT[dom]]
    if dom == "taxi":
        return here, set()
    colour = {a.args[0]: a.args[1] for a in s.atoms_with("color")}
    own = {colour.get(a.args[0]) for a in s.atoms_with("own")}
    shut = {at[a.args[0]] for a in s.atoms_with("locked") if a.args[0] in at}
    return here, shut | {at[x] for x in s.objects_of_type("lock")
                         if x in at and colour[x] not in own}


class Env(gd.Env):
    """The states of one operator in an exact model. ``names[m]`` is the member's (operator with its
    object, state of the model)."""

    Facts = Facts

    def __init__(self, dom: str, op: str, model, qs: dict, need: set | None = None,  # noqa: ANN001
                 more: bool = False) -> None:
        """``more``: a next state that is no member although the operator goes on there (it was seen
        but not kept) gets a number beyond the members and is listed in ``outside``."""
        self.dom, self.op, self.instances = grid(dom), op, []
        self.members, self._rows, self._index = [], [], {}
        self.names: list[tuple[str, int]] = []
        self.act_names: list[list[str]] = []
        self._r: list[list[float]] = []
        self.outside: list[tuple] = []
        where: dict = {}
        spec = OPS[dom][op]
        for key, oq in qs.items():
            if not key.startswith(op + "("):
                continue
            inst = spec.instantiate((key[key.index("(") + 1:-1],))
            for i in oq.states:
                if need is not None and (key, i) not in need:
                    continue
                s = model.states[i]
                same = (key, frozenset(o for o in s.objects if o.type != "dir"),
                        frozenset(s.atoms_with("wall")))
                if same not in where:
                    where[same] = len(self.instances)
                    self.instances.append(gd.Instance(str(len(where)), None, inst, (s,)))
                self._index[key, i] = len(self.members)
                self.members.append((where[same], s))
                self.names.append((key, i))
        sig = self.dom.predicates
        done: dict = {}
        for key, i in self.names:
            inst = self.instances[self.members[len(self._rows)][0]].op
            me, rows, names, rew = self.members[len(self._rows)][1], [], [], []
            for a, j, r, _ in model.moves[i]:
                t = model.states[j]
                if (key, j) not in done:
                    done[key, j] = inst.is_terminated(t, signature=sig)
                nxt = gd.SUCCESS if done[key, j] else self._index.get((key, j), gd.FAILURE)
                if more and nxt == gd.FAILURE and inst.precondition_holds(t, signature=sig):
                    nxt = len(self.names) + len(self.outside)
                    self._index[key, j] = nxt
                    self.outside.append((self.members[len(self._rows)][0], t, (key, j)))
                rows.append((act(dom, me, a), nxt, t))
                names.append(a)
                rew.append(r)
            self._rows.append(rows)
            self.act_names.append(names)
            self._r.append(rew)
        self.starts = list(range(len(self.members)))

    def reward(self, m: int, r: int) -> float:
        return self._r[m][r]

    def outcome(self, j: int) -> int:
        return j


def act(dom: str, s: State, a: str) -> gd.Act:
    b = gd.Atom.parse(a)
    if b.pred != "move":
        return gd.Act(b.pred, b.args)
    (r, c), (u, v) = blocked(dom, s)[0], gd.cell(b.args[0])
    return gd.Act("move", b.args, next(d for d, x in MOVES.items() if x == (u - r, v - c)))


def training(dom: str, op: str) -> gm.Train:
    """The rows and Q-values on which ``same_planar`` scores the LLM: every state with exact Q*, or
    with SAME_SAMPLED the kept states with learned ones (``same_sampled``)."""
    _, d = sl.data(dom, op)
    env = Env(dom, op, d["model"], d["q"], more=bool(tx.SUFFIX))
    q = np.array([d["q"][key].q[i][a] for (key, i), names in zip(env.names, env.act_names,
                                                                 strict=True) for a in names])
    train = gm.Train(env, q)
    for i, s, name in env.outside:  # after the training states, as ``grid_sampled.train`` has them
        env.members.append((i, s))
        env.names.append(name)
        env._rows.append([])  # noqa: SLF001
        env.act_names.append([])
        env._r.append([])  # noqa: SLF001
    return train


def use(version: str, kind: type = sf.Feature) -> None:
    sr.use(version, kind)
    gr.training = training


def llm_code(dom: str, cand: dict) -> gm.CodeFn:
    phis = [sp.compile_fn(f["code"]) for f in cand.get("phi", [])]
    psis = [sp.compile_fn(f["code"]) for f in cand.get("psi", [])]
    seen: dict = {}

    def view(s: State) -> sp.View:
        if s not in seen:
            seen[s] = sl.view(dom, s)
        return seen[s]

    def code(e: Env, m: int) -> gm.Code:
        s = e.members[m][1]
        v, p = view(s), next(iter(e.binding(m).values()))
        cells = sp._names(frozenset(sl.OLD[dom][0](s)["free"]))  # noqa: SLF001
        bs = []
        for a, (_, _, t) in zip(e.act_names[m], e.rows(m), strict=True):
            b = sp.Action(sp._rename(sl.OLD[dom][1](a), cells))  # noqa: SLF001
            b.after = view(t)
            bs.append(repr((b["name"], *(g(v, p, b) for g in psis))))
        return repr(tuple(f(v, p) for f in phis)), bs

    return code


# ------------------------------------------------------------------ the whole task
class Task:
    """A test set: every state that is not a goal, with the operator that the plan starts there."""

    def __init__(self, dom: str, name: str) -> None:
        self.dom = dom
        if dom == "taxi":
            for op in OPS[dom]:
                tg.ACTIONS_KEPT[op] = lambda a, p: True  # every legal action, as in training
            d = tg.test_rows("pickup", name)[1]
            model, whole = d["model"], tx.WholeTask()
            self.goal = {i for i, s in enumerate(model.states) if whole.is_terminated(s)}
            qs = {k: v for k, v in d["q"].items() if k != tx.TASK}
            key = {i: to.next_operator(s) for i, s in enumerate(model.states) if i not in self.goal}
            start, self.horizon = to.tf.is_start, to.tf.task_horizon(model)
        else:
            data = be.load(name)
            model, qs = data.model, data.q
            self.goal = set(np.flatnonzero(data.beta[f"task({GEM})"]).tolist())
            key = {i: bo.next_operator(model.states[i]) for i in qs[f"task({GEM})"].states}
            start, self.horizon = bo.is_start, bo.task_horizon(model)
        self.starts = [i for i in key if start(model.states[i])]
        need = set(key.items())
        self.env = {op: Env(dom, op, model, qs, {(k, i) for i, k in need}) for op in OPS[dom]}
        self.at = {i: (op, m) for op, e in self.env.items() for m, (_, i) in enumerate(e.names)}
        if self.at.keys() != key.keys():
            raise RuntimeError(f"{len(key) - len(self.at)} states have no operator to run")
        # (next state, reward, terminal), with the operator's own terminal reward
        self.rows = {}
        for i, (op, m) in self.at.items():
            e = self.env[op]
            self.rows[i] = []
            inst = e.instances[e.members[m][0]].op
            for r, (_, j, t) in enumerate(e.rows(m)):
                to_ = next(x for a, x, _, _ in model.moves[i] if a == e.act_names[m][r])
                broken = j != gd.SUCCESS and not inst.precondition_holds(
                    t, signature=e.dom.predicates)
                self.rows[i].append((to_, e.reward(m, r) + tx.TERMINAL_REWARD * (
                    (j == gd.SUCCESS) - broken), j == gd.SUCCESS or broken))


def success(task: Task, agents: dict, rng: random.Random) -> float:
    """Share of N_STARTS start states from which the greedy policy, with ties broken at random,
    completes the whole task."""
    n = min(N_STARTS, len(task.starts))
    ok = 0
    for k in np.random.default_rng(0).choice(len(task.starts), n, replace=False):
        i = task.starts[k]
        for _ in range(task.horizon):
            op, m = task.at[i]
            rows = agents[op].best(task.env[op], m)
            if not rows:  # zero-shot: an abstract state that training did not show
                break
            i = task.rows[i][rng.choice(rows)][0]
            if i in task.goal:
                ok += 1
                break
    return ok / n


def learn(task: Task, agents: dict, seed: int) -> list[float]:
    """Success before learning and every 5,000 steps of whole-task episodes."""
    rng = random.Random(seed)
    out, t = [success(task, agents, random.Random(seed))], 0
    while t < gr.STEPS:
        i = rng.choice(task.starts)
        for _ in range(task.horizon):
            op, m = task.at[i]
            env = task.env[op]
            r = agents[op].act(env, m, rng)
            j, rew, term = task.rows[i][r]
            if not term:
                op2, m2 = task.at[j]
                rew += gr.GAMMA * max(agents[op2].values(task.env[op2], m2))
            agents[op].learn(env, m, r, rew)
            t += 1
            if t % grl.REFIT == 0:
                for x in agents.values():
                    x.refit()
            if t % gr.EVERY == 0:
                out.append(success(task, agents, random.Random(seed)))
            if j in task.goal or t >= gr.STEPS:
                break
            i = j
    return out


TASK: Task
VALUES: dict = {}  # method -> operator -> its training values
NETS: dict = {}  # seed -> operator -> (inputs, network)


def _job(j: tuple[str, str, int]) -> tuple:
    m, mode, seed = j
    agents = ({op: gt.Net(*x, seed) for op, x in NETS[seed].items()} if m == "grl" else
              {op: gt.Table(v, mode) for op, v in VALUES[m].items()})
    return j, success(TASK, agents, random.Random(seed)) if mode == "zero" else learn(
        TASK, agents, seed)


def method_codes(dom: str, version: str, trains: dict, res: dict
                 ) -> dict[str, dict[str, gm.CodeFn]]:
    out: dict = {}
    files = {op: sr.d2l_file(version, dom, op) for op in OPS[dom]}
    d2l = {op: json.loads(f.read_text()) for op, f in files.items() if f.exists()}
    for kind in ("maxsat", "greedy"):
        if all("features" in d2l.get(op, {}).get(kind, {}) for op in OPS[dom]):
            out[kind] = {op: sr.d2l_code(trains[op], version, d2l[op][kind]["features"])
                         for op in OPS[dom]}
    for n, hist in sr.llm_runs(dom, list(OPS[dom]), version, res).items():
        for rule in RULES:
            out[f"llm{rule}_{n}"] = {
                op: llm_code(dom, min(h, key=lambda x: pl.RULES[rule](x["result"]))["cand"])  # noqa: B023
                for op, h in hist.items()}
    return out


def score(dom: str, version: str, name: str, jobs: int, part: str) -> None:
    """Every complete method on one test set; saved after each job."""
    global TASK
    use(version)
    trains = {op: training(dom, op) for op in OPS[dom]}
    TASK = Task(dom, name)
    f = sr.score_file(version, f"{dom}_{name}")
    res = json.loads(f.read_text()) if f.exists() else {}
    if part != "grl":
        for m, codes in method_codes(dom, version, trains, res).items():
            VALUES[m] = {op: gr.Values(trains[op], c) for op, c in codes.items()}
            res[f"{m}|train"] = {op: list(map(int, trains[op].score(c)))
                                 for op, c in codes.items()}
    methods = list(VALUES)
    if part != "tables" and all(sr.net_file(version, dom, op).exists() for op in OPS[dom]):
        use(version, sr.ForGRL)
        for op in OPS[dom]:
            inp, _ = sr._inputs(dom, op, version)  # noqa: SLF001
            for seed, p in pickle.loads(sr.net_file(version, dom, op).read_bytes())[1].items():  # noqa: S301
                net = grl.MLP(inp.size, np.random.default_rng(seed))
                net.p = p
                NETS.setdefault(seed, {})[op] = (inp, net)
        methods.append("grl")
    todo = [(m, mode, s) for mode in ("zero", "warm") for s in gr.SEEDS for m in methods
            if f"{m}|{mode}|{s}" not in res]
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for (m, mode, s), c in pool.imap_unordered(_job, todo):
            res[f"{m}|{mode}|{s}"] = c
            f.write_text(json.dumps(res))
            print(dom, name, version, m, mode, s, c if mode == "zero" else c[-1], flush=True)


def main(argv: list[str]) -> int:
    cmd, dom, *a = argv
    if cmd == "score":
        score(dom, a[0], a[1], int(a[2]) if len(a) > 2 else 4, a[3] if len(a) > 3 else "all")
        return 0
    op, version = a[:2]
    if cmd == "d2l":
        use(version)
        gr.select(dom, op, sr.K, float(a[2]) if len(a) > 2 else 600)
    elif cmd == "grl":
        use(version, sr.ForGRL)
        sr.train_nets(dom, op, version, int(a[2]) if len(a) > 2 else 5)
    else:
        raise SystemExit(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
