"""Policies and episodes of the current runs: seven domains, the same facts for every method, the
picks of ``results/studies/learning_rate/picks`` and the new test maps.

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=1 BOXWORLD_NEW=1
    python -m reprel.viz.current <domain> [jobs] [zero|warm|cold|long ...]

``zero``: Ours and the versions of D2L, compared with the saved zero-shot scores. ``warm``: the same
after 50,000 steps with the start and rate chosen on the validation maps (training values minus the
largest one, .01); its checkpoints are kept in ``curves/`` of the store, to be compared with the
runs up to 1M steps. ``cold``: no abstraction, compared with the saved curves. ``long`` (only when
named): the learners of ``fresh_long.py`` after 1M steps, read from its saved states in ``LEARNED``
and not trained again. A score that differs from the saved one stops the program. ``D2L_TAG``
names the solver's set of selections with slack; the greedy ones are in ``d2l_greedy_slack2_tol``
(branch claude/project-thread-whdgno).

``DISTANCE=around``: the distances around obstacles, a process of its own because the study's
modules hold one version. Its methods are named ``around_llm_0`` and so on, with the main picks of
``results/studies/learning_rate/loop_free`` (no loop from where the training plans begin). D2L's
selections are the first of the five runs in ``d2l_runs/around`` (Box World: its only one), read
from ``D2L_AROUND``, a copy of ``results/studies`` of branch claude/project-thread-whdgno.
"""

from __future__ import annotations

import ast
import collections
import functools
import json
import logging
import multiprocessing as mp
import os
import pickle
import random
import re
import sys
from pathlib import Path

import numpy as np

os.environ["WITH"] = "taxifuel"  # the studies leave Taxi with fuel out without it
STUDY = Path("results/studies/learning_rate")
FUEL = Path("results/studies/taxi_fuel")
sys.path.insert(0, str(STUDY))

import fresh_long as fl  # noqa: E402
import longer  # noqa: E402
import new_maps as nm  # noqa: E402

from reprel.rddl import bw_exact as bx  # noqa: E402
from reprel.rddl import grid_domains as gd  # noqa: E402
from reprel.rddl import grid_run as gr  # noqa: E402
from reprel.rddl import grid_task as gt  # noqa: E402
from reprel.rddl import same_d2l_slack as ss  # noqa: E402
from reprel.rddl import same_exact as se  # noqa: E402
from reprel.rddl import same_no_feedback as nf  # noqa: E402
from reprel.rddl import same_validate as sv  # noqa: E402

from . import record as rc  # noqa: E402

AROUND = os.environ.get("DISTANCE") == "around"
START, RATE, GROUND_RATE = "low", "0.01", "1"
STEPS = tuple(t for t in longer.LONG if t <= gr.STEPS)
MODES = ("zero", "warm", "cold")
NAMES: dict[str, str] = {}  # method as recorded -> name of its pick in the saved results
VALUES: dict[str, dict] = {}  # method -> operator -> training values
POLICIES: dict = {}  # method -> operator -> selection, the versions of D2L with slack
SLACK = {"d2l_slack": ("d2l_slack2_k7", "d2l_slack2"),
         "d2l_greedy_slack": ("d2l_greedy_slack2_tol",
                              "d2l_greedy_slack2")}  # the second: tolerance 0, Taxi with fuel
FEATURES: dict[str, dict] = {}
D2L_AROUND = Path(os.environ.get("D2L_AROUND", "results/studies"))
LEARNED = Path(os.environ.get("LEARNED", "temp/few_shot_state"))


# ------------------------------------------------------------------------------- the methods
class Slack(ss.Agent):
    """D2L with slack: a class is good or not; "+q" has the training values where none is good."""

    def __init__(self, p: ss.Policy, v: gr.Values) -> None:
        super().__init__(p)
        self.v = v

    def values(self, env: gd.Env, m: int) -> list:
        rows, x = set(self.p.best(env, m)), self.p.code(env, m)
        good = [(a, *(3 * int(z) + s + 1 for z, s in zip(x[0], ch, strict=True))) in self.p.good
                for a, *ch in x[1]]
        if any(good) or not rows:
            return ["good" if g else "not good" for g in good]
        return [self.v.q0[p] if p < self.v.seen else None for p in self.v.pairs(env, m)]


def of_llm(cand: dict) -> dict:
    out = {k: [f["name"] for f in cand.get(k, [])] for k in ("phi", "psi")}
    return {"phi": out["phi"], "psi": ["name", *out["psi"]], "code": {
        k: {f["name"]: f["code"].strip() for f in cand.get(k, [])} for k in ("phi", "psi")}}


def of_d2l(c: dict) -> dict:
    return {"phi": c["features"], "psi": ["name", "sign of each change"]}


def home(dom: str, method: str) -> Path:
    """The folder of a version of D2L; the solver's longer runs where they are scored."""
    if method == "d2l":
        return sv.HOME / "d2l"
    return next(h for x in SLACK[method] if (h := sv.HOME / x / ss.V) and (
        h / f"fresh_{dom}.json").exists())


@functools.cache
def scores(dom: str, method: str) -> dict:
    """The saved zero-shot scores on the final maps."""
    if method.startswith("around_d2l"):
        f = D2L_AROUND / f"d2l_runs/around/test_{dom}.json"
        if dom in nm.EXACT:
            kind = "d2l_greedy_slack2_tol/around" if method in POLICIES else "d2l_around"
            f = D2L_AROUND / "validation" / kind / f"fresh_{dom}.json"
        return json.loads(f.read_text())
    if dom == "taxifuel" and method.startswith("llm"):  # in the form of the other domains
        out = {}
        for name in nf.TESTS[dom]:
            f = FUEL / "fixed_prompt_scores" / f"test_{rc.slug(name.removesuffix(' fresh'))}.json"
            for k, (done, twice) in json.loads(f.read_text().replace("NaN", "null")).items():
                run, seed = k[1:].split("|")
                key = f"{NAMES[f'llm_{run}']}|{name}|{seed}"
                out[key], out[key + "|twice"] = done, twice
        return out
    f = nf.HOME / "test" / f"{dom}.json" if method.startswith("llm") else (
        home(dom, method) / f"fresh_{dom}.json")
    return json.loads(f.read_text())


def with_slack(dom: str, op: str, method: str, pick: str) -> dict:
    """The selection of a pick such as "k7+q" (features of size <= 7, rule "+q")."""
    k, plus, rule = pick.partition("+")
    found = json.loads((home(dom, method) / f"{dom}_{op}.json").read_text())
    found = ss.cheapest(found) if method == "d2l_slack" else found
    return {**found[k], "rule": plus + rule}


def fuel_picks() -> tuple[dict, dict]:
    """Run -> operator -> [the pick], and the picks' names, by the rule of ``test_ours.py`` (the
    runs with the corrected prompt)."""
    nf.sr.use("through")
    os.environ["SET"] = "fixed_prompt"
    sys.path.insert(0, str(FUEL))
    import test_ours
    nm.TRAIN.update({op: gr.training("taxifuel", op) for op in gt.OPS["taxifuel"]})
    llm = {n: {op: [test_ours.pick(op, n)] for op in gt.OPS["taxifuel"]} for n in range(5)}
    return llm, {f"held_{n}": {op: sv.cid(hs[0]) for op, hs in ops.items()}
                 for n, ops in llm.items()}


def load_around(dom: str) -> None:
    """The main picks of Ours for "around", as ``fresh_long.load_around`` has them."""
    import loop_free as lf
    lf.use("around", dom)
    nm.sd.candidates = lambda _: {}
    nm.setup(dom)
    picks = json.loads((lf.OUT / f"picks_{dom}_around_plans.json").read_text())["picks"]
    for n, pick in picks.items():
        hs = {op: {sv.cid(h): h for h in lf.history(dom, op, int(n))} for op in pick}
        m = f"around_llm_{n}"
        NAMES[m] = f"{n}:" + ",".join(f"{op}={c}" for op, c in pick.items())
        VALUES[m] = {op: nm.values(dom, op, "llm", hs[op][c]) for op, c in pick.items()}
        FEATURES[m] = {op: of_llm(hs[op][c]["cand"]) for op, c in pick.items()}
    for m, found in d2l_around(dom).items():
        VALUES[m] = {op: nm.values(dom, op, "d2l", c) for op, c in found.items()}
        FEATURES[m] = {op: of_d2l(c) for op, c in found.items()}


def d2l_around(dom: str) -> dict[str, dict]:
    """Method -> operator -> selection, greedy without and with slack."""
    def read(f: str) -> dict:
        return json.loads((D2L_AROUND / f).read_text())

    out: dict = {}
    for m, kind in (("around_d2l", "d2l"), ("around_d2l_greedy_slack", "slack")):
        if dom in nm.EXACT:
            home = "validation/" + ("d2l_around" if kind == "d2l" else
                                    "d2l_greedy_slack2_tol/around")
            NAMES[m] = next(iter(read(f"{home}/fresh_{dom}.json"))).split("|")[0]
            pick = dict(zip(nf.OPS[dom], NAMES[m].split(","), strict=True))
            of = {op: read(f"{home}/{dom}_{op}.json") for op in pick}
        else:
            NAMES[m] = f"{kind}_run0"
            pick = read(f"d2l_runs/around/picks_{dom}.json")[NAMES[m]]
            of = {op: read(f"d2l_runs/around/select/{dom}_{op}_run0.json")[kind] for op in pick}
        out[m] = {op: of[op][k if k in of[op] else k.removesuffix("+q")] for op, k in pick.items()}
        if kind == "slack":
            out[m] = {op: x | {"rule": "+q" if pick[op].endswith("+q") else ""}
                      for op, x in out[m].items()}
            POLICIES[m] = out[m]
    return out


def check_around(dom: str, method: str, t: str, shares: dict) -> None:
    """The saved scores of "around" are sums over the seeds, per map: [solved, within twice the
    plan (not in Box World), ..., episodes]."""
    f = STUDY / "loop_free" / f"final_{dom}_around.json"
    x = json.loads(f.read_text())[f"{NAMES[method]}|{t}"]
    for i, k in enumerate(sorted(shares[0])):
        for j in range(1 if dom in nm.EXACT else 2):
            mine, want = np.mean([s[k][j] for s in shares.values()]), x[i][j] / x[i][-1]
            if abs(mine - want) > 2e-4:
                raise ValueError(f"{t} {method} map {k}: {mine}, saved {want}")


def load(dom: str) -> None:
    if AROUND:
        load_around(dom)
        return
    if dom == "taxifuel":
        (llm, p), d2l = fuel_picks(), {}
    else:
        llm, d2l = nm.setup(dom)
        p = json.loads((STUDY / "picks" / f"{dom}.json").read_text())
    for n, ops in llm.items():
        pick = p[f"held_{n}"]
        cs = {op: next(h for h in hs if sv.cid(h) == pick[op]) for op, hs in ops.items()}
        NAMES[f"llm_{n}"] = f"feedback{n}:" + ",".join(pick.values())
        VALUES[f"llm_{n}"] = {op: nm.values(dom, op, "llm", c) for op, c in cs.items()}
        FEATURES[f"llm_{n}"] = {op: of_llm(c["cand"]) for op, c in cs.items()}
    found = {}
    if d2l:
        NAMES["d2l"] = next(iter(scores(dom, "d2l"))).split("|")[0]
        found["d2l"] = {op: d2l[op][c] for op, c in zip(
            nf.OPS[dom], NAMES["d2l"].split(","), strict=True)}
    for m in SLACK if d2l else ("d2l_greedy_slack",):  # the others are not scored with fuel
        NAMES[m] = next(iter(scores(dom, m))).split("|")[0]
        POLICIES[m] = {op: with_slack(dom, op, m, x)
                       for op, x in zip(nf.OPS[dom], NAMES[m].split(","), strict=True)}
    for m, of in (found | POLICIES).items():
        VALUES[m] = {op: nm.values(dom, op, "d2l", c) for op, c in of.items()}
        FEATURES[m] = {op: of_d2l(c) for op, c in of.items()}
    NAMES["none"] = "ground"
    ground = gt.Ground if dom in nm.EXACT else longer.Ground
    VALUES["none"] = {op: ground() for op in nm.TRAIN}
    FEATURES["none"] = {op: {"phi": ["ground state"], "psi": ["ground action"]}
                        for op in nm.TRAIN}


def learned(dom: str, method: str, t: str, seed: int) -> tuple[dict, list]:
    """The agents of ``fresh_long.py`` after its last step, and their scores at its checkpoints."""
    n, ids = method[-1], [x.split("=")[-1] for x in NAMES[method].split(":")[1].split(",")]
    maps = t if dom in nm.EXACT else f"{t}#{seed}"
    key = dom, f"llm{n}:" + ",".join(ids), maps, RATE, START, seed
    f = LEARNED / ("fresh_llm-around" if AROUND else "fresh_llm") / nm._state("", key).name  # noqa: SLF001
    x = pickle.loads(f.read_bytes())  # noqa: S301 - written by longer.learn
    if x["at"][0] != longer.LONG[-1] or len(x["out"]) != len(longer.LONG):
        raise ValueError(f"{f} stopped at {x['at']}")
    agents = agents_of(method, "warm")
    for op, (q, count, pairs) in x["agents"].items():
        v = agents[op].v
        if list(pairs)[:v.seen] != list(v.ids)[:v.seen]:
            raise ValueError(f"{f}: other training pairs in {op}")
        agents[op].q, agents[op].n, v.ids = q, count, pairs
        v._pairs = {}  # noqa: SLF001
    return agents, x["out"]


def agents_of(method: str, mode: str) -> dict:
    vs = VALUES[method]
    if mode == "cold":
        return {op: nm.base.Rate(v, GROUND_RATE, "scratch") for op, v in vs.items()}
    if mode == "warm":
        return {op: nm.base.Rate(v, RATE, START) for op, v in vs.items()}
    if method in POLICIES:
        return {op: Slack(ss.Policy(nm.TRAIN[op], c, c["rule"]), vs[op])
                for op, c in POLICIES[method].items()}
    return {op: gt.Table(v, "zero") for op, v in vs.items()}


def saved(dom: str, method: str, t: str, seed: int, k: int) -> list[float]:
    """[success within the normal step limit, within twice the plan's steps] on map ``k``."""
    res, key = scores(dom, method), f"{NAMES[method]}|{t}|{seed}"
    return [res[key]] * 2 if dom in nm.EXACT else [res[key][k], res[key + "|twice"][k]]


# ------------------------------------------------------------------------------- the episodes
def parts(v: object) -> tuple[str, ...]:
    """The values of an abstract state or action (proposed code returns the repr of a tuple)."""
    if isinstance(v, str):
        try:
            v = ast.literal_eval(v)
        except (ValueError, SyntaxError):  # a set inside
            v = eval(v, {"__builtins__": {}, "frozenset": frozenset, "set": set})  # noqa: S307
    return tuple(rc.text(x) for x in v) if isinstance(v, tuple) else (rc.text(v),)


def text_q(q: list) -> list:
    return [x if x is None or isinstance(x, str) else round(float(x), 3) for x in q]


def decide(env: gd.Env, m: int, agent: gt.Table, name: str, layout: str) -> tuple:
    """(decision, rows to choose from, the value of every row)"""
    v = agent.v
    acts = [str(a) for a, *_ in env.rows(m)]
    if isinstance(v, gt.Ground):
        x, bs, known = None, [(a,) for a in acts], [True] * len(acts)
    else:
        x, bs = v.code(env, m)
        x, bs = parts(x), [parts(b) for b in bs]
        known = [p < v.seen for p in v.pairs(env, m)]
    atoms = tuple(sorted(map(str, env.members[m][1].atoms)))
    d = rc.Decision(name, layout, atoms, x, any(known), tuple(zip(acts, bs, known, strict=True)))
    return d, agent.best(env, m), text_q(agent.values(env, m))


def stopped(d: rc.Decision, method: str) -> str:
    return "nogood" if method in POLICIES and d.seen else "unseen"


def rows_of(method: str, agents: dict, env: gd.Env, m: int, keep: bool, name: str, layout: str,
            memo: dict) -> tuple:
    """``decide``, which is left out for a start that is not kept."""
    if m not in memo or (keep and memo[m][0] is None):
        agent = agents[env.op]
        memo[m] = decide(env, m, agent, name, layout) if keep else (None, agent.best(env, m), None)
    return memo[m]


class Grids:
    """Maps of a grid domain: all of a set, or one group of 8 (``fresh_long``)."""

    def __init__(self, dom: str, t: str, group: int | None) -> None:
        of = fl.groups(dom, t)
        if group is None:
            self.task, starts = gt.Task(dom, t), gt.saved_starts(dom, t)
            self.ids = list(range(len(of)))
        else:
            self.task, starts = fl.grid(dom, t, group)
            self.ids = [k for k, g in enumerate(of) if g == group]
        self.starts = [(self.task.enter(k, s), n, k) for k, s, n in starts]
        self.maps = {str(self.ids[i]): rc.layout_map(x[:1])
                     for i, x in enumerate(self.task.layouts)}
        self.keep = set()  # the first starts of two maps per group
        for g in range(fl.GROUPS) if group is None else (group,):
            mine = [i for i, (_, _, k) in enumerate(self.starts) if of[self.ids[k]] == g]
            self.keep |= {mine[0], mine[len(mine) // 2]}

    def learn(self, agents: dict, seed: int, steps: tuple) -> list:
        starts = [(node, n) for node, n, _ in self.starts]
        return longer.learn(longer.Grid(self.task), agents, lambda: nm.score(
            self.task, agents, starts, (seed,))[gt.DONE], seed, steps)

    def play(self, agents: dict, method: str, mode: str, seed: int) -> tuple[dict, list]:
        """Map -> the share of its starts, and the episodes. Ties are broken as in the saved scores:
        by the start's number on its map, and after learning (and for Ours with "around") by its
        number in the group."""
        task, memo, out, shares = self.task, collections.defaultdict(dict), [], {}
        for i, (node, n, k) in enumerate(self.starts):
            mine = shares.setdefault(self.ids[k], [])
            rng = random.Random(1000 * seed + (
                len(mine) if mode == "zero" and not method.startswith("around_llm") else i))
            how, steps, end, state, keep = "slow", [], 0, None, i in self.keep
            for step in range(1, max(task.limit, 2 * n) + 1):
                op, m = node
                env = task.envs[op]
                j = env.members[m][0]
                d, rows, q = rows_of(method, agents, env, m, keep, str(env.instances[j].op),
                                     str(self.ids[task.layout[op][j]]), memo[op])
                if not rows:
                    how, state = "unseen", env.members[m][1]
                    if keep:
                        how = stopped(d, method)
                        steps.append((d, -1, q))
                    break
                r = rng.choice(rows)
                if step <= task.limit:  # what is shown ends at the normal limit
                    steps += [(d, r, q)] if keep else []
                    state = env.rows(m)[r][2]
                node = task.step(node, r)[1]
                if node in (gt.DONE, gt.FAILED):
                    end = step if node == gt.DONE else 0
                    how = node if step <= task.limit else "slow"
                    break
            mine.append((0 < end <= task.limit, 0 < end <= 2 * n))
            if keep:
                first = self.ids[k] * 100 + len(mine)
                out.append(rc.Episode(mode, seed if mode == "zero" else 0, first, n, steps, how,
                                      tuple(sorted(map(str, state.atoms)))))
        return {k: [round(float(x), 4) for x in np.mean(v, 0)] for k, v in shares.items()}, out


class Exact:
    """One map of Taxi or Box World; the choices of ``same_exact.success``. One start is kept."""

    def __init__(self, dom: str, t: str) -> None:
        self.dom, self.task = dom, se.Task(dom, t)
        self.maps, self._names = {}, {}
        self.k = int(re.search(r"\d+$", t).group())
        self.size = bx.LAYOUTS[bx.SETS[t][0]][1] if dom == "boxworld" else 0
        n = min(se.N_STARTS, len(self.task.starts))
        self.starts = [self.task.starts[k] for k in np.random.default_rng(0).choice(
            len(self.task.starts), n, replace=False)]
        self.fewest = self._fewest()

    def _fewest(self) -> dict[int, int]:
        back = collections.defaultdict(list)
        for i, rows in self.task.rows.items():
            for j, *_ in rows:
                back[j].append(i)
        dist, todo = dict.fromkeys(self.task.goal, 0), collections.deque(self.task.goal)
        while todo:
            j = todo.popleft()
            for i in back[j]:
                if i not in dist:
                    dist[i] = dist[j] + 1
                    todo.append(i)
        return dist

    def layout(self, s: object) -> str:
        key = tuple(sorted(o.name for o in s.objects if o.name.startswith("l_"))), tuple(
            sorted(map(str, s.atoms_with("wall")))), tuple(sorted(map(str, s.objects)))
        if key not in self._names:
            name = self._names[key] = f"{self.k}_{len(self._names)}"
            self.maps[name] = rc.layout_map([s]) | ({"size": self.size} if self.size else {})
        return self._names[key]

    def learn(self, agents: dict, seed: int, steps: tuple) -> list:
        return longer.learn(longer.Exact(self.task), agents, lambda: se.success(
            self.task, agents, random.Random(seed)), seed, steps)

    def play(self, agents: dict, method: str, mode: str, seed: int) -> tuple[dict, list]:
        task, rng, out, ok = self.task, random.Random(seed), [], 0
        memo: dict = collections.defaultdict(dict)
        for n, i in enumerate(self.starts):
            first, how, steps, state, keep = i, "slow", [], None, n == 0
            for _ in range(task.horizon):
                op, m = task.at[i]
                env = task.env[op]
                s = env.members[m][1]
                d, rows, q = rows_of(method, agents, env, m, keep, env.names[m][0],
                                     self.layout(s) if keep else "", memo[op])
                if not rows:
                    how, state = "unseen", s
                    if keep:
                        how = stopped(d, method)
                        steps.append((d, -1, q))
                    break
                r = rng.choice(rows)
                steps += [(d, r, q)] if keep else []
                state = env.rows(m)[r][2]
                i = task.rows[i][r][0]
                if i in task.goal:
                    how, ok = "done", ok + 1
                    break
            if keep:
                out.append(rc.Episode(mode, seed if mode == "zero" else 0, self.k,
                                      self.fewest.get(first), steps, how,
                                      tuple(sorted(map(str, state.atoms)))))
        return {self.k: [ok / len(self.starts)] * 2}, out


# ------------------------------------------------------------------------------------- the runs
def sets(dom: str) -> dict[str, list[str]]:
    """Name of the set -> its maps, one by one in Taxi and Box World."""
    out: dict[str, list[str]] = {}
    for t in nf.TESTS[dom]:
        out.setdefault(re.sub(r"[ _]h?\d+$", "", t) if dom in nm.EXACT else t, []).append(t)
    only = os.environ.get("VIZ_SETS")  # such as "three fresh,four fresh"
    return {k: x for k, x in out.items() if not only or k in only.split(",")}


def jobs_of(dom: str, name: str, modes: tuple) -> list[tuple]:
    """(domain, set, maps, group, methods, modes). Zero-shot in the grid domains: one job per method
    and all maps of the set. After learning: per method and group. Taxi and Box World: per map."""
    methods = {m: [x for x in NAMES if (x == "none") == (m == "cold") and (
        m != "long" or "llm_" in x)] for m in modes}
    if dom in nm.EXACT:
        return [(dom, name, t, None, [(m, x) for x, ms in methods.items() for m in ms])
                for t in sets(dom)[name][:rc.EPISODES]]
    return [(dom, name, name, g, [(m, x)]) for x, ms in methods.items() for m in ms
            for g in ((None,) if x == "zero" else range(fl.GROUPS))]


def part(j: tuple, m: str, mode: str) -> Path:
    return rc.STORE / "final/parts" / j[0] / (
        rc.slug(j[2], str(j[3]), m, mode).replace(" ", "_") + ".pkl.gz")


def job(j: tuple) -> str:
    dom, _, t, group, cases = j
    cases = [c for c in cases if not part(j, *c).exists()]
    if not cases:
        return f"{j[:4]} there"
    exact, line = dom in nm.EXACT, []
    world = Exact(dom, t) if exact else Grids(dom, t, group)
    for method, mode in cases:
        got: dict = {"shares": {}, "curve": None, "episodes": []}
        if mode == "zero":
            for s in gr.SEEDS:
                share, eps = world.play(agents_of(method, mode), method, mode, s)
                for k, x in () if method.startswith("around_llm") else share.items():
                    if x[0 if exact else slice(None)] != (y := saved(dom, method, t, s, k))[
                            0 if exact else slice(None)]:
                        raise ValueError(f"{t} {method} seed {s} map {k}: {x}, saved {y}")
                got["shares"][s], got["episodes"] = share, got["episodes"] + eps
            if method.startswith("around_llm"):
                check_around(dom, method, t, got["shares"])
        else:
            seed = world.k % fl.GROUPS if exact else group
            if mode == "long":
                agents, curve = learned(dom, method, t, seed)
            else:
                agents = agents_of(method, mode)
                curve = world.learn(agents, seed, STEPS)
            got["curve"] = curve
            got["shares"][0], got["episodes"] = world.play(agents, method, mode, seed)
            mean = np.mean(list(got["shares"][0].values()), 0)
            if abs(np.atleast_1d(curve[-1])[0] - mean[0]) > 2e-4:
                raise ValueError(f"{j} {method}: replayed {mean}, scored {curve[-1]}")
        got["maps"] = dict(world.maps)
        f = part(j, method, mode)
        rc.save(got, *f.relative_to(rc.STORE).parts)
        mean = np.mean([list(x.values()) for x in got["shares"].values()], (0, 1))
        line.append(f"{method} {mode} {mean.round(3)}")
        if not exact:
            world = None  # one case per job
    return f"{dom} {t} {group} " + ", ".join(line)


def main(argv: list[str]) -> int:
    dom, jobs, modes = argv[0], int(argv[1]) if len(argv) > 1 else 4, tuple(argv[2:]) or MODES
    load(dom)
    if dom not in nm.EXACT:
        for t in sets(dom):
            gt.saved_starts(dom, t)  # written once, before the fork
    todo = {name: jobs_of(dom, name, modes) for name in sets(dom)}
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for line in pool.imap_unordered(job, [j for x in todo.values() for j in x]):
            print(line, flush=True)
    for name, js in todo.items():
        for m, mode in dict.fromkeys(c for j in js for c in j[4]):
            join(dom, name, m, mode, [part(j, m, mode) for j in js if (m, mode) in j[4]])
    return 0


def join(dom: str, name: str, method: str, mode: str, files: list[Path]) -> None:
    """The recording of one method on one set from its parts."""
    r, parts_ = rc.Recording(dom, name, method, FEATURES[method]), [rc.load(f) for f in files]
    if mode == "zero" and dom in nm.EXACT and method.startswith("around_llm"):
        # the same, saved as a mean over the seeds
        x = json.loads((STUDY / "loop_free" / f"final_{dom}_around.json").read_text())
        mean = float(np.mean([x[f"{NAMES[method]}|{t}"][0][0] for t in sets(dom)[name]]))
        r.success[mode] = {s: [mean] * 2 for s in gr.SEEDS}
    elif mode == "zero" and dom in nm.EXACT:  # the saved scores also have the maps not replayed
        r.success[mode] = {s: list(np.mean([saved(dom, method, t, s, 0) for t in sets(dom)[name]],
                                           0)) for s in gr.SEEDS}
    else:
        r.success[mode] = {s: list(np.mean([x for p in parts_ for x in p["shares"][s].values()], 0))
                           for s in parts_[0]["shares"]}
    if dom in nm.EXACT:
        merge(r, {i: (p["episodes"], p["maps"]) for i, p in enumerate(parts_)})
    else:
        for p in parts_:
            r.maps |= p["maps"]
            r.episodes += p["episodes"]
    r.share_parts()
    rc.save(r, "final", "raw", dom, rc.slug(name, method, mode) + ".pkl.gz")
    if mode != "zero":
        f = rc.STORE / "final/curves" / dom / (rc.slug(name, method, mode) + ".json")
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"pick": NAMES[method], "curves": [p["curve"] for p in parts_]}))


def merge(r: rc.Recording, seeds: dict) -> None:
    """The jobs number the layouts of Taxi and Box World as they meet them."""
    known: dict[str, str] = {}
    for s in sorted(seeds):
        eps, maps = seeds[s]
        new = {}
        for name, x in maps.items():
            text = json.dumps([x, name if r.domain not in nm.EXACT else ""], sort_keys=True)
            if r.domain in nm.EXACT:  # the walls are atoms, not in the map
                walls = next((sorted(a for a in d.atoms if a.startswith("wall")) for e in eps
                              for d, _, _ in e.steps if d.layout == name), [])
                text += json.dumps(walls)
            new[name] = known.setdefault(text, str(len(known)))
            r.maps[new[name]] = x
        for e in eps:
            e.steps = [(rc.Decision(d.operator, new[d.layout], d.atoms, d.abstract, d.seen,
                                    d.actions), a, q) for d, a, q in e.steps]
        r.episodes += eps


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    raise SystemExit(main(sys.argv[1:]))
