"""Policies and episodes of the current runs: seven domains, the same facts for every method, the
picks of ``results/studies/learning_rate/picks`` and the new test maps.

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=1 BOXWORLD_NEW=1
    python -m reprel.viz.current <domain> [jobs] [zero|warm|cold ...]

``zero``: Ours and the versions of D2L, compared with the saved zero-shot scores. ``warm``: the same
after 50,000 steps with the start and rate chosen on the validation maps (training values minus the
largest one, .01); its checkpoints are kept in ``curves/`` of the store, to be compared with the
runs up to 1M steps. ``cold``: no abstraction, compared with the saved curves. A score that differs
from the saved one stops the program. ``D2L_TAG`` names the solver's set of selections with
slack; the greedy ones are in ``d2l_greedy_slack2_tol`` (branch claude/project-thread-whdgno).
"""

from __future__ import annotations

import ast
import collections
import json
import logging
import multiprocessing as mp
import random
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np

STUDY = Path("results/studies/learning_rate")
sys.path.insert(0, str(STUDY))

import longer  # noqa: E402
import new_maps as nm  # noqa: E402

from reprel.rddl import bw_exact as bx  # noqa: E402
from reprel.rddl import grid_domains as gd  # noqa: E402
from reprel.rddl import grid_run as gr  # noqa: E402
from reprel.rddl import grid_task as gt  # noqa: E402
from reprel.rddl import same_d2l_slack as ss  # noqa: E402
from reprel.rddl import same_exact as se  # noqa: E402
from reprel.rddl import same_validate as sv  # noqa: E402

from . import record as rc  # noqa: E402

START, RATE, GROUND_RATE = "low", "0.01", "1"
STEPS = tuple(t for t in longer.LONG if t <= gr.STEPS)
MODES = ("zero", "warm", "cold")
NAMES: dict[str, str] = {}  # method as recorded -> name of its pick in the saved results
VALUES: dict[str, dict] = {}  # method -> operator -> training values
POLICIES: dict = {}  # method -> operator -> selection, the versions of D2L with slack
SLACK = {"d2l_slack": ss.HOME / ss.V, "d2l_greedy_slack": sv.HOME / "d2l_greedy_slack2_tol" / ss.V}
FEATURES: dict[str, dict] = {}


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


def with_slack(dom: str, op: str, home: Path, pick: str) -> dict:
    """The selection of a pick such as "k7+q" (features of size <= 7, rule "+q")."""
    k, plus, rule = pick.partition("+")
    found = json.loads((home / f"{dom}_{op}.json").read_text())
    found = ss.cheapest(found) if home == SLACK["d2l_slack"] else found
    return {**found[k], "rule": plus + rule}


def load(dom: str) -> None:
    llm, d2l = nm.setup(dom)
    p = json.loads((STUDY / "picks" / f"{dom}.json").read_text())
    for n, ops in llm.items():
        pick = p[f"held_{n}"]
        cs = {op: next(h for h in hs if sv.cid(h) == pick[op]) for op, hs in ops.items()}
        NAMES[f"llm_{n}"] = f"llm{n}:" + ",".join(pick.values())
        VALUES[f"llm_{n}"] = {op: nm.values(dom, op, "llm", c) for op, c in cs.items()}
        FEATURES[f"llm_{n}"] = {op: of_llm(c["cand"]) for op, c in cs.items()}
    cs = {op: d2l[op][c] for op, c in p["d2l-held"].items()}
    NAMES["d2l"] = ",".join(p["d2l-held"].values())
    for m, home in SLACK.items():
        NAMES[m] = json.loads((home / f"picks_{dom}.json").read_text())["held"]
        POLICIES[m] = {op: with_slack(dom, op, home, x)
                       for op, x in zip(cs, NAMES[m].split(","), strict=True)}
    for m, of in (("d2l", cs), *POLICIES.items()):
        VALUES[m] = {op: nm.values(dom, op, "d2l", c) for op, c in of.items()}
        FEATURES[m] = {op: of_d2l(c) for op, c in of.items()}
    NAMES["none"] = "ground"
    VALUES["none"] = {op: gt.Ground() for op in nm.TRAIN}
    FEATURES["none"] = {op: {"phi": ["ground state"], "psi": ["ground action"]}
                        for op in nm.TRAIN}


def agents_of(method: str, mode: str) -> dict:
    vs = VALUES[method]
    if mode == "cold":
        return {op: nm.base.Rate(v, GROUND_RATE, "scratch") for op, v in vs.items()}
    if mode == "warm":
        return {op: nm.base.Rate(v, RATE, START) for op, v in vs.items()}
    if method in SLACK:
        return {op: Slack(ss.Policy(nm.TRAIN[op], c, c["rule"]), vs[op])
                for op, c in POLICIES[method].items()}
    return {op: gt.Table(v, "zero") for op, v in vs.items()}


def saved(dom: str, method: str, t: str, mode: str, seed: int) -> tuple[int, object] | None:
    """The saved result and the measure it has: 0 the normal step limit, 1 twice the plan."""
    if mode == "zero" and method.startswith("llm"):
        f = json.loads((STUDY / "final" / f"{dom}.json").read_text())
        x = f[f"{NAMES[method]}|{t}|-|zero|{seed}"]
        return 0, x if dom in nm.EXACT else x[0]
    if mode == "zero":
        home = SLACK.get(method, sv.HOME / "d2l")
        return 1, json.loads((home / f"test_{dom}.json").read_text())[
            f"{NAMES[method]}|{t}|{seed}"]
    if mode == "cold":
        f = json.loads((STUDY / "ground_final" / f"{dom}.json").read_text())
        return 0, f[f"ground|{t}|{GROUND_RATE}|scratch|{seed}"]
    f = STUDY / "long_llm" / f"{dom}.json"  # not there before the runs up to 1M steps are in
    if method.startswith("llm") and f.exists():
        res = json.loads(f.read_text())
        x = res.get(f"{NAMES[method]}|{t}|{RATE}|{START}|{seed}")
        return x and (0, x[:len(STEPS)])
    return None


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
    return "nogood" if method in SLACK and d.seen else "unseen"


class Grids:
    """The five grid domains; the choices of ``new_maps.score``."""

    def __init__(self, dom: str, t: str) -> None:
        self.task = nm.base._task(dom, t)  # noqa: SLF001
        self.starts = [(self.task.enter(k, s), n) for k, s, n in nm.base.WORLD[t][1]]
        self.maps = {str(i): rc.layout_map(x[:1]) for i, x in enumerate(self.task.layouts)}

    def learn(self, agents: dict, seed: int, steps: tuple) -> list:
        return longer.learn(longer.Grid(self.task), agents, lambda: nm.score(
            self.task, agents, self.starts, (seed,))[gt.DONE], seed, steps)

    def play(self, agents: dict, method: str, mode: str, seed: int) -> tuple[list, list]:
        task, memo, out, shares = self.task, {}, [], []
        keep = set(rc.picked(len(self.starts)))
        for k, (node, n) in enumerate(self.starts):
            rng, how, steps, end = random.Random(1000 * seed + k), "slow", [], 0
            state = None
            for step in range(1, max(gt.HORIZON, 2 * n) + 1):
                op, m = node
                env = task.envs[op]
                if node not in memo:
                    i = env.members[m][0]
                    memo[node] = decide(env, m, agents[op], str(env.instances[i].op),
                                        str(task.layout[op][i])) if k in keep else (
                        None, agents[op].best(env, m), None)
                elif k in keep and memo[node][0] is None:
                    i = env.members[m][0]
                    memo[node] = decide(env, m, agents[op], str(env.instances[i].op),
                                        str(task.layout[op][i]))
                d, rows, q = memo[node]
                if not rows:
                    how, state = "unseen", env.members[m][1]
                    if k in keep:
                        how = stopped(d, method)
                        steps.append((d, -1, q))
                    break
                r = rng.choice(rows)
                if step <= gt.HORIZON:  # what is shown ends at the normal limit
                    steps += [(d, r, q)] if k in keep else []
                    state = env.rows(m)[r][2]
                node = task.step(node, r)[1]
                if node in (gt.DONE, gt.FAILED):
                    end = step if node == gt.DONE else 0
                    how = node if step <= gt.HORIZON else "slow"
                    break
            shares.append((0 < end <= gt.HORIZON, 0 < end <= 2 * n))
            if k in keep:
                out.append(rc.Episode(mode, seed, k, n, steps, how,
                                      tuple(sorted(map(str, state.atoms)))))
        return [round(float(x), 4) for x in np.mean(shares, 0)], out


class Exact:
    """Taxi and Box World; the choices of ``same_exact.success``."""

    def __init__(self, dom: str, t: str) -> None:
        self.dom, self.task = dom, nm.base.WORLD[t][0]
        self.maps, self._names = {}, {}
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
            name = self._names[key] = str(len(self._names))
            self.maps[name] = rc.layout_map([s]) | ({"size": self.size} if self.size else {})
        return self._names[key]

    def learn(self, agents: dict, seed: int, steps: tuple) -> list:
        return longer.learn(longer.Exact(self.task), agents, lambda: se.success(
            self.task, agents, random.Random(seed)), seed, steps)

    def play(self, agents: dict, method: str, mode: str, seed: int) -> tuple[list, list]:
        task, rng, out, ok, best = self.task, random.Random(seed), [], 0, {}
        keep = set(rc.picked(len(self.starts)))
        for k, i in enumerate(self.starts):
            first, how, steps, state = i, "slow", [], None
            for _ in range(task.horizon):
                op, m = task.at[i]
                env = task.env[op]
                if k in keep:
                    s = env.members[m][1]
                    d, rows, q = decide(env, m, agents[op], env.names[m][0], self.layout(s))
                else:
                    if i not in best:
                        best[i] = agents[op].best(env, m)
                    d, rows, q = None, best[i], None
                if not rows:
                    how, state = "unseen", env.members[m][1]
                    if k in keep:
                        how = stopped(d, method)
                        steps.append((d, -1, q))
                    break
                r = rng.choice(rows)
                steps += [(d, r, q)] if k in keep else []
                state = env.rows(m)[r][2]
                i = task.rows[i][r][0]
                if i in task.goal:
                    how, ok = "done", ok + 1
                    break
            if k in keep:
                out.append(rc.Episode(mode, seed, k, self.fewest.get(first), steps, how,
                                      tuple(sorted(map(str, state.atoms)))))
        return [ok / len(self.starts)] * 2, out


# ------------------------------------------------------------------------------------- the runs
def job(j: tuple) -> tuple:
    dom, method, t, mode, seed = j
    world = (Exact if dom in nm.EXACT else Grids)(dom, t)
    agents, curve = agents_of(method, mode), None
    if mode != "zero":
        curve = world.learn(agents, seed, STEPS if mode == "warm" else longer.OLD)
        rc.save({op: (a.q, getattr(a.v, "ids", None)) for op, a in agents.items()}, "current",
                "policies", dom, rc.slug(t, method, f"s{seed}") + ".pkl.gz")
    share, eps = world.play(agents, method, mode, seed)
    if curve and (curve[-1] if isinstance(curve[-1], list) else [curve[-1]] * 2) != share:
        raise ValueError(f"{j}: replayed {share}, scored {curve[-1]}")
    note, old = "", saved(dom, method, t, mode, seed)
    if old is None:
        note = "not checked"
    elif (curve or share[old[0]]) != old[1]:
        raise ValueError(f"{j}: {curve or share[old[0]]}, saved {old[1]}")
    return j, share, curve, eps, world.maps, note


def recordings(dom: str, jobs: int, todo: list[tuple], work: Callable = job) -> Iterator[tuple]:
    if jobs == 1:
        yield from map(work, todo)
        return
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        yield from pool.imap_unordered(work, todo)


def main(argv: list[str]) -> int:
    dom, jobs, modes = argv[0], int(argv[1]) if len(argv) > 1 else 4, argv[2:] or MODES
    load(dom)
    methods = {"zero": [m for m in NAMES if m != "none"], "cold": ["none"]}
    methods["warm"] = methods["zero"]
    for t in nm.TESTS[dom]:
        todo = [(dom, m, t, mode, s) for mode in modes for m in methods[mode] for s in gr.SEEDS
                if not (rc.STORE / "current/raw" / dom / (
                    rc.slug(t, m, mode) + ".pkl.gz")).exists()]
        if not todo:
            continue
        nm.base.world(dom, t)
        got: dict = {}
        for (_, m, _, mode, s), share, curve, eps, maps, note in recordings(dom, jobs, todo):
            r, seeds, curves = got.setdefault((m, mode), (rc.Recording(
                dom, t, m, FEATURES[m]), {}, {}))
            r.success.setdefault(mode, {})[s] = share
            seeds[s], curves[s] = (eps, maps), curve
            print(dom, t, m, mode, s, share, note or "as saved", flush=True)
            if len(seeds) == len(gr.SEEDS):
                merge(r, seeds)
                r.share_parts()
                rc.save(r, "current", "raw", dom, rc.slug(t, m, mode) + ".pkl.gz")
                if mode != "zero":
                    f = rc.STORE / "current/curves" / dom / (rc.slug(t, m, mode) + ".json")
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.write_text(json.dumps({"pick": NAMES[m], "curves": curves}))
                del got[m, mode]
        nm.base.WORLD.clear()
    return 0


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
