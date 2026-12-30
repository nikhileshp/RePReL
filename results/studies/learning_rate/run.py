"""Few-shot with other learning rates (PLAN.md). No LLM call.

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 PYTHONPATH=. OMP_NUM_THREADS=1
    python results/studies/learning_rate/run.py choose DOMAIN [jobs]          # not on test maps
    python results/studies/learning_rate/run.py test DOMAIN SETTING [jobs]    # usual test maps
    python results/studies/learning_rate/run.py check DOMAIN [jobs]           # 0.1 = the saved curves?

Needs the code of branch claude/project-thread-u6f9u9 (its validation maps). Results are saved after
each job, method|run|maps|setting|start|seed -> the curve; start is ``warm`` or ``scratch``.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import random
import sys
from pathlib import Path

from reprel.rddl import grid_domains as gd
from reprel.rddl import grid_run as gr
from reprel.rddl import grid_task as gt
from reprel.rddl import prompt_larger as pl
from reprel.rddl import same_exact as se
from reprel.rddl import same_planar as sl
from reprel.rddl import same_prompt as sp
from reprel.rddl import same_run as sr
from reprel.rddl import taxi_generalize as tg

HOME = Path(__file__).parent
V = "through"
SETTINGS = ("0.1", "0.01", "shrink")
CHOOSE = {"minigrid": "10x10 few", "boxworld": "eight few"}  # the others: their training maps
EXACT = ("taxi", "boxworld")
VALUES: dict = {}  # (method, run) -> operator -> training values
WORLD: dict = {}  # maps -> (task, starts), set before the fork


class Rate(gt.Table):
    """A table with one of the learning rates: "a", or "a/c" for a / (1 + n / c); ``shrink`` is
    "0.1/50". ``start``: ``warm`` = training values, ``scratch`` = every value 0, ``level`` =
    training values minus their maximum, so that the order stays and no value is above 0."""

    def __init__(self, v: gr.Values, setting: str, start: str) -> None:
        super().__init__(v, "warm")
        self.setting, self.scratch, self.n = setting, start == "scratch", {}
        a, _, c = ("0.1/50" if setting == "shrink" else setting).partition("/")
        self.a, self.c = float(a), float(c) if c else None
        self.default = 0.0 if self.scratch else v.default
        if self.scratch:
            self.q = {}
        elif start == "level":
            top = max(self.q.values())
            self.q = {p: x - top for p, x in self.q.items()}
            self.default -= top

    def value(self, p: int) -> float:
        return self.q.get(p, self.default)

    def values(self, env: gd.Env, m: int) -> list[float]:
        return [self.value(p) for p in self.v.pairs(env, m)]

    def act(self, env: gd.Env, m: int, rng: random.Random) -> int:  # as ``Table.act``
        ps = self.v.pairs(env, m)
        if rng.random() < gr.EPSILON:
            p = rng.choice(sorted(set(ps)))
        else:
            top = max(self.value(k) for k in ps)
            p = rng.choice(sorted({k for k in ps if self.value(k) == top}))
        return rng.choice([r for r, k in enumerate(ps) if k == p])

    def learn(self, env: gd.Env, m: int, r: int, target: float) -> None:
        p = self.v.pairs(env, m)[r]
        self.n[p] = self.n.get(p, 0) + 1
        a = self.a if self.c is None else self.a / (1 + self.n[p] / self.c)
        self.q[p] = self.value(p) + a * (target - self.value(p))


def setup(dom: str) -> None:
    """The LLM's picks by the rule so far (5 runs) and D2L's greedy selection."""
    sr.PROPOSALS = "proposals_v3" if dom == "dungeon" else "proposals_v2"
    exact = dom in EXACT
    (se if exact else sr).use(V)
    ops = list(se.OPS[dom]) if exact else gt.OPS[dom]
    trains = {op: (se if exact else gr).training(dom, op) for op in ops}
    for n, hist in sr.llm_runs(dom, ops, V, {}).items():
        VALUES["llm", n] = {}
        for op, h in hist.items():
            c = min(h, key=lambda x: pl.RULES[""](x["result"]))["cand"]
            VALUES["llm", n][op] = gr.Values(
                trains[op], se.llm_code(dom, c) if exact else sp.gp.candidate_code(c))
    fs = {op: json.loads(sr.d2l_file(V, dom, op).read_text())["greedy"]["features"] for op in ops}
    VALUES["d2l", 0] = {op: gr.Values(trains[op], sr.d2l_code(trains[op], V, fs[op]))
                        for op in ops}


def world(dom: str, maps: str) -> None:
    if dom in EXACT:
        if (dom, maps) == ("taxi", "train"):
            old, tg.test_rows = tg.test_rows, lambda op, name: sl.data("taxi", op)
            try:
                WORLD[maps] = se.Task(dom, maps), None
            finally:
                tg.test_rows = old
        else:
            WORLD[maps] = se.Task(dom, maps), None
        return
    if maps != "train":
        WORLD[maps] = None, gt.saved_starts(dom, maps)
        return
    WORLD[maps] = None, gt.task_starts(_task(dom, maps))


def _task(dom: str, maps: str) -> gt.Task:
    # CraftWorld: the training boards on which the whole task exists (they have sticks)
    boards = gd.resets(dom, "go_to") if (dom, maps) == ("craftworld", "train") else None
    return gt.Task(dom, maps, boards)


def _job(j: tuple) -> tuple:
    dom, m, n, maps, setting, start, seed = j
    agents = {op: Rate(v, setting, start) for op, v in VALUES[m, n].items()}
    task, starts = WORLD[maps]
    if dom in EXACT:
        return j, se.learn(task, agents, seed)
    task = _task(dom, maps)
    return j, gt.learn(task, agents, [(task.enter(k, s), c) for k, s, c in starts], seed)


def run(dom: str, f: Path, maps: tuple, cases: list[tuple[str, str]], seeds: range,
        jobs: int) -> dict:
    f.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(f.read_text()) if f.exists() else {}
    setup(dom)
    for t in maps:
        world(dom, t)
    todo = [(dom, m, n, t, c, start, s) for s in seeds for c, start in cases for t in maps
            for m, n in VALUES if f"{m}|{n}|{t}|{c}|{start}|{s}" not in res]
    print(dom, len(VALUES), "methods and runs,", len(todo), "jobs", flush=True)
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for (_, m, n, t, c, start, s), r in pool.imap_unordered(_job, todo):
            res[f"{m}|{n}|{t}|{c}|{start}|{s}"] = r
            f.write_text(json.dumps(res))
            print(dom, m, n, t, c, start, s, r[0], r[-1], round(sum(r[1:]) / 10, 3), flush=True)
    return res


def tests(dom: str) -> tuple:
    return se.SETS[dom] if dom in EXACT else gd.grid(dom).tests


def saved(dom: str, maps: str) -> dict:
    """The curves for 0.1 with transfer that ``same_facts`` has."""
    d = sr.HOME / V / ("score_proposals_v3" if dom == "dungeon" else "score_proposals_v2")
    x = json.loads((d / (f"{dom}_{maps}.json" if dom in EXACT else f"{dom}.json")).read_text())
    mid = "" if dom in EXACT else f"{maps}|"
    names = {("d2l", 0): "greedy", **{("llm", n): f"llm_{n}" for n in range(5)}}
    return {(m, n, s): x[f"{k}|{mid}warm|{s}"] for (m, n), k in names.items() for s in range(5)}


def main(cmd: str, dom: str, *a: str) -> int:
    if cmd == "choose":
        run(dom, HOME / "choose" / f"{dom}.json", (CHOOSE.get(dom, "train"),),
            [(c, "warm") for c in SETTINGS], range(3), int(a[0]) if a else 4)
    elif cmd == "test":
        cases = [("0.1", "scratch")] + [(a[0], x) for x in ("warm", "scratch") if a[0] != "0.1"]
        run(dom, HOME / "test" / f"{dom}.json", tests(dom), cases, range(5),
            int(a[1]) if len(a) > 1 else 4)
    elif cmd == "check":
        t = tests(dom)[0]
        r = run(dom, HOME / "check" / f"{dom}.json", (t,), [("0.1", "warm")], range(1),
                int(a[0]) if a else 4)
        old = saved(dom, t)
        same = [r[f"{m}|{n}|{t}|0.1|warm|0"] == old[m, n, 0] for m, n in VALUES]
        print("CHECK", dom, t, sum(same), "of", len(same), "curves equal the saved ones")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
