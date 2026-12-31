"""Sample efficiency (results/studies/sample_efficiency/PLAN.md): D2L on the data of Fixed. "d2l":
its greedy with optimal transitions only. "slack": our greedy with slack (``d2l_greedy_slack``).

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=1
    python -m reprel.rddl.sample_d2l select DOMAIN OP BUDGET RUN   # feature sizes 4 to 8
    python -m reprel.rddl.sample_d2l pick DOMAIN [jobs]            # validation maps, .1 budget
    python -m reprel.rddl.sample_d2l test DOMAIN [jobs]            # larger maps, once

The feature pool (all of size <= 8) is generated on the run's own data. The saved pool of the main
runs must not be used here: of features that are equal on the small data it keeps the ones that
larger data tell apart, so it gives a small run an unfair hint. The pick is that of
``sample_validate`` (trials within the domain's step limit,
ties by fewer steps, then the training score); no candidate is left out for being unsafe. With
slack, every size has two candidates, without and with the fallback to the highest mean Q-value.
"""

from __future__ import annotations

import functools
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

from . import d2l_greedy_slack as dg
from . import grid_domains as gd
from . import grid_methods as gm
from . import grid_run as gr
from . import grid_task as gt
from . import planning_d2l as d2
from . import same_d2l_slack as sd
from . import same_no_feedback as nf
from . import same_run as sr
from . import same_validate as sv
from . import sample_efficiency as se
from . import sample_test as st
from . import sample_validate as va

METHODS, KS, TOL = ("d2l", "slack"), (4, 5, 6, 7, 8), .01


def out(kind: str, dom: str, budget: int, run: int, op: str = "") -> Path:
    return se.OUT / "d2l" / kind / f"{budget // 1000}k" / f"{dom}{op and '_' + op}_run{run}.json"


@functools.cache
def training(dom: str, op: str, budget: int, run: int) -> gm.Train:
    t = se.saved(dom, op, budget, run)
    t.env.dom = gd.grid(dom)
    return t


def select(dom: str, op: str, budget: int, run: int) -> dict:
    sr.use(sd.V)
    return search(training(dom, op, budget, run))


SHARED: tuple = ()


def _search(j: tuple[str, int]) -> tuple:
    m, k = j
    train, p, prob, size, names = SHARED
    at = np.flatnonzero(size <= k)
    if m == "d2l":
        q = p if len(at) == len(size) else gm.Pool([p.feats[c] for c in at], p.nz[:, at],
                                                   p.chg[:, at], None)
        cols = d2.greedy(train, q, max_steps=14, log=lambda _: None)
        bad = d2._score(train, q, cols)  # noqa: SLF001
        return m, k, {"features": [names[at[c]] for c in cols], "bad": bad[0]}
    r = dg.finish(prob, dg.greedy(prob, sd.DELTA, lambda _: None, TOL, at), sd.DELTA, 60)
    return m, k, {"features": [names[c] for c in r["chosen"]],
                  "good": [[str(train.actions[a]), *c] for a, *c in r["good"]],
                  "bad": r["stuck"] + r["late"] + r["never"], "value": r["value"]}


def search(train: gm.Train, jobs: int = 1) -> dict:
    """Both greedy versions for every feature size, from a pool generated on ``train``. The
    processes share the features' values, which take gigabytes."""
    global SHARED
    t0 = time.time()
    p = gm.pool(gm.DL(train), train, max(KS), log=lambda _: None)
    size = np.array([f.compute_complexity() for f in p.feats])
    SHARED = train, p, sd.problem(train, p, exact=False), size, [str(f) for f in p.feats]
    got = {}
    todo = [(m, k) for k in sorted(KS, reverse=True) for m in ("slack", "d2l")]
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for m, k, r in pool.imap_unordered(_search, todo, 1):
            got[m, k] = r
            print(f"{time.time() - t0:.0f}s {m} {k}", flush=True)
    res: dict = {"states": train.n, "pool": len(size), "d2l": {}, "slack": {}}
    for k in KS:
        res["d2l"][f"greedy{k}"] = got["d2l", k]
        r = got["slack", k]
        if r["features"]:
            for rule in sd.RULES:
                res["slack"][f"k{k}{rule}"] = {"features": r["features"], "rule": rule, **r}
    res["seconds"] = round(time.time() - t0)
    return res


def table_of(method: str, train: gm.Train, c: dict) -> gt.Table:
    if method == "slack":
        return sd.Agent(sd.Policy(train, c, c["rule"]))
    return gt.Table(gr.Values(train, sr.d2l_code(train, sd.V, c["features"])), "zero")


class Tried(va.Tried):
    def __init__(self, table: gt.Table) -> None:
        self.table, self.trials, self.done, self.steps = table, 0, 0, 0
        self.how = {"unseen": 0, "failed": 0, "loop": 0, "limit": 0}


def _pick(j: tuple) -> str:
    method, dom, budget, run = j
    task = gt.Task(dom, va.MAPS[dom])
    cands, names = {}, {}
    for op in gt.OPS[dom]:
        cs = json.loads(out("select", dom, budget, run, op).read_text())[method]
        names[op] = sorted(cs, key=lambda n, cs=cs: (cs[n]["bad"], n))
        cands[op] = [Tried(table_of(method, training(dom, op, budget, run), cs[n]))
                     for n in names[op]]
    res: dict = {"picked": None}
    if all(cands.values()):
        steps = budget - round(se.TRAIN_SHARE * budget)
        res = {"steps": va.validate(task, cands, steps, se.seed_of(budget, run)), "picked": {},
               "candidates": {}}
        for op, ns in names.items():
            c = cands[op]
            i = min(range(len(ns)), key=lambda i, c=c: (not c[i].trials, c[i].order()))
            res["picked"][op] = ns[i]
            res["candidates"][op] = {n: {"trials": x.trials, "done": x.done, "steps": x.steps,
                                         **x.how} for n, x in zip(ns, c, strict=True)}
    sv.write(out(f"pick_{method}", dom, budget, run), res)
    return f"{method} {dom} {budget} {run} {res['picked']}"


def pick(dom: str, jobs: int) -> None:
    sr.use(sd.V)
    todo = [(m, dom, b, r) for m in METHODS for b in se.BUDGETS for r in range(se.RUNS)
            if not out(f"pick_{m}", dom, b, r).exists()
            and all(out("select", dom, b, r, op).exists() for op in gt.OPS[dom])]
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for line in pool.imap_unordered(_pick, todo):
            print(line, flush=True)


STARTS: dict = {}


def _test(j: tuple) -> tuple:
    """Every set and seed of one run, so that its policies are built once."""
    method, dom, budget, run = j
    picked = json.loads(out(f"pick_{method}", dom, budget, run).read_text())["picked"]
    got = {}
    if picked:
        agents = {op: table_of(method, training(dom, op, budget, run), json.loads(
            out("select", dom, budget, run, op).read_text())[method][n])
            for op, n in picked.items()}
    for t, starts in STARTS.items():
        task = gt.Task(dom, t)
        for s in gr.SEEDS:
            key = f"{st.name_of(method, budget, run)}|{t}|{s}"
            got[key], got[f"{key}|twice"] = nf.per_map(task, agents, starts, s) if picked else [
                [0.] * len({k for k, *_ in starts})] * 2
    return j, got


def test(dom: str, jobs: int) -> None:
    sr.use(sd.V)
    f = se.OUT / "d2l" / "test" / f"{dom}.json"
    res = sv.read(f)
    STARTS.update({t: gt.saved_starts(dom, t) for t in nf.TESTS[dom]})
    todo = [(m, dom, b, r) for m in METHODS for b in se.BUDGETS for r in range(se.RUNS)
            if not any(k.startswith(st.name_of(m, b, r) + "|") for k in res)
            and out(f"pick_{m}", dom, b, r).exists()]
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for j, got in pool.imap_unordered(_test, todo):
            res |= got
            sv.write(f, res)
            print(*j, round(float(np.mean([np.mean(x) for k, x in got.items()
                                           if not k.endswith("|twice")])), 3), flush=True)


if __name__ == "__main__":
    cmd, dom_, *a_ = sys.argv[1:]
    if cmd == "select":
        job = dom_, a_[0], int(a_[1]), int(a_[2])
        r_ = select(*job)
        sv.write(out("select", dom_, job[2], job[3], job[1]), r_)
        print("DONE", *job, r_["states"], "states", r_["pool"], "features", r_["seconds"], "s", {
            m: {n: len(c["features"]) for n, c in r_[m].items()} for m in METHODS}, flush=True)
    else:
        {"pick": pick, "test": test}[cmd](dom_, int(a_[0]) if a_ else 2)
