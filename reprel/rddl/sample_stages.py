"""Sample efficiency, step 2: training in three stages from small to large maps, with the LLM in
between (results/studies/sample_efficiency/PLAN.md). The method Staged.

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=1
    python -m reprel.rddl.sample_stages run BUDGET [--domains goldminer] [--runs 0-4] [--jobs 4]
    python -m reprel.rddl.sample_stages pick DOMAIN BUDGET RUN     # on the validation maps, no LLM

One stage, on the maps of one size:

1. Act for .3 B steps with ground Q-learning. A state met for the first time starts from the
   abstract Q-values of the best candidate so far; optimistic where there is no candidate yet or its
   abstract state is new or unsafe.
2. Learn Q from the log of all stages, keep the trusted states, refine on them.
3. Score all earlier candidates again on them.
4. Ask the LLM for 4 more, unless a candidate is safe and meets no new abstract state on this
   stage's maps.
5. Compute the abstract Q-values of the best candidate by the rule so far.

At most one LLM call per operator and stage, so never more than the 3 of Fixed. A run can be started
again: it acts again with the same seed and uses the saved answers, and stops if a prompt differs.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import pickle
import random
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from . import grid_domains as gd
from . import grid_methods as gm
from . import grid_propose as gp
from . import grid_run as gr
from . import grid_sampled as gs
from . import grid_task as gt
from . import planning_features as pf
from . import same_prompt as sp
from . import sample_efficiency as se
from . import sample_llm as sl
from . import sample_validate as va
from .prompt_larger import swap

STAGES, SHARE = 3, 0.3
ONE_SIZE = sp.ONE_SIZE


def seed_of(budget: int, run: int) -> int:
    return 1000 + se.seed_of(budget, run)


def home(name: str, budget: int, run: int) -> Path:
    return se.OUT / "llm_stages" / f"{budget // 1000}k" / name / f"run{run}"


def cells(task: gt.Task, k: int) -> int:
    return len(task.layouts[k][0].objects_of_type("location"))


def stages(task: gt.Task) -> list[list[int]]:
    """The layouts of every stage: one stage for each number of cells."""
    sizes = sorted({cells(task, k) for k in range(len(task.layouts))})
    if len(sizes) != STAGES:
        raise ValueError(f"{len(sizes)} map sizes")
    return [[k for k in range(len(task.layouts)) if cells(task, k) == n] for n in sizes]


def data_text(name: str, task: gt.Task, layouts: list[int]) -> str:
    """The training maps used so far, in the words of the prompt."""
    states = [task.layouts[k][0] for k in layouts]
    if name == "goldminer":
        return {9: "maps of 3x3", 12: "maps of 3x3, 3x4 and 4x3", 16: gp.TEXT[name][2]}[
            max(cells(task, k) for k in layouts)]
    side = sorted({round(cells(task, k) ** 0.5) for k in layouts})
    n = [sum(o.type not in ("location", "agent", "dir") for o in s.objects) for s in states]
    size = f"of {side[0]}x{side[0]}" if len(side) == 1 else (
        f"from {side[0]}x{side[0]} to {side[-1]}x{side[-1]}")
    return f"boards {size} with {min(n)} to {max(n)} objects"


class Start:
    """The abstract Q-values of one candidate as the first values of a ground state."""

    def __init__(self, train: gm.Train, cand: dict) -> None:
        self.code = gp.candidate_code(cand)
        self.v = gr.Values(train, self.code)
        cs = [self.code(train.env, m) for m in range(train.n)]
        ids: dict = {}
        x = np.array([ids.setdefault(c[0], len(ids)) for c in cs])
        acts: dict = {}
        b = np.array([acts.setdefault(k, len(acts)) for c in cs for k in c[1]])
        shared: dict[int, set] = {}
        good: list[set] = [set() for _ in range(train.n)]
        for m, k, g in zip(*pf.pairs(train, b), strict=True):
            if g:
                good[m].add(k)
        for m in range(train.n):
            i = int(x[m])
            shared[i] = shared[i] & good[m] if i in shared else good[m]
        self.safe = {k for k, i in ids.items() if shared[i]}
        self.known = set(ids)
        self.used = {"abstract": 0, "new": 0, "unsafe": 0, "error": 0}

    def __call__(self, env: gd.Env, m: int) -> list[float]:
        n = len(env.rows(m))
        try:
            x, bs = self.code(env, m)
            how = "new" if x not in self.known else "abstract" if x in self.safe else "unsafe"
        except Exception:  # noqa: BLE001 - proposer code
            how = "error"
        self.used[how] += 1
        if how != "abstract":
            return [gs.Q0] * n
        ids = [self.v.ids.get((x, b)) for b in bs]
        return [gs.Q0 if i is None else float(self.v.q0[i]) for i in ids]


class Staged(se.Collector):
    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.start: dict[str, Start] = {}

    def first(self, o: str, m: int) -> list[float]:
        return self.start[o](self.task.envs[o], m) if o in self.start else super().first(o, m)


def met_new(train: gm.Train, cand: dict, now: list[int], layout: list[int]) -> bool:
    """Whether the candidate has an abstract state on this stage's maps that no earlier map has.
    True as well if none of the kept states is on this stage's maps."""
    code = gp.candidate_code(cand)
    here = [layout[train.env.members[m][0]] in now for m in range(train.n)]
    xs = [code(train.env, m)[0] for m in range(train.n)]
    old = {x for x, h in zip(xs, here, strict=True) if not h}
    return not any(here) or any(x not in old for x, h in zip(xs, here, strict=True) if h)


def write(f: Path, x: object) -> None:
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(x, indent=1, default=list))


def propose(name: str, op: str, k: int, d: Path, text_of_data: str,
            done: Callable[[list[dict]], bool]) -> bool:
    """Steps 3 and 4 for one operator, in ``d/stage<k>/<op>``; whether the LLM was asked.
    ``done``: a function of the earlier candidates' scores that says to stop asking."""
    tag, here = f"{name}_{op}", d / f"stage{k}" / op
    rd = here / f"r{k}"
    (rd / f"scores_{tag}.json").unlink(missing_ok=True)  # of an earlier start of this run
    for j in range(1, k):  # the earlier candidates, scored on the data of now
        f = d / f"stage{k - 1}" / op / f"r{j}" / f"answer_{tag}.json"
        if f.exists():
            ans = json.loads(f.read_text())
            write(here / f"r{j}" / f.name, ans)
            write(here / f"r{j}" / f"scores_{tag}.json",
                  [sp.score(name, op, c) for c in ans["candidates"]])
    if done(gp.history(here, tag)):
        return False
    rd.mkdir(parents=True, exist_ok=True)
    text = swap(sp.prompt(name, op, sl.VERSION, here), f"Training data: {gp.TEXT[name][2]}.",
                f"Training data: {text_of_data}.")
    p, a = rd / f"prompt_{tag}.txt", rd / f"answer_{tag}.json"
    if a.exists():
        if p.read_text() != text:
            raise ValueError(f"{p}: the prompt changed since the answer was given")
        ans = json.loads(a.read_text())
    else:
        p.write_text(text)
        ans = sp.pa.ask(text, rd, tag)
        write(a, ans)
    write(rd / f"scores_{tag}.json", [sp.score(name, op, c) for c in ans["candidates"]])
    return True


def run(name: str, budget: int, n: int) -> dict:
    d, t0 = home(name, budget, n), time.time()
    sl.use(budget, n, False)
    c, rng = Staged(name), random.Random(seed_of(budget, n))
    parts, data = stages(c.task), {}
    sp.train_of = lambda _, op: data[op]
    steps = round(SHARE * budget)
    res: dict = {"domain": name, "budget": budget, "run": n, "seed": seed_of(budget, n),
                 "steps": 0, "calls": 0, "stages": []}
    for k, now in enumerate(parts, 1):
        c.act(steps, rng, now)
        res["steps"] += steps
        so_far = [x for p in parts[:k] for x in p]
        row: dict = {"maps": len(now), "data": data_text(name, c.task, so_far), "operators": {}}
        # with one map size so far there are no smaller maps to compare with
        sp.ONE_SIZE = ONE_SIZE | {name} if k == 1 else ONE_SIZE
        for op, env in c.task.envs.items():
            keep, near = se.kept(env, c.seen[op])
            o = row["operators"][op] = {
                "visited": len({m for m, _ in c.seen[op]}), "kept": len(keep), "near": near}
            if op in c.start:
                o["first_values"] = dict(c.start[op].used)
            if not keep:
                continue
            t = data[op] = gs.train(env, c.seen[op], keep, c.starts[op])
            t.visited = gs.more_predicates(env, c.seen[op], t)
            layout = c.task.layout[op]
            o["kept_here"] = sum(layout[t.env.members[m][0]] in now for m in range(t.n))
            sp.ABSTRACTIONS = f = d / f"stage{k}" / f"refined_{op}.json"
            if not f.exists():
                write(f, sl.refined(name, op, t))
            t.env.dom = gd.grid(name)

            def stop(hist: list[dict], t=t, layout=layout, now=now) -> bool:  # noqa: ANN001
                return any(h["result"].get("unsafe") == 0 and not met_new(
                    t, h["cand"], now, layout) for h in hist)

            asked = propose(name, op, k, d, row["data"], stop)
            res["calls"] += asked
            hs = va.working(gp.history(d / f"stage{k}" / op, f"{name}_{op}"))
            o |= {"asked": asked, "candidates": len(hs),
                  "safe": sum(h["result"]["unsafe"] == 0 for h in hs)}
            if hs:
                c.start[op] = Start(t, hs[0]["cand"])
                o["best"] = va.sv.cid(hs[0])
            else:
                c.start.pop(op, None)
        res["stages"].append(row)
    for op, t in data.items():
        (d / f"{op}.pkl").write_bytes(pickle.dumps(t))
    res["seconds"] = round(time.time() - t0)
    write(d / "summary.json", res)
    return res


def pick(name: str, budget: int, n: int) -> dict:
    """The choice on the validation maps, as for Fixed: same rule, same number of steps."""
    d = home(name, budget, n)
    sl.use(budget, n, False)
    data = {op: pickle.loads((d / f"{op}.pkl").read_bytes()) for op in gt.OPS[name]}  # noqa: S301
    for t in data.values():
        t.env.dom = gd.grid(name)
    sp.train_of = lambda _, op: data[op]
    hist = {op: va.working(gp.history(d / f"stage{STAGES}" / op, f"{name}_{op}")) for op in data}
    return va.pick(name, budget, n, hist, d.parents[1])


def job(j: tuple[str, int, int]) -> str:
    name, budget, n = j
    try:
        f = home(*j) / "summary.json"
        res = json.loads(f.read_text()) if f.exists() else run(*j)
        out = pick(*j)
        return f"{j} ok, {res['calls']} calls, " + json.dumps(
            {op: o["picked"] for op, o in out["operators"].items()})
    except Exception as e:  # noqa: BLE001 - the other runs go on
        return f"{j} FAILED: {type(e).__name__}: {str(e)[:300]}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run")
    a.add_argument("budget", type=int, choices=se.BUDGETS)
    a.add_argument("--domains", nargs="*", default=se.NAMES, choices=se.NAMES)
    a.add_argument("--runs", default="0-4")
    a.add_argument("--jobs", type=int, default=4)
    a = sub.add_parser("pick")
    a.add_argument("domain", choices=se.NAMES)
    a.add_argument("budget", type=int, choices=se.BUDGETS)
    a.add_argument("run", type=int)
    a = ap.parse_args(argv)
    if not gr.SAMPLED:
        raise SystemExit("set GRID_SAMPLED=1")
    if a.cmd == "pick":
        print(json.dumps(pick(a.domain, a.budget, a.run), indent=1))
        return 0
    lo, hi = (int(x) for x in (a.runs.split("-") * 2)[:2])
    jobs = [(x, a.budget, n) for n in range(lo, hi + 1) for x in a.domains]
    with mp.get_context("fork").Pool(a.jobs, maxtasksperchild=1) as pool:
        for line in pool.imap_unordered(job, jobs):
            print(line, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
