"""Pick each proposal run's candidates by success on the whole training task (rule and test plan:
results/studies/training_success/PLAN.md, fixed before the test).

    GRID_SAMPLED=1 PYTHONHASHSEED=0 python -m reprel.rddl.training_success pick [jobs]
    GRID_SAMPLED=1 PYTHONHASHSEED=0 python -m reprel.rddl.training_success test <domain> [jobs]
    python -m reprel.rddl.training_success table

``pick`` reads the training layouts only. A comparison: the current picks are not changed.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import random
import sys
import time

import numpy as np

from . import grid_domains as gd
from . import grid_propose as gp
from . import grid_run as gr
from . import grid_task as gt
from .grid_sampled import hammer_only
from .paths import RESULTS, WHOLE_TASK, place
from .taxi_exact import GAMMA

OUT = RESULTS / "studies/training_success"
DOMAINS = ("craftworld", "goldminer", "dungeon", "office", "minigrid")
N_STARTS, SEEDS, HORIZON, PASSES = 100, (0, 1), 300, 3
RULES = {"current": "Current picks", "error": "Smallest Q-value error",
         "training": "Training success"}


def candidates(name: str, op: str, run: int) -> dict[str, dict]:
    """The run's allowed candidates: code, abstract states and mean Q-value error."""
    d = gr.RESULTS / name / "proposals" / f"run{run}"
    scored = json.loads((RESULTS / "studies/fallback" / f"{name}_{op}.json").read_text())
    scored = scored["runs"][d.name]
    return {k: {**scored[k], "cand": h["cand"]} for h in gp.history(d, f"{name}_{op}")
            if (k := f"r{h['round']}c{h['index']}") in scored}


def training_task(name: str) -> gt.Task:
    task = gt.Task(name, "train", gd.resets(name, gt.OPS[name][0]))
    if name == "craftworld":
        task.plan = hammer_only(task.plan)
    return task


def starts(task: gt.Task) -> list[gt.Node]:
    rng, out = random.Random(0), []
    while len(out) < N_STARTS:
        k = len(out) % len(task.layouts)
        node = task.enter(k, rng.choice(task.layouts[k]))
        if node not in (gt.DONE, gt.FAILED):
            out.append(node)
    return out


def value(task: gt.Task, agents: dict, begin: list[gt.Node]) -> float:
    """Mean 0.99^T over the starts and seeds."""
    total = 0.0
    for seed in SEEDS:
        for k, node in enumerate(begin):
            rng = random.Random(1000 * seed + k)
            for t in range(1, HORIZON + 1):
                op, m = node
                rows = agents[op].best(task.envs[op], m)
                if not rows:
                    break
                node = task.step(node, rng.choice(rows))[1]
                if node in (gt.DONE, gt.FAILED):
                    total += GAMMA ** t if node == gt.DONE else 0.0
                    break
    return total / len(begin) / len(SEEDS)


def pick(job: tuple[str, int]) -> tuple[tuple, dict]:
    name, run = job
    t0, ops = time.time(), gt.OPS[name]
    task = training_task(name)
    begin = starts(task)
    cands, agents, now = {}, {}, {}
    for op in ops:
        train = gr.training(name, op)
        cands[op] = candidates(name, op, run)
        for k, c in cands[op].items():
            agents[op, k] = gt.Table(gr.Values(train, gp.candidate_code(c["cand"])), "zero")
        h = gr.haiku_runs(name, op)[f"haiku_{run}"]
        now[op] = f"r{h['round']}c{h['index']}"
    size = lambda op, k: (round(cands[op][k]["error"], 6), cands[op][k]["states"])  # noqa: E731
    out = {"current": dict(now),
           "error": {op: min(cands[op], key=lambda k, op=op: size(op, k)) for op in ops}}
    memo: dict[tuple, float] = {}

    def score(ks: dict[str, str]) -> float:
        key = tuple(ks[op] for op in ops)
        if key not in memo:
            memo[key] = value(task, {op: agents[op, ks[op]] for op in ops}, begin)
        return memo[key]

    trace = []
    for _ in range(PASSES):
        before = dict(now)
        for op in ops:
            got = {k: score({**now, op: k}) for k in cands[op]}
            now[op] = min(got, key=lambda k, op=op, got=got: (-round(got[k], 2), *size(op, k)))
            top = round(max(got.values()), 2)
            trace.append([op, {k: round(v, 3) for k, v in got.items()},
                          sum(round(v, 2) == top for v in got.values())])
        if now == before:
            break
    out["training"] = now
    out["score"] = {r: round(score(out[r]), 3) for r in RULES}
    out["trace"], out["seconds"] = trace, round(time.time() - t0)
    return job, out


def pick_all(jobs: int) -> None:
    f = OUT / "picks.json"
    done = json.loads(f.read_text()) if f.exists() else {}
    todo = [(n, r) for n in DOMAINS for r in range(5) if str(r) not in done.get(n, {})]
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for (n, r), got in pool.imap_unordered(pick, todo):
            done.setdefault(n, {})[str(r)] = got
            f.write_text(json.dumps(done, indent=1))
            print(n, r, {k: v for k, v in got.items() if k != "trace"}, flush=True)


def test(name: str, jobs: int) -> None:
    """The picks that differ from the current ones, with ``grid_task``'s test."""
    picks = json.loads((OUT / "picks.json").read_text())[name]
    gt.STARTS = {t: gt.saved_starts(name, t) for t in gd.grid(name).tests}
    gt.VALUES = {}
    todo: dict[str, dict[str, str]] = {}
    for run, p in picks.items():
        for rule in ("error", "training"):
            if p[rule] != p["current"]:
                todo["_".join((run, *p[rule].values()))] = p[rule]
    made: dict[tuple, gr.Values] = {}
    for op in gt.OPS[name]:
        train = gr.training(name, op)
        for key, ks in todo.items():
            at = key[0], op, ks[op]
            if at not in made:
                c = candidates(name, op, int(key[0]))[ks[op]]["cand"]
                made[at] = gr.Values(train, gp.candidate_code(c))
            gt.VALUES[key, op] = made[at]
    print(name, len(todo), "pairs to test", flush=True)
    gt.result_file = lambda n: OUT / f"{n}.json"
    gt.run(name, list(todo), jobs)


def table() -> str:
    picks = json.loads((OUT / "picks.json").read_text())
    lines = ["Whole task, mean of the two test sets and five seeds; five proposal runs. "
             "Rule and test plan: PLAN.md.", "",
             "| Domain | Rule | Training score | Zero-shot | runs | Few-shot | runs |",
             "|---" * 7 + "|"]
    for name in DOMAINS:
        f = OUT / f"{name}.json"
        if not f.exists():
            continue
        new = json.loads(f.read_text())["methods"]
        old = json.loads(place(name, WHOLE_TASK, f"{name}.json").read_text())["methods"]
        for rule, label in RULES.items():
            zero, few = [], []
            for run, p in sorted(picks[name].items()):
                r = (old[f"haiku_{run}"] if p[rule] == p["current"] else
                     new["_".join((run, *p[rule].values()))])
                zero.append(np.mean([x["done"] for t in r.values() for x in t["zero"].values()]))
                few.append(np.mean([x[-1] for t in r.values() for x in t["warm"].values()]))
            score = np.mean([p["score"][rule] for p in picks[name].values()])
            lines.append(f"| {name} | {label} | {score:.2f} | " + " | ".join(
                f"{np.mean(v):.3f} | " + " ".join(f"{x:.2f}" for x in v) for v in (zero, few))
                + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    if argv[0] == "pick":
        pick_all(int(argv[1]) if len(argv) > 1 else 4)
    elif argv[0] == "test":
        test(argv[1], int(argv[2]) if len(argv) > 2 else 4)
    else:
        (OUT / "table.md").write_text(table())
        print(table())
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
