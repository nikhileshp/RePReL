"""Sample efficiency (results/studies/sample_efficiency/PLAN.md), step 0: one log for all operators.

    python -m reprel.rddl.sample_efficiency collect <domain> <budget> <run>   # act, count, save
    python -m reprel.rddl.sample_efficiency again <domain> <budget> <run>     # without exact check
    python -m reprel.rddl.sample_efficiency table                             # the kept states

A budget B counts every environment step of the whole task: .9 B collect the log, .1 B are left
for validation. The acting rules are those of ``grid_sampled.collect``, but the steps of every
operator are kept. A run of each budget has its own seed, so budgets share no step.
"""

from __future__ import annotations

import json
import pickle
import random
import sys
import time
from dataclasses import replace
from pathlib import Path

from . import grid_domains as gd
from . import grid_methods as gm
from . import grid_sampled as gs
from . import grid_task as gt
from .paths import RESULTS

NAMES, BUDGETS, RUNS = ("goldminer", "craftworld"), (100_000, 300_000, 1_000_000, 3_000_000), 5
TRANSFER = (*NAMES, "minigrid")  # MiniGrid only at 1M steps, for its different task
TRAIN_SHARE, FEWEST = 0.9, 50  # a smaller ``near`` is used while an operator keeps fewer states
OUT = RESULTS / "studies/sample_efficiency"
Log = dict[tuple[int, int], int]


def seed_of(budget: int, run: int) -> int:
    return 1000 + 10 * BUDGETS.index(budget) + run


def training_maps(name: str) -> list[gd.Instance]:
    """The training maps of every operator, each once. CraftWorld and MiniGrid have a set for each
    operator, and in CraftWorld the same key can name a different map in each."""
    if name == "goldminer":
        return gd.resets(name, gt.OPS[name][0])
    out, known = [], set()
    for op in gt.OPS[name]:
        for i in gd.resets(name, op):
            if i.starts not in known:
                known.add(i.starts)
                out.append(replace(i, key=f"{op}_{i.key}"))
    return out


class Collector:
    """Acts on the training maps by ground Q-learning and keeps, for each operator, the outcome of
    every (member, row) that was tried (``seen``) and the members in which it started."""

    def __init__(self, name: str) -> None:
        self.task = task = gt.Task(name, "train", training_maps(name))
        if name == "craftworld":
            task.plan = gs.hammer_only(task.plan)
        self.q: dict[str, dict[int, list[float]]] = {o: {} for o in task.ops}
        self.seen: dict[str, Log] = {o: {} for o in task.ops}
        self.starts: dict[str, list[int]] = {o: [] for o in task.ops}

    def first(self, o: str, m: int) -> list[float]:
        """The Q-values with which a state starts when it is met for the first time."""
        return [gs.Q0] * len(self.task.envs[o].rows(m))

    def values(self, o: str, m: int) -> list[float]:
        if m not in self.q[o]:
            self.q[o][m] = self.first(o, m)
        return self.q[o][m]

    def act(self, steps: int, rng: random.Random, layouts: list[int] | None = None) -> None:
        """``steps`` environment steps, in episodes on ``layouts`` (all, if not given)."""
        task, values = self.task, self.values
        ks = list(range(len(task.layouts))) if layouts is None else layouts

        def begin(node: gt.Node | str) -> gt.Node | str:
            if node not in (gt.DONE, gt.FAILED):
                self.starts[node[0]].append(node[1])
            return node

        def reset() -> gt.Node | str:
            k = ks[rng.randrange(len(ks))]
            return begin(task.enter(k, rng.choice(task.layouts[k])))

        node, left = reset(), gs.HORIZON
        for _ in range(steps):
            while node in (gt.DONE, gt.FAILED) or not left:
                node, left = reset(), gs.HORIZON
            o, m = node
            v = values(o, m)
            if rng.random() < gs.EPSILON:
                r = rng.randrange(len(v))
            else:
                top = max(v)
                r = rng.choice([i for i, x in enumerate(v) if x >= top - 1e-12])
            j, node = task.step(node, r)
            self.seen[o][m, r] = j
            v[r] = gs.ENDS[j] if j < 0 else task.envs[o].reward(m, r) + gs.GAMMA * max(values(o, j))
            left -= 1
            if j == gd.SUCCESS:
                begin(node)


def collect(name: str, steps: int, seed: int) -> tuple[gt.Task, dict[str, Log], dict[str, list]]:
    """The task as far as it was visited, and the log and the starts of every operator."""
    c = Collector(name)
    c.act(steps, random.Random(seed))
    return c.task, c.seen, c.starts


def kept(env: gd.Env, seen: Log) -> tuple[list[int], int]:
    """(the states that the abstraction may use, how near an untried action may be to them)."""
    for near in range(gs.NEAR, -1, -1):
        keep = gs.trusted(seen, lambda m: len(env.rows(m)), near) if seen else []
        if len(keep) >= FEWEST:
            break
    return keep, near


def folder(name: str, budget: int, run: int) -> Path:
    d = OUT / "logs" / name / f"{budget // 1000}k" / f"run{run}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def saved(name: str, op: str, budget: int, run: int) -> gm.Train:
    """The training data of one run at one budget."""
    return pickle.loads((folder(name, budget, run) / f"{op}.pkl").read_bytes())  # noqa: S301


def main(name: str, budget: int, run: int, check: bool = True) -> int:
    """``check``: compare with the exact solver; without it the numbers of an earlier check stay."""
    d, t0 = folder(name, budget, run), time.time()
    f = d / "summary.json"
    old = json.loads(f.read_text())["operators"] if f.exists() and not check else {}
    steps = round(TRAIN_SHARE * budget)
    task, seen, starts = collect(name, steps, seed_of(budget, run))
    res: dict = {"domain": name, "budget": budget, "run": run, "seed": seed_of(budget, run),
                 "steps": steps, "seconds": round(time.time() - t0), "operators": {}}
    for op, env in task.envs.items():
        keep, near = kept(env, seen[op])
        row = {"visited": len({m for m, _ in seen[op]}), "tried": len(seen[op]),
               "kept_at_3": len(gs.trusted(seen[op], lambda m, e=env: len(e.rows(m)))),
               "kept": len(keep), "near": near}
        if keep:
            t = gs.train(env, seen[op], keep, starts[op])
            t.visited = gs.more_predicates(env, seen[op], t)
            (d / f"{op}.pkl").write_bytes(pickle.dumps(t))
            # the exact solver needs too much memory in CraftWorld and is slow on the largest log
            if check and name == "goldminer" and budget < BUDGETS[-1]:
                row["same_optimal_actions"] = gs.compare(t)["same_optimal_actions"]
        if op in old:
            if any(old[op][k] != row[k] for k in row):
                raise ValueError(f"{name} {op} {budget} run {run}: the collection changed")
            row = old[op]
        res["operators"][op] = row
        print(name, budget, run, op, json.dumps(row), flush=True)
    if not old:
        res["seconds_with_check"] = round(time.time() - t0)
        f.write_text(json.dumps(res, indent=1))
    return 0


def table() -> int:
    print("| Domain | Operator | Budget | Kept at 3 steps, five runs | Kept | Rule relaxed | "
          "Right optimal actions |\n|---|---|---|---|---|---|---|")
    for name in NAMES:
        for op in gt.OPS[name]:
            for b in BUDGETS:
                rows = [json.loads(f.read_text())["operators"][op] for f in sorted(
                    (OUT / "logs" / name / f"{b // 1000}k").glob("run*/summary.json"))]
                right = [r["same_optimal_actions"] for r in rows if "same_optimal_actions" in r]
                at_3, kept_ = ([f"{r[k]:,}" for r in rows] for k in ("kept_at_3", "kept"))
                print(f"| {name} | {op} | {b // 1000}k | {', '.join(at_3)} | {', '.join(kept_)} | "
                      f"{sum(r['near'] < gs.NEAR for r in rows)} of {len(rows)} | "
                      f"{f'{min(right):.3f} to {max(right):.3f}' if right else 'not checked'} |")
    return 0


if __name__ == "__main__":
    from reprel.rddl import sample_efficiency as _m  # pickles name the module, not __main__

    a = sys.argv[1:]
    raise SystemExit(_m.table() if a[0] == "table" else
                     _m.main(a[1], int(a[2]), int(a[3]), a[0] == "collect"))
