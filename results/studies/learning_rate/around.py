"""Zero-shot with distances "through" and "around" on the new test maps (PLAN.md, sixth addendum).

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 PYTHONPATH=. OMP_NUM_THREADS=1 BOXWORLD_NEW=1
    python results/studies/learning_rate/around.py picks DOMAIN VERSION   # one process per version
    python results/studies/learning_rate/around.py score DOMAIN VERSION
    python results/studies/learning_rate/around.py score DOMAIN VERSION rates   # eighth addendum
    python results/studies/learning_rate/around.py table
    python results/studies/learning_rate/around.py choice
"""

from __future__ import annotations

import json
import random
import sys

import new_maps as nm
import numpy as np

from reprel.rddl import grid_task as gt
from reprel.rddl import prompt_larger as pl
from reprel.rddl import same_validate as sv

OUT = nm.HOME / "around"
DOMAINS = ("minigrid", "dungeon", "craftworld", "goldminer")
VERSIONS = ("through", "around")
OUTCOMES = ("solved", "twice", "loop", "limit", "unseen", "broken")


def read(name: str) -> dict:
    f = OUT / f"{name}.json"
    return json.loads(f.read_text()) if f.exists() else {}


def write(name: str, x: dict) -> None:
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(x, indent=1))


def setup(dom: str, version: str) -> dict:
    """run -> operator -> the working candidates."""
    nm.base.V = version
    nm.sd.candidates = lambda _: {}  # no D2L here
    return nm.setup(dom)[0]


def picks(dom: str, version: str) -> None:
    """The rule of ``new_maps.picks`` for "held"."""
    llm, out, val = setup(dom, version), {}, {}
    nm.cases(dom)
    for n, ops in llm.items():
        out[n] = {}
        for op, hs in ops.items():
            for h in hs:
                nm.wait_for_memory()
                val[f"{n}|{op}|{sv.cid(h)}"] = nm._alone((dom, "llm", n, op, sv.cid(h), h))[-1]  # noqa: SLF001

            def rank(h: dict, n: int = n, op: str = op) -> tuple:
                got = val[f"{n}|{op}|{sv.cid(h)}"]
                return -round(got[0], 2), round(got[1], 2), *pl.RULES[""](h["result"])
            out[n][op] = sv.cid(min(hs, key=rank))
        print(dom, version, n, out[n], flush=True)
    write(f"picks_{dom}_{version}", {"picks": out, "validation": val})
    if version == "through":
        old = json.loads((nm.HOME / "picks" / f"{dom}.json").read_text())
        print("CHECK", dom, sum(out[n] == old[f"held_{n}"] for n in out), "of", len(out),
              "picks equal the saved ones", flush=True)


def episode(task: gt.Task, agents: dict, node: gt.Node, plan: int, rng: random.Random,
            memo: dict) -> list[bool]:
    """``OUTCOMES`` of one episode, with the random choices of ``new_maps.score``."""
    seen, back, how = {node}, False, "limit"
    for t in range(1, max(task.limit, 2 * plan) + 1):
        if node not in memo:
            memo[node] = agents[node[0]].best(task.envs[node[0]], node[1])
        if not memo[node]:
            how = "unseen"
            break
        node = task.step(node, rng.choice(memo[node]))[1]
        if node in (gt.DONE, gt.FAILED):
            how = "broken" if node == gt.FAILED else "solved" if t <= task.limit else "limit"
            return [how == "solved", node == gt.DONE and t <= 2 * plan, how == "limit" and back,
                    how == "limit" and not back, False, how == "broken"]
        back |= node in seen
        seen.add(node)
    return [False, False, how == "limit" and back, how == "limit" and not back, how == "unseen",
            False]


def score(dom: str, version: str, maps: str = "") -> None:
    if maps:  # the larger validation maps; this process builds no test set
        nm.rate_maps()
        nm.TESTS = nm.RATE_MAPS
    llm, p = setup(dom, version), read(f"picks_{dom}_{version}")["picks"]
    res = {}
    for t in nm.TESTS[dom]:
        for n, ops in llm.items():
            nm.wait_for_memory()
            agents = {op: gt.Table(nm.values(dom, op, "llm", next(
                h for h in hs if sv.cid(h) == p[str(n)][op])), "zero") for op, hs in ops.items()}
            task, by, memo = gt.Task(dom, t), {}, {}
            starts = [(k, task.enter(k, s), c) for k, s, c in gt.saved_starts(dom, t)]
            for seed in range(5):
                for i, (k, node, c) in enumerate(starts):
                    by.setdefault(k, []).append(episode(
                        task, agents, node, c, random.Random(1000 * seed + i), memo))
            res[f"{n}|{t}"] = [np.sum(by[k], 0).tolist() + [len(by[k])] for k in sorted(by)]
            x = np.sum(res[f"{n}|{t}"], 0)
            print(dom, version, n, t, dict(zip(OUTCOMES, (x[:-1] / x[-1]).round(3).tolist(),
                                               strict=True)), flush=True)
    write(f"score_{dom}_{version}{maps and '_' + maps}", res)


def choice() -> None:
    """The version that the larger validation maps choose, and the better one on the old test."""
    def runs(dom: str, v: str, maps: str) -> np.ndarray:
        by: dict = {}
        for k, m in read(f"score_{dom}_{v}{maps}").items():
            x = np.sum(m, 0)
            by.setdefault(k.split("|")[0], []).append(x[0] / x[-1])
        return np.array([np.mean(by[n]) for n in sorted(by)])
    print("| domain | validation: through | around | chosen | old test: through | around | "
          "better | runs where the choice is right |\n" + "|---" * 8 + "|")
    for dom in nm.RATE_MAPS:
        val, test = ([runs(dom, v, m) for v in VERSIONS] for m in ("_rates", ""))
        name = [VERSIONS[int(x[1].mean() > x[0].mean())] if x[0].mean() != x[1].mean() else "tie"
                for x in (val, test)]
        right = sum(np.sign(a - b) == np.sign(c - d)
                    for a, b, c, d in zip(*val, *test, strict=True))
        print(f"| {dom} | {val[0].mean():.2f} | {val[1].mean():.2f} | {name[0]} | "
              f"{test[0].mean():.2f} | {test[1].mean():.2f} | {name[1]} | {right} of 5 |")
        for what, x in (("validation", val), ("old test", test)):
            print(f"|  {what}, per run | {x[0].round(2).tolist()} | {x[1].round(2).tolist()} "
                  "| | | | | |")


def table() -> None:
    rng = np.random.default_rng(0)
    for k, what in enumerate(("normal step limit", "twice the plan's steps")):
        print(f"\n{what}\n\n| domain | through | around | around - through | "
              "failures that are loops, through | around |\n|---|---|---|---|---|---|")
        for dom in DOMAINS:
            share, draws, loops = {}, {}, {}
            sizes = nm.TESTS[dom]
            maps = {t: None for t in sizes}
            for v in VERSIONS:
                res = read(f"score_{dom}_{v}")
                x = {t: np.array([[m[k] / m[-1] for m in res[f"{n}|{t}"]] for n in range(5)])
                     for t in sizes}  # [run, map]
                runs = rng.integers(0, 5, (10_000, 5))
                for t in sizes:
                    if maps[t] is None:  # the same maps for both versions
                        maps[t] = rng.integers(0, x[t].shape[1], (10_000, x[t].shape[1]))
                draws[v] = np.mean([[x[t][r][:, m].mean() for r, m in zip(runs, maps[t],
                                                                          strict=True)]
                                    for t in sizes], 0)
                share[v] = np.mean([x[t].mean() for t in sizes])
                all_ = np.sum([m for r in res.values() for m in r], 0)
                fails = all_[-1] - all_[0]
                loops[v] = f"{all_[2] / fails:.0%} of {fails}" if fails else "no failures"

            def ci(d: np.ndarray) -> str:
                return "[{:+.2f}, {:+.2f}]".format(*np.percentile(d, [2.5, 97.5]))
            print(f"| {dom} | " + " | ".join(f"{share[v]:.2f} {ci(draws[v])}" for v in VERSIONS)
                  + f" | {share['around'] - share['through']:+.2f} "
                  f"{ci(draws['around'] - draws['through'])} | {loops['through']} | "
                  f"{loops['around']} |")


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    {"picks": picks, "score": score, "table": table, "choice": choice}[cmd](*a)
