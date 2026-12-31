"""Splits the "loop" failures on the final maps: closed loops, which no draw of the policy leaves,
and random wandering to the step limit. Same episodes as ``loop_free_score.py final``.

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 PYTHONPATH=. OMP_NUM_THREADS=1
    python results/studies/learning_rate/loop_kinds.py DOMAIN VERSION      # loop_free/kinds_*.json
    python results/studies/learning_rate/loop_kinds.py table

An episode that visits a state twice and reaches the step limit is counted by the states that the
policy can reach from its last state within the operator. closed: they are all known and none ends
the operator. wander: one of them ends it. large: more than ``MOST`` states, no end among them, so
neither is shown.
"""

from __future__ import annotations

import multiprocessing as mp
import random
import sys
from collections import deque

import loop_free as lf
import loop_free_score as ls
import new_maps as nm
import numpy as np

from reprel.rddl import grid_task as gt
from reprel.rddl import same_no_feedback as nf
from reprel.rddl import same_validate as sv

MOST, KINDS = 3000, ("closed", "wander", "large")


def kind(task: gt.Task, agents: dict, node: gt.Node, memo: dict) -> str:
    op, seen, todo = node[0], {node}, deque([node])
    while todo:
        at = todo.popleft()
        if at not in memo:
            memo[at] = agents[at[0]].best(task.envs[at[0]], at[1])
        for r in memo[at]:
            new = task.step(at, r)[1]
            if new in (gt.DONE, gt.FAILED) or new[0] != op:
                return "wander"
            if new not in seen:
                seen.add(new)
                todo.append(new)
        if len(seen) > MOST:
            return "large"
    return "closed"


def episode(task: gt.Task, agents: dict, node: gt.Node, plan: int, rng: random.Random,
            memo: dict, known: dict) -> tuple[str, str]:
    """(outcome, operator), with the draws of ``around.episode``. Only the normal limit counts."""
    seen, back = {node}, False
    for _ in range(task.limit):
        if node not in memo:
            memo[node] = agents[node[0]].best(task.envs[node[0]], node[1])
        if not memo[node]:
            return "unseen", node[0]
        op, node = node[0], task.step(node, rng.choice(memo[node]))[1]
        if node in (gt.DONE, gt.FAILED):
            return "solved" if node == gt.DONE else "broken", op
        back |= node in seen
        seen.add(node)
    if not back:
        return "limit", node[0]
    if node not in known:
        known[node] = kind(task, agents, node, memo)
    return known[node], node[0]


AGENTS: dict = {}  # (rule, run) -> operator -> table; set before the fork


def _part(j: tuple) -> tuple:
    """The episodes on a few maps of a set, in a process of its own: a wandering agent meets so many
    states that all maps together need over 15 GB."""
    dom, rule, n, t, maps = j
    nm.wait_for_memory(20)
    task, memo, known, out = gt.Task(dom, t), {}, {}, {}
    for i, (k, s, c) in enumerate(gt.saved_starts(dom, t)):
        if k in maps:
            node = task.enter(k, s)
            for seed in range(5):
                x = "|".join(episode(task, AGENTS[rule, n], node, c, random.Random(
                    1000 * seed + i), memo, known))
                out[x] = out.get(x, 0) + 1
    return f"{rule}|{n}|{t}", out


def main(dom: str, version: str) -> None:
    p = sv.read(lf.OUT / f"picks_{dom}_{version}{ls.MAIN}.json")["picks"]
    rules = {"plan starts": {int(n): q for n, q in p.items() if all(q.values())}}
    if version == "through":
        rules["not filtered"] = ls.old_picks(dom)
    lf.use(version, dom)
    nm.sd.candidates = lambda _: {}
    nm.setup(dom)
    todo: list = []
    for rule, picks in rules.items():
        for n, q in picks.items():
            hs = {op: {sv.cid(h): h for h in lf.history(dom, op, n)} for op in q}
            AGENTS[rule, n] = {op: gt.Table(nm.values(dom, op, "llm", hs[op][c]), "zero")
                               for op, c in q.items()}
            for t in nf.TESTS[dom]:
                ks = sorted({k for k, _, _ in gt.saved_starts(dom, t)})
                todo += [(dom, rule, n, t, ks[x:x + 4]) for x in range(0, len(ks), 4)]
    res: dict = {}
    with mp.get_context("fork").Pool(1, maxtasksperchild=1) as pool:
        for key, out in pool.imap(_part, todo):
            for x, c in out.items():
                res.setdefault(key, {})[x] = res.get(key, {}).get(x, 0) + c
            print(dom, version, key, sum(res[key].values()), "episodes", flush=True)
    sv.write(lf.OUT / f"kinds_{dom}_{version}.json", res)


def table() -> None:
    print("| domain, distance, rule | runs | solved | " + " | ".join(KINDS)
          + " | limit | unseen | broken | where |\n" + "|---" * 10 + "|")
    for dom in lf.DOMAINS[:-1]:
        for v in ls.VERSIONS:
            res = sv.read(lf.OUT / f"kinds_{dom}_{v}.json")
            for rule in dict.fromkeys(k.split("|")[0] for k in res):
                rows = [{k: x / sum(r.values()) for k, x in r.items()}
                        for key, r in res.items() if key.startswith(rule + "|")]
                share = {k: float(np.mean([r.get(k, 0) for r in rows]))
                         for k in dict.fromkeys(k for r in rows for k in r)}
                cells = [sum(x for k, x in share.items() if k.split("|")[0] == o)
                         for o in ("solved", *KINDS, "limit", "unseen", "broken")]
                where = ", ".join(f"{k.replace('|', ' in ')} {x:.2f}" for k, x in sorted(
                    share.items(), key=lambda y: -y[1]) if x >= .005 and k[:6] != "solved")
                runs = len({k.split("|")[1] for k in res if k.startswith(rule + "|")})
                print(f"| {dom}, {v}, {rule} | {runs} | " + " | ".join(f"{c:.3f}" for c in cells)
                      + f" | {where} |")


if __name__ == "__main__":
    table() if sys.argv[1] == "table" else main(*sys.argv[1:])
