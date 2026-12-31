"""Scores of the loop-free picks and of D2L, and the choice between the distances (PLAN.md, tenth
addendum). The maps and the measure are those of ``choice_maps``. No LLM call.

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 PYTHONPATH=. OMP_NUM_THREADS=1 BOXWORLD_NEW=1
    python results/studies/learning_rate/loop_free_score.py choice DOMAIN VERSION
    python results/studies/learning_rate/loop_free_score.py choose         # loop_free/choices.json
    python results/studies/learning_rate/loop_free_score.py final DOMAIN VERSION
    python results/studies/learning_rate/loop_free_score.py table [twice]
    python results/studies/learning_rate/loop_free_score.py fails          # what fails, by operator

``final`` refuses to run before the picks and ``choices.json`` are committed.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
from collections.abc import Callable

import around as ar
import choice_maps as cm
import d2l_around as da
import loop_free as lf
import new_maps as nm
import numpy as np

from reprel.rddl import grid_task as gt
from reprel.rddl import same_no_feedback as nf
from reprel.rddl import same_validate as sv

MAIN = "_plans"  # Nick, December 31, 05:21 UTC
SETS = {"plan starts": MAIN, "every state": "", "starts only": "_starts"}
FAILS = ("loop", "limit", "unseen", "broken")
KINDS = ("picks", "no_validation")
VERSIONS = ("around", "through")


class Watch:
    """A task that remembers the operator in which the episode is."""

    def __init__(self, task: gt.Task, node: gt.Node) -> None:
        self.task, self.envs, self.op = task, task.envs, node[0]

    def step(self, node: gt.Node, row: int) -> tuple:
        out = self.task.step(node, row)
        if out[1] not in (gt.DONE, gt.FAILED):
            self.op = out[1][0]
        return out


_episode = ar.episode


def episode(task: gt.Task, agents: dict, node: gt.Node, plan: int, rng: random.Random,
            memo: dict) -> list[bool]:
    """``around.episode``, then ``FAILS`` for every operator: where a failed episode ended."""
    w = Watch(task, node)
    out = _episode(w, agents, node, plan, rng, memo)
    return out + [x and op == w.op for op in agents for x in out[2:]]


def name(pick: dict, run: int) -> str:
    """Of a complete pick; two rules with the same candidates share the score."""
    return f"{run}:" + ",".join(f"{op}={c}" for op, c in pick.items())


def old_picks(dom: str) -> dict[int, dict]:
    """The picks of the "through" curves: validation only, not filtered for loops."""
    p = json.loads((nm.HOME / "picks" / f"{dom}.json").read_text())
    return {n: p[f"held_{n}"] for n in range(5)}


def wanted(dom: str, version: str, part: str) -> dict[str, tuple[int, dict]]:
    """The complete picks of every set and kind."""
    out = {name(q, n): (n, q) for n, q in old_picks(dom).items()} \
        if (version, part) == ("through", "final") else {}
    for s in SETS.values():
        p = sv.read(lf.OUT / f"picks_{dom}_{version}{s}.json")
        for kind in KINDS:
            for n, pick in p.get(kind, {}).items():
                if all(pick.values()):
                    out[name(pick, int(n))] = int(n), pick
    return out


def tables(part: str) -> Callable[[str, str], dict]:
    def make(dom: str, version: str) -> dict:
        lf.use(version, dom)
        nm.sd.candidates = lambda _: {}
        nm.setup(dom)
        out = {}
        for k, (n, pick) in wanted(dom, version, part).items():
            hs = {op: {sv.cid(h): h for h in lf.history(dom, op, n)} for op in pick}
            out[k] = {op: nm.values(dom, op, "llm", hs[op][c]) for op, c in pick.items()}
        out["d2l"] = {op: nm.values(dom, op, "d2l", json.loads(
            nm.sr.d2l_file(version, dom, op).read_text())["greedy"]) for op in nf.OPS[dom]}
        if part == "final" and version == "around":
            da.use()
            out["d2l-held"] = da.values(dom, "held")
        elif part == "final":
            cs, p = da.candidates(dom), json.loads(
                (nm.HOME / "picks" / f"{dom}.json").read_text())["d2l-held"]
            out["d2l-held"] = {op: nm.values(dom, op, "d2l", cs[op][k]) for op, k in p.items()}
        return out
    return make


def score(part: str, dom: str, version: str) -> None:
    if part == "final":
        files = [str(lf.OUT / "choices.json"), *map(str, sorted(lf.OUT.glob("picks_*.json"))),
                 *map(str, sorted(da.OUT.glob("*.json")))]
        new = subprocess.run(["git", "status", "--porcelain", "--", *files],
                             capture_output=True, text=True, check=True).stdout
        if new or not (lf.OUT / "choices.json").exists():
            raise SystemExit(f"commit the picks and the choices first: {new}")
    cm.OUT, cm.tables, ar.episode = lf.OUT, tables(part), episode
    cm.score(dom, version, part)


def choose() -> None:
    """Per run the version with the higher success on the choice maps (two decimals, ties
    "through"); a version without a complete run cannot be chosen."""
    out: dict = {}
    cm.OUT = lf.OUT
    for dom in lf.DOMAINS:
        val = {}
        for v in VERSIONS:
            p = sv.read(lf.OUT / f"picks_{dom}_{v}{MAIN}.json").get("picks", {})
            val[v] = {n: x for n, x in p.items() if all(x.values())}
        got = {v: cm.success(dom, v, "choice") for v in VERSIONS}
        out[dom] = {}
        for n in map(str, range(5)):
            have = [v for v in VERSIONS if n in val[v]]
            x = {v: round(got[v][name(val[v][n], int(n))], 4) for v in have} if len(have) == 2 \
                else {}
            best = None if not have else have[0] if len(have) == 1 else \
                "around" if round(x["around"], 2) > round(x["through"], 2) else "through"
            out[dom][n] = {"complete": have, **x, "chosen": best}
        d = {v: got[v]["d2l"] for v in VERSIONS}
        out[dom]["d2l"] = {**{v: round(x, 4) for v, x in d.items()}, "chosen": "around" if round(
            d["around"], 2) > round(d["through"], 2) else "through"}
        print(dom, out[dom])
    sv.write(lf.OUT / "choices.json", out)


def table(twice: str = "") -> None:
    """Final maps: mean over 5 runs; a run without a complete pick counts as 0."""
    k = int(bool(twice))
    choices = json.loads((lf.OUT / "choices.json").read_text())
    cm.OUT = lf.OUT
    rows: dict = {}
    for dom in lf.DOMAINS:
        got = {v: cm.success(dom, v, "final", k) for v in VERSIONS}
        for v in VERSIONS:
            for label, s in SETS.items():
                p = sv.read(lf.OUT / f"picks_{dom}_{v}{s}.json")
                for kind in KINDS if p else ():
                    x = [got[v][name(q, int(n))] for n, q in p[kind].items() if all(q.values())]
                    rows.setdefault(f"{v}, {label}, {kind}", {})[dom] = sum(x) / 5, len(x)
        x = [got[c["chosen"]][name(sv.read(lf.OUT / f"picks_{dom}_{c['chosen']}{MAIN}.json")[
            "picks"][n], int(n))] for n, c in choices[dom].items() if n != "d2l" and c["chosen"]]
        rows.setdefault("larger maps choose", {})[dom] = sum(x) / 5, len(x)
        x = [got["through"][name(q, n)] for n, q in old_picks(dom).items()]
        rows.setdefault("through, not filtered for loops", {})[dom] = sum(x) / 5, 5
        for label, v, k2 in (("D2L around", "around", "d2l-held"),
                             ("D2L through", "through", "d2l-held"),
                             ("D2L around, size 8", "around", "d2l"),
                             ("D2L through, size 8", "through", "d2l"),
                             ("D2L size 8, larger maps choose", choices[dom]["d2l"]["chosen"],
                              "d2l")):
            rows.setdefault(label, {})[dom] = got[v][k2], 1
    print("| row | " + " | ".join(lf.DOMAINS) + " | mean |\n"
          + "|---" * (len(lf.DOMAINS) + 2) + "|")
    for label, x in rows.items():
        cells = [f"{x[d][0]:.2f} ({x[d][1]})" if d in x else "0.00 (0)" for d in lf.DOMAINS]
        print(f"| {label} | " + " | ".join(cells)
              + f" | {np.mean([x.get(d, (0,))[0] for d in lf.DOMAINS]):.2f} |")


def fails() -> None:
    """Final maps, main rule, picks: shares of all episodes, mean over sizes and runs."""
    print("| domain, distance | solved | " + " | ".join(FAILS) + " | in which operator |\n"
          + "|---" * 7 + "|")
    for dom in lf.DOMAINS[:-1]:  # Box World's scores have no outcomes
        for v in VERSIONS:
            res = sv.read(lf.OUT / f"final_{dom}_{v}.json")
            x = []
            for n, q in sv.read(lf.OUT / f"picks_{dom}_{v}{MAIN}.json")["picks"].items():
                if all(q.values()):
                    x += [np.sum(m, 0)[:-1] / np.sum(m, 0)[-1] for k, m in res.items()
                          if k.startswith(name(q, int(n)) + "|")]
            if not x:
                continue
            y = np.mean(x, 0)
            by = y[6:].reshape(len(nf.OPS[dom]), len(FAILS))
            where = [f"{op} {f} {by[i, j]:.3f}" for i, op in enumerate(nf.OPS[dom])
                     for j, f in enumerate(FAILS) if by[i, j] > 0]
            print(f"| {dom}, {v} | {y[0]:.3f} | " + " | ".join(f"{z:.3f}" for z in y[2:6])
                  + " | " + ", ".join(where) + " |")


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    if cmd in ("choice", "final"):
        score(cmd, *a)
    else:
        {"choose": choose, "table": table, "fails": fails}[cmd](*a)
