"""Why does learning hurt in Gold Miner? Exploratory, on final maps ("through", picks of the running
curves): nothing in the method may be tuned from it. The learner is unchanged; its first 5,000 steps
are run again and must give the saved scores.

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 PYTHONPATH=. OMP_NUM_THREADS=1
    python results/studies/learning_rate/why_goldminer.py            # writes why_goldminer.json
"""

from __future__ import annotations

import json
import random

import fresh_long as fl
import longer
import loop_free_score as ls
import new_maps as nm
import numpy as np

from reprel.rddl import grid_task as gt
from reprel.rddl import same_no_feedback as nf

DOM, MAPS, STEPS = "goldminer", "10x10 fresh", (0, 5_000)
COLUMNS = ("solved", "twice", *ls.FAILS)


def greedy(q: dict[int, float], pairs: dict) -> list:
    """The abstract actions with the highest value (9 digits, as ``Table.best``)."""
    top = max(round(q[p], 9) for p in pairs.values())
    return sorted(str(b) for b, p in pairs.items() if round(q[p], 9) == top)


def ends(task: gt.Task, agents: dict, starts: list, seed: int) -> list[float]:
    """``COLUMNS``, then ``FAILS`` for every operator, as shares of the episodes."""
    memo: dict = {}
    return np.mean([ls.episode(task, agents, node, n, random.Random(1000 * seed + k), memo)
                    for k, (node, n) in enumerate(starts)], 0).round(4).tolist()


def one(pick: str, g: int, saved: list) -> dict:
    ops = nf.OPS[DOM]
    vs = nm.PICKS[pick]
    agents = {op: nm.base.Rate(vs[op], "0.01", "low") for op in ops}
    before = {op: nm.base.Rate(vs[op], "0.01", "low") for op in ops}
    task, rows = fl.grid(DOM, MAPS, g)
    starts = [(task.enter(k, s), n) for k, s, n in rows]
    curve = longer.learn(longer.Grid(task), agents, lambda: nm.score(
        task, agents, starts, (g,))[gt.DONE], g, STEPS)
    if curve != saved:
        raise RuntimeError(f"{pick} {g}: {curve} is not the saved {saved}")
    out: dict = {"curve": curve, "before": ends(task, before, starts, g),
                 "after": ends(task, agents, starts, g), "old_table_for": {}, "new_table_for": {},
                 "changed": {}}
    for op in ops:
        for name, a, b in (("old_table_for", agents, before), ("new_table_for", before, agents)):
            out[name][op] = nm.score(task, {**a, op: b[op]}, starts, (g,))[gt.DONE][0]
        states: dict = {}
        for (x, b), p in vs[op].ids.items():
            states.setdefault(x, {})[b] = p
        q0, q1 = ({p: a.value(p) for p in vs[op].ids.values()} for a in (before[op], agents[op]))
        n = agents[op].n
        out["changed"][op] = [{
            "state": str(x), "before": greedy(q0, ps), "after": greedy(q1, ps),
            "actions": {str(b): [n.get(p, 0), round(q0[p], 3), round(q1[p], 3)]
                        for b, p in ps.items()}}
            for x, ps in states.items() if greedy(q0, ps) != greedy(q1, ps)]
        out["changed"][op + " visited"] = sum(any(n.get(p) for p in ps.values())
                                              for ps in states.values())
    return out


def main() -> None:
    nm.load(DOM, final=True, rules=(nm.LONG_RULES["llm"],))
    f = nm.HOME / "fresh_llm" / f"{DOM}.json"
    old, out = json.loads(f.read_text()), {}
    for pick in sorted(nm.PICKS):
        for g in range(fl.GROUPS):
            out[f"{pick}|{g}"] = one(pick, g, old[f"{pick}|{MAPS}#{g}|0.01|low|{g}"][:2])
            print(pick, g, out[f"{pick}|{g}"]["curve"], flush=True)
    (nm.HOME / "why_goldminer.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
