"""Why does learning hurt in Box World with "around" in runs 0 and 4 and not in 1 to 3? A diagnosis:
nothing in the method may be tuned from it. Larger validation maps (``choice_maps``, 8 per size),
not the final ones; the learner is that of the curves, 5,000 steps, normalized start, rate .01.

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 PYTHONPATH=. OMP_NUM_THREADS=1 BOXWORLD_NEW=1
    python results/studies/learning_rate/why_boxworld.py            # writes why_boxworld.json
"""

from __future__ import annotations

import json
import random

import choice_maps as cm
import fresh_long as fl
import longer
import new_maps as nm
import numpy as np
from why_goldminer import greedy

from reprel.rddl import same_exact as se
from reprel.rddl import same_no_feedback as nf

DOM, STEPS, MAPS = "boxworld", (0, 5_000), 8


def ends(task: se.Task, agents: dict, seed: int) -> dict[str, float]:
    """Outcome and the operator at the end, as shares, with the starts and draws of ``success``."""
    rng, out = random.Random(seed), {}
    n = min(se.N_STARTS, len(task.starts))
    for k in np.random.default_rng(0).choice(len(task.starts), n, replace=False):
        i, how = task.starts[k], "loop"
        for _ in range(task.horizon):
            op, m = task.at[i]
            rows = agents[op].best(task.env[op], m)
            if not rows:
                how = "stop"
                break
            i = task.rows[i][rng.choice(rows)][0]
            if i in task.goal:
                how = "solved"
                break
        out[f"{how} {op}"] = out.get(f"{how} {op}", 0) + 1 / n
    return {k: round(v, 4) for k, v in out.items()}


def one(task: se.Task, vs: dict, seed: int) -> dict:
    ops = nf.OPS[DOM]
    new, old = ({op: nm.base.Rate(vs[op], "0.01", "low") for op in ops} for _ in range(2))
    curve = longer.learn(longer.Exact(task), new, lambda: se.success(
        task, new, random.Random(seed)), seed, STEPS)
    out: dict = {"curve": curve, "after": ends(task, new, seed), "old_table_for": {},
                 "new_table_for": {}, "changed": {}, "gap": {}}
    for op in ops:
        for name, a, b in (("old_table_for", new, old), ("new_table_for", old, new)):
            out[name][op] = se.success(task, {**a, op: b[op]}, random.Random(seed))
        q0, q1 = ({p: a.value(p) for p in vs[op].ids.values()} for a in (old[op], new[op]))
        n, states = new[op].n, {}
        for (x, b), p in vs[op].ids.items():
            states.setdefault(x, {})[b] = p
        out["changed"][op] = [{
            "state": str(x), "before": greedy(q0, ps), "after": greedy(q1, ps),
            "actions": {str(b): [n.get(p, 0), round(q0[p], 3), round(q1[p], 3)]
                        for b, p in ps.items()}}
            for x, ps in states.items() if any(n.get(p) for p in ps.values())
            and greedy(q0, ps) != greedy(q1, ps)]
        out["gap"][op] = {str(x): round(float(np.diff(sorted(q0[p] for p in ps.values())[-2:])[0]),
                                        3)
                          for x, ps in states.items()
                          if len(ps) > 1 and any(n.get(p) for p in ps.values())}
    return out


def main() -> None:
    fl.load_main(DOM, "around")
    cm.box_sets()
    out: dict = {}
    for w in cm.BOX:
        for k in range(MAPS):
            task = se.Task(DOM, f"{w} choice {k}")
            for pick, vs in nm.PICKS.items():
                x = out[f"{pick}|{w} {k}"] = one(task, vs, k % fl.GROUPS)
                print(pick, w, k, x["curve"], flush=True)
    (nm.HOME / "why_boxworld.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
