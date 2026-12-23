"""Do the zero-shot failures of the generated features sit where the shortest path is a detour?
A start is direct if its fewest steps equal the distance ignoring obstacles (Grid.bound), else a
detour.

Run from the root of branch claude/project-thread-1m95s9 (PR #6): python detour.py office pickup
with GRID_SAMPLED=1 for Q* learned from samples (collect first: python -m reprel.rddl.grid_sampled).
*_exact.txt and the dungeon files: exact Q*, old Python simulators (26695a61)."""
import random
import sys

import numpy as np

sys.path.insert(0, ".")
from reprel.rddl import grid_domains as gd
from reprel.rddl import grid_propose as gp
from reprel.rddl import grid_run as gr

name, op = sys.argv[1:3]
tr, g = gr.training(name, op), gd.grid(name)
runs = {k: gr.Values(tr, gp.candidate_code(h["cand"])) for k, h in gr.haiku_runs(name, op).items()}
for t in g.tests:
    env = gr.test_env(name, op, t)
    starts = gr.test_starts(env, gr.OUT / "starts" / f"{name}_{op}_{t.replace(' ', '_')}.json")
    extra = np.array([n - g.bound(op, env.members[m][1], env.binding(m)) for m, n in starts])
    assert extra.min() >= 0
    tot = []
    for v in runs.values():
        def best(m: int, v=v) -> list[int]:
            q = [round(v.q0[p], 9) if p < v.seen else None for p in v.pairs(env, m)]
            top = max((x for x in q if x is not None), default=None)
            return [] if top is None else [r for r, x in enumerate(q) if x == top]
        r = np.array([[gr.rollout(env, m, n, best, random.Random(1000 * s + k))
                       for k, (m, n) in enumerate(starts)] for s in gr.SEEDS], float).mean(0)
        tot.append(np.c_[r[:, 0], r[:, 2], 1 - r[:, 0] - r[:, 2]])
    a = np.array(tot)  # runs, starts, (solved, unseen, wrong)
    print(f"{name} {op} / {t}: all {np.round(a.mean((0, 1)), 2)}")
    for lab, m in (("direct", extra == 0), ("detour", extra > 0)):
        if m.any():
            print(f"   {lab} {m.mean():.2f} of starts: solved/unseen/wrong "
                  f"{np.round(a[:, m].mean((0, 1)), 2)}"
                  f"  solved per run {np.round(a[:, m, 0].mean(1), 2)}")
    n = np.array([x for _, x in starts])  # the same comparison among starts of similar length
    for lo, hi in ((1, 5), (6, 9), (10, 99)):
        b = (n >= lo) & (n <= hi)
        cells = [f"{lab} n={(m & b).sum()} {a[:, m & b, 0].mean():.2f}" for lab, m in
                 (("direct", extra == 0), ("detour", extra > 0)) if (m & b).any()]
        print(f"   fewest {lo}-{hi}, solved: {', '.join(cells)}")
