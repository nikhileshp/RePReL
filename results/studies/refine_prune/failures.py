"""Why zero-shot episodes of the picks fail in five domains (whole task, and each grid operator
alone). No LLM calls. A process per job: ``Values`` keys its cache by the id of the environment.

    GRID_SAMPLED=1 PYTHONHASHSEED=0 PYTHONPATH=. python results/studies/refine_prune/failures.py <domain>
"""

import sys, json, multiprocessing as mp
from pathlib import Path
from reprel.rddl import prompt_ablation_test as pt

d = sys.argv[1]
out = Path("results/studies/refine_prune/proposals").resolve()
c = {m: v for m, v in pt.picks(out, d).items()}
if d == "blocksworld":
    from reprel.rddl import planning_task as mod

    pt.blocks(d, c, [*pt.SETS[d]])
else:
    from reprel.rddl import grid_task as mod

    pt.grids(d, c, [])
pt.JOB[:] = [mod._job]
todo = [(m, d, t, "zero", s) for m in c for t in mod.STARTS for s in range(5)]
R = []
with mp.get_context("fork").Pool(4, maxtasksperchild=1) as p:
    for (m, _, t, _, s), r in p.imap_unordered(pt._call, todo):
        R.append((m, t, s, r))
ops = {}
if d != "blocksworld":
    from reprel.rddl import grid_run as gr, grid_domains as gd

    def f(j):
        (m, op), t = j
        e = gr.test_env(d, op, t)
        v = mod.VALUES[m, op]
        return m, op, t, gr.zero_shot(v, e, gr.test_starts(e, gr.starts_file(d, op, t)))

    globals()["f"] = f
    pt.JOB[:] = [f]
    with mp.get_context("fork").Pool(4, maxtasksperchild=1) as p:
        ops = p.map(pt._call, [(k, t) for k in mod.VALUES for t in gd.grid(d).tests], chunksize=1)
json.dump({"task": R, "ops": ops}, open(out / f"failures/{d}.json", "w"))
