"""The rule on one distance as D2L can write it: zero or infinite, and the sign of its change by the
whole action, not by the cell the action points at. Zero-shot on the larger maps.

GRID_SAMPLED=1 PYTHONHASHSEED=0 PYTHONPATH=. python results/studies/distances/d2l_style.py DOMAIN VERSION
"""

import json
import multiprocessing as mp
import sys

import numpy as np

from reprel.rddl import grid_domains as gd
from reprel.rddl import grid_run as gr
from reprel.rddl import grid_task as gt
from reprel.rddl import same_run as sr

name, version = sys.argv[1:3]
sr.use(version)
gt.STARTS = {t: gt.saved_starts(name, t) for t in gd.grid(name).tests}
gt.VALUES = {}
for op in gt.OPS[name]:
    train = gr.training(name, op)
    p = train.env.dom.operators[op].roles[0]
    f = ("n_concept_distance(c_primitive(agent-at,0),r_primitive(step,0,1),"
         f"c_some(r_inverse(r_primitive(at,0,1)),c_primitive(p-{p},0)))")
    gt.VALUES["rule", op] = gr.Values(train, sr.d2l_code(train, version, [f]))
jobs = [("rule", name, t, "zero", s) for s in gr.SEEDS for t in gt.STARTS]
out: dict = {}
with mp.get_context("fork").Pool(2, maxtasksperchild=1) as pool:
    for (_, _, t, _, _), r in pool.imap(gt._job, jobs):  # noqa: SLF001
        out.setdefault(t, []).append(r["done"])
print(name, version, json.dumps(out), {t: round(float(np.mean(v)), 3) for t, v in out.items()})
