"""Few-shot with other learning rates, nothing else changed (temporary probe, writes only to temp)."""
import sys, json, multiprocessing as mp, numpy as np
from reprel.rddl import same_run as sr, same_prompt as sp, grid_run as gr, grid_task as gt, grid_domains as gd, prompt_larger as pl
name, version, props = sys.argv[1:4]
sr.PROPOSALS = props; sr.use(version); ops = gt.OPS[name]
trains = {op: gr.training(name, op) for op in ops}
gt.STARTS = {t: gt.saved_starts(name, t) for t in gd.grid(name).tests}; gt.VALUES = {}
for n, hist in sr.llm_runs(name, ops, version, {}).items():
    for op, h in hist.items():
        for x in h: x["result"]["growth"] = {"new": x["result"].get("new", 0)}
        gt.VALUES[f"llm_{n}", op] = gr.Values(trains[op], sp.gp.candidate_code(min(h, key=lambda x: pl.RULES[""](x["result"]))["cand"]))
base = gt.Table.learn
def decay(self, env, m, r, target):
    p = self.v.pairs(env, m)[r]; c = self.__dict__.setdefault("n", {}); c[p] = c.get(p, 0) + 1
    old = self.q.get(p, self.v.default); self.q[p] = old + .1 / (1 + c[p] / 50) * (target - old)
def go(j):
    kind, rest = j[0], j[1:]
    gt.Table.learn = decay if kind == "decay" else base
    gr.ALPHA = {"0.1": .1, "0.01": .01, "decay": .1}[kind]
    if hasattr(gt, "ALPHA"): gt.ALPHA = gr.ALPHA
    return kind, rest[2], gt._job(rest)[1]
jobs = [(k, f"llm_{n}", name, t, "warm", s) for k in ("0.1", "0.01", "decay") for n in range(5) for t in gt.STARTS for s in (0, 1, 2)]
with mp.get_context("fork").Pool(14, maxtasksperchild=1) as p: res = p.map(go, jobs, chunksize=1)
for k in ("0.1", "0.01", "decay"):
    c = np.array([r for a, _, r in res if a == k])
    print(name, version, "alpha", k, "mean curve", np.round(c.mean(0), 2).tolist(), "final %.2f" % c[:, -1].mean(), "jump between checkpoints %.2f" % np.abs(np.diff(c[:, 1:], axis=1)).mean(), flush=True)
