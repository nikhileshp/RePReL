"""Few-shot for longer: the same picks and test maps as ``same_validate test DOMAIN warm``, with
more steps, counting how much of the experience is in abstract pairs that training never saw.

    python -m reprel.rddl.same_longer DOMAIN [steps] [jobs] [seeds] [rate] [size,size]

``rate``: "const" (learning rate .1, as everywhere), "low" (.01), "decay" (.1 * 1000 / (1000 + n)
after n updates of the pair).
"""

from __future__ import annotations

import multiprocessing as mp
import sys
import time
from collections import Counter

from . import grid_run as gr
from . import grid_task as gt
from . import same_prompt as sp
from . import same_run as sr
from . import same_validate as sv

RATE = "const"
RULES = ("now", "now-fewest", "held3")


class Counted(gt.Table):
    """Counts, per block of ``gr.EVERY`` steps: steps in a state without any trained pair, steps
    whose own pair is untrained, untrained pairs met for the first time."""

    def __init__(self, v: gr.Values, log: list[list[int]], clock: list[int]) -> None:
        super().__init__(v, "warm")
        self.log, self.clock, self.new, self.n = log, clock, set(), Counter()

    def learn(self, env, m, r, target) -> None:  # noqa: ANN001
        ps = self.v.pairs(env, m)
        k = self.clock[0] // gr.EVERY
        while len(self.log) <= k:
            self.log.append([0, 0, 0])
        self.log[k][0] += all(p >= self.v.seen for p in ps)
        self.log[k][1] += ps[r] >= self.v.seen
        if ps[r] >= self.v.seen and ps[r] not in self.new:
            self.new.add(ps[r])
            self.log[k][2] += 1
        self.clock[0] += 1
        p = ps[r]
        self.n[p] += 1
        rate = {"const": gr.ALPHA, "low": gr.ALPHA / 10,
                "decay": gr.ALPHA * 1000 / (999 + self.n[p])}[RATE]
        old = self.q.get(p, self.v.default)
        self.q[p] = old + rate * (target - old)


def _job(j: tuple) -> tuple:
    m, name, t, s = j
    task, log, clock = gt.Task(name, t), [], [0]
    starts = [(task.enter(k, x), n) for k, x, n in gt.STARTS[t]]
    agents = {op: Counted(gt.VALUES[m, op], log, clock) for op in gt.OPS[name]}
    return j, {"done": gt.learn(task, agents, starts, s), "unseen": log,
               "trained_pairs": sum(gt.VALUES[m, op].seen for op in gt.OPS[name])}


def main(name: str, steps: int = 300_000, jobs: int = 4, seeds: int = 1, rate: str = "const",
         sizes: str = "") -> int:
    global RATE
    RATE = rate
    tests = [f"{x} new" for x in sizes.split(",") if x] or sv.TESTS[name]
    gr.STEPS, gr.EVERY = steps, 10_000
    sr.use(sv.VERSION)
    f = sv.HOME / "longer" / f"{name}_{steps // 1000}k{"" if rate == "const" else "_" + rate}.json"
    res = sv.read(f)
    gt.STARTS = {t: gt.saved_starts(name, t) for t in tests}
    gt.VALUES = {}
    sv.TRAIN.update({op: gr.training(name, op) for op in gt.OPS[name]})
    names, new = {}, {}
    for k, p in sv.picks(name).items():
        if k.partition("_")[0] in RULES:
            names[k] = m = f"{k.rpartition('_')[2]}:" + ",".join(
                sv.cid(p[op]) for op in gt.OPS[name])
            new.update({(m, op): h["cand"] for op, h in p.items()})
    sv.write(f.with_name(f"{name}_picks.json"), names)
    with mp.get_context("fork").Pool(jobs) as pool:
        for m, op, cand, x in pool.imap_unordered(sv._values,  # noqa: SLF001
                                                  [(*k, c) for k, c in new.items()]):
            gt.VALUES[m, op] = v = gr.Values.__new__(gr.Values)
            vars(v).update(x, code=sp.gp.candidate_code(cand))
    todo = [(m, name, t, s) for s in gr.SEEDS[:seeds] for t in tests
            for m in sorted(set(names.values())) if f"{m}|{t}|{s}" not in res]
    print(len(todo), "jobs", flush=True)
    t0 = time.time()
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for k, ((m, _, t, s), r) in enumerate(pool.imap_unordered(_job, todo), 1):
            res[f"{m}|{t}|{s}"] = r
            sv.write(f, res)
            print(f"[{time.time() - t0:.0f}s] {k}/{len(todo)}", m, t, s, r["done"][-1],
                  flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], *map(int, sys.argv[2:5]), *sys.argv[5:]))
