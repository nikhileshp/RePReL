"""Few-shot when the abstraction may change on the new map (no LLM call).

Every 10,000 steps, Q-values of the ground states are computed from the transitions the agent has
made on the test maps so far. An abstract state with a counterexample there (no abstract action is
best in all the fully tried ground states it merges) is split into its ground states, which start
from its current values. Everything else keeps its abstraction. The split is made again each time,
so a false counterexample goes away. (Exploring the test maps completely for their exact Q* needs
more memory than the machine has.)

    python -m reprel.rddl.same_split DOMAIN SIZE none|split|split0|ground [steps] [jobs] [seeds]

``split0`` is ``split`` with the split states starting from the TRAINING values, which learning on
the new map may already have damaged in ``split``. ``ground`` splits every abstract state (the control: does it matter WHICH states are split?).
"""

from __future__ import annotations

import multiprocessing as mp
import sys
import time
from itertools import islice

import numpy as np

from . import grid_domains as gd
from . import grid_run as gr
from . import grid_task as gt
from . import same_prompt as sp
from . import same_run as sr
from . import same_validate as sv

RULES = ("now", "now-fewest", "held3")
TOL = 1e-6
TERMINAL = gt.TERMINAL_REWARD


class Split(gt.Table):
    """``how``: which members have their own values, started from their abstract state's."""

    def __init__(self, v: gr.Values, how: str) -> None:
        super().__init__(v, "warm")
        self.how, self.own, self.bad = how, {}, set()
        self.tried: dict[int, dict[int, int]] = {}
        self.env: gd.Env | None = None
        self.calls, self.log, self.x = 0, [], {}
        self.names: list = []

    def _own(self, env: gd.Env, m: int) -> list[float] | None:
        if self.how == "none":
            return None
        if self.how != "ground":
            if m not in self.x:
                ps = self.v.pairs(env, m)
                while len(self.names) < len(self.v.ids):  # ids are numbered in insertion order
                    self.names += [x for x, _ in islice(self.v.ids, len(self.names), None)]
                self.x[m] = self.names[ps[0]] if ps else None
            if self.x[m] not in self.bad:
                return None
        if m not in self.own:
            q0 = dict(enumerate(self.v.q0)) if self.how == "split0" else self.q
            self.own[m] = [float(q0.get(p, self.v.default)) for p in self.v.pairs(env, m)]
        return self.own[m]

    def values(self, env: gd.Env, m: int) -> list[float]:
        return self._own(env, m) or super().values(env, m)

    def act(self, env, m, rng) -> int:  # noqa: ANN001
        q = self._own(env, m)
        if not q:
            return super().act(env, m, rng)
        if rng.random() < gr.EPSILON:
            return rng.randrange(len(q))
        top = max(q)
        return rng.choice([r for r, x in enumerate(q) if x == top])

    def learn(self, env, m, r, target) -> None:  # noqa: ANN001
        self.env = env
        self.tried.setdefault(m, {})[r] = env.outcome(env.rows(m)[r][1])
        q = self._own(env, m)
        if q:
            q[r] += gr.ALPHA * (target - q[r])
        else:
            super().learn(env, m, r, target)

    def refit(self) -> None:
        """Called every 2,500 steps; looks for counterexamples every 10,000."""
        self.calls += 1
        if self.calls % 4 or self.how not in ("split", "split0") or not self.tried:
            return
        env, at = self.env, {m: i for i, m in enumerate(self.tried)}
        rows = [(at[m], r, j) for m, rs in self.tried.items() for r, j in rs.items()]
        i, j = np.array([x[0] for x in rows]), np.array([x[2] for x in rows])
        low = gd.STEP_REWARD / (1 - gr.GAMMA) - TERMINAL
        reward = np.array([env.reward(m, r) for m, rs in self.tried.items() for r in rs]) + (
            TERMINAL) * ((j == gd.SUCCESS) * 1.0 - (j == gd.FAILURE))
        to = np.array([at.get(int(x), -1) if x >= 0 else -1 for x in j])
        v = np.full(len(at), low)
        for _ in range(500):
            q = reward + gr.GAMMA * np.where(to >= 0, v[to], np.where(j >= 0, low, 0.0))
            new = np.full(len(v), low)
            np.maximum.at(new, i, q)
            if np.abs(new - v).max() < TOL / 10:
                break
            v = new
        best = q >= v[i] - TOL
        ok: dict = {}
        opt: dict[int, dict[int, bool]] = {}
        for (_, r, _), m, o in zip(rows, [m for m, rs in self.tried.items() for _ in rs], best,
                                   strict=True):
            opt.setdefault(m, {})[r] = bool(o)
        for m, rs in opt.items():
            bs = self.v.pairs(env, m)  # within one abstract state: its actions
            if len(rs) < len(bs) or v[at[m]] <= low + 1:
                continue  # not every action tried, or no way to the end known
            x = self.x[m]
            good = set(bs) - {b for r, b in enumerate(bs) if not rs[r]}
            ok[x] = ok[x] & good if x in ok else good
        self.bad = {x for x, g in ok.items() if not g}
        inside = sum(self.x[m] in self.bad for m in self.tried)
        self.log.append([len(self.bad), len(ok), inside, len(self.tried)])


def _job(j: tuple) -> tuple:
    m, name, t, how, s = j
    task = gt.Task(name, t)
    agents = {op: Split(gt.VALUES[m, op], how) for op in gt.OPS[name]}
    starts = [(task.enter(k, x), n) for k, x, n in gt.STARTS[t]]
    done = gt.learn(task, agents, starts, s)
    return j, {"done": done, "split": {op: a.log for op, a in agents.items()}}


def main(name: str, size: str, how: str, steps: str = "100000", jobs: str = "4",
         seeds: str = "1") -> int:
    gr.STEPS, gr.EVERY = int(steps), 10_000
    sr.use(sv.VERSION)
    t, t0 = f"{size} new", time.time()
    f = sv.HOME / "split" / f"{name}_{size}_{how}.json"
    res = sv.read(f)
    gt.STARTS = {t: gt.saved_starts(name, t)}
    sv.TRAIN.update({op: gr.training(name, op) for op in gt.OPS[name]})
    gt.VALUES, names, new = {}, {}, {}
    for k, p in sv.picks(name).items():
        if k.partition("_")[0] in RULES:
            names[k] = m = f"{k.rpartition('_')[2]}:" + ",".join(
                sv.cid(p[op]) for op in gt.OPS[name])
            new.update({(m, op): h["cand"] for op, h in p.items()})
    with mp.get_context("fork").Pool(int(jobs)) as pool:
        for m, op, cand, x in pool.imap_unordered(sv._values,  # noqa: SLF001
                                                  [(*k, c) for k, c in new.items()]):
            gt.VALUES[m, op] = v = gr.Values.__new__(gr.Values)
            vars(v).update(x, code=sp.gp.candidate_code(cand))
    todo = [(m, name, t, how, s) for s in gr.SEEDS[:int(seeds)] for m in sorted(set(names.values()))
            if f"{m}|{t}|{s}" not in res]
    print(len(todo), "jobs", f"{time.time() - t0:.0f}s", flush=True)
    with mp.get_context("fork").Pool(int(jobs), maxtasksperchild=1) as pool:
        for (m, _, _, _, s), r in pool.imap_unordered(_job, todo):
            res[f"{m}|{t}|{s}"] = r
            sv.write(f, res)
            print(f"[{time.time() - t0:.0f}s]", m, s, r["done"][0], r["done"][-1], {o: x[-1:] for o, x in r["split"].items()},
                  flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
