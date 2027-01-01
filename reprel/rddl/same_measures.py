"""Loops and episode reward of every LLM candidate, on the training maps and the validation maps,
for the saved runs, the runs without feedback and the rounds 4 to 6 (no LLM call).

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 BOXWORLD_NEW=1 OMP_NUM_THREADS=1
    python -m reprel.rddl.same_measures DOMAIN SIDE [jobs]     # feedback, none, more or loops
    python -m reprel.rddl.same_measures table

One operator alone, the greedy policy of the abstraction (best mean training Q-value, ties at
random), up to 60 starts x 3 seeds, as in ``same_loops``. A run stops after four times the fewest
steps + 10. Its reward: the environment's reward of each step, +11 at the operator's end, -11 if it
fails, undiscounted.
"reached": the operator's end; "loop": stopped by the limit after coming back to a ground state.
"no loops" holds for a candidate if every run on the training maps reaches the end.
"""

from __future__ import annotations

import multiprocessing as mp
import random
import sys

import numpy as np

from . import grid_domains as gd
from . import grid_run as gr
from . import grid_task as gt
from . import same_exact as se
from . import same_no_feedback as nf
from . import same_run as sr
from . import same_validate as sv
from . import same_validate_exact as sx
from .taxi_exact import TERMINAL_REWARD

N, SEEDS = 60, 3
FIRST = {"feedback": 1, "none": 2, "more": 4, "loops": 2}  # its first own round
WHAT = ("reached", "loop", "reward", "unseen")
ENVS: dict = {}
TRAIN: dict = {}


def remember() -> None:
    """The states and actions that the features see are the same for every candidate: they are made
    once per process and operator, at most two environments (training and validation) at a time. Results equal those without it (179 Gold Miner candidates)."""
    gp, kept = sv.sp.gp, {}

    def once(f, env: gd.Env, m: int, *a: object) -> object:  # noqa: ANN001
        if id(env) not in kept:
            if len(kept) == 2:
                kept.clear()
            kept[id(env)] = {}
        d = kept[id(env)]
        if m not in d:
            d[m] = f(env, m, *a)
        return d[m]
    acts, view, seen = gp.acts, gp.view, {}

    def one(dom: gd.Grid, s: object) -> object:
        if len(seen) > 60_000:
            seen.clear()
        if s not in seen:
            seen[s] = view(dom, s)
        return seen[s]
    gp.acts = lambda env, m, old=False: once(acts, env, m, old)
    gp.view = one


def rollout(env: gd.Env, m: int, fewest: int, best, rng: random.Random) -> tuple:  # noqa: ANN001
    seen, back, total = {m}, False, 0.
    for _ in range(4 * fewest + 10):
        rows = best(m)
        if not rows:
            return 0, 0, total, 1
        r = rng.choice(rows)
        total += env.reward(m, r)
        m = env.outcome(env.rows(m)[r][1])
        if m < 0:
            ok = m == gd.SUCCESS
            return int(ok), 0, total + TERMINAL_REWARD * (1 if ok else -1), 0
        back = back or m in seen
        seen.add(m)
    return 0, int(back), total, 0


def measure(env: gd.Env, starts: list[tuple[int, int]], best) -> dict:  # noqa: ANN001
    memo: dict = {}

    def once(m: int) -> list[int]:
        if m not in memo:
            memo[m] = best(env, m)
        return memo[m]
    out = [rollout(env, m, n, once, random.Random(1000 * s + k))
           for s in range(SEEDS) for k, (m, n) in enumerate(starts)]
    return dict(zip(WHAT, np.round(np.mean(out, 0), 4).tolist(), strict=True))


def _job(j: tuple) -> tuple:
    dom, n, op, h = j
    code = se.llm_code(dom, h["cand"]) if dom in se.OPS else sv.sp.gp.candidate_code(h["cand"])
    t = gt.Table(gr.Values(TRAIN[op], code), "zero")
    return f"{n}|{op}|{sv.cid(h)}", {
        w: measure(*ENVS[op, w], lambda env, m: t.best(env, m)) for w in ("train", "validation")}


def setup(dom: str) -> None:
    """The training maps' starts are those of ``same_loops``."""
    exact = dom in se.OPS
    if exact:
        sx.setup(dom, nf.VERSION, sx.SET[dom])
    else:
        sr.use(nf.VERSION)
        remember()
    for op in nf.OPS[dom]:
        train = TRAIN[op] = sx.TRAIN[op] if exact else gr.training(dom, op)
        if exact:
            env = sx.TASK.env[op]
            ENVS[op, "validation"] = env, sx.starts(env)[:N]
            ENVS[op, "train"] = train.env, sx.starts(train.env)[:N]
            continue
        env = gr.test_env(dom, op, sv.VALIDATION[dom])
        ENVS[op, "validation"] = env, gr.test_starts(
            env, sv.HOME / "validation" / f"starts_{dom}_{op}.json")[:N]
        eps, starts = train.episodes(), []
        for k in np.random.default_rng(0).permutation(len(eps)):
            d = gd.fewest_steps(train.env, eps[k])
            if d is not None:
                starts.append((eps[k], d))
            if len(starts) == N:
                break
        ENVS[op, "train"] = train.env, starts


def run(dom: str, side: str, jobs: int) -> None:
    f = nf.HOME / "measures" / side / f"{dom}.json"
    res = sv.read(f)
    setup(dom)
    todo = [(dom, n, op, h) for op in nf.OPS[dom] for n in range(5)
            for h in nf.history(side, dom, op, n) if h["round"] >= FIRST[side] and nf.works(h)
            and f"{n}|{op}|{sv.cid(h)}" not in res]
    with mp.get_context("fork").Pool(jobs) as pool:
        for k, r in pool.imap_unordered(_job, todo):
            res[k] = r
            sv.write(f, res)
    print(dom, side, len(res), "candidates", flush=True)


def value(res: dict, n: int, op: str, h: dict, where: str, what: str) -> float:
    """A candidate that does not run reaches nothing. It has no reward (nan)."""
    if not nf.works(h):
        return float("nan") if what in ("reward", "loop") else 0.
    return res[f"{n}|{op}|{sv.cid(h)}"][where][what]


def rounds_of(side: str) -> dict:
    """(where, what) -> (domain, operator) -> round -> per run the mean of its 4 candidates."""
    out: dict = {}
    last = nf.LAST if side == "more" else 3
    for dom in nf.OPS:
        res = sv.read(nf.HOME / "measures/feedback" / f"{dom}.json")
        if side != "feedback":
            if side != "more":
                res = {k: v for k, v in res.items() if k.split("|")[2].startswith("r1")}
            res = res | sv.read(nf.HOME / "measures" / side / f"{dom}.json")
        for op in nf.OPS[dom]:
            hs = [nf.history(side, dom, op, n) for n in range(5)]
            for where in ("train", "validation"):
                for what in (*WHAT[:3], "no loops"):
                    if what == "no loops":
                        f = lambda n, h: float(  # noqa: E731
                            value(res, n, op, h, where, "reached") == 1)  # noqa: B023
                    else:
                        f = lambda n, h: value(res, n, op, h, where, what)  # noqa: B023,E731
                    out.setdefault((where, what), {})[dom, op] = [
                        [float(np.nanmean([f(n, h) for h in x if h["round"] == r] or [np.nan]))
                         for n, x in enumerate(hs)] for r in range(1, last + 1)]
    return out


def table() -> None:
    for side in (*nf.SIDES, "more", "loops"):
        if not all((nf.HOME / "measures" / side / f"{d}.json").exists() for d in nf.OPS):
            print(f"\n{side}: not measured in every domain")
            continue
        for (where, what), by in rounds_of(side).items():
            n = len(next(iter(by.values())))
            means = [np.nanmean([np.nanmean(x[r]) for x in by.values()]) for r in range(n)]
            print(f"{side:8} {where:10} {what:8}", " ".join(f"{m:7.3f}" for m in means))


if __name__ == "__main__":
    if sys.argv[1] == "table":
        table()
    else:
        run(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4)
