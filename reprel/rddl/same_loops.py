"""How the greedy policy of every saved LLM candidate fails, and whether its loops pass through
unsafe abstract states (no LLM call).

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 SAME_PROPOSALS=proposals_v2
    python -m reprel.rddl.same_loops DOMAIN [jobs]

On the training maps (what feedback to the LLM could show) and on the validation maps. A rollout of
one operator is: done (within twice the fewest steps), unseen (stopped in an unseen abstract state),
wrong end, loop (not done after four times the fewest steps + 10, and a ground state came back) or
slow. For a loop: whether the states visited more than once include one in an abstract state that is
unsafe on the training data, and whether that abstract state is one of the three that the feedback
already shows.
"""

from __future__ import annotations

import multiprocessing as mp
import random
import sys
from collections import Counter

import numpy as np

from . import grid_domains as gd
from . import grid_run as gr
from . import grid_task as gt
from . import planning_features as pf
from . import same_prompt as sp
from . import same_run as sr
from . import same_validate as sv

N, SEEDS = 60, 3
ENVS: dict = {}  # (operator, "train" or "validation") -> (env, starts with fewest steps)


def unsafe_states(train, code) -> tuple[set, set]:  # noqa: ANN001
    """(abstract states without a shared optimal action, the three that the feedback shows)."""
    cs = [code(train.env, m) for m in range(train.n)]
    ids: dict = {}
    x = np.array([ids.setdefault(c[0], len(ids)) for c in cs])
    acts: dict = {}
    b = np.array([acts.setdefault(k, len(acts)) for c in cs for k in c[1]])
    good: list[set] = [set() for _ in range(train.n)]
    for m, k, g in zip(*pf.pairs(train, b), strict=True):
        if g:
            good[m].add(k)
    shared: dict = {}
    for m in range(train.n):
        shared[x[m]] = shared[x[m]] & good[m] if x[m] in shared else good[m]
    size, names = np.bincount(x), list(ids)
    bad = [c for c in np.argsort(-size, kind="stable") if not shared[c]]
    return {names[c] for c in bad}, {names[c] for c in bad[:3]}


def _job(j: tuple) -> tuple:
    n, op, h = j
    code = sp.gp.candidate_code(h["cand"])
    v = gr.Values(sv.TRAIN[op], code)
    bad, shown = unsafe_states(sv.TRAIN[op], code)
    out = {}
    for where in ("train", "validation"):
        env, starts = ENVS[op, where]
        count: Counter = Counter()
        for s in range(SEEDS):
            for k, (m, fewest) in enumerate(starts):
                rng, seen, how = random.Random(1000 * s + k), Counter([m]), None
                for t in range(1, 4 * fewest + 11):
                    q = [round(v.q0[p], 9) if p < v.seen else None for p in v.pairs(env, m)]
                    top = max((y for y in q if y is not None), default=None)
                    if top is None:
                        how = "unseen"
                        break
                    m = env.rows(m)[rng.choice([r for r, y in enumerate(q) if y == top])][1]
                    if m < 0:
                        how = ("done" if t <= 2 * fewest else "slow") if m == gd.SUCCESS else (
                            "wrong end")
                        break
                    seen[m] += 1
                back = [y for y, c in seen.items() if c > 1]
                if how is None:
                    how = "loop" if back else "slow"
                count[how] += 1
                if how == "loop":
                    xs = {code(env, y)[0] for y in back}
                    count["loop with unsafe"] += bool(xs & bad)
                    count["loop with a shown one"] += bool(xs & shown)
        out[where] = dict(count)
    return n, op, sv.cid(h), out


def main(name: str, jobs: str = "4") -> int:
    sr.use(sv.VERSION)
    f = sv.HOME / "loops" / f"{name}.json"
    res = sv.read(f)
    for op in gt.OPS[name]:
        train = sv.TRAIN[op] = gr.training(name, op)
        env = gr.test_env(name, op, sv.VALIDATION[name])
        ENVS[op, "validation"] = env, gr.test_starts(
            env, sv.HOME / "validation" / f"starts_{name}_{op}.json")[:N]
        eps, starts = train.episodes(), []
        for k in np.random.default_rng(0).permutation(len(eps)):
            d = gd.fewest_steps(train.env, eps[k])
            if d is not None:
                starts.append((eps[k], d))
            if len(starts) == N:
                break
        ENVS[op, "train"] = train.env, starts
        print(op, {w: len(ENVS[op, w][1]) for w in ("train", "validation")}, flush=True)
    todo = [(n, op, h) for n, ops in sv.candidates(name).items() for op, hs in ops.items()
            for h in hs if f"{n}|{op}|{sv.cid(h)}" not in res]
    with mp.get_context("fork").Pool(int(jobs), maxtasksperchild=4) as pool:
        for n, op, c, r in pool.imap_unordered(_job, todo):
            res[f"{n}|{op}|{c}"] = r
            sv.write(f, res)
    print(name, len(res), "candidates", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
