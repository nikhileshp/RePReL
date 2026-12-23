"""Box World few-shot with episodes that start where they can start with act and reset only: the
first operator of the plan (pick_key of the free key) from a normal reset, every later one where
the operator before it hands over (unlock(L) on the cell where its key was picked up, holding it;
pick_key of a freed key or the gem on the opened lock's cell).

A plan runs each grounding once, so an episode draws the grounding uniformly, then one of its
starts; success is averaged over the groundings in the same way. ``success_all_states`` is the
measure of bw_eval.fewshot (the same sampled states). Everything else as bw_eval.fewshot: warm
start, 5 seeds, 50,000 steps.

    uv run python -m reprel.rddl.bw_reset --set three --jobs 3    # -> reset/three.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp

import numpy as np

from . import bw_eval as be
from .bw_overall import is_start, next_operator

OUT = be.OUT / "runs/few_shot/reset"
SEEDS = (0, 1, 2, 3, 4)
STEPS = list(range(0, 50_001, 1_000))
RUNS: dict = {}  # (op, method) -> (environment, training values, default, starts); before the fork


def episode_starts(model, beta: dict[str, np.ndarray], op: str) -> dict[str, list[int]]:  # noqa: ANN001
    """{grounding: states its episodes begin in}: resets, and the states in which some operator
    just ended and the plan asks for the grounding next."""
    out: dict[str, set[int]] = {}
    for i, s in enumerate(model.states):
        if is_start(s) and next_operator(s).startswith(op + "("):
            out.setdefault(next_operator(s), set()).add(i)
    for i, moves in enumerate(model.moves):
        if not moves:
            continue
        now = next_operator(model.states[i])
        for _a, j, _r, _d in moves:
            if beta[now][j] and model.moves[j]:
                nxt = next_operator(model.states[j])
                if nxt.startswith(op + "("):
                    out.setdefault(nxt, set()).add(j)
    return {k: sorted(v) for k, v in sorted(out.items())}


def fewshot(init: dict, env: dict, seed: int, q0: float, starts: dict[str, list[int]]) -> dict:
    rng = np.random.default_rng(seed)
    states = list(env)
    every = [states[k] for k in rng.choice(len(states), min(be.EVAL_STATES, len(states)),
                                           replace=False)]
    tests = {k: [(k, v[n]) for n in rng.choice(len(v), min(be.EVAL_STATES, len(v)), replace=False)]
             for k, v in starts.items()}
    keys = list(starts)
    Q = dict(init)
    res: dict = {"success": [], "success_all_states": [], "by_grounding": {k: [] for k in keys}}
    steps = 0
    for cp in STEPS:
        while steps < cp:
            key = keys[rng.integers(len(keys))]
            cur = (key, starts[key][rng.integers(len(starts[key]))])
            for _ in range(be.MAX_STEPS):
                s, acts = env[cur]
                if rng.random() < be.EPS:
                    b, j, r, term = acts[rng.integers(len(acts))]
                else:
                    b, j, r, term = be._greedy(Q, q0, s, acts, rng)
                target = r
                if not term:
                    s2, acts2 = env[(key, j)]
                    target += be.GAMMA * max(Q.get((s2, b2), q0) for b2, *_ in acts2)
                q = Q.get((s, b), q0)
                Q[(s, b)] = q + be.ALPHA * (target - q)
                steps += 1
                if term or steps >= cp:
                    break
                cur = (key, j)
        for k in keys:
            res["by_grounding"][k].append(be._success(Q, q0, env, tests[k]))
        res["success"].append(float(np.mean([res["by_grounding"][k][-1] for k in keys])))
        res["success_all_states"].append(be._success(Q, q0, env, every))
    return res


def _one(job: tuple) -> tuple:
    env, init, q0, starts = RUNS[job[:2]]
    return job, fewshot(init, env, job[2], q0, starts)


def main(argv: list[str] | None = None) -> int:
    from . import bw_d2l_select as bs
    from . import bw_larger as bl

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", required=True)
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args(argv)
    be.TESTS = [a.set]
    train, test = be.load(be.TRAIN), be.load(a.set)
    res: dict = {"set": a.set, "checkpoints": STEPS, "seeds": list(SEEDS), "ops": {}}
    for op in be.OPS:
        starts = episode_starts(test.model, test.beta, op)
        res["ops"][op] = {"starts": {k: len(v) for k, v in starts.items()}, "methods": {}}
        print(op, a.set, res["ops"][op]["starts"], flush=True)
        for n, m in {**bl.methods(op, a.set), **bs.methods(op)}.items():
            q = be.q_init(m, train, op)
            RUNS[(op, n)] = (be.env_of(m, test, op), q, float(np.mean(list(q.values()))), starts)
    with mp.get_context("fork").Pool(a.jobs) as pool:
        got = dict(pool.imap_unordered(_one, [(*k, sd) for k in RUNS for sd in SEEDS], chunksize=1))
    for op, n in RUNS:
        runs = [got[(op, n, sd)] for sd in SEEDS]
        res["ops"][op]["methods"][n] = {
            "success": [r["success"] for r in runs],
            "success_all_states": [r["success_all_states"] for r in runs],
            "by_grounding": {k: [r["by_grounding"][k] for r in runs]
                             for k in res["ops"][op]["starts"]}}
        print(op, a.set, n, "end", round(float(np.mean([r["success"][-1] for r in runs])), 3),
              "all states", round(float(np.mean([r["success_all_states"][-1] for r in runs])), 3),
              flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.set}.json").write_text(json.dumps(res))
    print("DONE", a.set, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
