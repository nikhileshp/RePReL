"""Few-shot curves (bw_eval.fewshot, unchanged, continued to 50,000 steps) of the picked proposer
candidates next to Ours. The first 10,000 steps are the protocol of eval_ours; the run checks
that Ours reproduces its saved curves there.

    uv run python -m reprel.rddl.bw_fewshot_picks --jobs 4
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp

import numpy as np

from . import bw_eval as be
from .bw_eval_ours import candidates, ours
from .fewshot_report import report

OLD = "r14c2 (449 states, 0 unsafe), excluded: solves the problem"
PICKS = {"pick_key": {"Ours r10c3 (286 states, 11 unsafe)": (10, 3),
                      OLD: (14, 2),
                      "r10c0 (24 states, 12 unsafe), held-out pick": (10, 0)},
         "unlock": {"Ours r2c0 (153 states, 0 unsafe)": (2, 0),
                    "r3c0 (97 states, 0 unsafe)": (3, 0),
                    "r1c1 (17 states, 3 unsafe), held-out pick": (1, 1)}}
SEEDS = (0, 1, 2, 3, 4)
SHORT = len(be.CHECKPOINTS)
STEPS = list(range(0, 50_001, 1_000))
RUNS: dict = {}  # (op, set, label) -> (environment, training values, default); before the fork


def one(job: tuple) -> tuple:
    op, s, name, mode, seed = job
    env, init, q0 = RUNS[(op, s, name)]
    be.CHECKPOINTS = STEPS
    return job, be.fewshot(init if mode == "warm" else {}, env, seed, q0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args(argv)
    train, tests = be.load(be.TRAIN), {n: be.load(n) for n in be.TESTS}
    for op, picks in PICKS.items():
        for n, rk in picks.items():
            m = ours(op, next(h for h in candidates(op) if (h["round"], h["index"]) == rk))
            init = be.q_init(m, train, op)
            for s, data in tests.items():
                RUNS[(op, s, n)] = (be.env_of(m, data, op), init, float(np.mean(list(init.values()))))
    jobs = [(op, s, n, mode, seed) for op, s, n in RUNS for mode in ("warm", "cold")
            for seed in SEEDS]
    got = {}
    with mp.get_context("fork").Pool(a.jobs) as pool:
        for job, succ in pool.imap_unordered(one, jobs, chunksize=1):
            got[job] = succ
            print(len(got), "/", len(jobs), *job, np.round(succ[::10], 3).tolist(), flush=True)
    curves = {op: {s: {n: {m: [got[(op, s, n, m, sd)] for sd in SEEDS] for m in ("warm", "cold")}
                       for n in picks} for s in be.TESTS} for op, picks in PICKS.items()}
    saved = json.loads((be.OUT / "runs/few_shot/eval_ours" / "results.json").read_text())["methods"]["ours"]
    for op, sets in curves.items():
        for s, runs in sets.items():
            for mode, per_seed in runs.get(OLD, next(iter(runs.values()))).items():
                same = np.allclose([c[:SHORT] for c in per_seed], saved[op]["fewshot"][s][mode])
                print("reproduces eval_ours to 10k:", op, s, mode, same, flush=True)
    report(curves, STEPS, be.OUT / "runs/few_shot", "Box World few-shot of the picked candidates",
           "Tabular Q-learning as bw_eval.fewshot (alpha 0.1, epsilon 0.1, 100-step episodes), "
           "success over 400 sampled start states per seed (all if fewer), greedy ties: first in "
           "order. Warm = mean training Q*, unseen pairs at the mean training value; cold = every "
           "pair at that value. 5 seeds.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
