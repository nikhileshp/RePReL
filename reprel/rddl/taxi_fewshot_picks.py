"""Few-shot curves (taxi_fewshot.run, unchanged) of the picked proposer candidates next to Ours.

    uv run python -m reprel.rddl.taxi_fewshot_picks --jobs 6 # -> results/taxi/runs/few_shot/fewshot_picks.*
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp

import numpy as np

from . import taxi_fewshot as tf
from . import taxi_propose as tp
from .fewshot_report import report
from .taxi_exact import OUT
from .taxi_generalize import test_rows

PICKS = {"pickup": {"Ours r2c0 (119 states, 0 unsafe)": (2, 0),
                    "r1c3 (21 states, 10 unsafe), held-out pick": (1, 3),
                    "r1c2 (25 states, 14 unsafe), held-out pick, shared rule": (1, 2),
                    "r1c0 (9 states, 8 unsafe)": (1, 0)},
         "drop": {"Ours r1c2 (144 states, 0 unsafe)": (1, 2),
                  "r4c2 (117 states, 0 unsafe)": (4, 2),
                  "r3c0 (25 states, 8 unsafe), test-selected, upper bound": (3, 0)}}
TWO = "walls_new_2p, layouts w3+w4 only"  # the two-layout set of the locality experiments
SETS = ("walls_new_2p", TWO, "five_2p", "six_walls_2p")
SEEDS = (0, 1, 2, 3, 4)
MDPS: dict = {}  # (op, set, label) -> (TestMDP, training values); filled before the fork


def rows_of(op: str, s: str) -> tuple[list, dict]:
    if s != TWO:
        return test_rows(op, s)
    from reprel.domains.taxi_layouts import LAYOUTS

    rows, data = test_rows(op, "walls_new_2p")
    keep = {LAYOUTS[n].free_cells for n in ("four_w3", "four_w4")}
    free = {i: frozenset(tp.view(data["model"].states[i])["free"]) for i in {r[0] for r in rows}}
    return [r for r in rows if free[r[0]] in keep], data


def one(job: tuple) -> tuple:
    op, s, name, mode, seed = job
    mdp, init = MDPS[(op, s, name)]
    succ: list[float] = []
    tf.run({}, init if mode == "warm" else {}, mdp, seed, succ)
    return job, succ


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args(argv)
    for op, picks in PICKS.items():
        rows, data = tp.load_rows(op)
        cands = {n: json.loads((OUT / "proposals/main" / op / f"r{r}" / f"answer_{op}.json").read_text())[
            "candidates"][k] for n, (r, k) in picks.items()}
        for s in SETS:
            t = rows_of(op, s)
            for n, c in cands.items():
                mdp, init = tf.TestMDP(c, *t), tf.train_values(c, rows, data)
                mdp.default = float(np.mean(list(init.values())))
                mdp.acts = {k: dict(v) for k, v in mdp.acts.items()}
                MDPS[(op, s, n)] = (mdp, init)
    jobs = [(op, s, n, mode, seed) for op, s, n in MDPS for mode in ("warm", "cold")
            for seed in SEEDS]
    got = {}
    with mp.get_context("fork").Pool(a.jobs) as pool:
        for job, succ in pool.imap_unordered(one, jobs, chunksize=1):
            got[job] = succ
            print(len(got), "/", len(jobs), *job, np.round(succ[::10], 3).tolist(), flush=True)
    curves = {op: {s: {n: {m: [got[(op, s, n, m, sd)] for sd in SEEDS] for m in ("warm", "cold")}
                       for n in picks} for s in SETS} for op, picks in PICKS.items()}
    report(curves, list(tf.CHECKPOINTS), OUT / "runs/few_shot", "Taxi few-shot of the picked candidates",
           "Tabular Q-learning as taxi_fewshot (alpha 0.1, epsilon 0.1, 50-step episodes), "
           "success over every start state, greedy ties: first in order. Warm = mean training Q*, "
           "unseen pairs at the mean training value; cold = every pair at that value. 5 seeds.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
