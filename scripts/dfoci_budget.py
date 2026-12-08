"""Sample budget of the hand-written D-FOCI abstraction on Taxi (no loop).

For one budget B, passenger count and seed: train the learner on the D-FOCI statements
for B environment steps with the domain's schedule (this counts the episodes), then again
with the fitted schedule for that budget (README 1.2 of Experiment 1: exploration falls
linearly from the domain's starting value to 0.01 by 80% of the episodes of the first
run, then constant). Same learner, seeds and evaluation as
``scripts/dynabs_exp1_reference.py``; evaluations every 5,000 steps (``dense_eval``: an
evaluation has its own random generator, so training is the same whatever the interval).

Usage, all runs of the given budgets in one process:
    PYTHONHASHSEED=0 uv run python scripts/dfoci_budget.py --budgets 50000 75000 \
        --passengers 2 3 --seeds 3000-3009 [--out results/dynabs/dfoci_budget]

Writes ``<out>/<schedule>/dfoci_taxi_p<p>_b<B>_<seed>.json`` (schedule: domain, fitted).
A record that exists is not replaced. The run log goes to ``<out>/logs``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from dynabs_exp1 import FINAL_RUN, fitted_schedule, history_of, reached
from dynabs_problems import dense_eval, make_problem

from reprel.abstraction.abstraction import make_abstraction
from reprel.dynabs.actions import describe, learner
from reprel.dynabs.loop import EVAL_OFFSET
from reprel.execution.evaluation import train
from reprel.logging.runlog import _git_hash, note, run_log, traced


def _train(problem: Any, seed: int, budget: int) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """One training run on the D-FOCI abstraction; evaluations and table sizes."""
    made = make_abstraction("dfoci", signature=problem.domain.predicates, spec="taxi")
    executor, pool, _ = learner(problem, made)
    run_seed = [seed, FINAL_RUN]
    history = train(
        executor,
        np.random.default_rng(run_seed),
        total_steps=budget,
        eval_every=problem.eval_every,
        eval_episodes=problem.eval_episodes,
        eval_epsilon=problem.eval_epsilon,
        schedule=problem.schedule,
        eval_rng=np.random.default_rng([*run_seed, EVAL_OFFSET]),
    )
    return history_of(history), {op: pool.get(op).n_keys for op in problem.operators}


@traced
def one(passengers: int, seed: int, budget: int, out: Path) -> Path:
    """Domain-schedule run (episode count), then the fitted run; write both records."""
    name = f"dfoci_taxi_p{passengers}_b{budget}_{seed}.json"
    paths = {s: out / s / name for s in ("domain", "fitted")}
    if paths["fitted"].exists():
        raise FileExistsError(f"{paths['fitted']} exists; nothing is replaced")
    problem = dense_eval(make_problem("taxi", passengers))
    base = {"abstraction": "dfoci", "domain": "taxi", "passengers": passengers, "seed": seed,
            "budget": budget, "git_hash": _git_hash(),
            "python_hash_seed": os.environ.get("PYTHONHASHSEED"), "steps": budget}
    evals, sizes = _train(problem, seed, budget)
    episodes = evals[-1]["episodes"]
    domain_rec = {**base, **describe(problem), "schedule": "domain", "evaluations": evals,
                  **reached(evals), "table_sizes": sizes}
    fitted = fitted_schedule(problem.schedule, episodes)
    fitted_problem = dataclasses.replace(problem, schedule=fitted)
    evals_f, sizes_f = _train(fitted_problem, seed, budget)
    fitted_rec = {**base, **describe(fitted_problem), "schedule": "fitted",
                  "schedule_episodes": fitted.episodes, "domain_schedule_episodes": episodes,
                  "domain_schedule_success": domain_rec["final_success"],
                  "evaluations": evals_f, **reached(evals_f), "table_sizes": sizes_f}
    for key, rec in (("domain", domain_rec), ("fitted", fitted_rec)):
        paths[key].parent.mkdir(parents=True, exist_ok=True)
        paths[key].write_text(json.dumps(rec, indent=1))
    return paths["fitted"]


def _seeds(text: str) -> list[int]:
    lo, _, hi = text.partition("-")
    return list(range(int(lo), int(hi or lo) + 1))


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run every (budget, passengers, seed) in a run log."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--budgets", type=int, nargs="+", required=True)
    parser.add_argument("--passengers", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--seeds", default="3000-3009")
    parser.add_argument("--out", default="results/dynabs/dfoci_budget")
    args = parser.parse_args(argv)
    out = Path(args.out)
    with run_log("dfoci_budget", out, sys.argv[1:] if argv is None else argv):
        for budget in args.budgets:
            for p in args.passengers:
                for seed in _seeds(args.seeds):
                    note(f"wrote {one(p, seed, budget, out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
