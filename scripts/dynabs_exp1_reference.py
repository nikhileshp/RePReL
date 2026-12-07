"""Experiment 1, reference rows: no loop, a fixed abstraction.

Trains the same learner as the final training run of ``scripts/dynabs_exp1.py`` (same
problem, steps, seed and evaluations), with one of two fixed abstractions in place of the
loop's: the hand-written D-FOCI statements (``dfoci``, Taxi only) or the full ground state
(``none``, every domain).

Usage, one run per process:
    PYTHONHASHSEED=0 uv run python scripts/dynabs_exp1_reference.py --passengers 1 \
        --seed 3000 --abstraction dfoci [--out results/dynabs/exp1]

Writes ``<out>/reference/<abstraction>_taxi_p<passengers>_<seed>.json`` for Taxi and
``<out>/reference/<abstraction>_<domain>_<seed>.json`` for the toy domains.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from dynabs_exp1 import FINAL_RUN, history_of, reached
from dynabs_problems import STEPS, make_problem

from reprel.abstraction.abstraction import make_abstraction
from reprel.agents.agent_pool import AgentPool
from reprel.agents.q_learning import QLearningAgent
from reprel.dynabs.loop import EVAL_OFFSET
from reprel.execution.evaluation import train
from reprel.execution.executor import RePReLExecutor
from reprel.logging.runlog import _git_hash, note, run_log, traced

ABSTRACTIONS = ("dfoci", "none")


@traced
def reference(passengers: int, seed: int, name: str, out: Path, domain: str = "taxi") -> Path:
    """Train on one fixed abstraction and write the evaluations."""
    problem = make_problem(domain, passengers)
    pddl = problem.domain
    if name == "dfoci":
        made = make_abstraction("dfoci", signature=pddl.predicates, spec="taxi")
    else:
        made = make_abstraction("none")
    pool = AgentPool(lambda: QLearningAgent(pddl.n_actions, problem.alpha, problem.gamma))
    executor = RePReLExecutor(pddl, problem.planner, made, pool, problem.executor)
    run_seed = [seed, FINAL_RUN]
    history = train(
        executor,
        np.random.default_rng(run_seed),
        total_steps=STEPS[domain],
        eval_every=problem.eval_every,
        eval_episodes=problem.eval_episodes,
        eval_epsilon=problem.eval_epsilon,
        schedule=problem.schedule,
        eval_rng=np.random.default_rng([*run_seed, EVAL_OFFSET]),
    )
    evaluations = history_of(history)
    record = {
        "abstraction": name, "domain": domain, "passengers": passengers, "seed": seed,
        "git_hash": _git_hash(), "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
        "steps": STEPS[domain],
        "evaluations": evaluations, **reached(evaluations),
        "table_sizes": {op: pool.get(op).n_keys for op in problem.operators},
    }  # fmt: skip
    setting = f"taxi_p{passengers}" if domain == "taxi" else domain
    path = out / "reference" / f"{name}_{setting}_{seed}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1))
    return path


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run inside a run log."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--domain", choices=("taxi", "switches", "grabber"), default="taxi")
    parser.add_argument("--passengers", type=int, default=1)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--abstraction", choices=ABSTRACTIONS, required=True)
    parser.add_argument("--out", default="results/dynabs/exp1")
    args = parser.parse_args(argv)
    if args.abstraction == "dfoci" and args.domain != "taxi":
        parser.error("the D-FOCI statements are written for Taxi only")
    out = Path(args.out)
    with run_log("dynabs_exp1_reference", out, sys.argv[1:] if argv is None else argv):
        note(f"wrote {reference(args.passengers, args.seed, args.abstraction, out, args.domain)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
