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

With ``--schedule fitted`` the run is trained again with the fitted schedule (README 1.2:
exploration reaches 0.01 by 80% of the episodes of the stored run with the domain's
schedule, which must exist) and written to ``<out>/reference_fitted/``; nothing is
replaced.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path

import numpy as np
from dynabs_exp1 import FINAL_RUN, fitted_schedule, history_of, reached
from dynabs_problems import STEPS, make_problem

from reprel.abstraction.abstraction import make_abstraction
from reprel.dynabs.actions import describe, learner
from reprel.dynabs.loop import EVAL_OFFSET
from reprel.execution.evaluation import train
from reprel.logging.runlog import _git_hash, note, run_log, traced

ABSTRACTIONS = ("dfoci", "none")


@traced
def reference(passengers: int, seed: int, name: str, out: Path, domain: str = "taxi",
              schedule: str = "domain") -> Path:  # fmt: skip
    """Train on one fixed abstraction and write the evaluations."""
    problem = make_problem(domain, passengers)
    setting = f"taxi_p{passengers}" if domain == "taxi" else domain
    folder = out / ("reference" if schedule == "domain" else "reference_fitted")
    path = folder / f"{name}_{setting}_{seed}.json"
    if path.exists():
        raise FileExistsError(f"{path} exists; nothing is replaced")
    extra = {}
    if schedule == "fitted":
        stored = json.loads((out / "reference" / path.name).read_text())
        episodes = stored["evaluations"][-1]["episodes"]
        fitted = fitted_schedule(problem.schedule, episodes)
        problem = dataclasses.replace(problem, schedule=fitted)
        extra = {"schedule": "fitted", "schedule_episodes": fitted.episodes,
                 "domain_schedule_episodes": episodes,
                 "domain_schedule_success": stored["final_success"]}  # fmt: skip
    pddl = problem.domain
    if name == "dfoci":
        made = make_abstraction("dfoci", signature=pddl.predicates, spec="taxi")
    else:
        made = make_abstraction("none")
    executor, pool, _ = learner(problem, made)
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
        "steps": STEPS[domain], **describe(problem),
        "evaluations": evaluations, **reached(evaluations),
        "table_sizes": {op: pool.get(op).n_keys for op in problem.operators}, **extra,
    }  # fmt: skip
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
    parser.add_argument("--schedule", choices=("domain", "fitted"), default="domain")
    args = parser.parse_args(argv)
    if args.abstraction == "dfoci" and args.domain != "taxi":
        parser.error("the D-FOCI statements are written for Taxi only")
    out = Path(args.out)
    with run_log("dynabs_exp1_reference", out, sys.argv[1:] if argv is None else argv):
        path = reference(args.passengers, args.seed, args.abstraction, out, args.domain,
                         args.schedule)  # fmt: skip
        note(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
