"""Fixed abstractions trained for the loop's whole budget (Q2/Q3 curves at matched budgets).

The loop's runs spend rounds of 100,000 steps plus a final training of 100,000 steps; the
reference rows were trained for 100,000 steps only, so a curve over training trajectories
stopped long before the loop's. Here a fixed abstraction is trained for the most steps any
loop run of the setting used (``BUDGETS``), with everything else as the loop's own learners:
the domain's exploration schedule (0.75 to 0.01 over 2,000 episodes, the rounds' schedule,
which does not depend on the budget), seeds ``[seed, FINAL_RUN]``, evaluations every 5,000
steps over 20 episodes at exploration 0.01 with generator ``[seed, FINAL_RUN, EVAL_OFFSET]``.

Abstractions:

- ``none``: the full ground state;
- ``dfoci``: RePReL's D-FOCI statements (Taxi: ``taxi``; Office, Box World: Table 1 as
  printed, ``<domain>_table1``);
- ``llm``: the language model's DBN that round 0 of the 1d run of the same seed trained on
  (``rounds[0].trained_on``), with no refinement: "LLM only".

Usage, one run per process:
    PYTHONHASHSEED=0 uv run python scripts/dynabs_matched_budget.py --setting taxi_p2 \
        --abstraction dfoci --seed 3000 [--steps N] [--out results/dynabs/exp1/matched_budget]

Writes ``<out>/<abstraction>_<setting>_<seed>.json``; nothing existing is replaced. The run
log goes to ``<out>/logs``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from dynabs_epsilon_replay import rebuild
from dynabs_exp1 import FINAL_RUN, history_of, problem_of, reached
from dynabs_paper_curves import loop_files

from reprel.abstraction.abstraction import make_abstraction
from reprel.dynabs.actions import describe, learner
from reprel.dynabs.loop import EVAL_OFFSET
from reprel.dynabs.model import ModelSet
from reprel.dynabs.unroll import abstraction
from reprel.execution.evaluation import train
from reprel.logging.runlog import _git_hash, note, run_log, traced

# The most environment steps any stored loop run of the setting used (rounds and final
# training; 1b, 1d and 1g): scripts/dynabs_paper_curves.py records, rounded up.
BUDGETS = {"taxi_p1": 300_000, "taxi_p2": 300_000, "taxi_p3": 400_000, "office": 300_000,
           "boxworld": 500_000}  # fmt: skip
ABSTRACTIONS = ("none", "dfoci", "llm")


def split(setting: str) -> tuple[str, int]:
    """Domain and passengers of a setting name."""
    if setting.startswith("taxi_p"):
        return "taxi", int(setting[len("taxi_p") :])
    return setting, 1


def made_for(setting: str, name: str, seed: int, problem: Any) -> tuple[Any, dict[str, Any]]:
    """The abstraction to train, and what to record about where it came from."""
    domain, _ = split(setting)
    if name == "none":
        return make_abstraction("none"), {}
    if name == "dfoci":
        spec = "taxi" if domain == "taxi" else f"{domain}_table1"
        return make_abstraction("dfoci", signature=problem.domain.predicates, spec=spec), {
            "spec": spec
        }
    (path,) = [p for p in loop_files(setting, "1d", "fresh") if p.stem.endswith(f"_{seed}")]
    trained_on = json.loads(path.read_text())["rounds"][0]["trained_on"]
    nodes = problem.node_sets()
    model = ModelSet({op: rebuild(nodes[op], dbn) for op, dbn in trained_on.items()})
    return abstraction(model), {"llm_dbn_from": str(path), "llm_dbn": trained_on}


@traced
def one_run(setting: str, name: str, seed: int, steps: int, out: Path) -> Path:
    """Train one fixed abstraction for ``steps`` steps and write its evaluations."""
    path = out / f"{name}_{setting}_{seed}.json"
    if path.exists():
        raise FileExistsError(f"{path} exists; nothing is replaced")
    domain, passengers = split(setting)
    # The 1d problem: the loop's learner with evaluations every 5,000 steps.
    problem = problem_of(domain, passengers, "1d")
    made, source = made_for(setting, name, seed, problem)
    executor, pool, _ = learner(problem, made)
    run_seed = [seed, FINAL_RUN]
    history = train(
        executor, np.random.default_rng(run_seed), total_steps=steps,
        eval_every=problem.eval_every, eval_episodes=problem.eval_episodes,
        eval_epsilon=problem.eval_epsilon, schedule=problem.schedule,
        eval_rng=np.random.default_rng([*run_seed, EVAL_OFFSET]),
    )  # fmt: skip
    evaluations = history_of(history)
    record = {
        "abstraction": name, "setting": setting, "domain": domain, "passengers": passengers,
        "seed": seed, "git_hash": _git_hash(),
        "python_hash_seed": os.environ.get("PYTHONHASHSEED"), "steps": steps,
        "schedule": "domain", **describe(problem), **source, "evaluations": evaluations,
        **reached(evaluations),
        "table_sizes": {op: pool.get(op).n_keys for op in problem.operators},
    }  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1))
    return path


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run inside a run log."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--setting", choices=sorted(BUDGETS), required=True)
    parser.add_argument("--abstraction", choices=ABSTRACTIONS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=None, help="default: BUDGETS[setting]")
    parser.add_argument("--out", type=Path, default=Path("results/dynabs/exp1/matched_budget"))
    args = parser.parse_args(argv)
    steps = args.steps or BUDGETS[args.setting]
    with run_log("dynabs_matched_budget", args.out, sys.argv[1:] if argv is None else argv):
        path = one_run(args.setting, args.abstraction, args.seed, steps, args.out)
        note(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
