"""Experiment 1, reference rows for Office World and Box World: no loop, a fixed abstraction.

The learner, reward, budget and schedule are those of the loop's final training in these
domains (``reprel.dynabs.office``: intrinsic subtask reward, step -0.1, terminal 11,
precondition-break failure; 100,000 steps; evaluations every 5,000 steps, 20 episodes at
exploration 0.01): first a run with the domain's schedule (0.75 -> 0.01 over 2,000 episodes)
to count episodes, then the reported run with the fitted schedule (0.01 by 80% of those
episodes; README 1.2), seeds ``[seed, FINAL_RUN]``. Both are recorded.

Abstractions:

- ``dfoci``: RePReL Table 1 as printed (``reprel/dfoci/<domain>_table1.yaml``; Office
  without the new_domains wall/plant parents, Box World with neighbor). Condition label 1a.
- ``none``: the full ground state.

After training, the fitted policy is run once, without learning, at the evaluation
exploration rate, from every start state (Office: every free start cell of the agent;
items, walls and plants are fixed) or from a fixed sample of ``SAMPLE`` start states drawn
by ``reset`` with generator ``[SAMPLE_SEED]`` (Box World: the layout is drawn per episode;
the same states for every run, draws may repeat). Episode ``i`` uses generator
``[EVAL_SEED, i]``.

Usage, one run per process:
    PYTHONHASHSEED=0 uv run python scripts/dynabs_exp1_reference_grid.py --domain office \
        --abstraction dfoci --seed 3000 [--out results/dynabs/exp1/reference_grid]

Writes ``<out>/<abstraction>_<domain>_<seed>.json`` and
``<out>/starts/<abstraction>_<domain>_<seed>.csv``. Nothing existing is replaced. The run
log goes to ``<out>/logs``.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from dynabs_exp1 import FINAL_RUN, fitted_schedule, history_of, reached
from dynabs_problems import STEPS, dense_eval, make_problem

from reprel.abstraction.abstraction import make_abstraction
from reprel.core.state import Atom, State
from reprel.dynabs.actions import describe, learner
from reprel.dynabs.loop import EVAL_OFFSET
from reprel.execution.evaluation import train
from reprel.logging.runlog import _git_hash, note, run_log, traced

DOMAINS = ("office", "boxworld")
ABSTRACTIONS = ("dfoci", "none")
SAMPLE, SAMPLE_SEED, EVAL_SEED = 5_000, 0, 11


def start_states(domain: Any) -> tuple[list[State], bool]:
    """Every start state (Office) or a fixed sample of ``SAMPLE`` (Box World); sampled?"""
    if domain.name == "office":
        from reprel.domains.office import AGENT, loc_name
        from reprel.domains.office_layout import HEIGHT, ITEMS, PLANTS, WIDTH

        occupied = {c for cells in ITEMS.values() for c in cells} | set(PLANTS)
        free = sorted(c for c in ((x, y) for x in range(WIDTH) for y in range(HEIGHT))
                      if c not in occupied)  # fmt: skip  (as OfficeDomain.reset)
        states = [State(domain._static | {Atom("at", (AGENT, loc_name(c)))}, domain._objects)
                  for c in free]  # fmt: skip
        return states, False
    rng = np.random.default_rng([SAMPLE_SEED])
    return [domain.reset(rng) for _ in range(SAMPLE)], True


def run_train(problem: Any, made: Any, seed: int) -> tuple[Any, list, dict]:
    executor, pool, _ = learner(problem, made)
    run_seed = [seed, FINAL_RUN]
    history = train(executor, np.random.default_rng(run_seed), total_steps=STEPS[problem.name],
                    eval_every=problem.eval_every, eval_episodes=problem.eval_episodes,
                    eval_epsilon=problem.eval_epsilon, schedule=problem.schedule,
                    eval_rng=np.random.default_rng([*run_seed, EVAL_OFFSET]))  # fmt: skip
    return executor, history_of(history), {op: pool.get(op).n_keys for op in problem.operators}


@traced
def reference(domain_name: str, name: str, seed: int, out: Path) -> Path:
    path = out / f"{name}_{domain_name}_{seed}.json"
    if path.exists():
        raise FileExistsError(f"{path} exists; nothing is replaced")
    problem = dense_eval(make_problem(domain_name))
    if name == "dfoci":
        made = make_abstraction("dfoci", signature=problem.domain.predicates,
                                spec=f"{domain_name}_table1")  # fmt: skip
    else:
        made = make_abstraction("none")
    _, dom_evals, dom_sizes = run_train(problem, made, seed)
    episodes = dom_evals[-1]["episodes"]
    fitted = fitted_schedule(problem.schedule, episodes)
    fitted_problem = dataclasses.replace(problem, schedule=fitted)
    executor, evals, sizes = run_train(fitted_problem, made, seed)

    states, sampled = start_states(problem.domain)
    rows = []
    for i, s in enumerate(states):
        r = executor.run_episode(np.random.default_rng([EVAL_SEED, i]), problem.eval_epsilon,
                                 learn=False, initial_state=s)  # fmt: skip
        rows.append({"start": i, "success": int(r.success), "length": r.env_steps,
                     "return": round(r.env_return, 4)})  # fmt: skip
    (out / "starts").mkdir(parents=True, exist_ok=True)
    with (out / "starts" / f"{name}_{domain_name}_{seed}.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    ok = [r for r in rows if r["success"]]
    record = {
        "abstraction": name, "condition": "1a" if name == "dfoci" else "full state",
        "spec": f"{domain_name}_table1" if name == "dfoci" else None,
        "domain": domain_name, "seed": seed, "git_hash": _git_hash(),
        "python_hash_seed": os.environ.get("PYTHONHASHSEED"), "steps": STEPS[domain_name],
        **describe(fitted_problem), "schedule": "fitted", "schedule_episodes": fitted.episodes,
        "domain_schedule_episodes": episodes, "evaluations": evals, **reached(evals),
        "table_sizes": sizes,
        "domain_schedule": {"evaluations": dom_evals, **reached(dom_evals),
                            "table_sizes": dom_sizes},
        "start_state_eval": {"states": len(rows), "sampled": sampled,
                             "sample_seed": SAMPLE_SEED if sampled else None,
                             "eval_seed": EVAL_SEED, "epsilon": problem.eval_epsilon,
                             "success": float(np.mean([r["success"] for r in rows])),
                             "mean_length": float(np.mean([r["length"] for r in rows])),
                             "mean_length_successful": (float(np.mean([r["length"] for r in ok]))
                                                        if ok else None),
                             "mean_return": float(np.mean([r["return"] for r in rows]))},
    }  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1))
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--domain", choices=DOMAINS, required=True)
    parser.add_argument("--abstraction", choices=ABSTRACTIONS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/dynabs/exp1/reference_grid"))
    args = parser.parse_args(argv)
    with run_log("dynabs_exp1_reference_grid", args.out, sys.argv[1:] if argv is None else argv):
        note(f"wrote {reference(args.domain, args.abstraction, args.seed, args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
