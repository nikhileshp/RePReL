"""Does success imply the missing edges do not matter? Evaluation only (README 3j).

For each run named in ``RUNS`` (stored Taxi runs that end with a missing edge and fitted
final success at least 0.95) and its references (same folder, setting and condition, 0
missing edges; the hand-written D-FOCI abstraction of ``reference_fitted``, same seed):

1. the fitted final training is run again with its seeds (the Q-tables are not stored);
   its evaluation history must equal the stored one, or the run is marked not reproduced;
2. the greedy policy (the learner's evaluation epsilon), no learning, is run once from
   every start state of the training setting, and once from every start state with one
   more passenger (a uniform sample of ``SAMPLE`` when there are more than
   ``SAMPLE_ABOVE``: 4 passengers only), the Q-tables and abstraction unchanged.

Start states are ``reset``'s support, built as ``reset`` builds them: the taxi on a free
cell that is not a depot, each passenger at a depot of its own, its destination another
depot. Reported per policy and setting: success, mean return, mean steps.

Usage:
    PYTHONHASHSEED=0 uv run python scripts/dynabs_exp1_eval_missing.py [--workers 2]

Writes ``results/dynabs/exp1/eval_missing/{policies.csv,summary.md}``. No LLM call.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations, product
from pathlib import Path
from typing import Any

import numpy as np
from dynabs_exp1 import FINAL_RUN, history_of, problem_of
from dynabs_problems import STEPS, make_problem

from reprel.abstraction.abstraction import make_abstraction
from reprel.abstraction.dbn import load_dbn
from reprel.core.state import Atom, State
from reprel.domains.taxi import TAXI, loc_name, passenger_name
from reprel.dynabs.actions import learner
from reprel.dynabs.fitted import fitted_schedule
from reprel.dynabs.loop import EVAL_OFFSET
from reprel.dynabs.model import ModelSet, restrict
from reprel.dynabs.unroll import abstraction
from reprel.execution.evaluation import train
from reprel.logging.runlog import note, run_log

OUT = Path("results/dynabs/exp1")
# Above SAMPLE_ABOVE start states (only 4 passengers: 99,144) a uniform sample of SAMPLE.
SAMPLE, SAMPLE_ABOVE, SAMPLE_SEED, EVAL_SEED = 5_000, 40_000, 0, 7
# (folder, condition, passengers, seed, role): the runs with a missing edge and their
# references with 0 missing (README 3j).
RUNS = [
    ("followups/patience3/steps_10000", "1b", 3, 3002, "missing edges"),
    ("followups/patience3/steps_10000", "1b", 3, 3004, "reference (0 missing)"),
    ("followups/round0_largest/steps_10000", "1b", 2, 3002, "missing edges"),
    ("followups/round0_largest/steps_10000", "1b", 2, 3001, "reference (0 missing)"),
    ("followups/round0_largest/steps_10000", "1b", 2, 3003, "reference (0 missing)"),
]


def start_states(domain: Any) -> tuple[list[tuple[int, ...]], Any]:
    """Every start state of ``reset``'s support as index tuples, and a builder."""
    grid = domain.grid
    depots = [grid.depots[k] for k in sorted(grid.depots)]
    cells = sorted(grid.free_cells - set(depots))
    n = domain.cfg.num_passengers
    combos = []
    for c in range(len(cells)):
        for picks in permutations(range(len(depots)), n):
            others = [[d for d in range(len(depots)) if d != p] for p in picks]
            for dests in product(*others):
                combos.append((c, *picks, *dests))

    def build(combo: tuple[int, ...]) -> State:
        atoms = set(domain._static_atoms)  # as reset builds it
        atoms.add(Atom("at", (TAXI, loc_name(cells[combo[0]]))))
        for i in range(n):
            atoms.add(Atom("at", (passenger_name(i + 1), loc_name(depots[combo[1 + i]]))))
            atoms.add(Atom("dest", (passenger_name(i + 1), loc_name(depots[combo[1 + n + i]]))))
        return State(frozenset(atoms), domain._objects)

    return combos, build


def evaluate_from(executor: Any, problem: Any, rng_seed: int, sample: int) -> dict[str, Any]:
    """One greedy episode from every start state (or a uniform sample) of ``problem``."""
    combos, build = start_states(problem.domain)
    total = len(combos)
    if total > max(sample, SAMPLE_ABOVE) or sample < SAMPLE:
        pick = np.random.default_rng(SAMPLE_SEED).choice(total, min(sample, total),
                                                         replace=False)  # fmt: skip
        combos = [combos[i] for i in sorted(pick)]
    executor.domain, executor.planner = problem.domain, problem.planner
    rng = np.random.default_rng(rng_seed)
    results = [executor.run_episode(rng, problem.eval_epsilon, learn=False,
                                    initial_state=build(c)) for c in combos]  # fmt: skip
    return {"start_states": total, "evaluated": len(combos),
            "sampled": len(combos) < total,
            "success": float(np.mean([r.success for r in results])),
            "mean_return": float(np.mean([r.env_return for r in results])),
            "mean_steps": float(np.mean([r.env_steps for r in results]))}  # fmt: skip


def model_of(record: dict[str, Any], problem: Any) -> ModelSet:
    """The run's final DBNs, read as ``load_dbn`` reads a stored DBN."""
    node_sets = problem.node_sets()
    dbns = {}
    with tempfile.TemporaryDirectory() as folder:
        for op, final in record["final"].items():
            path = Path(folder) / f"{op}.json"
            path.write_text(json.dumps(final["dbn"]))
            dbns[op] = load_dbn(path, restrict(node_sets[op]))
    return ModelSet(dbns)


def trained(kind: str, folder: str, condition: str, passengers: int, seed: int) -> tuple:
    """The final training again (or the D-FOCI reference): executor, reproduced or not."""
    if kind == "dfoci":
        problem = make_problem("taxi", passengers)
        stored = json.loads((OUT / "reference_fitted" /
                             f"dfoci_taxi_p{passengers}_{seed}.json").read_text())  # fmt: skip
        episodes, steps = stored["domain_schedule_episodes"], STEPS["taxi"]
        made = make_abstraction("dfoci", signature=problem.domain.predicates, spec="taxi")
    else:
        problem = problem_of("taxi", passengers, condition)
        name = f"{condition}_taxi_p{passengers}_{seed}.json"
        stored = json.loads((OUT / folder / "runs" / name).read_text())
        episodes = stored["final_training"]["domain_schedule_episodes"]
        steps = stored["final_training"]["steps"]
        made = abstraction(model_of(stored, problem))
        stored = stored["final_training"]
    fitted = fitted_schedule(problem.schedule, episodes)
    problem = dataclasses.replace(problem, schedule=fitted)
    executor, _, _ = learner(problem, made)
    history = train(
        executor, np.random.default_rng([seed, FINAL_RUN]), total_steps=steps,
        eval_every=problem.eval_every, eval_episodes=problem.eval_episodes,
        eval_epsilon=problem.eval_epsilon, schedule=fitted,
        eval_rng=np.random.default_rng([seed, FINAL_RUN, EVAL_OFFSET]),
    )  # fmt: skip
    return executor, history_of(history) == stored["evaluations"]


def one(job: tuple[str, str, str, int, int, str, int]) -> list[dict[str, Any]]:
    kind, folder, condition, passengers, seed, role, sample = job
    executor, reproduced = trained(kind, folder, condition, passengers, seed)
    rows = []
    for test, p in (("training setting", passengers), ("one more passenger", passengers + 1)):
        problem = make_problem("taxi", p)
        found = evaluate_from(executor, problem, EVAL_SEED, sample)
        rows.append({"policy": "D-FOCI (hand-written)" if kind == "dfoci" else
                     f"{condition} {folder.split('/')[1]}", "role": role,
                     "trained_passengers": passengers, "seed": seed, "reproduced": reproduced,
                     "test": test, "test_passengers": p, **found})  # fmt: skip
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--sample", type=int, default=SAMPLE,
                        help="start states evaluated at most (uniform sample above it)")
    parser.add_argument("--out", type=Path, default=OUT / "eval_missing")
    parser.add_argument("--only", type=int, default=None, help="first N jobs (smoke test)")
    args = parser.parse_args(argv)
    folder = args.out
    folder.mkdir(parents=True, exist_ok=True)
    with run_log("dynabs_exp1_eval_missing", folder, argv):
        jobs = [("loop", f, c, p, s, role, args.sample) for f, c, p, s, role in RUNS]
        jobs += [("dfoci", "", "", p, s, "D-FOCI, same seed", args.sample)
                 for p, s in sorted({(p, s) for _, _, p, s, _ in RUNS})]  # fmt: skip
        jobs = jobs[: args.only] if args.only else jobs
        with ProcessPoolExecutor(args.workers) as pool:
            rows = [r for found in pool.map(one, jobs) for r in found]
        with (folder / "policies.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        note(f"wrote {folder / 'policies.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
