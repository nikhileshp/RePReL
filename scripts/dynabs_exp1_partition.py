"""Does a run's final abstraction split ground states as the hand-written D-FOCI does?

For every finished Taxi run under ``results/dynabs/exp1`` (all folders except the
``superseded`` ones and ``llm/gpt-oss-120b``, a second LLM), the abstraction of its final
DBNs (``reprel.dynabs.unroll.abstraction``, what the final training uses) is compared with
the hand-written D-FOCI abstraction on two sets of (ground state, operator instance) pairs,
built once per passenger count:

- **start states**: every start state of ``reset``'s support (as in
  ``scripts/dynabs_exp1_eval_missing.py``), each with every ``pickup`` instance (all
  passengers wait, so every ``pickup`` is in scope);
- **visited states**: every pair the executor keys in ``EPISODES`` episodes with random
  actions (epsilon 1, no learning; the planner still picks the subtasks), started from a
  uniform sample of start states (fixed seed): the pairs the abstraction is called on in
  which the operator's termination condition does not hold yet (the executor also keys the
  state after the operator's last step; a terminal update never reads that row).

Q-tables are per operator name, so a cell is (operator name, key). Two abstractions give the
same partition of a set when the number of distinct cells of each equals the number of
distinct (operator name, key of one, key of the other). Otherwise the one with more cells
is finer on that set (``loop finer``, ``D-FOCI finer``) or each splits states the other
joins (``crossed``).

Next to it, missing edges vs the answer key (``results/dynabs/exp1/keys``): needed edges
into reward, termination or a predicate the answer key keeps (``missing_among_needed``,
README 3g) and the loop's compared set (``missing_compared``).

Usage:
    PYTHONHASHSEED=0 uv run python scripts/dynabs_exp1_partition.py [--workers 2]

Writes ``results/dynabs/exp1/partition/{runs.csv,abstractions.csv}``. No training, no LLM
call.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
import time
from collections.abc import Hashable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from dynabs_exp1 import problem_of
from dynabs_exp1_eval_missing import start_states
from dynabs_exp1_unseen_undecided import edges_of, needed_sets
from dynabs_problems import make_problem

from reprel.abstraction.abstraction import Abstraction, make_abstraction
from reprel.abstraction.dbn import DBNError, load_dbn
from reprel.core.query import matches
from reprel.core.state import State
from reprel.dynabs.actions import learner
from reprel.dynabs.model import ModelSet, restrict
from reprel.dynabs.unroll import abstraction
from reprel.logging.runlog import note, run_log
from reprel.planning.operators import OperatorInstance

OUT = Path("results/dynabs/exp1")
SKIP = ("superseded", "gpt-oss-120b")
EPISODES, VISIT_SEED, START_SEED = 300, 11, 12
CHUNK = 12  # distinct final models per job

Pairs = list[tuple[State, OperatorInstance]]


class Recorder(Abstraction):
    """Wraps an abstraction and keeps every (ground state, operator instance) it is asked."""

    def __init__(self, inner: Abstraction) -> None:
        self.inner = inner
        self.seen: dict[tuple[State, OperatorInstance], None] = {}

    def abstract(self, state: State, op: OperatorInstance) -> Hashable:
        self.seen.setdefault((state, op), None)
        return self.inner.abstract(state, op)


def model_of(record: dict[str, Any], problem: Any) -> ModelSet:
    """The run's final DBNs over the restricted node set (Llama starts), or over the full
    one when they name a node about another object (1g grows from the full set)."""
    node_sets = problem.node_sets()
    dbns = {}
    with tempfile.TemporaryDirectory() as folder:
        for op, final in record["final"].items():
            path = Path(folder) / f"{op}.json"
            path.write_text(json.dumps(final["dbn"]))
            try:
                dbns[op] = load_dbn(path, restrict(node_sets[op]))
            except DBNError:
                dbns[op] = load_dbn(path, node_sets[op])
    return ModelSet(dbns)


def dfoci(problem: Any) -> Abstraction:
    return make_abstraction("dfoci", signature=problem.domain.predicates, spec="taxi")


def pair_sets(passengers: int) -> dict[str, Pairs]:
    """Start-state pairs and visited pairs for one passenger count."""
    problem = make_problem("taxi", passengers)
    recorder = Recorder(dfoci(problem))
    executor, _, _ = learner(problem, recorder)
    combos, build = start_states(problem.domain)
    rng = np.random.default_rng(VISIT_SEED)
    picks = np.random.default_rng(START_SEED).choice(len(combos), min(EPISODES, len(combos)),
                                                     replace=False)  # fmt: skip
    for i in sorted(picks):
        executor.run_episode(rng, 1.0, learn=False, initial_state=build(combos[i]))
    # Only states in which the operator has not terminated: the executor also keys the
    # state after the last step, but a terminal update never reads that key's row.
    visited = [(s, op) for s, op in recorder.seen if not terminated(s, op)]
    pickups = sorted({op for _, op in visited if op.name == "pickup"}, key=lambda o: o.args)
    starts = [(build(c), op) for c in combos for op in pickups]
    return {"start states": starts, "visited states": visited}


def terminated(state: State, op: OperatorInstance) -> bool:
    """True when the operator's termination condition holds in ``state``."""
    return next(matches(op.spec.termination, state, op.binding), None) is not None


def compare(ours: Abstraction, theirs: Abstraction, pairs: Pairs) -> dict[str, Any]:
    a, b, both = set(), set(), set()
    for state, op in pairs:
        x, y = (op.name, ours.abstract(state, op)), theirs.abstract(state, op)
        a.add(x)
        b.add((op.name, y))
        both.add((x, y))
    if len(a) == len(b) == len(both):
        verdict = "same partition"
    elif len(both) == len(a):
        verdict = "loop finer"
    elif len(both) == len(b):
        verdict = "D-FOCI finer"
    else:
        verdict = "crossed"
    return {"verdict": verdict, "pairs": len(pairs), "loop_cells": len(a),
            "dfoci_cells": len(b), "joint_cells": len(both)}  # fmt: skip


def one(job: tuple[int, str, list[str]]) -> list[dict[str, Any]]:
    """Every distinct final model of one passenger count, against D-FOCI."""
    passengers, _, paths = job
    sets = pair_sets(passengers)
    reference = dfoci(make_problem("taxi", passengers))
    out = []
    for path in paths:
        record = json.loads(Path(path).read_text())
        problem = problem_of("taxi", passengers, record["condition"])
        made = abstraction(model_of(record, problem))
        row: dict[str, Any] = {"model": path}
        for name, pairs in sets.items():
            began = time.monotonic()
            found = compare(made, reference, pairs)
            tag = name.split()[0]
            row.update({f"{tag}_{k}": v for k, v in found.items()})
            row[f"{tag}_seconds"] = round(time.monotonic() - began, 2)
        out.append(row)
    return out


def missing(record: dict[str, Any], keys: dict[str, Any]) -> tuple[int, int]:
    among = compared = 0
    for op, final in record["final"].items():
        end = edges_of(final["dbn"]["parents"], set(keys[op]["variables"]))
        relevant, comp = needed_sets(keys[op], end)
        among += len(relevant - end)
        compared += len(comp - end)
    return among, compared


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path, default=OUT / "partition")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    with run_log("dynabs_exp1_partition", args.out, argv):
        runs, models = [], {}
        for path in sorted(OUT.rglob("runs/*taxi_p*.json")):
            if any(s in str(path) for s in SKIP):
                continue
            record = json.loads(path.read_text())
            if "final" not in record:
                continue
            p = record["passengers"]
            # Runs with the same final DBNs share one abstraction: compared once.
            sig = (p, json.dumps({op: f["dbn"] for op, f in record["final"].items()},
                                 sort_keys=True))  # fmt: skip
            models.setdefault(sig, str(path))
            runs.append((path, record, sig))
        jobs = []
        for p in sorted({p for p, _ in models}):
            mine = [m for (q, _), m in models.items() if q == p]
            jobs += [(p, "", mine[i : i + CHUNK]) for i in range(0, len(mine), CHUNK)]
        with ProcessPoolExecutor(args.workers) as pool:
            compared = {r["model"]: r for found in pool.map(one, jobs) for r in found}
        keys = {p: json.loads((OUT / "keys" / f"taxi_p{p}.json").read_text())["operators"]
                for p in sorted({p for p, _ in models})}  # fmt: skip
        rows = []
        for path, record, sig in runs:
            among, comp = missing(record, keys[record["passengers"]])
            c = compared[models[sig]]
            rows.append({
                "folder": str(path.parent.parent.relative_to(OUT)), "run": path.stem,
                "condition": record["condition"], "passengers": record["passengers"],
                "seed": record["seed"], "missing_among_needed": among,
                "missing_compared": comp,
                "same_partition_as_dfoci_start_states": c["start_verdict"],
                "same_partition_as_dfoci_visited_states": c["visited_verdict"],
                "model": models[sig],
            })  # fmt: skip
        for name, table in (("runs.csv", rows), ("abstractions.csv", list(compared.values()))):
            with (args.out / name).open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(table[0]))
                writer.writeheader()
                writer.writerows(table)
        note(f"{len(rows)} runs, {len(compared)} distinct final models")
    return 0


if __name__ == "__main__":
    sys.exit(main())
