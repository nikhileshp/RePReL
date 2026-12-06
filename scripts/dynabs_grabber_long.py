"""Grabber with rounds of 100,000 steps: does detection of violating pairs go on?

The rounds of Experiment 1 are about 10,000 steps in Grabber. This script trains a fresh
learner once for 100,000 steps on the final abstraction of each stored condition-1a run
and counts, after every 1,000 steps, the violating pairs of ``get`` for which the log holds
two different results. It also lists, for one violating pair that no stored run detected
(hand and item of the subtask at the same position), the ground states and results the
simulator check has for it. The simulator check is only read here; nothing decides on it.

    PYTHONHASHSEED=0 uv run python scripts/dynabs_grabber_long.py [--seeds 3000 3001 ...]
        [--steps 100000] [--out results/dynabs/exp1]

Writes ``<out>/grabber_long.json`` and the rows under ``<out>/raw/long_grabber_<seed>/``
(not in git). The run log goes to ``<out>/logs``. No LLM call is made.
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
from dynabs_exp1 import history_of, settings_of, store
from dynabs_exp1_key import all_states, with_lifted_actions
from dynabs_plots_figs import detection_curve, violating_of
from dynabs_problems import make_problem

from reprel.abstraction.dbn import make_dbn
from reprel.data_driven.coded_check import cell_conflicts
from reprel.data_driven.exact import build_table
from reprel.data_driven.stored import load_rows
from reprel.dynabs.loop import collect_with_sizes
from reprel.dynabs.model import ModelSet
from reprel.dynabs.problem import Problem
from reprel.dynabs.rows import view_of
from reprel.logging.runlog import _git_hash, note, run_log, traced

# The operator with violating pairs in Grabber, and the seed element of the long run
# (the rounds use 0, 1, ... and the final training run 1000).
OPERATOR, LONG_RUN = "get", 2000
# The pair whose ground states are listed: hand at x1, item of the subtask at x1, grab.
DIAGONAL = "(((('x1',),), (('x1',),), ()), 'grab')"


def rows_per_pair(view: Any, kept: list[str], names: list[str]) -> dict[str, int]:
    """Number of logged rows of every pair in ``names`` (0 when the pair was never visited)."""
    codes, keys = view.project(kept)
    count = {name: 0 for name in names}
    pairs = zip(codes[view.now].tolist(), view.action.tolist(), strict=True)
    for key, action in pairs:
        name = repr((keys[key], view.table.actions[action]))
        if name in count:
            count[name] += 1
    return count


@traced
def long_run(problem: Problem, out: Path, seed: int, steps: int) -> dict[str, Any]:
    """Train once for ``steps`` on the stored final abstraction of ``seed`` and count."""
    record = json.loads((out / "runs" / f"1a_grabber_{seed}.json").read_text())
    node_sets = problem.node_sets()
    model = ModelSet(
        {op: make_dbn(node_sets[op], entry["dbn"]["parents"])
         for op, entry in record["final"].items()}
    )  # fmt: skip
    settings = dataclasses.replace(settings_of("grabber", "1a"), steps_per_round=steps)
    hook, history, _ = collect_with_sizes(problem, model, settings, [seed, LONG_RUN])
    folder = out / "raw" / f"long_grabber_{seed}"
    store(folder, "long", hook)
    table, arrays, _ = load_rows(folder / f"long_{OPERATOR}")
    view = view_of(table, arrays, arrays["scope"], list(table.columns))
    check = violating_of(out, "grabber", OPERATOR, record["final"][OPERATOR]["kept"])
    names = check["violating_groups"]
    curve = detection_curve(view, check["kept"], OPERATOR, names)
    evaluations = history_of(history)
    note(f"seed {seed}: {curve['detected'][-1]} of {len(names)} violating pairs detected")
    found = cell_conflicts(view, check["kept"], OPERATOR)["conflicts"]
    return {
        **curve,
        "detected_pairs": sorted(name for name in names if name in found),
        "rows_of_get": int(len(view.now)),
        "rows_per_violating_pair": rows_per_pair(view, check["kept"], names),
        "success": [[e["steps"], e["success"]] for e in evaluations],
    }


@traced
def results_in_check(problem: Problem, kept: list[str], name: str) -> list[dict[str, Any]]:
    """Every different result the simulator check has for the pair ``name``, with one
    ground state and subtask per result."""
    lifter = problem.lifters(problem.node_sets())[OPERATOR]
    table = with_lifted_actions(build_table(problem.domain, lifter, all_states(problem)), lifter)
    positions = [table.columns.index(c) for c in kept]
    own = [table.columns.index(c) for c in kept if c in table.own_columns]
    found: dict[tuple[Any, ...], dict[str, Any]] = {}
    for i in np.flatnonzero(table.in_scope).tolist():
        values = table.values[int(table.now[i])]
        pair = (tuple(values[p] for p in positions), table.actions[int(table.action[i])])
        if repr(pair) != name:
            continue
        after = tuple(table.values[int(table.next[i])][p] for p in own)
        result = (table.rewards[int(table.reward[i])], table.endings[int(table.done[i])], after)
        state, args = table.states[int(table.state[i])]
        entry = found.setdefault(result, {
            "reward": result[0], "ending": result[1], "ground_states": 0,
            "subtask": f"{OPERATOR}({','.join(args)})",
            "ground_state": sorted(str(a) for a in state.atoms),
        })  # fmt: skip
        entry["ground_states"] += 1
    return list(found.values())


def main(argv: list[str] | None = None) -> int:
    """Run the long rounds and write ``grabber_long.json``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(3000, 3010)))
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--out", default="results/dynabs/exp1")
    args = parser.parse_args(argv)
    out = Path(args.out)
    with run_log("dynabs_grabber_long", out, sys.argv[1:] if argv is None else argv):
        problem = make_problem("grabber")
        runs = {str(seed): long_run(problem, out, seed, args.steps) for seed in args.seeds}
        kept = violating_of(out, "grabber", OPERATOR, ["at(hand,Pos)", "at(X,Pos)", "held(X)"])
        result = {
            "git_hash": _git_hash(), "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
            "steps": args.steps, "operator": OPERATOR, "kept": kept["kept"],
            "violating_pairs": kept["violating_groups"], "runs": runs,
            "diagonal_pair": DIAGONAL,
            "diagonal_results_in_simulator_check": results_in_check(
                problem, kept["kept"], DIAGONAL
            ),
        }  # fmt: skip
        (out / "grabber_long.json").write_text(json.dumps(result, indent=1))
        note(f"wrote {out / 'grabber_long.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
