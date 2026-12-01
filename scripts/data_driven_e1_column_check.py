"""Are the old and the new ``others:on_agent_cell`` equal in every row of the E0 logs?

E1 redefines the column as "at least one other *in the required state* is on the agent's
cell" (before: any other on the agent's cell). This script collects every E0 log again from
its generator seed and compares the two definitions row by row, on the current and on the
next state. Switches and Noisy have no agent position and so no such column; they are listed
with zero rows compared. No check and no test is run.

    uv run python scripts/data_driven_e1_column_check.py [--out results/data_driven/e1]

Writes ``<out>/column_check.md``. Exit code 1 if any row differs.
"""

from __future__ import annotations

import argparse
import multiprocessing
from pathlib import Path

import numpy as np

# The E0 script lies next to this one; running a script puts its folder on the import path.
from data_driven_e0 import LABELS, STEP_COST, STOCHASTIC, build

from reprel.abstraction.nodes import build_node_sets
from reprel.data_driven.rows import OTHERS_ON_CELL, Lifter, collect_random
from reprel.execution.subtask import SubtaskSemantics
from reprel.logging.runlog import _git_hash, note, run_log, traced

SIZES = (100, 300, 1000, 3000, 10000)
# (label, operator) -> [rows compared, rows that differ, rows with the old column true]
Counts = dict[tuple[str, str], list[int]]


def compare(task: tuple[str, int, int, int]) -> Counts:
    """Compare the two definitions on one log."""
    label, size_index, n, seed = task
    domain, planner, hints = build(label)
    steps = collect_random(
        domain, n, np.random.default_rng([seed, LABELS.index(label), size_index])
    )
    node_sets = build_node_sets(domain, planner.operator_specs)
    semantics = SubtaskSemantics(reward="intrinsic", step_cost=STEP_COST)
    out: Counts = {}
    for spec in planner.operator_specs:
        nodes = node_sets[spec.name]
        new = Lifter(domain, spec, nodes, semantics, hints, on_cell="required")
        old = Lifter(domain, spec, nodes, semantics, hints, on_cell="any")
        counts = out.setdefault((label, spec.name), [0, 0, 0])
        if OTHERS_ON_CELL not in new.columns:
            continue
        position = new.columns.index(OTHERS_ON_CELL)
        for a, b in zip(new.rows(steps), old.rows(steps), strict=True):
            # Two comparisons per row: the current and the next value of the column.
            counts[0] += 2
            counts[1] += int(a.now[position] != b.now[position])
            counts[1] += int(a.next[position] != b.next[position])
            counts[2] += int(bool(b.now[position])) + int(bool(b.next[position]))
    return out


@traced
def run(out: Path, workers: int, seeds: int, noisy_seeds: int) -> int:
    """Compare on every E0 log and write the table."""
    tasks = [
        (label, size_index, n, seed)
        for label in LABELS
        for size_index, n in enumerate(SIZES)
        for seed in range(noisy_seeds if label in STOCHASTIC else seeds)
    ]
    total: Counts = {}
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        for counts in pool.imap_unordered(compare, tasks, chunksize=8):
            for key, (rows, differ, true) in counts.items():
                entry = total.setdefault(key, [0, 0, 0])
                entry[0], entry[1], entry[2] = entry[0] + rows, entry[1] + differ, entry[2] + true
    lines = [
        "# Old and new `others:on_agent_cell` on the E0 logs",
        "",
        f"Git hash `{_git_hash()}`; `uv run python scripts/data_driven_e1_column_check.py`;",
        f"{len(tasks)} logs (the E0 logs: sizes 100 to 10,000, seeds 0 to {seeds - 1}, Noisy 0 to",
        f"{noisy_seeds - 1}), collected again from their generator seeds. A value is compared",
        "for the current and for the next state of every lifted row.",
        "",
        "| domain | operator | values compared | values that differ | old column true |",
        "|---|---|---|---|---|",
    ]
    for (label, operator), (rows, differ, true) in sorted(total.items()):
        shown = f"{rows:,}" if rows else "0 (no such column)"
        lines.append(f"| {label} | {operator} | {shown} | {differ:,} | {true:,} |")
    differing = sum(v[1] for v in total.values())
    lines += ["", f"Values that differ in all: {differing:,}.", ""]
    out.mkdir(parents=True, exist_ok=True)
    (out / "column_check.md").write_text("\n".join(lines))
    note(f"values that differ: {differing}")
    return 1 if differing else 0


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run inside a run log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/data_driven/e1")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--noisy-seeds", type=int, default=200)
    args = parser.parse_args(argv)
    with run_log("data_driven_e1_column_check", args.out, argv):
        return run(Path(args.out), args.workers, args.seeds, args.noisy_seeds)


if __name__ == "__main__":
    raise SystemExit(main())
