"""Share of lifted rows with ``locked(S)`` true, by step number inside an episode (Switches).

Recorded after E0b; no check and no test is run here. The logs are the E0 and E0b logs of
Switches, collected again from the same generator seeds (``default_rng([seed, domain index,
size index])``), so every log is identical to the one the experiments used. Nothing sets a
state. The rows are the lifted rows of ``turn_on(S)``: one per logged step and per switch
that is off. The failure setting changes neither the rows nor their current values.

    uv run python scripts/data_driven_e0b_locked_by_step.py [--out results/data_driven/e0b]

Writes ``<out>/locked_by_step.md``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

# The E0 script lies next to this one; running a script puts its folder on the import path.
from data_driven_e0 import LABELS, STEP_COST, build

from reprel.abstraction.nodes import build_node_sets
from reprel.data_driven.rows import Lifter, collect_random
from reprel.execution.subtask import SubtaskSemantics
from reprel.logging.runlog import _git_hash, note, run_log, traced

LABEL = "switches"
SIZES = (100, 300, 1000, 3000, 10000)
SEEDS = 10
# Width of a bin of step numbers; an episode of Switches has at most 50 steps.
BIN = 5
COLUMNS = ("locked(S)", "dusty(S)")
# The value of a boolean column that holds (the empty binding, once).
TRUE = ((),)

# (rows, rows with the column true) per column, bin of step numbers, in one log.
Counts = dict[str, dict[int, tuple[int, int]]]


def count_log(size_index: int, n: int, seed: int) -> Counts:
    """Counts per column and bin for the log of one size and seed."""
    domain, planner, hints = build(LABEL)
    steps = collect_random(
        domain, n, np.random.default_rng([seed, LABELS.index(LABEL), size_index])
    )
    # Step number inside the episode: position of the step in its trajectory, from 0.
    first: dict[int, int] = {}
    for step in steps:
        first.setdefault(step.trajectory_id, step.step_id)
    spec = planner.operator_specs[0]
    semantics = SubtaskSemantics(
        reward="intrinsic", step_cost=STEP_COST, fail_on_precondition_break=False
    )
    lifter = Lifter(
        domain, spec, build_node_sets(domain, planner.operator_specs)[spec.name], semantics, hints
    )
    counts: Counts = {column: {} for column in COLUMNS}
    for row in lifter.rows(steps):
        number = (row.step_id - first[row.trajectory_id]) // BIN
        for column in COLUMNS:
            rows, true = counts[column].get(number, (0, 0))
            holds = row.now[lifter.columns.index(column)] == TRUE
            counts[column][number] = (rows + 1, true + int(holds))
    return counts


def table(column: str, per_log: dict[tuple[int, int], Counts]) -> list[str]:
    """Markdown table of one column: a line per bin of step numbers, a column pair per n."""
    bins = sorted({b for counts in per_log.values() for b in counts[column]})
    head = "| step in episode | " + " | ".join(f"n = {n:,}: rows | share" for n in SIZES)
    lines = [head + " | n = 10,000: min to max over seeds |", "|---" * (2 + 2 * len(SIZES)) + "|"]
    for b in bins:
        cells = [f"{b * BIN} to {b * BIN + BIN - 1}"]
        for n in SIZES:
            pairs = [per_log[(n, seed)][column].get(b, (0, 0)) for seed in range(SEEDS)]
            rows, true = sum(p[0] for p in pairs), sum(p[1] for p in pairs)
            cells += [f"{rows:,}", f"{true / rows:.3f}" if rows else "n/a"]
        shares = [
            t / r
            for r, t in (per_log[(SIZES[-1], s)][column].get(b, (0, 0)) for s in range(SEEDS))
            if r
        ]
        cells.append(f"{min(shares):.3f} to {max(shares):.3f}" if shares else "n/a")
        lines.append("| " + " | ".join(cells) + " |")
    cells = ["all steps"]
    for n in SIZES:
        pairs = [p for seed in range(SEEDS) for p in per_log[(n, seed)][column].values()]
        rows, true = sum(p[0] for p in pairs), sum(p[1] for p in pairs)
        cells += [f"{rows:,}", f"{true / rows:.3f}"]
    lines.append("| " + " | ".join(cells) + " | |")
    return lines


@traced
def run(out: Path) -> int:
    """Count every Switches log of E0b and write the tables."""
    per_log = {
        (n, seed): count_log(size_index, n, seed)
        for size_index, n in enumerate(SIZES)
        for seed in range(SEEDS)
    }
    lines = [
        "# Switches: share of lifted rows with a column true, by step number in the episode",
        "",
        f"Git hash `{_git_hash()}`; `uv run python scripts/data_driven_e0b_locked_by_step.py`;",
        f"domain `switches`, operator `turn_on(S)`, seeds 0 to {SEEDS - 1}, log generator",
        "`default_rng([seed, domain index, size index])` (the E0 and E0b logs, collected again).",
        "No check and no test is run. Rows are pooled over the 10 seeds of each n. At reset",
        "`locked(s)` holds with probability 0.3 and `dusty(s)` with 0.5; a row exists only while",
        "its switch is off.",
        "",
    ]
    for column in COLUMNS:
        lines += [f"## `{column}`", "", *table(column, per_log), ""]
    (out / "locked_by_step.md").write_text("\n".join(lines))
    note(f"wrote {out / 'locked_by_step.md'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run inside a run log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/data_driven/e0b")
    args = parser.parse_args(argv)
    with run_log("data_driven_e0b_locked_by_step", args.out, argv):
        return run(Path(args.out))


if __name__ == "__main__":
    raise SystemExit(main())
