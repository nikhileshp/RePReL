"""Experiment E0: the instrument on synthetic domains with a known answer.

Nothing here sets a state: logs come from ``reset`` and random actions only. The answer key
(true parents per target) is read from ``truth.json``, written by
``scripts/data_driven_truth.py``.

For every domain, log size and seed one log is collected. For every operator and failure
setting the log is lifted and three kinds of candidate are checked: the true parents, the
true parents with one column removed, the true parents plus one non-parent. Deterministic
domains get the conflict check, the stochastic one the independence tests (thinned and not).

    uv run python scripts/data_driven_e0.py [--out results/data_driven/e0] [--workers 10] \
        [--seeds 10] [--noisy-seeds 200] [--sizes 100 300 1000 3000 10000] [--hours 1.0]

Writes ``<out>/raw/<domain>.json``, ``<out>/meta.json`` and ``<out>/logs/``. Tables are made
by ``scripts/summarise_data_driven_e0.py``. Exit code 2 when the time limit stopped the run.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from reprel.abstraction.nodes import build_node_sets
from reprel.data_driven.instrument import NEXT, Candidate, Conflict, Report, Table, check
from reprel.data_driven.rows import DomainHints, GroundStep, LiftedRow, Lifter, collect_random
from reprel.data_driven.stochastic import independence_tests
from reprel.data_driven.synthetic import SWITCHES_HINTS, grabber_hints
from reprel.execution.subtask import SubtaskSemantics
from reprel.logging.runlog import _git_hash, note, run_log, traced
from tests.synthetic_domains import Grabber, GrabberPlanner, Noisy, Switches, SwitchesPlanner

# Step cost of the intrinsic reward on the synthetic domains (as in the truth script).
STEP_COST = -1.0
# Domain labels in a fixed order; the position seeds the random generator of a log.
LABELS = ("switches", "noisy", "grabber_distinct", "grabber_shared")
# The stochastic domain: independence tests in place of the conflict check.
STOCHASTIC = frozenset({"noisy"})
# Permutations per independence test.
PERMUTATIONS = 1000
# Example conflicts stored per record.
MAX_EXAMPLES = 3


def build(label: str) -> tuple[Any, Any, DomainHints]:
    """(domain, planner, hints) for a domain label."""
    if label == "switches":
        return Switches(n=3), SwitchesPlanner(), SWITCHES_HINTS
    if label == "noisy":
        return Noisy(n=3), SwitchesPlanner(), SWITCHES_HINTS
    # Both Grabber variants: three items; ``distinct`` decides whether items can share a cell.
    distinct = label == "grabber_distinct"
    return Grabber(n_items=3, distinct=distinct), GrabberPlanner(), grabber_hints()


def describe(row: LiftedRow, columns: tuple[str, ...]) -> dict[str, Any]:
    """One lifted row with its ground step, as plain data for the report."""
    step: GroundStep = row.step
    return {
        "operator": f"{row.operator}({','.join(row.args)})",
        "trajectory": row.trajectory_id,
        "step": row.step_id,
        "now": {c: repr(v) for c, v in zip(columns, row.now, strict=True)},
        "action": row.action,
        "ground_action": step.action,
        "reward": row.reward,
        "done": row.done,
        "next": {c: repr(v) for c, v in zip(columns, row.next, strict=True)},
        "ground_state": sorted(str(a) for a in step.state.atoms),
        "ground_next_state": sorted(str(a) for a in step.next_state.atoms),
    }


def conflict_key(conflict: Conflict) -> str:
    """``target|kind|columns`` for counting conflicts of the same sort."""
    return f"{conflict.target}|{conflict.kind}|{' & '.join(conflict.columns)}"


def report_data(report: Report, table: Table, keep_example: Any) -> dict[str, Any]:
    """A conflict-check report as plain data.

    ``keep_example(conflict)`` says whether a conflict may be stored as an example.
    """
    counts: dict[str, int] = {}
    examples: list[dict[str, Any]] = []
    seen: set[str] = set()
    for conflict in report.conflicts:
        key = conflict_key(conflict)
        counts[key] = counts.get(key, 0) + 1
        # At most one example per sort of conflict, and only a few per record.
        if key not in seen and len(examples) < MAX_EXAMPLES and keep_example(conflict):
            seen.add(key)
            examples.append(
                {
                    "key": key,
                    "group": repr(conflict.group),
                    "row_a": describe(conflict.row_a, table.columns),
                    "row_b": describe(conflict.row_b, table.columns),
                }
            )
    return {
        "kept": sorted(report.kept),
        "masked": list(report.masked),
        "targets": list(report.targets),
        "conflicts": counts,
        "coverage": {f"{c}|{t}": n for (c, t), n in report.coverage.items()},
        "status": dict(report.status),
        "groups": dict(report.groups),
        "examples": examples,
    }


def tests_data(table: Table, candidate: Candidate, rng: np.random.Generator) -> dict[str, Any]:
    """Independence tests (thinned and not) and coverage of a candidate, as plain data."""
    thinned = independence_tests(table, candidate, rng, permutations=PERMUTATIONS, thin=True)
    plain = independence_tests(table, candidate, rng, permutations=PERMUTATIONS, thin=False)
    # Coverage is defined as on a deterministic domain; the conflicts of ``check`` are not
    # used here, because on a stochastic domain a conflict can come from the noise alone.
    report = check(table, candidate)
    return {
        "kept": sorted(report.kept),
        "masked": list(report.masked),
        "targets": list(report.targets),
        "tests": [
            {"target": a.target, "column": a.column, "p_thin": a.p_value, "p_plain": b.p_value}
            for a, b in zip(thinned, plain, strict=True)
        ],
        "coverage": {f"{c}|{t}": n for (c, t), n in report.coverage.items()},
    }


def candidates(truth: dict[str, Any], columns: tuple[str, ...]) -> list[tuple[str, str, Candidate]]:
    """(kind, column, candidate): the true parents, each parent removed, each non-parent added."""
    parents = {t: frozenset(p) for t, p in truth["parents"].items()}
    true = Candidate(parents)
    kept = true.kept()
    out: list[tuple[str, str, Candidate]] = [("true", "", true)]
    out += [("removed", c, true.without(c)) for c in sorted(kept)]
    out += [
        ("added", c, true.with_extra(c, parents.get(NEXT + c, frozenset())))
        for c in columns
        if c not in kept
    ]
    return out


def run_task(task: tuple[str, int, int, int, bool, dict[str, Any]]) -> list[dict[str, Any]]:
    """One log (domain, size, seed): every operator, failure setting and candidate.

    ``only_true`` restricts the work to the true candidate (the extra seeds of P1 on the
    stochastic domain).
    """
    label, size_index, n, seed, only_true, truths = task
    domain, planner, hints = build(label)
    # The log: random actions from reset states, seeded by (seed, domain, size).
    seeds = [seed, LABELS.index(label), size_index]
    steps = collect_random(domain, n, np.random.default_rng(seeds))
    node_sets = build_node_sets(domain, planner.operator_specs)
    records: list[dict[str, Any]] = []
    for spec in planner.operator_specs:
        for failing in (False, True):
            semantics = SubtaskSemantics(
                reward="intrinsic", step_cost=STEP_COST, fail_on_precondition_break=failing
            )
            lifter = Lifter(domain, spec, node_sets[spec.name], semantics, hints)
            table = Table(lifter.columns, lifter.rows(steps))
            truth = truths[f"{label}/{spec.name}/fail={failing}/in_scope"]
            # A separate generator for the tests, so they do not depend on the log's draws.
            rng = np.random.default_rng([*seeds, int(failing), 1])
            for kind, column, candidate in candidates(truth, lifter.columns):
                if only_true and kind != "true":
                    continue
                base = {
                    "domain": label, "operator": spec.name, "failure": failing, "n": n,
                    "seed": seed, "candidate": kind, "column": column,
                    "rows": len(table.rows), "trajectories": steps[-1].trajectory_id + 1,
                    "own_columns": list(lifter.own_columns),
                }  # fmt: skip
                if label in STOCHASTIC:
                    records.append({**base, **tests_data(table, candidate, rng)})
                    continue

                def keep_example(
                    conflict: Conflict, kind: str = kind, column: str = column
                ) -> bool:
                    """Examples: everything unexpected; for a removed parent, wrong blames
                    always and a right blame for seed 0."""
                    if kind != "removed":
                        return True
                    return conflict.columns != (column,) or seed == 0

                records.append(
                    {**base, **report_data(check(table, candidate), table, keep_example)}
                )
    return records


@traced
def run(out: Path, args: argparse.Namespace) -> int:
    """Run every task in a process pool and write the records per domain."""
    truths = json.loads((out / "truth" / "truth.json").read_text())
    tasks: list[tuple[str, int, int, int, bool, dict[str, Any]]] = []
    for label in LABELS:
        mine = {k: v for k, v in truths.items() if k.startswith(label + "/")}
        # The stochastic domain has extra seeds, used for the true candidate only.
        count = max(args.seeds, args.noisy_seeds) if label in STOCHASTIC else args.seeds
        for size_index, n in enumerate(args.sizes):
            for seed in range(count):
                tasks.append((label, size_index, n, seed, seed >= args.seeds, mine))
    # Largest logs first, so that the pool is not left with the slow tasks at the end.
    tasks.sort(key=lambda t: -t[2])
    note(f"{len(tasks)} tasks, {args.workers} workers, limit {args.hours} h")
    started = time.monotonic()
    by_label: dict[str, list[dict[str, Any]]] = {label: [] for label in LABELS}
    stopped = False
    # ``spawn`` gives every worker a fresh interpreter, as the other scripts of the repo do.
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        for done, records in enumerate(pool.imap_unordered(run_task, tasks), start=1):
            by_label[records[0]["domain"]] += records
            if done % 50 == 0 or done == len(tasks):
                note(f"{done}/{len(tasks)} tasks after {time.monotonic() - started:.0f} s")
            if time.monotonic() - started > args.hours * 3600:
                # The compute limit: stop, keep what is there, and say so.
                note("time limit reached; stopping")
                stopped = True
                pool.terminate()
                break
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for label, records in by_label.items():
        # A fixed order makes the files comparable between runs.
        records.sort(
            key=lambda r: (
                r["operator"],
                r["failure"],
                r["n"],
                r["seed"],
                r["candidate"],
                r["column"],
            )
        )
        (raw / f"{label}.json").write_text(json.dumps(records))
    meta = {
        "git_hash": _git_hash(),
        "command": "uv run python scripts/data_driven_e0.py " + " ".join(sys.argv[1:]),
        "seeds": args.seeds,
        "noisy_seeds": args.noisy_seeds,
        "sizes": args.sizes,
        "permutations": PERMUTATIONS,
        "step_cost": STEP_COST,
        "terminal_reward": 10.0,
        "domains": {
            "switches": "Switches(n=3)",
            "noisy": "Noisy(n=3)",
            "grabber_distinct": "Grabber(n_items=3, distinct=True)",
            "grabber_shared": "Grabber(n_items=3, distinct=False)",
        },  # fmt: skip
        "log_seed": "numpy default_rng([seed, domain index, size index])",
        "test_seed": "numpy default_rng([seed, domain index, size index, failure, 1])",
        "wall_seconds": round(time.monotonic() - started, 1),
        "stopped_by_time_limit": stopped,
        "tasks": len(tasks),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return 2 if stopped else 0


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run inside a run log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/data_driven/e0")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--noisy-seeds", type=int, default=200)
    parser.add_argument("--sizes", type=int, nargs="*", default=[100, 300, 1000, 3000, 10000])
    parser.add_argument("--hours", type=float, default=1.0)
    args = parser.parse_args(argv)
    with run_log("data_driven_e0", args.out, argv):
        return run(Path(args.out), args)


if __name__ == "__main__":
    raise SystemExit(main())
