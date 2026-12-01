"""Experiment E0b: the follow-up to E0 on the same logs.

The logs are collected exactly as in E0 (same domains, sizes, seeds and generator seeds).
Nothing here sets a state; the answer key is read from ``<out>/truth/truth.json``, the
extended key written by ``scripts/data_driven_truth.py --out <out>/truth``.

Deterministic domains: for every candidate the E0 rule (mixed profiles set aside, now with
support for each blame) and the E0b rule (a rule per target, blame loop) are run on the same
table. Noisy: the true parents (false-alarm rate of the three tests) and ``locked(S)``
removed (detection, the blame loop, and the association of the other columns with it).

    uv run python scripts/data_driven_e0b.py [--out results/data_driven/e0b] [--workers 10] \
        [--seeds 10] [--noisy-seeds 200] [--sizes 100 300 1000 3000 10000] [--hours 2.0] \
        [--on-cell any|required] [--only LABEL ...]

``--on-cell`` selects the definition of ``others:on_agent_cell`` (default: the one E0 and E0b
ran with); the answer key in ``<out>/truth`` must have been derived with the same rule.

Writes ``<out>/raw/<domain>.json``, ``<out>/meta.json`` and ``<out>/logs/``. Tables are made
by ``scripts/summarise_data_driven_e0b.py``. Exit code 2 when the time limit stopped the run.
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

# The E0 script lies next to this one; running a script puts its folder on the import path.
from data_driven_e0 import LABELS, STEP_COST, STOCHASTIC, build, describe

from reprel.abstraction.nodes import build_node_sets
from reprel.data_driven.citest import permutation_test
from reprel.data_driven.instrument import NEXT, Candidate, Table, check
from reprel.data_driven.mixed import MixedReport, check_mixed
from reprel.data_driven.rows import Lifter, collect_random
from reprel.execution.subtask import SubtaskSemantics
from reprel.logging.runlog import _git_hash, note, run_log, traced

PERMUTATIONS = 1000
# Independent random draws per test.
DRAWS = 5
# Example row pairs stored per record.
MAX_EXAMPLES = 2
# The removed parent of the stochastic domain.
LOCKED = "locked(S)"

Task = tuple[str, int, int, int, bool, dict[str, Any], dict[str, Any], str]


def report_data(report: MixedReport, table: Table, examples: bool) -> dict[str, Any]:
    """A report of ``check_mixed`` as plain data."""
    return {
        "kept": sorted(report.kept),
        "masked": list(report.masked),
        "targets": list(report.targets),
        "rule": dict(report.rule),
        "unexplained": dict(report.unexplained),
        "blames": [
            {
                "target": b.target, "kind": b.kind, "columns": list(b.columns),
                "support": b.support, "conflicts": b.conflicts,
            }
            for b in report.blames
        ],  # fmt: skip
        "rounds": {
            target: [
                {
                    "added": list(r.added),
                    "tests": [
                        {
                            "column": t.column, "plain": list(t.plain), "thin": list(t.thin),
                            "fallback": list(t.fallback), "strength": t.strength,
                        }
                        for t in r.tests
                    ],
                }
                for r in rounds
            ]
            for target, rounds in report.rounds.items()
        },  # fmt: skip
        "coverage": {f"{c}|{t}": n for (c, t), n in report.coverage.items()},
        "status": dict(report.status),
        "examples": [
            {
                "target": b.target, "kind": b.kind, "columns": list(b.columns),
                "row_a": describe(b.row_a, table.columns),
                "row_b": describe(b.row_b, table.columns),
            }
            for b in report.blames[:MAX_EXAMPLES]
        ] if examples else [],
    }  # fmt: skip


def candidates(
    parents: dict[str, list[str]], columns: tuple[str, ...], constant: list[str]
) -> dict[tuple[str, str], Candidate]:  # noqa: E501
    """(kind, column) -> candidate: true parents, each parent removed, each varying
    non-parent added (class B, a constant column added, is not rerun)."""
    sets = {t: frozenset(p) for t, p in parents.items()}
    true = Candidate(sets)
    kept = true.kept()
    out: dict[tuple[str, str], Candidate] = {("true", ""): true}
    for column in sorted(kept):
        out[("removed", column)] = true.without(column)
    for column in columns:
        if column not in kept and column not in constant:
            out[("added", column)] = true.with_extra(column, sets.get(NEXT + column, frozenset()))
    return out


def cramers_v(a: list[Any], b: list[Any]) -> float:
    """Cramér's V between two columns over the rows (0 when either is constant)."""
    levels_a, levels_b = sorted(set(a), key=repr), sorted(set(b), key=repr)
    if len(levels_a) < 2 or len(levels_b) < 2:
        return 0.0
    table = np.zeros((len(levels_a), len(levels_b)))
    for x, y in zip(a, b, strict=True):
        table[levels_a.index(x), levels_b.index(y)] += 1.0
    expected = table.sum(1, keepdims=True) * table.sum(0, keepdims=True) / table.sum()
    chi2 = float(((table - expected) ** 2 / expected).sum())
    return float(np.sqrt(chi2 / (table.sum() * (min(table.shape) - 1))))


def association(table: Table, rng: np.random.Generator) -> dict[str, Any]:
    """How strongly every other column goes with ``locked(S)`` in the log.

    Per column: Cramér's V over the rows, and the p-values of the primary test of the column
    against ``locked(S)`` within action groups, one per draw.
    """
    locked = [row.now[table.index(LOCKED)] for row in table.rows]
    actions = [row.action for row in table.rows]
    trajectories = [row.trajectory_id for row in table.rows]
    out: dict[str, Any] = {}
    for column in table.columns:
        if column == LOCKED:
            continue
        values = [row.now[table.index(column)] for row in table.rows]
        out[column] = {
            "cramers_v": cramers_v(values, locked),
            "p_plain": [
                permutation_test(
                    actions, trajectories, values, locked, rng,
                    permutations=PERMUTATIONS, thin=False,
                )
                for _ in range(DRAWS)
            ],
        }  # fmt: skip
    return out


def run_task(task: Task) -> list[dict[str, Any]]:
    """One log (domain, size, seed): every operator, failure setting and candidate."""
    label, size_index, n, seed, only_true, old_truths, new_truths, on_cell = task
    domain, planner, hints = build(label)
    # The same generator seeds as E0, so the log is the E0 log.
    seeds = [seed, LABELS.index(label), size_index]
    steps = collect_random(domain, n, np.random.default_rng(seeds))
    node_sets = build_node_sets(domain, planner.operator_specs)
    stochastic = label in STOCHASTIC
    records: list[dict[str, Any]] = []
    for spec in planner.operator_specs:
        for failing in (False, True):
            semantics = SubtaskSemantics(
                reward="intrinsic", step_cost=STEP_COST, fail_on_precondition_break=failing
            )
            nodes = node_sets[spec.name]
            lifter = Lifter(domain, spec, nodes, semantics, hints, on_cell=on_cell)
            table = Table(lifter.columns, lifter.rows(steps))
            key = f"{label}/{spec.name}/fail={failing}/in_scope"
            new, old = new_truths[key], old_truths[key]
            # A generator of its own for the tests of E0b (last number 2; E0 used 1).
            rng = np.random.default_rng([*seeds, int(failing), 2])
            before = candidates(old["parents"], lifter.columns, old["constant"])
            for (kind, column), candidate in candidates(
                new["extended_parents"], lifter.columns, new["constant"]
            ).items():
                if stochastic and (kind == "added" or (only_true and kind != "true")):
                    continue
                # Did the extended key change this candidate's parent sets?
                earlier = before.get((kind, column))
                changed = earlier is None or any(
                    candidate.parents.get(t, frozenset()) != earlier.parents.get(t, frozenset())
                    for t in set(candidate.targets()) | set(earlier.targets())
                )
                record: dict[str, Any] = {
                    "domain": label, "operator": spec.name, "failure": failing, "n": n,
                    "seed": seed, "candidate": kind, "column": column, "rows": len(table.rows),
                    "trajectories": steps[-1].trajectory_id + 1, "key_changed": changed,
                    "group_parents": new.get("group_parents", {}),
                }  # fmt: skip
                if stochastic:
                    report = check_mixed(
                        table,
                        candidate,
                        rng,
                        force_test=True,
                        permutations=PERMUTATIONS,
                        draws=DRAWS,
                    )
                    record["e0b"] = report_data(report, table, False)
                    if kind == "removed":
                        record["association"] = association(table, rng)
                else:
                    set_aside = check_mixed(table, candidate, rng, set_aside=True)
                    # Sanity: the E0 variant blames what the E0 instrument blames.
                    old_blames = {
                        (c.target, c.columns)
                        for c in check(table, candidate).conflicts
                        if c.columns
                    }
                    new_blames = {(b.target, b.columns) for b in set_aside.blames}
                    if old_blames != new_blames:
                        raise RuntimeError(f"E0 variant differs from the E0 instrument: {record}")
                    report = check_mixed(
                        table, candidate, rng, permutations=PERMUTATIONS, draws=DRAWS
                    )
                    record["e0"] = report_data(set_aside, table, kind != "removed")
                    record["e0b"] = report_data(report, table, kind != "removed")
                records.append(record)
    return records


@traced
def run(out: Path, args: argparse.Namespace) -> int:
    """Run every task in a process pool and write the records per domain."""
    new_truths = json.loads((out / "truth" / "truth.json").read_text())
    old_truths = json.loads(Path(args.old_truth).read_text())
    labels = [label for label in LABELS if not args.only or label in args.only]
    tasks: list[Task] = []
    for label in labels:
        new = {k: v for k, v in new_truths.items() if k.startswith(label + "/")}
        old = {k: v for k, v in old_truths.items() if k.startswith(label + "/")}
        count = max(args.seeds, args.noisy_seeds) if label in STOCHASTIC else args.seeds
        for size_index, n in enumerate([100, 300, 1000, 3000, 10000]):
            # Size indices are those of E0, so a subset of sizes still gives the E0 logs.
            if n in args.sizes:
                for seed in range(count):
                    tasks.append(
                        (label, size_index, n, seed, seed >= args.seeds, old, new, args.on_cell)
                    )
    tasks.sort(key=lambda t: -t[2])
    note(f"{len(tasks)} tasks, {args.workers} workers, limit {args.hours} h")
    started = time.monotonic()
    by_label: dict[str, list[dict[str, Any]]] = {label: [] for label in labels}
    stopped = False
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        for done, records in enumerate(pool.imap_unordered(run_task, tasks), start=1):
            by_label[records[0]["domain"]] += records
            if done % 50 == 0 or done == len(tasks):
                note(f"{done}/{len(tasks)} tasks after {time.monotonic() - started:.0f} s")
            if time.monotonic() - started > args.hours * 3600:
                note("time limit reached; stopping")
                stopped = True
                pool.terminate()
                break
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for label, records in by_label.items():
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
        "command": "uv run python scripts/data_driven_e0b.py " + " ".join(sys.argv[1:]),
        "seeds": args.seeds, "noisy_seeds": args.noisy_seeds, "sizes": args.sizes,
        "permutations": PERMUTATIONS, "draws": DRAWS, "step_cost": STEP_COST,
        "terminal_reward": 10.0,
        "log_seed": "numpy default_rng([seed, domain index, size index]) (as E0)",
        "test_seed": "numpy default_rng([seed, domain index, size index, failure, 2])",
        "wall_seconds": round(time.monotonic() - started, 1),
        "stopped_by_time_limit": stopped, "tasks": len(tasks), "on_cell": args.on_cell,
    }  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return 2 if stopped else 0


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run inside a run log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/data_driven/e0b")
    parser.add_argument("--old-truth", default="results/data_driven/e0/truth/truth.json")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--noisy-seeds", type=int, default=200)
    parser.add_argument("--sizes", type=int, nargs="*", default=[100, 300, 1000, 3000, 10000])
    parser.add_argument("--only", nargs="*", default=[], help="domain labels to run")
    parser.add_argument("--hours", type=float, default=2.0)
    parser.add_argument("--on-cell", default="any", choices=("any", "required"))
    args = parser.parse_args(argv)
    with run_log("data_driven_e0b", args.out, argv):
        return run(Path(args.out), args)


if __name__ == "__main__":
    raise SystemExit(main())
