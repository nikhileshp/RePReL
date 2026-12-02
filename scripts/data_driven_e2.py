"""Experiment E2: what the learner's log reaches (measures per log; tables in the report script).

Domain type: deterministic (checked on the raw rows by the collection scripts). Nothing here
runs a statistical test or the loop; cells are judged by the conflict rule only.

Standing rule from E2 on: the rows of operator calls that started with the precondition
false are dropped before anything is counted, and their number is recorded.

    uv run python scripts/data_driven_e2.py --what stored   # parts a and b: rows of E1b and E1d
    uv run python scripts/data_driven_e2.py --what exact    # part b: what the exact table varies
    uv run python scripts/data_driven_e2.py --what new      # part c: rows of E2 (three floors)

Options: ``[--out results/data_driven/e2] [--e1 results/data_driven/e1] [--workers 28]``.
Writes ``<out>/stored.json``, ``<out>/exact.json`` and ``<out>/new.json``.
"""

# ruff: noqa: E501  (records are kept on one line each)
from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# The other scripts lie next to this one; running a script puts its folder on the import path.
from data_driven_e1 import KEPT, OPERATOR, config, lifter_for
from data_driven_e1b import ANSWER_ON, lifted, vstar
from data_driven_e2_rows import CAP, FLOORS, SEEDS, log_name

from reprel.data_driven.coded_check import View, cell_conflicts
from reprel.data_driven.coverage import comparisons, groups_with_two_values, old_coverage
from reprel.data_driven.exact import build_table
from reprel.data_driven.loop import cell_codes
from reprel.data_driven.rows import OTHERS_ON_CELL
from reprel.data_driven.stored import load_rows
from reprel.data_driven.taxi import OTHERS_IN_TAXI
from reprel.domains.taxi_adapter import TaxiAdapter
from reprel.logging.runlog import _git_hash, note, run_log, traced
from reprel.scripts.common import build_domain, build_planner

STEP_COUNTS = (10_000, 30_000, 100_000, 300_000, 1_000_000)
PASSENGERS = (2, 3)
# The kept variables of a cell: the hand-written set, and the corrected set.
KEPT_SETS: dict[str, tuple[str, ...]] = {"H": KEPT["H"][1], "N2": ANSWER_ON}
STORED = {"E1b": ("results/data_driven/e1b", tuple(range(10))), "E1d": ("results/data_driven/e1d", tuple(range(1000, 1010)))}  # fmt: skip


def hidden_of(columns: list[str], kept: tuple[str, ...]) -> list[str]:
    """The lifted variables outside ``kept``."""
    return [c for c in columns if c not in kept and c != OTHERS_IN_TAXI]


def cell_names(view: View, kept: tuple[str, ...], codes: np.ndarray) -> list[str]:
    """Names of cell codes, written as the answer key writes them."""
    _, keys = view.project(list(kept))
    n_actions = len(view.table.actions)
    return [repr((keys[c // n_actions], view.table.actions[c % n_actions])) for c in codes.tolist()]


def analyse(
    table: Any, arrays: dict[str, np.ndarray], calls: list[list[Any]] | None,
    passengers: int, failing: bool, e1: Path, all_rows: bool,
) -> dict[str, Any]:  # fmt: skip
    """Every E2 measure of one log."""
    total = len(arrays["step"])
    if calls is None:
        keep = np.ones(total, dtype=bool)
        dropped_calls = 0
    else:
        outside = np.array([not c[3] for c in calls], dtype=bool)
        keep = ~outside[arrays["call"]]
        dropped_calls = int(outside.sum())
    scope = keep & arrays["scope"]
    last = int(arrays["step"].max()) + 1 if total else 0
    counts = [n for n in STEP_COUNTS if n <= max(last, 1) + 5_000]
    record: dict[str, Any] = {
        "rows": total, "calls": None if calls is None else len(calls), "dropped_calls": dropped_calls,
        "dropped_rows": int((~keep).sum()), "rows_in_scope": int(scope.sum()), "step_counts": counts,
        "measures": {}, "values_in_scope": {}, "varying_cells": {},
    }  # fmt: skip
    view = View(table, arrays, scope, list(table.columns))
    columns = lifted(table)
    value_of: dict[str, np.ndarray] = {}
    for name in [*columns, OTHERS_IN_TAXI]:
        codes, _ = view.project([name])
        value_of[name] = codes[view.now]
        record["values_in_scope"][name] = int(len(np.unique(value_of[name])))
    within = {n: view.step < n for n in counts}
    reach_cells = vstar(e1, KEPT["H"][0], passengers, True)
    for label, kept in KEPT_SETS.items():
        cell, _ = cell_codes(view, kept)
        hidden = hidden_of(columns, kept)
        measures: dict[str, Any] = {}
        varying: dict[str, list[str]] = {}
        for name in [*hidden, OTHERS_IN_TAXI]:
            x = value_of[name]
            if record["values_in_scope"][name] < 2:
                measures[name] = {str(n): [0, 0, 0] for n in counts}
                varying[name] = []
                continue
            # The cell together with the values of the other hidden variables.
            other_codes, other_values = view.project([h for h in hidden if h != name])
            del other_values
            others = other_codes[view.now]
            per_count = {}
            for n in counts:
                m = within[n]
                pairs = comparisons(cell[m], x[m], view.trajectory[m])
                only = comparisons(cell[m], x[m], view.trajectory[m], others[m])
                per_count[str(n)] = [old_coverage(cell[m], x[m]), sum(pairs.values()), sum(only.values())]
                if label == "H" and name == OTHERS_ON_CELL:
                    names = dict(zip(cell_names(view, kept, np.array(sorted(pairs))), (pairs[c] for c in sorted(pairs)), strict=True))
                    record.setdefault("reach", {})[str(n)] = [names.get(c, 0) for c in reach_cells]
            measures[name] = per_count
            varying[name] = cell_names(view, kept, groups_with_two_values(cell, x))
        record["measures"][label] = measures
        record["varying_cells"][label] = varying
    if "reach" not in record:
        record["reach"] = {str(n): [0] * len(reach_cells) for n in counts}
    if failing:
        # Recall as in E1: the known cells with two outcomes under H, and their support.
        record["recall"] = {}
        for n in counts:
            found = cell_conflicts(View(table, arrays, scope & (arrays["step"] < n), columns), KEPT["H"][1], OPERATOR)["conflicts"]
            record["recall"][str(n)] = [found[c]["support"] if c in found else 0 for c in reach_cells]
            record.setdefault("conflicts_outside", {})[str(n)] = sum(c not in reach_cells for c in found)
    elif all_rows:
        # The 4 cells of the table of all rows, with the control variable others:in_taxi.
        everything = View(table, arrays, keep, list(table.columns))
        cell, _ = cell_codes(everything, KEPT["H"][1])
        codes, _ = everything.project([OTHERS_IN_TAXI])
        x = codes[everything.now]
        wanted = vstar(e1, KEPT["H"][0], passengers, False, everything=True)
        record["reach_all"] = {}
        for n in counts:
            m = everything.step < n
            pairs = comparisons(cell[m], x[m], everything.trajectory[m])
            names = dict(zip(cell_names(everything, KEPT["H"][1], np.array(sorted(pairs))), (pairs[c] for c in sorted(pairs)), strict=True))
            record["reach_all"][str(n)] = [names.get(c, 0) for c in wanted]
    return record


def log_task(task: tuple[str, str, str, int, bool, int, str, str]) -> dict[str, Any]:
    """Load one stored log and analyse it."""
    folder, name, source, passengers, failing, seed, group, e1 = task
    started = time.monotonic()
    table, arrays, extra = load_rows(Path(folder) / "raw" / name)
    record = analyse(table, arrays, extra.get("calls"), passengers, failing, Path(e1), source == "b")
    record.update(
        {"log": name, "source": source, "passengers": passengers, "failure": failing, "seed": seed,
         "group": group, "seconds": round(time.monotonic() - started, 1)}
    )  # fmt: skip
    return record


def exact_task(passengers: int) -> dict[str, Any]:
    """What the exact table varies in scope: values per variable, cells with two values."""
    started = time.monotonic()
    cfg = config(passengers, True, 1)
    domain, planner = build_domain(cfg), build_planner(cfg)
    lifter = lifter_for(cfg, domain, planner)
    table = build_table(domain, lifter, TaxiAdapter(domain).enumerate_states())  # type: ignore[arg-type]
    index = np.flatnonzero(table.in_scope)
    columns = [c for c in table.columns if c != OTHERS_IN_TAXI]
    record: dict[str, Any] = {
        "passengers": passengers, "entries_in_scope": len(index), "values_in_scope": {}, "varying_cells": {},
    }  # fmt: skip

    def project(names: list[str]) -> np.ndarray:
        positions = [table.columns.index(c) for c in names]
        seen: dict[tuple[Any, ...], int] = {}
        return np.array([seen.setdefault(tuple(v[i] for i in positions), len(seen)) for v in table.values])

    value_of = {name: project([name])[table.now[index]] for name in table.columns}
    for name in table.columns:
        record["values_in_scope"][name] = int(len(np.unique(value_of[name])))
    for label, kept in KEPT_SETS.items():
        positions = [table.columns.index(c) for c in kept]
        seen: dict[tuple[Any, ...], int] = {}
        key_of = np.array([seen.setdefault(tuple(v[i] for i in positions), len(seen)) for v in table.values])
        keys = list(seen)
        cell = key_of[table.now[index]] * len(table.actions) + table.action[index]
        record["varying_cells"][label] = {
            name: [
                repr((keys[c // len(table.actions)], table.actions[c % len(table.actions)]))
                for c in groups_with_two_values(cell, value_of[name]).tolist()
            ]
            for name in [*hidden_of(columns, kept), OTHERS_IN_TAXI]
        }
        record.setdefault("cells", {})[label] = int(len(np.unique(cell)))
    record["seconds"] = round(time.monotonic() - started, 1)
    return record


def stored_tasks(e1: str) -> list[tuple[Any, ...]]:
    """The learner logs and the random logs at cap 50 of E1b and E1d."""
    tasks: list[tuple[Any, ...]] = []
    for group, (folder, seeds) in STORED.items():
        for n in PASSENGERS:
            for failing in (True, False):
                for seed in seeds:
                    tasks.append((folder, f"b_{n}_{str(failing).lower()}_{seed}", "b", n, failing, seed, group, e1))
                    tasks.append((folder, f"a_{n}_{CAP}_{seed}_{'on' if failing else 'off'}", "a", n, failing, seed, group, e1))
    return tasks


def new_tasks(out: str, e1: str) -> list[tuple[Any, ...]]:
    """The learner logs of the three floors and the random logs of E2."""
    tasks: list[tuple[Any, ...]] = []
    for n in PASSENGERS:
        for failing in (True, False):
            for seed in SEEDS:
                for floor in FLOORS:
                    tasks.append((out, log_name(n, failing, seed, floor), "b", n, failing, seed, f"floor {floor}", e1))
                tasks.append((out, f"a_{n}_{CAP}_{seed}_{'on' if failing else 'off'}", "a", n, failing, seed, "random", e1))
    return tasks


@traced
def run(out: Path, what: str, e1: str, workers: int) -> int:
    """Compute one of the three record files."""
    started = time.monotonic()
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        if what == "exact":
            records = pool.map(exact_task, PASSENGERS, chunksize=1)
        else:
            tasks = stored_tasks(e1) if what == "stored" else new_tasks(str(out), e1)
            note(f"{len(tasks)} logs, {workers} workers")
            records = []
            for done, record in enumerate(pool.imap_unordered(log_task, tasks), start=1):
                records.append(record)
                if done % 20 == 0 or done == len(tasks):
                    note(f"{done}/{len(tasks)} logs after {time.monotonic() - started:.0f} s")
            records.sort(key=lambda r: (r["group"], r["source"], r["passengers"], r["failure"], r["seed"]))
    payload = {
        "git_hash": _git_hash(), "command": "uv run python scripts/data_driven_e2.py " + " ".join(sys.argv[1:]),
        "wall_seconds": round(time.monotonic() - started, 1), "step_counts": list(STEP_COUNTS), "records": records,
    }  # fmt: skip
    (out / f"{what}.json").write_text(json.dumps(payload))
    print(f"{what}: {len(records)} records, wall time {payload['wall_seconds']} s")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run inside a run log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/data_driven/e2")
    parser.add_argument("--e1", default="results/data_driven/e1")
    parser.add_argument("--what", choices=("stored", "exact", "new"), required=True)
    parser.add_argument("--workers", type=int, default=28)
    args = parser.parse_args(argv)
    with run_log(f"data_driven_e2_{args.what}", args.out, argv):
        return run(Path(args.out), args.what, args.e1, args.workers)


if __name__ == "__main__":
    raise SystemExit(main())
