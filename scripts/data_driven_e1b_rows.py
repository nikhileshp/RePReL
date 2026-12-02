"""E1b, step 0: collect the E1 logs again with stored rows, compare with E1, check determinism.

The same logs as E1, from the same seeds (``scripts/data_driven_e1.py``): 40 random logs and
40 training runs. This time the coded rows are written to ``<out>/raw/`` with trajectory,
step and operator call. Two checks are made on every log:

- S1: the rows per cell and outcome of the hand-written set equal E1's stored record
  (``<e1>/raw/*.json``), for the same selections of rows;
- S2: no (ground state, action) of the raw steps is followed by two different outcomes.

    uv run python scripts/data_driven_e1b_rows.py [--out results/data_driven/e1b] \
        [--e1 results/data_driven/e1] [--workers 11] [--seeds 10] [--passengers 2 3] \
        [--seed-list S ...] [--caps C ...]

With ``--e1 ""`` nothing is compared with E1 (new seeds have no E1 record); only the
determinism check is made. ``--seed-list`` and ``--caps`` choose other seeds and episode caps.

Writes ``<out>/raw/<log>.npz``, ``<out>/raw/<log>.pkl`` and ``<out>/step0.json``. Exit code 1
if S1 or S2 fails for a log.
"""

# ruff: noqa: E501  (messages are kept on one line each)
from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

# The E1 script lies next to this one; running a script puts its folder on the import path.
from data_driven_e1 import CAPS, KEPT, OPERATOR, config, lifter_for

from reprel.data_driven.coded import CodedRows
from reprel.data_driven.coded_check import View, cell_conflicts
from reprel.data_driven.rows import collect_random
from reprel.data_driven.stored import CallHook, Determinism, save_rows
from reprel.data_driven.taxi import OTHERS_IN_TAXI
from reprel.execution import train
from reprel.logging.runlog import _git_hash, note, run_log, traced
from reprel.scripts.common import build_domain, build_planner, build_runner, build_schedule
from reprel.seeding import seed_everything

PARTS = ("whole", "third 1", "third 2", "third 3")


def cells_of(table: CodedRows, arrays: dict[str, np.ndarray], rows: np.ndarray) -> dict[str, Any]:
    """Rows per cell and outcome, and the first steps of every conflict, for the set H."""
    columns = [c for c in table.columns if c != OTHERS_IN_TAXI]
    found = cell_conflicts(View(table, arrays, rows, columns), KEPT["H"][1], OPERATOR)
    firsts = {k: [v["first"], v["first_support_two"]] for k, v in found["conflicts"].items()}
    return {"rows_per_cell": found["rows_per_cell"], "firsts": firsts}


def differs(mine: dict[str, Any], theirs: dict[str, Any]) -> str | None:
    """A short description of the first difference from E1's record, or ``None``."""
    old = theirs["rows_per_cell"]
    if mine["rows_per_cell"] != old:
        cell = next(
            k
            for k in sorted(set(mine["rows_per_cell"]) | set(old))
            if mine["rows_per_cell"].get(k) != old.get(k)
        )
        return f"rows of cell {cell}: {mine['rows_per_cell'].get(cell)} now, {old.get(cell)} in E1"
    old_firsts = {k: [v["first"], v["first_support_two"]] for k, v in theirs["conflicts"].items()}
    if mine["firsts"] != old_firsts:
        return "first steps of a conflict differ"
    return None


def source_a(out: str, e1: str, passengers: int, cap: int, seed: int, steps: int) -> dict[str, Any]:
    """One random log of E1, collected again."""
    cfg = config(passengers, True, steps)
    domain = build_domain(cfg, {"max_steps": cap})
    planner = build_planner(cfg)
    log = collect_random(domain, steps, np.random.default_rng([seed, passengers, cap]))
    check = Determinism()
    for step in log:
        check.add(step.state, step.action, (step.next_state, step.env_reward, step.done))
    old = (
        json.loads((Path(e1) / "raw" / f"a_{passengers}_{cap}_{seed}.json").read_text())
        if e1
        else None
    )
    record: dict[str, Any] = {
        "source": "a", "passengers": passengers, "cap": cap, "seed": seed,
        "determinism": check.summary(), "compared": 0, "differences": [], "rows": {},
    }  # fmt: skip
    shared = None
    for failing in (False, True):
        lifter = lifter_for(config(passengers, failing, steps), domain, planner)
        if shared is not None:
            lifter.share_cache(shared)
        shared = lifter
        table = CodedRows(lifter.columns, lifter.own_columns, tuple(domain.actions))
        for step in log:
            for op in lifter.instances(step.state):
                table.add(lifter.lift(step, op), True)
        label = "on" if failing else "off"
        mine = cells_of(table, table.arrays(), np.ones(len(table), dtype=bool))
        if old is not None:
            difference = differs(mine, old["settings"][label]["whole"]["H"]["cells"])
            record["compared"] += 1
            if difference:
                record["differences"].append(f"failure {label}: {difference}")
        record["rows"][label] = len(table)
        save_rows(Path(out) / "raw" / f"a_{passengers}_{cap}_{seed}_{label}", table)
    return record


def source_b(
    out: str, e1: str, passengers: int, failing: bool, seed: int, steps: int
) -> dict[str, Any]:
    """One training run of E1, run again with the call hook."""
    cfg = config(passengers, failing, steps)
    domain, planner = build_domain(cfg), build_planner(cfg)
    lifter = lifter_for(cfg, domain, planner)
    table = CodedRows(lifter.columns, lifter.own_columns, tuple(domain.actions))
    hook = CallHook(domain, lifter, table)
    rng, eval_rng = seed_everything(seed), seed_everything(seed + 10_007)
    runner, _ = build_runner(cfg, domain)
    train(
        runner, rng,
        total_steps=steps, eval_every=cfg.training.eval_every,
        eval_episodes=cfg.training.eval_episodes, eval_epsilon=cfg.training.eval_epsilon,
        schedule=build_schedule(cfg), eval_rng=eval_rng,
        logger=hook,  # type: ignore[arg-type]
        initial_eval=True,
    )  # fmt: skip
    arrays = table.arrays()
    name = f"b_{passengers}_{str(failing).lower()}_{seed}"
    old = json.loads((Path(e1) / "raw" / f"{name}.json").read_text()) if e1 else None
    record: dict[str, Any] = {
        "source": "b", "passengers": passengers, "failure": failing, "seed": seed,
        "steps": hook.steps, "rows": len(table), "determinism": hook.determinism.summary(),
        "compared": 0, "differences": [],
    }  # fmt: skip
    if old is not None and (hook.steps, len(table)) != (old["steps"], old["rows"]):
        record["differences"].append(
            f"steps and rows {hook.steps}, {len(table)} now; {old['steps']}, {old['rows']} in E1"
        )
    third = steps // 3
    parts = {
        "whole": np.ones(len(table), dtype=bool),
        "third 1": arrays["step"] < third,
        "third 2": (arrays["step"] >= third) & (arrays["step"] < 2 * third),
        "third 3": arrays["step"] >= 2 * third,
    }
    for part, rows in parts.items():
        selections = [("in_scope", rows & arrays["scope"])]
        if not failing:
            selections.append(("all_rows", rows))
        for label, chosen in selections:
            if old is None:
                continue
            difference = differs(cells_of(table, arrays, chosen), old[label][part]["H"]["cells"])
            record["compared"] += 1
            if difference:
                record["differences"].append(f"{label}, {part}: {difference}")
    calls = [
        [c.args, c.episode, c.first_step, c.started_in_scope, c.delivered_at_start, c.rows]
        for c in hook.calls
    ]
    save_rows(
        Path(out) / "raw" / name, table,
        {"call_of_row": hook.call_of_row, "calls": calls, "steps": hook.steps},
    )  # fmt: skip
    return record


def run_task(task: tuple[Any, ...]) -> tuple[dict[str, Any] | None, str | None]:
    """Run one task; returns (record, error text)."""
    kind, *args = task
    started = time.monotonic()
    try:
        record = source_a(*args) if kind == "a" else source_b(*args)
        record["seconds"] = round(time.monotonic() - started, 1)
        return record, None
    except Exception:  # noqa: BLE001 - reported to the parent, which records it and exits non-zero
        return None, f"{task[3:]}: {traceback.format_exc()}"


@traced
def run(out: Path, args: argparse.Namespace) -> int:
    """Collect every log again and write ``step0.json``."""
    (out / "raw").mkdir(parents=True, exist_ok=True)
    seeds = args.seed_list or list(range(args.seeds))
    tasks: list[tuple[Any, ...]] = [
        ("b", str(out), args.e1, n, failing, seed, args.steps_b)
        for n in sorted(args.passengers, reverse=True)
        for failing in (True, False)
        for seed in seeds
    ]
    tasks += [
        ("a", str(out), args.e1, n, cap, seed, args.steps_a)
        for n in sorted(args.passengers, reverse=True)
        for cap in (args.caps or CAPS)
        for seed in seeds
    ]
    note(f"{len(tasks)} tasks, {args.workers} workers")
    started = time.monotonic()
    records: list[dict[str, Any]] = []
    errors: list[str] = []
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        for done, (record, error) in enumerate(pool.imap_unordered(run_task, tasks), start=1):
            if record is not None:
                records.append(record)
            if error is not None:
                errors.append(error)
                note(f"FAILED {error.strip().splitlines()[-1]}")
            if done % 10 == 0 or done == len(tasks):
                note(f"{done}/{len(tasks)} tasks after {time.monotonic() - started:.0f} s")
    different = [r for r in records if r["differences"]]
    two = [r for r in records if r["determinism"]["two_outcomes"]]
    payload = {
        "git_hash": _git_hash(),
        "command": "uv run python scripts/data_driven_e1b_rows.py " + " ".join(sys.argv[1:]),
        "wall_seconds": round(time.monotonic() - started, 1), "tasks": len(tasks),
        "errors": errors, "logs_that_differ_from_e1": len(different),
        "logs_with_two_outcomes": len(two),
        "records": sorted(records, key=lambda r: (r["source"], r["passengers"], str(r.get("cap", r.get("failure"))), r["seed"])),
    }  # fmt: skip
    (out / "step0.json").write_text(json.dumps(payload, indent=1))
    note(f"S1: {len(different)} logs differ from E1; S2: {len(two)} logs with two outcomes")
    compared = sum(r["compared"] for r in records)
    first = (
        f"S1: {len(different)}/{len(records)} logs differ from E1."
        if compared
        else "S1: not made (no E1 record for these seeds)."
    )
    print(
        f"{first} S2: {len(two)}/{len(records)} logs have a (state, action) with two outcomes. Errors: {len(errors)}."
    )
    return 1 if different or two or errors else 0


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run inside a run log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/data_driven/e1b")
    parser.add_argument("--e1", default="results/data_driven/e1")
    parser.add_argument("--workers", type=int, default=11)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--passengers", type=int, nargs="*", default=[2, 3])
    parser.add_argument(
        "--seed-list", type=int, nargs="*", default=[], help="seeds, in place of 0..seeds-1"
    )
    parser.add_argument(
        "--caps", type=int, nargs="*", default=[], help="episode caps of source (a)"
    )
    parser.add_argument("--steps-a", type=int, default=100_000)
    parser.add_argument("--steps-b", type=int, default=1_000_000)
    args = parser.parse_args(argv)
    with run_log("data_driven_e1b_rows", args.out, argv):
        return run(Path(args.out), args)


if __name__ == "__main__":
    raise SystemExit(main())
