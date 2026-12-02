"""E2, part c, collection: learner runs with an exploration floor, and random logs.

Domain type: deterministic. Every raw ground step of every log goes through the determinism
check; exit code 1 if a (ground state, action) is followed by two different outcomes.

A learner run is an E1 training run (``scripts/data_driven_e1.py``) with two differences:
the schedule object passed to ``train`` is the learner's schedule with a floor (the larger
of the two; floor 0.01 is the learner's own schedule, passed unchanged), and evaluation is
every 10,000 steps on 100 episodes. The rows, the operator calls behind them, the evaluation
history and the return and success of every training episode are stored.

    uv run python scripts/data_driven_e2_rows.py [--out results/data_driven/e2] \
        [--workers 28] [--seed-list 2000 ... 2009] [--floors 0.01 0.05 0.2] \
        [--passengers 2 3] [--one N FAILING SEED FLOOR] [--label runs]

``--one`` runs a single learner run (for timing) and writes it under ``<out>/timing/``.
Writes ``<out>/raw/<log>.npz``, ``<out>/raw/<log>.pkl`` and ``<out>/<label>.json``.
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

# The other scripts lie next to this one; running a script puts its folder on the import path.
from data_driven_e1 import config, lifter_for
from data_driven_e1b_rows import source_a

from reprel.data_driven.coded import CodedRows
from reprel.data_driven.coverage import FloorSchedule
from reprel.data_driven.stored import CallHook, save_rows
from reprel.execution import train
from reprel.logging.runlog import _git_hash, note, run_log, traced
from reprel.scripts.common import build_domain, build_planner, build_runner, build_schedule
from reprel.seeding import seed_everything

FLOORS = (0.01, 0.05, 0.2)
SEEDS = tuple(range(2000, 2010))
EVAL = ("training.eval_every=10000", "training.eval_episodes=100")
CAP, STEPS_A, STEPS_B = 50, 100_000, 1_000_000
BINS = 10


class Recorder:
    """Stands between ``train`` and the runner and keeps the result of every training episode."""

    def __init__(self, runner: Any) -> None:
        """Wrap ``runner``."""
        self.runner = runner
        self.episodes: list[tuple[float, int, bool]] = []

    def run_episode(self, rng: Any, epsilon: float, learn: bool, logger: Any = None) -> Any:
        """Run one episode on the wrapped runner; keep it when it is a training episode."""
        result = self.runner.run_episode(rng, epsilon, learn=learn, logger=logger)
        if learn:
            self.episodes.append((result.env_return, result.env_steps, bool(result.success)))
        return result


def log_name(passengers: int, failing: bool, seed: int, floor: float) -> str:
    """File name of one learner run. The floor is written in hundredths (f001, f005, f020):
    a dot in the name would be cut off as a file suffix when the rows are saved."""
    return f"b_{passengers}_{str(failing).lower()}_{seed}_f{round(floor * 100):03d}"


def training_cost(episodes: list[tuple[float, int, bool]], steps: int) -> dict[str, Any]:
    """Mean return and success of the training episodes: whole run, last third, tenths."""
    returns = np.array([e[0] for e in episodes])
    success = np.array([e[2] for e in episodes], dtype=float)
    start = np.cumsum([0] + [e[1] for e in episodes])[:-1]

    def part(rows: np.ndarray) -> list[float | int | None]:
        if not rows.any():
            return [None, None, 0]
        return [float(returns[rows].mean()), float(success[rows].mean()), int(rows.sum())]

    return {
        "whole": part(np.ones(len(episodes), dtype=bool)),
        "last_third": part(start >= 2 * (steps // 3)),
        "tenths": [
            part((start >= i * steps // BINS) & (start < (i + 1) * steps // BINS))
            for i in range(BINS)
        ],
    }


def learner_run(
    out: str, passengers: int, failing: bool, seed: int, floor: float, steps: int
) -> dict[str, Any]:
    """One training run with the given floor; rows, calls, evaluations and training episodes."""
    cfg = config(passengers, failing, steps, EVAL)
    domain, planner = build_domain(cfg), build_planner(cfg)
    lifter = lifter_for(cfg, domain, planner)
    table = CodedRows(lifter.columns, lifter.own_columns, tuple(domain.actions))
    hook = CallHook(domain, lifter, table)
    rng, eval_rng = seed_everything(seed), seed_everything(seed + 10_007)
    runner, _ = build_runner(cfg, domain)
    recorder = Recorder(runner)
    own = build_schedule(cfg)
    # Floor 0.01 is the end value of the learner's own schedule: pass that schedule unchanged.
    schedule = own if floor == cfg.epsilon.end else FloorSchedule(own, floor)
    history = train(
        recorder, rng,
        total_steps=steps, eval_every=cfg.training.eval_every,
        eval_episodes=cfg.training.eval_episodes, eval_epsilon=cfg.training.eval_epsilon,
        schedule=schedule, eval_rng=eval_rng,
        logger=hook,  # type: ignore[arg-type]
        initial_eval=True,
    )  # fmt: skip
    calls = [
        [c.args, c.episode, c.first_step, c.started_in_scope, c.delivered_at_start, c.rows]
        for c in hook.calls
    ]
    save_rows(
        Path(out) / "raw" / log_name(passengers, failing, seed, floor), table,
        {"call_of_row": hook.call_of_row, "calls": calls, "steps": hook.steps},
    )  # fmt: skip
    return {
        "source": "b", "passengers": passengers, "failure": failing, "seed": seed, "floor": floor,
        "steps": hook.steps, "rows": len(table), "episodes": len(recorder.episodes),
        "determinism": hook.determinism.summary(),
        "schedule": {"start": cfg.epsilon.start, "end": cfg.epsilon.end, "episodes": cfg.epsilon.episodes, "floor": floor},
        "eval": {"every": cfg.training.eval_every, "episodes": cfg.training.eval_episodes, "epsilon": cfg.training.eval_epsilon},
        "history": [[p.env_steps, p.episodes, p.epsilon, p.eval.success_rate, p.eval.return_mean] for p in history],
        "training": training_cost(recorder.episodes, steps),
    }  # fmt: skip


def run_task(task: tuple[Any, ...]) -> tuple[dict[str, Any] | None, str | None]:
    """Run one task; returns (record, error text)."""
    kind, *args = task
    started = time.monotonic()
    try:
        record = source_a(*args) if kind == "a" else learner_run(*args)
        record["seconds"] = round(time.monotonic() - started, 1)
        return record, None
    except Exception:  # noqa: BLE001 - reported to the parent, which records it and exits non-zero
        return None, f"{task[2:]}: {traceback.format_exc()}"


@traced
def run(out: Path, args: argparse.Namespace) -> int:
    """Collect the logs and write ``<label>.json``."""
    if args.one:
        n, failing, seed, floor = args.one
        tasks: list[tuple[Any, ...]] = [("b", str(out / "timing"), int(n), failing == "on", int(seed), float(floor), STEPS_B)]
        (out / "timing" / "raw").mkdir(parents=True, exist_ok=True)
    else:
        (out / "raw").mkdir(parents=True, exist_ok=True)
        tasks = [
            ("b", str(out), n, failing, seed, floor, STEPS_B)
            for floor in sorted(args.floors, reverse=True)
            for n in sorted(args.passengers, reverse=True)
            for failing in (True, False)
            for seed in args.seed_list
        ]
        tasks += [
            ("a", str(out), "", n, CAP, seed, STEPS_A)
            for n in sorted(args.passengers, reverse=True)
            for seed in args.seed_list
        ]
    note(f"{len(tasks)} tasks, {args.workers} workers")
    started = time.monotonic()
    records: list[dict[str, Any]] = []
    errors: list[str] = []
    with multiprocessing.get_context("spawn").Pool(min(args.workers, len(tasks))) as pool:
        for done, (record, error) in enumerate(pool.imap_unordered(run_task, tasks), start=1):
            if record is not None:
                records.append(record)
            if error is not None:
                errors.append(error)
                note(f"FAILED {error.strip().splitlines()[-1]}")
            if done % 10 == 0 or done == len(tasks):
                note(f"{done}/{len(tasks)} tasks after {time.monotonic() - started:.0f} s")
    two = [r for r in records if r["determinism"]["two_outcomes"]]
    payload = {
        "git_hash": _git_hash(),
        "command": "uv run python scripts/data_driven_e2_rows.py " + " ".join(sys.argv[1:]),
        "wall_seconds": round(time.monotonic() - started, 1), "tasks": len(tasks),
        "errors": errors, "logs_with_two_outcomes": len(two),
        "raw_steps": sum(r["determinism"]["steps"] for r in records),
        "groups": sum(r["determinism"]["groups"] for r in records),
        "records": sorted(records, key=lambda r: (r["source"], r.get("floor", 0), r["passengers"], str(r.get("failure")), r["seed"])),
    }  # fmt: skip
    target = (out / "timing" if args.one else out) / f"{args.label}.json"
    target.write_text(json.dumps(payload, indent=1))
    print(
        f"Determinism: {len(two)}/{len(records)} logs have a (state, action) with two outcomes "
        f"({payload['raw_steps']} raw steps, {payload['groups']} groups). Errors: {len(errors)}. "
        f"Wall time {payload['wall_seconds']} s."
    )
    return 1 if two or errors else 0


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run inside a run log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/data_driven/e2")
    parser.add_argument("--workers", type=int, default=28)
    parser.add_argument("--seed-list", type=int, nargs="*", default=list(SEEDS))
    parser.add_argument("--floors", type=float, nargs="*", default=list(FLOORS))
    parser.add_argument("--passengers", type=int, nargs="*", default=[2, 3])
    parser.add_argument("--one", nargs=4, metavar=("N", "FAILING", "SEED", "FLOOR"), default=None)
    parser.add_argument("--label", default="runs")
    args = parser.parse_args(argv)
    with run_log("data_driven_e2_rows", args.out, argv):
        return run(Path(args.out), args)


if __name__ == "__main__":
    raise SystemExit(main())
