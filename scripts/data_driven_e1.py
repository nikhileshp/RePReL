"""Experiment E1: does a log contain the known Taxi violations of ``pickup``?

Nothing here sets a state, except the reference run of the existing sampling verifier (its
counterexamples are only compared with the logged conflicts). The answer key is read from
``<out>/truth/truth.json`` (``scripts/data_driven_e1_truth.py``).

Three kinds of task, each one process:

- source (a): one log of uniform random actions from ``reset`` per (passengers, episode cap,
  seed), lifted for failure off and on;
- source (b): one training run per (passengers, failure setting, seed) with the hand-written
  abstraction; the rows of ``pickup`` are taken through the executor's transition-logger
  hook; then 100 episodes at epsilon 0;
- the simulator's counterexamples per number of passengers.

    uv run python scripts/data_driven_e1.py [--out results/data_driven/e1] [--workers 11] \
        [--seeds 10] [--passengers 2 3] [--hours 2.0] [--steps-a 100000] [--steps-b 1000000]

Writes ``<out>/raw/*.json`` (one file per task), ``<out>/meta.json`` and ``<out>/logs/``.
Tables are made by ``scripts/summarise_data_driven_e1.py``. Exit code 2 when the time limit
stopped the run.
"""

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

from reprel.abstraction.nodes import build_node_sets
from reprel.config import RunConfig, load_config, parse_overrides
from reprel.data_driven.coded import CodedRows, LearnerHook
from reprel.data_driven.coded_check import View, cell_conflicts, check_coded, score_coded
from reprel.data_driven.exact import CachedLifter
from reprel.data_driven.instrument import DONE, NEXT, REWARD, Candidate
from reprel.data_driven.rows import OTHERS_ON_CELL, collect_random
from reprel.data_driven.taxi import OTHERS_IN_TAXI, TaxiControlLifter, taxi_hints
from reprel.execution import train
from reprel.execution.executor import ExecutorConfig
from reprel.logging.runlog import _git_hash, note, run_log, traced
from reprel.scripts.common import (
    build_abstraction,
    build_domain,
    build_planner,
    build_runner,
    build_schedule,
    build_verifier,
)
from reprel.seeding import seed_everything

CONFIG = "reprel/configs/taxi_reprel_dfoci.yaml"
OPERATOR = "pickup"
TAXI_AT, P_AT, P_IN = "at(taxi,Location)", "at(P,Location)", "in(P,taxi)"
PREFIXES = (1_000, 3_000, 10_000, 30_000, 100_000)
CAPS = (50, 1000)
FINAL_EPISODES = 100
PERMUTATIONS, DRAWS = 1000, 5
# Verifier settings of ``reprel/configs/taxi_verify.yaml``.
VERIFY = ("verification.pairs=600", "verification.per_state=4", "verification.seed=0",
          "verification.explore_episodes=100", "verification.max_violation_rate=0.01")  # fmt: skip
# Candidate -> (name in the answer key, kept columns in the key's order).
KEPT: dict[str, tuple[str, tuple[str, ...]]] = {
    "H": ("hand (taxi.yaml)", (TAXI_AT, P_AT, P_IN)),
    "H-json": ("hand (pickup.json)", (TAXI_AT, P_AT)),
    "N": ("hand + on_agent_cell", (TAXI_AT, P_AT, P_IN, OTHERS_ON_CELL)),
    "N-out": ("hand + others:in_taxi", (TAXI_AT, P_AT, P_IN, OTHERS_IN_TAXI)),
    "positive": ("at(P) masked", (TAXI_AT, P_IN)),
}
IN_SCOPE = ("H", "H-json", "N", "positive")
ALL_ROWS = ("H", "H-json", "N-out")


class ControlLifter(CachedLifter, TaxiControlLifter):
    """The cached lifter with the control column ``others:in_taxi``."""


def candidates() -> dict[str, Candidate]:
    """The candidates of E1 (README, section 4)."""
    three, two = frozenset({TAXI_AT, P_AT, P_IN}), frozenset({TAXI_AT, P_AT})
    hand = Candidate(
        {
            REWARD: three, DONE: three, NEXT + P_IN: three,
            NEXT + TAXI_AT: frozenset({TAXI_AT}), NEXT + P_AT: frozenset({P_AT}),
        }
    )  # fmt: skip
    from_json = Candidate(
        {REWARD: two, DONE: two, NEXT + TAXI_AT: frozenset({TAXI_AT}), NEXT + P_AT: two}
    )
    return {
        "H": hand,
        "H-json": from_json,
        "N": hand.with_extra(OTHERS_ON_CELL, three | {OTHERS_ON_CELL}),
        "N-out": hand.with_extra(OTHERS_IN_TAXI, three | {OTHERS_IN_TAXI}),
        "positive": hand.without(P_AT),
    }


def config(passengers: int, failing: bool, steps: int, extra: tuple[str, ...] = ()) -> RunConfig:
    """The training config of source (b) (README, section 5)."""
    overrides = [
        f"domain.num_passengers={passengers}", "domain.distinct_pickups=true",
        "agent.alpha=0.1", "agent.terminal_reward=11.0", "executor.subtask_reward=intrinsic",
        f"executor.fail_on_precondition_break={'true' if failing else 'false'}",
        f"training.total_steps={steps}", *extra,
    ]  # fmt: skip
    return load_config(CONFIG, parse_overrides(overrides))


def lifter_for(cfg: RunConfig, domain: Any, planner: Any) -> ControlLifter:
    """The lifter of ``pickup`` with the config's subtask semantics and the new column rule."""
    spec = next(s for s in planner.operator_specs if s.name == OPERATOR)
    nodes = build_node_sets(domain, planner.operator_specs)[spec.name]
    semantics = ExecutorConfig(**vars(cfg.executor)).semantics
    return ControlLifter(domain, spec, nodes, semantics, taxi_hints(), on_cell="required")


def free_columns(lifter: ControlLifter) -> frozenset[str]:
    """Columns about the operator's own argument P: they cost nothing in the score."""
    return frozenset(n.name for n in lifter._nodes if n.kind == "role")


def analyse(
    table: CodedRows,
    arrays: dict[str, np.ndarray],
    rows: np.ndarray,
    names: tuple[str, ...],
    seed: list[int],
    *,
    check: bool = True,
    score_free: frozenset[str] | None = None,
) -> dict[str, Any]:
    """Cells, per-target check and score of the named candidates on a selection of rows."""
    out: dict[str, Any] = {}
    all_candidates = candidates()
    for index, name in enumerate(all_candidates):
        if name not in names:
            continue
        # ``others:in_taxi`` is a column of the table only for the control that uses it.
        columns = [c for c in table.columns if c != OTHERS_IN_TAXI or name == "N-out"]
        view = View(table, arrays, rows, columns)
        entry: dict[str, Any] = {"cells": cell_conflicts(view, KEPT[name][1], OPERATOR)}
        if check:
            entry["check"] = check_coded(
                view, all_candidates[name], OPERATOR, [*seed, index],
                permutations=PERMUTATIONS, draws=DRAWS,
            )  # fmt: skip
        if score_free is not None:
            entry["score"] = score_coded(view, all_candidates[name], score_free)
        out[name] = entry
    return out


def source_a(passengers: int, cap: int, seed: int, steps: int) -> dict[str, Any]:
    """One random log and everything computed from it."""
    cfg = config(passengers, True, steps)
    domain = build_domain(cfg, {"max_steps": cap})
    planner = build_planner(cfg)
    log = collect_random(domain, steps, np.random.default_rng([seed, passengers, cap]))
    record: dict[str, Any] = {
        "source": "a", "passengers": passengers, "cap": cap, "seed": seed, "steps": steps,
        "trajectories": log[-1].trajectory_id + 1, "settings": {},
    }  # fmt: skip
    shared: ControlLifter | None = None
    for failing in (False, True):
        lifter = lifter_for(config(passengers, failing, steps), domain, planner)
        if shared is not None:
            # Column values do not depend on the failure setting.
            lifter.share_cache(shared)
        shared = lifter
        table = CodedRows(lifter.columns, lifter.own_columns, tuple(domain.actions))
        for step in log:
            for op in lifter.instances(step.state):
                table.add(lifter.lift(step, op), True)
        arrays = table.arrays()
        base = [0, passengers, cap, seed, int(failing)]
        everything = np.ones(len(table), dtype=bool)
        setting: dict[str, Any] = {
            "rows": len(table),
            # The whole log: first steps of every conflict (recall at any n) and the score.
            "whole": analyse(
                table, arrays, everything, IN_SCOPE, [*base, 0],
                check=False, score_free=free_columns(lifter),
            ),
            "prefixes": {},
        }  # fmt: skip
        for position, n in enumerate(PREFIXES):
            if n > steps:
                continue
            rows = arrays["step"] < n
            found = analyse(table, arrays, rows, IN_SCOPE, [*base, 1 + position])
            # The cells of a prefix are given by the whole log's first steps.
            setting["prefixes"][str(n)] = {
                name: {"check": value["check"], "rows": int(rows.sum())}
                for name, value in found.items()
            }
        record["settings"]["on" if failing else "off"] = setting
    return record


def source_b(passengers: int, failing: bool, seed: int, steps: int) -> dict[str, Any]:
    """One training run with the learner hook, and everything computed from its rows."""
    cfg = config(passengers, failing, steps)
    domain, planner = build_domain(cfg), build_planner(cfg)
    lifter = lifter_for(cfg, domain, planner)
    table = CodedRows(lifter.columns, lifter.own_columns, tuple(domain.actions))
    hook = LearnerHook(domain, lifter, table)
    rng, eval_rng = seed_everything(seed), seed_everything(seed + 10_007)
    runner, _ = build_runner(cfg, domain)
    started = time.monotonic()
    history = train(
        runner, rng,
        total_steps=steps, eval_every=cfg.training.eval_every,
        eval_episodes=cfg.training.eval_episodes, eval_epsilon=cfg.training.eval_epsilon,
        schedule=build_schedule(cfg), eval_rng=eval_rng,
        logger=hook,  # type: ignore[arg-type]
        initial_eval=True,
    )  # fmt: skip
    arrays = table.arrays()
    total = hook.steps
    record: dict[str, Any] = {
        "source": "b", "passengers": passengers, "failure": failing, "seed": seed,
        "steps": total, "rows": len(table), "rows_in_scope": int(arrays["scope"].sum()),
        "episodes": history[-1].episodes, "train_seconds": round(time.monotonic() - started, 1),
        "final_eval": {
            "return": history[-1].eval.return_mean, "success": history[-1].eval.success_rate
        },
        "in_scope": {}, "all_rows": {},
    }  # fmt: skip
    base = [1, passengers, int(failing), seed]
    third = steps // 3
    parts = {
        "whole": np.ones(len(table), dtype=bool),
        "third 1": arrays["step"] < third,
        "third 2": (arrays["step"] >= third) & (arrays["step"] < 2 * third),
        "third 3": arrays["step"] >= 2 * third,
    }
    for position, (part, rows) in enumerate(parts.items()):
        record["in_scope"][part] = analyse(
            table, arrays, rows & arrays["scope"], IN_SCOPE, [*base, position, 0],
            score_free=free_columns(lifter) if part == "whole" else None,
        )  # fmt: skip
        # Rows outside the scope exist only with failure off.
        if not failing:
            record["all_rows"][part] = analyse(table, arrays, rows, ALL_ROWS, [*base, position, 1])
    # The final policy: episodes at epsilon 0 without learning, logged the same way.
    final = CodedRows(lifter.columns, lifter.own_columns, tuple(domain.actions))
    final_hook = LearnerHook(domain, lifter, final)
    final_rng = np.random.default_rng([seed, passengers, int(failing), 20_011])
    results = [
        runner.run_episode(final_rng, 0.0, learn=False, logger=final_hook)  # type: ignore[arg-type]
        for _ in range(FINAL_EPISODES)
    ]
    final_arrays = final.arrays()
    columns = [c for c in final.columns if c != OTHERS_IN_TAXI]
    visited: dict[str, Any] = {
        "episodes": FINAL_EPISODES, "steps": final_hook.steps, "rows": len(final),
        "success": sum(r.success for r in results) / FINAL_EPISODES,
    }  # fmt: skip
    everything = np.ones(len(final), dtype=bool)
    for label, chosen in (("in_scope", final_arrays["scope"]), ("all_rows", everything)):
        view = View(final, final_arrays, chosen, columns)
        visited[label] = cell_conflicts(view, KEPT["H"][1], OPERATOR)["rows_per_cell"]
    record["final_policy"] = visited
    return record


def simulator(passengers: int) -> dict[str, Any]:
    """Counterexamples of the existing sampling verifier for the hand-written abstraction.

    Reference only: the verifier sets state. Each counterexample is given as the cell
    (values of K of H, action) of its two states, with the nodes the verifier blames.
    """
    cfg = config(passengers, True, 1, VERIFY)
    domain, planner = build_domain(cfg), build_planner(cfg)
    lifter = lifter_for(cfg, domain, planner)
    spec = lifter.spec
    report = build_verifier(cfg, domain, planner).verify(
        spec, build_abstraction(cfg, domain, planner)
    )
    positions = [lifter.columns.index(c) for c in KEPT["H"][1]]
    found = []
    for cx in report.counterexamples:
        op = spec.instantiate(cx.args)
        cells = [
            repr((tuple(lifter.values(s, op)[i] for i in positions), cx.action))
            for s in (cx.state_a, cx.state_b)
        ]
        found.append(
            {
                "instance": str(op), "action": cx.action, "cell_a": cells[0], "cell_b": cells[1],
                "responsible": list(cx.responsible), "differs_in": list(cx.differs_in),
                "exception": cx.in_exception_set,
            }
        )  # fmt: skip
    return {
        "source": "simulator", "passengers": passengers, "pairs_tested": report.pairs_tested,
        "violations": report.violations, "stored": len(found), "counterexamples": found,
    }  # fmt: skip


def run_task(task: tuple[Any, ...]) -> tuple[str, float, str | None]:
    """Run one task and write its record; returns (file name, seconds, error text)."""
    kind, out, *args = task
    started = time.monotonic()
    name = f"{kind}_" + "_".join(str(a) for a in args[:3]).lower() + ".json"
    try:
        if kind == "a":
            record = source_a(*args)
        elif kind == "b":
            record = source_b(*args)
        else:
            record = simulator(*args)
        record["seconds"] = round(time.monotonic() - started, 1)
        (Path(out) / "raw" / name).write_text(json.dumps(record))
        return name, record["seconds"], None
    except Exception:  # noqa: BLE001 - reported to the parent, which records it and exits non-zero
        return name, round(time.monotonic() - started, 1), traceback.format_exc()


@traced
def run(out: Path, args: argparse.Namespace) -> int:
    """Run every task in a process pool."""
    (out / "raw").mkdir(parents=True, exist_ok=True)
    seeds = range(args.seeds)
    tasks: list[tuple[Any, ...]] = [("v", str(out), n) for n in args.passengers]
    # Longest tasks first.
    tasks += [
        ("b", str(out), n, failing, seed, args.steps_b)
        for n in sorted(args.passengers, reverse=True)
        for failing in (True, False)
        for seed in seeds
    ]
    tasks += [
        ("a", str(out), n, cap, seed, args.steps_a)
        for n in sorted(args.passengers, reverse=True)
        for cap in CAPS
        for seed in seeds
    ]
    if args.only:
        tasks = [t for t in tasks if t[0] in args.only]
    note(f"{len(tasks)} tasks, {args.workers} workers, limit {args.hours} h")
    started = time.monotonic()
    errors: dict[str, str] = {}
    stopped = False
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        for done, (name, _, error) in enumerate(pool.imap_unordered(run_task, tasks), start=1):
            if error is not None:
                errors[name] = error
                note(f"FAILED {name}: {error.strip().splitlines()[-1]}")
            if done % 10 == 0 or done == len(tasks):
                note(f"{done}/{len(tasks)} tasks after {time.monotonic() - started:.0f} s")
            if time.monotonic() - started > args.hours * 3600:
                note("time limit reached; stopping")
                stopped = True
                pool.terminate()
                break
    meta = {
        "git_hash": _git_hash(),
        "command": "uv run python scripts/data_driven_e1.py " + " ".join(sys.argv[1:]),
        "config": CONFIG, "seeds": args.seeds, "passengers": args.passengers,
        "steps_a": args.steps_a, "steps_b": args.steps_b, "prefixes": list(PREFIXES),
        "caps": list(CAPS), "permutations": PERMUTATIONS, "draws": DRAWS,
        "final_episodes": FINAL_EPISODES, "verifier": list(VERIFY),
        "log_seed_a": "numpy default_rng([seed, passengers, cap])",
        "train_seed_b": "seed_everything(seed), evaluation seed_everything(seed + 10007)",
        "test_seed": "numpy default_rng([source, passengers, cap or failure, seed, ..., "
        "selection, candidate, target])",
        "wall_seconds": round(time.monotonic() - started, 1), "tasks": len(tasks),
        "stopped_by_time_limit": stopped, "errors": errors,
    }  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    if errors:
        return 1
    return 2 if stopped else 0


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run inside a run log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/data_driven/e1")
    parser.add_argument("--workers", type=int, default=11)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--passengers", type=int, nargs="*", default=[2, 3])
    parser.add_argument("--hours", type=float, default=2.0)
    parser.add_argument("--steps-a", type=int, default=100_000)
    parser.add_argument("--steps-b", type=int, default=1_000_000)
    parser.add_argument("--only", nargs="*", default=[], help="task kinds to run: a b v")
    args = parser.parse_args(argv)
    with run_log("data_driven_e1", args.out, argv):
        return run(Path(args.out), args)


if __name__ == "__main__":
    raise SystemExit(main())
