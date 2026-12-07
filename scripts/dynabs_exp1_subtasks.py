"""Taxi per-subtask success: recompute a run's final training, then evaluate every subtask.

The record keeps the evaluation's success rate only (an episode succeeds when every
passenger is delivered), not the outcome of each subtask, and no Q-table. This script
retrains the final learner of a run on its final abstraction exactly as the run did (the
same calls and random generators as ``loop.collect_with_sizes``), checks that the
evaluations it gives are the stored ones (else it stops), and then runs ``--episodes``
evaluation episodes with the run's evaluation exploration rate, logging each subtask call:

- ``completes``: the operator's goal holds;
- ``wrong passenger``: a ``pickup(P)`` call ended with another passenger in the taxi (the
  pickup action takes the first waiting passenger in name order on the taxi's cell);
- ``timeout``: the last call of an episode that reached the step limit (1,000);
- ``other``: any other end (a broken precondition, the episode ending).

Schedules (``--schedule``):

- ``stored``: the run's own exploration schedule (0.75 to 0.01 over 2,000 episodes);
- ``fitted``: a separate, labelled condition. The same final training, with exploration
  decaying from 0.75 to 0.01 by 80% of the number of episodes the stored final training
  had (from its stored rows), then 0.01. Not checked against the record (it differs).

Writes ``<out>/subtasks/<schedule>/<run>.json``; nothing existing is replaced.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from dynabs_exp1 import FINAL_RUN, history_of, problem_of, settings_of
from dynabs_exp1_coverage import _table

from reprel.abstraction.dbn import make_dbn
from reprel.agents.schedules import LinearSchedule
from reprel.dynabs.actions import learner
from reprel.dynabs.loop import EVAL_OFFSET
from reprel.dynabs.model import ModelSet, restrict
from reprel.dynabs.unroll import abstraction
from reprel.execution.evaluation import train
from reprel.logging.runlog import run_log

FITTED_SHARE = 0.8
# Generator of the extra evaluation episodes: apart from every generator the run used.
SUBTASK_OFFSET = 20_011


@dataclass
class Calls:
    """Logger of evaluation episodes: the last record and step count of each subtask call."""

    current: tuple[Any, ...] | None = None
    calls: list[dict[str, Any]] = field(default_factory=list)

    def log(self, record: Any) -> None:
        key = (record.episode, record.operator, tuple(record.args))
        if key != self.current:
            self.current = key
            self.calls.append({"operator": record.operator, "passenger": record.args[0],
                               "steps": 0})  # fmt: skip
        call = self.calls[-1]
        call["steps"] += 1
        call["last"] = record

    def episode(self, steps: int, max_steps: int, success: bool) -> dict[str, Any]:
        """Close one episode: classify its calls and forget them."""
        found = []
        for i, call in enumerate(self.calls):
            last = call.pop("last")
            final = i == len(self.calls) - 1
            others = {a.args[0] for a in last.next_state.atoms_with("in")} - {call["passenger"]}
            if last.terminated:
                outcome = "completes"
            elif call["operator"] == "pickup" and others:
                outcome = "wrong passenger"
            elif final and steps >= max_steps:
                outcome = "timeout"
            else:
                outcome = "other"
            found.append({**call, "outcome": outcome})
        self.calls, self.current = [], None
        return {"steps": steps, "success": success, "calls": found}


def model_of(problem: Any, record: dict[str, Any]) -> ModelSet:
    """The final DBNs of the run (the abstraction its final training used)."""
    nodes = problem.node_sets()
    return ModelSet({op: make_dbn(restrict(nodes[op]), record["final"][op]["dbn"]["parents"])
                     for op in problem.operators})  # fmt: skip


def episodes_of(out: Path, run: str) -> int:
    """Episodes of the stored final training: trajectories over every operator's rows."""
    ids: set[int] = set()
    for path in sorted((out / "raw" / run).glob("final_*.npz")):
        _, arrays = _table(path.with_suffix(""))
        ids |= set(np.unique(arrays["trajectory"]).tolist())
    return len(ids)


def one(out: Path, run: str, schedule: str, episodes: int) -> dict[str, Any]:
    record = json.loads((out / "runs" / f"{run}.json").read_text())
    if record["domain"] != "taxi":
        raise ValueError(f"{run}: Taxi only")
    problem = problem_of("taxi", record["passengers"], record["condition"])
    settings = settings_of("taxi", record["condition"])
    seed = [record["seed"], FINAL_RUN]
    stored_episodes = episodes_of(out, run)
    if schedule == "fitted":
        fitted = LinearSchedule(problem.schedule.start, problem.schedule.end,
                                max(1, round(FITTED_SHARE * stored_episodes)))  # fmt: skip
        problem = replace(problem, schedule=fitted)
    executor, _, _ = learner(problem, abstraction(model_of(problem, record)))
    history = train(
        executor, np.random.default_rng(seed), total_steps=settings.steps_per_round,
        eval_every=problem.eval_every, eval_episodes=problem.eval_episodes,
        eval_epsilon=problem.eval_epsilon, schedule=problem.schedule,
        eval_rng=np.random.default_rng([*seed, EVAL_OFFSET]),
    )  # fmt: skip
    evaluations = history_of(history)
    if schedule == "stored" and evaluations != record["final_training"]["evaluations"]:
        raise RuntimeError(f"{run}: the recomputed final training differs from the record")
    calls = Calls()
    rng = np.random.default_rng([*seed, SUBTASK_OFFSET])
    max_steps = problem.domain.max_steps
    found = []
    for _ in range(episodes):
        result = executor.run_episode(rng, problem.eval_epsilon, learn=False, logger=calls)
        found.append(calls.episode(result.env_steps, max_steps, result.success))
    return {"run": run, "passengers": record["passengers"], "seed": record["seed"],
            "schedule": schedule, "schedule_episodes": getattr(problem.schedule, "episodes",
                                                               None),
            "stored_final_episodes": stored_episodes,
            "final_training_success": evaluations[-1]["success"],
            "recorded_final_success": record["final_training"]["final_success"],
            "eval_epsilon": problem.eval_epsilon, "episodes": found}  # fmt: skip


OUTCOMES = ("completes", "wrong passenger", "timeout", "other")


def summary(out: Path) -> str:
    """Tables per schedule and setting, pooled over the runs and their episodes."""
    lines = ["# Taxi per-subtask success (1b; 1g is identical)", "",
             "Pooled over the runs of a setting and their evaluation episodes (each run: its "
             "final learner, recomputed, then 200 episodes at the evaluation's exploration "
             "rate 0.01). An episode succeeds when every passenger is delivered. "
             "`compounded` = (pickup x drop)^passengers, from the per-call rates.", ""]  # fmt: skip
    for schedule in ("stored", "fitted"):
        lines += [f"## {schedule}", "",
                  "| passengers | runs | episodes | episode success | pickup success (calls) | "
                  "drop success (calls) | compounded | passengers delivered | pickup calls: "
                  "wrong passenger / timeout / other | drop calls: timeout / other | failed "
                  "episodes: timeout (after a wrong pickup) / other | final evaluation success "
                  "(20 episodes), median |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for n in (1, 2, 3):
            runs = [json.loads(f.read_text()) for f in
                    sorted((out / "subtasks" / schedule).glob(f"*_taxi_p{n}_*.json"))]  # fmt: skip
            if not runs:
                continue
            eps = [e for r in runs for e in r["episodes"]]
            calls = {op: Counter(c["outcome"] for e in eps for c in e["calls"]
                                 if c["operator"] == op) for op in ("pickup", "drop")}  # fmt: skip
            rate = {op: c["completes"] / max(1, sum(c.values())) for op, c in calls.items()}
            failed = [e for e in eps if not e["success"]]
            timeout = [e for e in failed if e["steps"] >= MAX_STEPS]
            after = sum(any(c["outcome"] == "wrong passenger" for c in e["calls"]) for e in timeout)
            # The run's own last evaluation of its final training (in ``fitted``: of the
            # retrained learner), as the record reports success.
            final = statistics.median(r["final_training_success"] for r in runs)
            lines.append(
                f"| {n} | {len(runs)} | {len(eps)} | "
                f"{sum(e['success'] for e in eps) / len(eps):.3f} | "
                f"{rate['pickup']:.3f} ({sum(calls['pickup'].values())}) | "
                f"{rate['drop']:.3f} ({sum(calls['drop'].values())}) | "
                f"{(rate['pickup'] * rate['drop']) ** n:.3f} | "
                f"{calls['drop']['completes'] / (n * len(eps)):.3f} | "
                f"{calls['pickup']['wrong passenger']} / {calls['pickup']['timeout']} / "
                f"{calls['pickup']['other']} | {calls['drop']['timeout']} / "
                f"{calls['drop']['other']} | {len(timeout)} ({after}) / "
                f"{len(failed) - len(timeout)} | {final:.3f} |"
            )
        lines.append("")
    return "\n".join(lines)


MAX_STEPS = 1000


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--runs", nargs="+", default=[])
    parser.add_argument("--summary", action="store_true",
                        help="write subtasks/summary.md from the stored results")
    parser.add_argument("--schedule", choices=("stored", "fitted"), default="stored")
    parser.add_argument("--episodes", type=int, default=200)
    args = parser.parse_args(argv)
    out = Path(args.out)
    if args.summary:
        text = summary(out)
        (out / "subtasks" / "summary.md").write_text(text)
        print(text)  # noqa: T201
        return 0
    folder = out / "subtasks" / args.schedule
    with run_log("dynabs_exp1_subtasks", out, sys.argv[1:] if argv is None else argv):
        folder.mkdir(parents=True, exist_ok=True)
        for run in args.runs:
            path = folder / f"{run}.json"
            if path.exists():
                raise FileExistsError(f"{path} exists; nothing is replaced")
            path.write_text(json.dumps(one(out, run, args.schedule, args.episodes)))
            print(path, flush=True)  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
