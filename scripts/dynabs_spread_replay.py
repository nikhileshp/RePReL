"""Spread-replay baseline: a fixed abstraction with Ours' total Q-updates, spread over time.

One learner, never rebuilt, trained online for T steps (the matching Ours run's online steps).
After every online Q-update it applies k replay updates, each to a transition drawn uniformly
from its own buffer of the transitions collected so far (all operators; each transition updates
the Q-table of the operator that made it). k = R - 1 with R = U_ours / T, the fractional part by
stochastic rounding, so the cumulative updates at step T are about U_ours (checked within 1%).
No burst replay, no restart: everything else is the no-replay baseline
(``scripts/dynabs_matched_budget.py``): same problem, schedule, seeds ``[seed, FINAL_RUN]`` and
evaluation generator. The replay draws use their own generator ``[seed, SPREAD_STREAM]``, so the
environment and policy streams are the no-replay run's until the first replayed update changes a
Q-value.

U_ours and T: ``results/dynabs/fullstate_n/analysis/updates.csv`` (Ours, LLM start 1d,
full_state on, same setting, N and seed; ``updates_end`` and ``steps_end``).

Usage, one run per process:
    PYTHONHASHSEED=0 PYTHONPATH=scripts uv run python scripts/dynabs_spread_replay.py \
        --setting taxi_p2 --abstraction dfoci --n 25000 --seed 3000 \
        [--spec boxworld_table1] [--out results/dynabs/spread_replay]

Writes ``<out>/steps_<n>/<kind>_<setting>_<seed>.json`` (kind: ``dfoci_spread``,
``none_spread``, ``dfoci_faithful_spread`` for Box World); nothing existing is replaced.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections.abc import Hashable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from dynabs_exp1 import FINAL_RUN, history_of, problem_of
from dynabs_matched_budget import made_for, split

from reprel.agents.q_learning import QLearningAgent
from reprel.dynabs.actions import describe, learner
from reprel.dynabs.loop import EVAL_OFFSET
from reprel.execution.evaluation import train
from reprel.logging.runlog import _git_hash, note, run_log, traced

UPDATES = Path("results/dynabs/fullstate_n/analysis/updates.csv")
SPREAD_STREAM = 7  # third element of the replay generator's seed
TRACE_EVERY = 1_000  # online updates between two points of the updates-vs-steps trace


class Buffer:
    """Transitions collected so far (all operators), the replay generator and the counts."""

    def __init__(self, rate: float, rng: np.random.Generator) -> None:
        self.extra = rate - 1.0  # expected replay updates after each online update
        self.rng = rng
        self.items: list[tuple[QLearningAgent, Hashable, int, float, Hashable, bool]] = []
        self.online = 0
        self.replay = 0
        self.trace: list[tuple[int, int]] = []  # (online updates, replay updates)


class SpreadAgent(QLearningAgent):
    """A Q-learner whose every online update is followed by k replay updates from the buffer."""

    def __init__(self, n_actions: int, alpha: float, gamma: float, buffer: Buffer) -> None:
        super().__init__(n_actions, alpha, gamma)
        self.buffer = buffer

    def update(self, key: Hashable, action: int, reward: float, next_key: Hashable, *,
               terminal: bool) -> None:  # fmt: skip
        b = self.buffer
        super().update(key, action, reward, next_key, terminal=terminal)
        b.items.append((self, key, action, reward, next_key, terminal))
        b.online += 1
        whole = int(np.floor(b.extra))
        k = whole + int(b.rng.random() < b.extra - whole)
        if k > 0:
            for i in b.rng.integers(len(b.items), size=k):
                agent, s, a, r, s2, t = b.items[i]
                QLearningAgent.update(agent, s, a, r, s2, terminal=t)
            b.replay += k
        if b.online % TRACE_EVERY == 0:
            b.trace.append((b.online, b.replay))


def ours_budget(setting: str, n: int, seed: int) -> tuple[int, int]:
    """(T, U_ours): online steps and total Q-updates of the matching Ours run."""
    for r in csv.DictReader(UPDATES.open()):
        if (r["kind"], r["mode"], r["N"], r["setting"], r["start"], r["seed"]) == (
                "loop", "on", str(n), setting, "1d", str(seed)):  # fmt: skip
            return int(r["steps_end"]), int(r["updates_end"])
    raise KeyError(f"no Ours run for {setting} N={n} seed={seed} in {UPDATES}")


def kind_of(setting: str, name: str, spec: str | None) -> str:
    if name == "dfoci" and setting == "boxworld":
        if spec and "boxworld_pos" in spec:  # positions instead of sensors (user, 2026-12-10)
            return "dfoci_pos_spread"
        return "dfoci_spread" if spec and "agentpos" in spec else "dfoci_faithful_spread"
    return f"{name}_spread"


@traced
def one_run(setting: str, name: str, n: int, seed: int, out: Path, spec: str | None = None,
            check_steps: int | None = None, k: int | None = None, steps: int | None = None,
            eval_every: int | None = None) -> Path:
    """Train one fixed abstraction with spread replay and write its evaluations."""
    kind = kind_of(setting, name, spec)
    path = out / f"steps_{n}" / f"{kind}_{setting}_{seed}.json"
    if path.exists():
        raise FileExistsError(f"{path} exists; nothing is replaced")
    if k is None:
        steps, target = ours_budget(setting, n, seed)
        rate = target / steps
    else:  # a fixed k: k replay updates after every online update
        steps = steps if steps is not None else ours_budget(setting, n, seed)[0]
        rate = k + 1.0
        target = round(rate * steps)
    if check_steps is not None:  # a short check: same rate, fewer steps
        steps, target = check_steps, round(rate * check_steps)
    domain, passengers = split(setting)
    problem = problem_of(domain, passengers, "1d")
    if eval_every is not None:
        problem = replace(problem, eval_every=eval_every)
    if spec is not None:
        from reprel.abstraction.abstraction import make_abstraction

        made = make_abstraction("dfoci", signature=problem.domain.predicates, spec=spec)
        source: dict[str, Any] = {"spec": spec}
    else:
        made, source = made_for(setting, name, seed, problem)
    buffer = Buffer(rate, np.random.default_rng([seed, FINAL_RUN, SPREAD_STREAM]))
    executor, pool, _ = learner(
        problem, made, make_agent=lambda k: SpreadAgent(k, problem.alpha, problem.gamma, buffer))
    run_seed = [seed, FINAL_RUN]
    history = train(
        executor, np.random.default_rng(run_seed), total_steps=steps,
        eval_every=problem.eval_every, eval_episodes=problem.eval_episodes,
        eval_epsilon=problem.eval_epsilon, schedule=problem.schedule,
        eval_rng=np.random.default_rng([*run_seed, EVAL_OFFSET]),
    )  # fmt: skip
    total = buffer.online + buffer.replay
    record = {
        "kind": kind, "abstraction": name, "setting": setting, "domain": domain,
        "passengers": passengers, "n": n, "seed": seed, "git_hash": _git_hash(),
        "python_hash_seed": os.environ.get("PYTHONHASHSEED"), "steps": steps,
        "ours_updates": target, "rate": rate, "online_updates": buffer.online,
        "replay_updates": buffer.replay, "fixed_k": k, "total_updates": total,
        "updates_within_1pct": abs(total - target) <= 0.01 * target,
        "updates_trace": buffer.trace, **describe(problem), **source,
        "evaluations": history_of(history),
        "table_sizes": {op: pool.get(op).n_keys for op in problem.operators},
    }  # fmt: skip
    record["final_success"] = record["evaluations"][-1]["success"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1))
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--setting", required=True)
    parser.add_argument("--abstraction", choices=("dfoci", "none"), required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--spec", default=None, help="D-FOCI spec (default: the setting's)")
    parser.add_argument("--out", type=Path, default=Path("results/dynabs/spread_replay"))
    parser.add_argument("--k", type=int, default=None,
                        help="fixed replay updates per online update (default: R - 1 from Ours)")
    parser.add_argument("--steps", type=int, default=None,
                        help="online steps T with --k (default: the matching Ours run's)")
    parser.add_argument("--eval-every", type=int, default=None,
                        help="steps between evaluations (default: the domain's)")
    parser.add_argument("--check-steps", type=int, default=None,
                        help="a short check: this many steps at the run's rate (not a result)")
    args = parser.parse_args(argv)
    with run_log("dynabs_spread_replay", args.out, sys.argv[1:] if argv is None else argv):
        path = one_run(args.setting, args.abstraction, args.n, args.seed, args.out, args.spec,
                       args.check_steps, args.k, args.steps, args.eval_every)
        note(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
