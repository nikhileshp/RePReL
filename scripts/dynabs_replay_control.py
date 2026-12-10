"""Replay control for the fixed abstractions (plan R8).

Ours (warm start C) trains in segments of 100,000 steps: every round and the final training
is a new learner whose Q-values first come from 10 sweeps of batch Q-learning over every
step recorded before it, under the segment's abstraction; no environment step is spent on
this. The fixed abstractions of Table 2 (no abstraction, D-FOCI, LLM only) were trained as
one learner without replay. Here each of them gets Ours' procedure with the abstraction held
fixed: the budget of ``scripts/dynabs_matched_budget.py`` cut into segments of
``SEGMENT`` steps at the same points, each segment warm-started by
:class:`reprel.dynabs.warm.WarmStarter` (``"offline"``) over the earlier segments' steps and
then trained online with the domain's schedule (restarted per segment, as Ours' rounds).

Seeds: segment s uses ``[seed, s]``, the last segment ``[seed, FINAL_RUN]`` (Ours' rounds
and final training); evaluation generator ``[*segment seed, EVAL_OFFSET]``.

Usage, one run per process:
    PYTHONHASHSEED=0 PYTHONPATH=scripts uv run python scripts/dynabs_replay_control.py \
        --setting taxi_p2 --abstraction dfoci --seed 3000 \
        [--out results/dynabs/exp1/replay_control]

Writes ``<out>/<abstraction>_<setting>_<seed>.json``; nothing existing is replaced.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from dynabs_epsilon_replay import rebuild
from dynabs_exp1 import FINAL_RUN, history_of, problem_of, reached
from dynabs_matched_budget import ABSTRACTIONS, BUDGETS, made_for, split

from reprel.abstraction.abstraction import make_abstraction
from reprel.dynabs.actions import describe, learner
from reprel.dynabs.loop import EVAL_OFFSET
from reprel.dynabs.model import ModelSet
from reprel.dynabs.unroll import abstraction
from reprel.dynabs.warm import WarmStarter
from reprel.execution.evaluation import train
from reprel.logging.runlog import _git_hash, note, run_log, traced

SEGMENT = 100_000  # Ours' steps per round and of its final training
SWEEPS = 10  # Ours' warm_sweeps


def llm_from_starts(starts: Path, domain: str, seed: int,
                    problem: Any) -> tuple[Any, dict[str, Any]]:  # fmt: skip
    """LLM only from a generation folder: candidate 0 of generation ``seed mod 3`` of every
    operator, the DBN round 0 of a loop run with that seed trains on (checked against the
    stored 1d runs: 100/100)."""
    folder = starts / "starts" / domain / f"g{seed % 3}"
    dbns = {op: json.loads((folder / op / "candidate_0.json").read_text())
            for op in problem.operators}  # fmt: skip
    nodes = problem.node_sets()
    model = ModelSet({op: rebuild(nodes[op], dbn) for op, dbn in dbns.items()})
    return abstraction(model), {"llm_dbn_from": str(folder), "llm_dbn": dbns}


@traced
def one_run(setting: str, name: str, seed: int, steps: int, segment: int, out: Path,
            rounds: int | None = None, llm_starts: Path | None = None,
            spec: str | None = None, lengths: list[int] | None = None) -> Path:
    """Train one fixed abstraction in warm-started segments and write its evaluations.

    With ``rounds`` the run has ``rounds`` segments of ``segment`` steps and then one of
    the rest of ``steps`` (Ours' rounds and final training of the same seed); otherwise
    segments of ``segment`` steps throughout. ``lengths`` gives the segments exactly (e.g.
    the round and final-training steps of a stored loop run; ``steps`` must be their sum).
    ``spec`` replaces the D-FOCI statements of ``--abstraction dfoci``.
    """
    path = out / f"{name}_{setting}_{seed}.json"
    if path.exists():
        raise FileExistsError(f"{path} exists; nothing is replaced")
    if rounds is None and lengths is None and steps % segment:
        raise ValueError(f"budget {steps} is not a multiple of the segment {segment}")
    if rounds is not None and not 0 < rounds * segment < steps:
        raise ValueError(f"{rounds} rounds of {segment} leave nothing of {steps}")
    if lengths is not None:
        if sum(lengths) != steps or rounds is not None:
            raise ValueError("--lengths must sum to --steps and excludes --rounds")
    else:
        lengths = ([segment] * (steps // segment) if rounds is None
                   else [segment] * rounds + [steps - rounds * segment])  # fmt: skip
    domain, passengers = split(setting)
    problem = problem_of(domain, passengers, "1d")
    if llm_starts is not None and name != "llm":
        raise ValueError("--llm-starts is for --abstraction llm only")
    if spec is not None and name != "dfoci":
        raise ValueError("--spec is for --abstraction dfoci only")
    if spec is not None:
        made = make_abstraction("dfoci", signature=problem.domain.predicates, spec=spec)
        source: dict[str, Any] = {"spec": spec}
    else:
        made, source = (llm_from_starts(llm_starts, domain, seed, problem) if llm_starts is not None
                        else made_for(setting, name, seed, problem))  # fmt: skip
    warm = WarmStarter("offline", SWEEPS)
    count = len(lengths)
    evaluations: list[dict[str, Any]] = []
    segments: list[dict[str, Any]] = []
    offset = 0
    for s in range(count):
        run_seed = [seed, FINAL_RUN] if s == count - 1 else [seed, s]
        # The fixed abstraction has no kept sets to project; offline replay does not use them.
        tracker, make, info = warm.prepare(made, {}, problem.alpha, problem.gamma)
        executor, pool, _ = learner(problem, tracker, make_agent=make)
        warm.pretrain(executor, info)
        history = train(
            executor, np.random.default_rng(run_seed), total_steps=lengths[s],
            eval_every=problem.eval_every, eval_episodes=problem.eval_episodes,
            eval_epsilon=problem.eval_epsilon, schedule=problem.schedule,
            eval_rng=np.random.default_rng([*run_seed, EVAL_OFFSET]),
        )  # fmt: skip
        found = history_of(history)
        info = warm.finish(made, {}, pool, problem.operators, info)
        segments.append({"segment": s, "seed": run_seed, "warm_start": info,
                         "evaluations": found,
                         "table_sizes": {op: pool.get(op).n_keys for op in problem.operators}})
        # Steps and episodes counted over the whole run, as the paper's curves chain them.
        episodes = evaluations[-1]["episodes"] if evaluations else 0
        evaluations += [{**e, "steps": e["steps"] + offset, "episodes": e["episodes"] + episodes}
                        for e in found]  # fmt: skip
        offset += found[-1]["steps"]
    record = {
        "abstraction": name, "setting": setting, "domain": domain, "passengers": passengers,
        "seed": seed, "git_hash": _git_hash(),
        "python_hash_seed": os.environ.get("PYTHONHASHSEED"), "steps": steps,
        "segment_steps": lengths, "warm_sweeps": SWEEPS, "schedule": "domain, per segment",
        **describe(problem), **source, "segments": segments, "evaluations": evaluations,
        "final_success": segments[-1]["evaluations"][-1]["success"],
        "final_segment": reached(segments[-1]["evaluations"]),
    }  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1))
    return path


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run inside a run log."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--setting", choices=sorted(BUDGETS), required=True)
    parser.add_argument("--abstraction", choices=ABSTRACTIONS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=None, help="default: BUDGETS[setting]")
    parser.add_argument("--segment", type=int, default=SEGMENT, help="a check may shorten it")
    parser.add_argument("--out", type=Path, default=Path("results/dynabs/exp1/replay_control"))
    parser.add_argument("--rounds", type=int, default=None,
                        help="segments of --segment steps before one final segment of the rest")
    parser.add_argument("--llm-starts", type=Path, default=None,
                        help="LLM only: generation folder to take candidate 0 of g<seed mod 3> "
                             "from (default: round 0 of the stored 1d run)")
    parser.add_argument("--spec", default=None,
                        help="D-FOCI spec name or YAML path (default: the setting's Table 1 spec)")
    parser.add_argument("--lengths", default=None,
                        help="comma-separated segment lengths, summing to --steps")
    args = parser.parse_args(argv)
    steps = args.steps or BUDGETS[args.setting]
    with run_log("dynabs_replay_control", args.out, sys.argv[1:] if argv is None else argv):
        path = one_run(args.setting, args.abstraction, args.seed, steps, args.segment, args.out,
                       args.rounds, args.llm_starts, args.spec,
                       [int(x) for x in args.lengths.split(",")] if args.lengths else None)
        note(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
