"""Exact check of an abstraction on a small problem: can an unpredictable action be optimal?

    python -m reprel.scripts.ground_check --config CFG [--operator NAME] [--out DIR]
        [--set key=value ...]

For every instance of every operator (or of ``--operator``), and for each combination of the
subtask reward (``env``, ``intrinsic``) and the failure switch, the subtask is solved exactly
and the config's abstraction is compared with the solution. Writes ``<out>/ground.json`` and
prints one line per row. Needs a domain whose adapter can list every state. Exit code 0 on
success, 2 when the config is invalid or the problem is too large.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from itertools import product
from pathlib import Path
from typing import Any

from reprel.config import load_config, parse_overrides
from reprel.execution import ExecutorConfig
from reprel.logging.runlog import note, run_log, traced
from reprel.verification import make_adapter
from reprel.verification.counters import Counters
from reprel.verification.ground import ExactSolutions, dominance_report

from .common import build_abstraction, build_domain, build_planner, find_operator


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--operator", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--max-states", type=int, default=2_000_000)
    parser.add_argument("--set", nargs="*", default=[], help="dotted overrides key=value")
    args = parser.parse_args(argv)
    # Everything below runs inside a run log: script name first, then each traced function.
    with run_log("ground_check", args.out or "outputs/ground", argv):
        code = run(args)
        note(f"exit code {code}")
        return code


@traced
def run(args: argparse.Namespace) -> int:
    """The script's work, given parsed arguments. Returns the process exit code."""
    try:
        cfg = load_config(args.config, parse_overrides(args.set))
        domain = build_domain(cfg)
        planner = build_planner(cfg)
        abstraction = build_abstraction(cfg, domain, planner)
        adapter = make_adapter(domain)
        specs = (
            [find_operator(planner, args.operator)] if args.operator else planner.operator_specs
        )
        base = ExecutorConfig(**vars(cfg.executor)).semantics
        objects = next(iter(adapter.enumerate_states())).types()  # type: ignore[attr-defined]
        rows: list[dict[str, Any]] = []
        counters = Counters()
        for reward, failing in product(("env", "intrinsic"), (False, True)):
            semantics = replace(base, reward=reward, fail_on_precondition_break=failing)
            solutions = ExactSolutions(
                domain, adapter, planner.operator_specs, semantics, cfg.agent.gamma, counters,
                max_states=args.max_states,
            )  # fmt: skip
            for spec in specs:
                choices = [
                    sorted(name for name, t in objects.items() if t == type_name)
                    for _, type_name in spec.params
                ]
                for combo in product(*choices):
                    op = spec.instantiate(combo)
                    report = dominance_report(solutions.solution(op), abstraction, cfg.agent.gamma)
                    rows.append(
                        {
                            "instance": str(op),
                            "subtask_reward": reward,
                            "fail_on_precondition_break": failing,
                            **report.to_dict(),
                        }
                    )
    except (ValueError, KeyError, FileNotFoundError, AttributeError) as exc:
        print(f"ground check failed: {exc}", file=sys.stderr)
        return 2
    out = Path(args.out or Path(cfg.output_dir) / "ground" / cfg.name)
    out.mkdir(parents=True, exist_ok=True)
    payload = {"config": cfg.to_dict(), "counters": counters.to_dict(), "rows": rows}
    (out / "ground.json").write_text(json.dumps(payload, indent=2))
    for row in rows:
        print(
            f"{row['instance']:<14} {row['subtask_reward']:<9} "
            f"fail={str(row['fail_on_precondition_break']):<5} states {row['states']:>7} "
            f"violating cells {row['violating_cells']:>5}/{row['cells']:<6} "
            f"exception pairs {row['exception_pairs']:>6} optimal "
            f"{row['exception_pairs_optimal']:>4} min gap {row['min_gap']:.3f} "
            f"policy optimal {row['policy_optimal_on_achievable']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
