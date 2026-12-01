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

from .common import build_abstraction, build_domain, build_planner, find_operator, results_folder


def main(argv: list[str] | None = None) -> int:
    """Parse the command line, open the run log and call :func:`run`. Returns the exit code."""
    # The module docstring doubles as the help text printed by ``--help``.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    # Restrict the check to one operator; by default every operator of the planner is checked.
    parser.add_argument("--operator", default=None)
    parser.add_argument("--out", default=None)
    # Upper limit on the states the exact solver may hold; a larger problem is refused
    # (exit code 2) instead of running out of memory.
    parser.add_argument("--max-states", type=int, default=2_000_000)
    # Config values changed from the command line, e.g. ``agent.gamma=0.9``.
    parser.add_argument("--set", nargs="*", default=[], help="dotted overrides key=value")
    args = parser.parse_args(argv)
    # Everything below runs inside a run log: script name first, then each traced function.
    # Fix the output folder now, so that the log is written beside the results.
    args.out = args.out or str(results_folder(args.config, args.set, "ground"))
    with run_log("ground_check", args.out, argv):
        code = run(args)
        # Record the outcome in the log, so the log alone tells how the run ended.
        note(f"exit code {code}")
        return code


# ``@traced`` writes one log line when ``run`` starts and one when it returns or raises.
@traced
def run(args: argparse.Namespace) -> int:
    """The script's work, given parsed arguments. Returns the process exit code."""
    try:
        # Read the YAML config and apply the ``--set`` overrides on top of it.
        cfg = load_config(args.config, parse_overrides(args.set))
        # The simulator, the planner (its operators are the subtasks) and the abstraction
        # that is compared with the exact solution.
        domain = build_domain(cfg)
        planner = build_planner(cfg)
        abstraction = build_abstraction(cfg, domain, planner)
        # The adapter holds the domain knowledge the solver needs; here, the list of every
        # legal state.
        adapter = make_adapter(domain)
        # The operators to check: the one named by ``--operator``, or all of them.
        specs = (
            [find_operator(planner, args.operator)] if args.operator else planner.operator_specs
        )
        # The config's subtask semantics (how a subtask rewards and ends). The loop below
        # varies two of its fields and leaves the others as configured.
        base = ExecutorConfig(**vars(cfg.executor)).semantics
        # Object name -> type name, read from the first enumerated state (every state has
        # the same objects). An adapter that cannot enumerate states has no
        # ``enumerate_states`` method; the AttributeError is caught below.
        objects = next(iter(adapter.enumerate_states())).types()  # type: ignore[attr-defined]
        # One row per (reward mode, failure switch, operator instance).
        # A domain may label wrong-object steps (Taxi: "away" or "tie"); the report then
        # gives the counts per label as well.
        kind = getattr(adapter, "exception_kind", None)
        rows: list[dict[str, Any]] = []
        # Counts the simulator steps the solver takes, summed over all rows.
        counters = Counters()
        # The four variants of subtask semantics: environment reward or a constant step cost,
        # each with and without ending the subtask as failed when its precondition breaks.
        # Whether an unpredictable action can be optimal depends on these choices.
        for reward, failing in product(("env", "intrinsic"), (False, True)):
            semantics = replace(base, reward=reward, fail_on_precondition_break=failing)
            # Exact solver for these semantics. It runs value iteration over all reachable
            # states of an operator instance the first time that instance is asked for.
            solutions = ExactSolutions(
                domain, adapter, planner.operator_specs, semantics, cfg.agent.gamma, counters,
                max_states=args.max_states,
            )  # fmt: skip
            for spec in specs:
                # For each parameter of the operator, the names of the objects of its type.
                choices = [
                    sorted(name for name, t in objects.items() if t == type_name)
                    for _, type_name in spec.params
                ]
                # Every way of filling the parameters gives one operator instance, e.g.
                # ``get(i1)`` and ``get(i2)``.
                for combo in product(*choices):
                    op = spec.instantiate(combo)
                    # Solve the instance and compare the abstraction with the solution: how
                    # many (key, action) cells mix different outcomes, and whether any of
                    # the actions in those cells is ever a best action.
                    report = dominance_report(
                        solutions.solution(op), abstraction, cfg.agent.gamma, kind=kind
                    )
                    # Label the report with the instance and the semantics it was solved under.
                    rows.append(
                        {
                            "instance": str(op),
                            "subtask_reward": reward,
                            "fail_on_precondition_break": failing,
                            **report.to_dict(),
                        }
                    )
    except (ValueError, KeyError, FileNotFoundError, AttributeError) as exc:
        # Bad config, unknown operator, a domain that cannot be enumerated, a stochastic
        # domain, or more states than ``--max-states``: exit code 2, no traceback.
        print(f"ground check failed: {exc}", file=sys.stderr)
        return 2
    # Output folder: ``--out`` if given, otherwise ``<output_dir>/ground/<config name>``.
    out = Path(args.out or Path(cfg.output_dir) / "ground" / cfg.name)
    out.mkdir(parents=True, exist_ok=True)
    # The resolved config, the solver's cost and all rows, in one JSON file.
    payload = {"config": cfg.to_dict(), "counters": counters.to_dict(), "rows": rows}
    (out / "ground.json").write_text(json.dumps(payload, indent=2))
    # Print the rows as an aligned table. The columns answer the question in the title:
    # "exception pairs ... optimal" counts unpredictable steps on other objects that are a
    # best action (0 means they never matter to an optimal agent), "min gap" is the least
    # amount by which such a step loses to the best action, and "policy optimal" says whether
    # acting greedily on values learned per key is optimal wherever the subtask can be done.
    for row in rows:
        print(
            f"{row['instance']:<14} {row['subtask_reward']:<9} "
            f"fail={str(row['fail_on_precondition_break']):<5} states {row['states']:>7} "
            f"violating cells {row['violating_cells']:>5}/{row['cells']:<6} "
            f"(reachable {row['violating_cells_reachable']:>5}) "
            f"exception pairs {row['exception_pairs']:>6} optimal "
            f"{row['exception_pairs_optimal']:>4} min gap {row['min_gap']:.3f} "
            f"policy optimal {row['policy_optimal_on_achievable']} by kind {row['by_kind']}"
        )
    # The check itself has no pass or fail; reaching this point is success.
    return 0


# Run the command when the file is executed as ``python -m reprel.scripts.ground_check``.
if __name__ == "__main__":
    raise SystemExit(main())
