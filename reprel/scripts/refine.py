"""Refine one operator's kept set with the automatic add-and-prune loop (the baseline).

    python -m reprel.scripts.refine --config CFG --operator NAME --start empty|all|PATH
        [--policy never|always|dominated] [--prune-orders 3] [--out DIR] [--set key=value ...]

``PATH`` is a DBN file; its kept set is the starting point. Writes ``<out>/refine.json`` (every
step, the residual and the cost), ``<out>/feedback.txt`` (the same in words) and
``<out>/<operator>.kept.yaml``. Exit code 0 on success,
2 when the config, the operator or the DBN is invalid.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from reprel.abstraction import load_dbn
from reprel.config import load_config, parse_overrides
from reprel.logging.runlog import note, run_log, traced
from reprel.verification.feedback import render_feedback
from reprel.verification.refine import refine

from .common import (
    build_domain,
    build_planner,
    build_policy,
    build_verifier,
    find_operator,
    results_folder,
)


def main(argv: list[str] | None = None) -> int:
    """Parse the command line, open the run log and call :func:`run`. Returns the exit code."""
    # The module docstring doubles as the help text printed by ``--help``.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    # Name of the operator whose kept set (the nodes forming its state key) is refined.
    parser.add_argument("--operator", required=True)
    parser.add_argument("--start", required=True, help="empty, all, or the path of a DBN file")
    # What to do with exceptions; when omitted the config's ``verification.policy`` is used.
    parser.add_argument("--policy", default=None, choices=("never", "always", "dominated"))
    # In how many different orders pruning is tried; the config's value when omitted.
    parser.add_argument("--prune-orders", type=int, default=None)
    parser.add_argument("--out", default=None)
    # Config values changed from the command line, e.g. ``verification.pairs=500``.
    parser.add_argument("--set", nargs="*", default=[], help="dotted overrides key=value")
    args = parser.parse_args(argv)
    # Everything below runs inside a run log: script name first, then each traced function.
    # Fix the output folder now, so that the log is written beside the results.
    args.out = args.out or str(results_folder(args.config, args.set, "refine"))
    with run_log("refine", args.out, argv):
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
        # The simulator and the planner whose operators are the subtasks.
        domain = build_domain(cfg)
        planner = build_planner(cfg)
        # Look the operator up by name; an unknown name raises KeyError (exit code 2 below).
        spec = find_operator(planner, args.operator)
        verifier = build_verifier(cfg, domain, planner)
        # The operator's nodes: every lifted state variable that could be part of its key.
        nodes = verifier.node_sets[spec.name]
        # Choose the kept set the loop starts from.
        if args.start == "empty":
            # Keep nothing: the loop has to add every node that is needed.
            initial: frozenset[str] = frozenset()
        elif args.start == "all":
            # Keep every state node: the loop only has to prune what is not needed.
            initial = frozenset(n.name for n in nodes.state_nodes())
        else:
            # Anything else is the path of a DBN file. Its kept set is the set of nodes that
            # influence reward or termination, directly or through other nodes (up to
            # ``max_depth`` steps back, when the config sets that limit).
            dbn = load_dbn(args.start, nodes, aliases=cfg.abstraction.params.get("aliases"))
            initial = dbn.kept(cfg.abstraction.params.get("max_depth"))
        # The exception policy: the command-line choice wins over the config.
        mode = args.policy or cfg.verification.policy
        policy = build_policy(mode, verifier, cfg)
        # Run the baseline loop. Add phase: verify, add the nodes that the counterexamples
        # blame, repeat (at most ``max_iters`` times). Prune phase: remove each kept node in
        # turn and leave it out if no new violation appears; this is repeated in
        # ``prune_orders`` different orders to see whether the result depends on the order.
        # ``other_names`` says whether objects other than the operator's own keep their names
        # in the key ("kept") or are replaced by "?" ("erased").
        result = refine(
            verifier,
            spec,
            initial,
            policy=policy,
            prune_orders=args.prune_orders or cfg.verification.prune_orders,
            seed=cfg.verification.seed,
            max_iters=cfg.verification.max_iters,
            other_names=cfg.abstraction.params.get("other_names", "kept"),
        )
    except (ValueError, KeyError, FileNotFoundError, RuntimeError) as exc:
        # Bad input (config, operator name, DBN file) or a loop that could not finish:
        # print the reason and exit with code 2 instead of showing a traceback.
        print(f"refine failed: {exc}", file=sys.stderr)
        return 2
    # Output folder: ``--out`` if given, otherwise ``<output_dir>/refine/<config name>``.
    out = Path(args.out or Path(cfg.output_dir) / "refine" / cfg.name)
    out.mkdir(parents=True, exist_ok=True)
    # The machine-readable record: the settings that produced the result and the result
    # itself (every step of the loop, the residual counterexamples and the cost).
    payload = {
        "config": cfg.to_dict(),
        "start": args.start,
        "policy": mode,
        "result": result.to_dict(),
    }
    (out / "refine.json").write_text(json.dumps(payload, indent=2))
    # The same steps written in words, with the counterexample behind each decision.
    (out / "feedback.txt").write_text(render_feedback(result, nodes))
    # The final kept set alone, in a small file that is easy to read and to compare.
    with open(out / f"{spec.name}.kept.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump({"operator": spec.name, "kept": sorted(result.final)}, fh)
    # One summary line: the final kept set, how many counterexamples the policy left alone
    # (the residual), whether all pruning orders gave the same set, and what the run cost in
    # verifier calls and simulator steps.
    # Hidden nodes that were tested too little for the pass rule, even after a focused check.
    thin = sorted(
        n for n, s in result.evidence.items() if s in ("under_sampled", "never_contrasted")
    )
    print(
        f"{spec.name}: {'PASSED' if result.passed else 'NOT PASSED'}; kept "
        f"{sorted(result.final)}; unresolved {len(result.unresolved)}; left alone "
        f"{len(result.residual)}; thin evidence {thin}; "
        f"set from order {result.final_order}; discarded orders "
        f"{sorted(n for n, ok in result.confirmed_by_order.items() if not ok)}; "
        f"confirmed orders agree: {result.order_invariant}; verifier calls "
        f"{result.counters.verifier_calls}, simulator steps {result.counters.simulator_steps}"
    )
    # Finishing is success even with a residual; the residual is reported, not judged here.
    # 0 only when the loop's own pass rule is met; 1 says the kept set was written but is
    # not confirmed (something unresolved, or too little evidence for some node).
    return 0 if result.passed else 1


# Run the command when the file is executed as ``python -m reprel.scripts.refine``.
if __name__ == "__main__":
    raise SystemExit(main())
