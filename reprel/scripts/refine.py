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

from .common import build_domain, build_planner, build_policy, build_verifier, find_operator


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--operator", required=True)
    parser.add_argument("--start", required=True, help="empty, all, or the path of a DBN file")
    parser.add_argument("--policy", default=None, choices=("never", "always", "dominated"))
    parser.add_argument("--prune-orders", type=int, default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--set", nargs="*", default=[], help="dotted overrides key=value")
    args = parser.parse_args(argv)
    # Everything below runs inside a run log: script name first, then each traced function.
    with run_log("refine", args.out or "outputs/refine", argv):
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
        spec = find_operator(planner, args.operator)
        verifier = build_verifier(cfg, domain, planner)
        nodes = verifier.node_sets[spec.name]
        if args.start == "empty":
            initial: frozenset[str] = frozenset()
        elif args.start == "all":
            initial = frozenset(n.name for n in nodes.state_nodes())
        else:
            dbn = load_dbn(args.start, nodes, aliases=cfg.abstraction.params.get("aliases"))
            initial = dbn.kept(cfg.abstraction.params.get("max_depth"))
        mode = args.policy or cfg.verification.policy
        policy = build_policy(mode, verifier, cfg)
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
        print(f"refine failed: {exc}", file=sys.stderr)
        return 2
    out = Path(args.out or Path(cfg.output_dir) / "refine" / cfg.name)
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": cfg.to_dict(),
        "start": args.start,
        "policy": mode,
        "result": result.to_dict(),
    }
    (out / "refine.json").write_text(json.dumps(payload, indent=2))
    (out / "feedback.txt").write_text(render_feedback(result, nodes))
    with open(out / f"{spec.name}.kept.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump({"operator": spec.name, "kept": sorted(result.final)}, fh)
    print(
        f"{spec.name}: kept {sorted(result.final)}; residual {len(result.residual)}; "
        f"orders agree: {result.order_invariant}; verifier calls "
        f"{result.counters.verifier_calls}, simulator steps {result.counters.simulator_steps}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
