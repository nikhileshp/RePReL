"""Test one fixed kept set with the verifier, without changing it.

Used for two questions that the refinement loop does not answer by itself:

- a focused check of named hidden nodes for a kept set a run ended with (``--focus``);
- verification transfer: the set found with two passengers, tested unchanged with more
  (``--set domain.num_passengers=N``).

For each seed (the configured one and the held-out one, seed + 10_007) it makes an unfocused
verifier call, tops up thinly sampled hidden nodes with one focused call each (the loop's own
``confirm``), and applies the loop's pass rule. With ``--focus`` it also makes one call per
named node in which every pair differs in that node.

    uv run python scripts/check_kept_set.py --config CFG --operator NAME \
        --kept "at(taxi,Location)" "at(P,Location)" [--focus "dest(Q,Location)"] \
        [--policy never|always|dominated] [--out DIR] [--set key=value ...]

Writes ``<out>/check.json`` and ``<out>/logs/check_kept_set-*.log``. Exit code 0 when the
set passes with both seeds, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from reprel.abstraction.node_abstraction import NodeAbstraction
from reprel.config import RunConfig, load_config, parse_overrides
from reprel.logging.runlog import note, run_log, traced
from reprel.scripts.common import (
    build_domain,
    build_planner,
    build_policy,
    build_verifier,
    find_operator,
)
from reprel.scripts.verify import HELD_OUT_OFFSET
from reprel.verification.refine import _acted_on, _fixable, confirm


@traced
def check(
    cfg: RunConfig, operator: str, kept: frozenset[str], mode: str, focus: list[str], seed: int
) -> dict[str, Any]:
    """Test ``kept`` for ``operator`` with one verifier seed; the outcome as plain data."""
    # The simulator, the planner whose operators are the subtasks, and a verifier that
    # explores and samples with ``seed``.
    domain = build_domain(cfg)
    planner = build_planner(cfg)
    spec = find_operator(planner, operator)
    verifier = build_verifier(cfg, domain, planner, seed=seed)
    policy = build_policy(mode, verifier, cfg)
    # The abstraction under test: this operator's key consists of the nodes in ``kept``.
    # ``other_names`` is read from the config, as in the refinement script.
    abstraction = NodeAbstraction(
        {spec.name: kept},
        verifier.node_sets,
        other_names=cfg.abstraction.params.get("other_names", "kept"),
    )
    # Unfocused call, then the loop's final check (one focused call per thin hidden node).
    report = verifier.verify(spec, abstraction)
    evidence, unresolved, passed = confirm(verifier, spec, abstraction, kept, report, policy)
    note(f"seed {seed}: passed={passed} unresolved={len(unresolved)} evidence={evidence}")
    # The extra focused calls asked for on the command line, one per node.
    focused: dict[str, Any] = {}
    for node in focus:
        result = verifier.verify(spec, abstraction, focus=frozenset({node}))
        # Counterexamples of this call that the policy acts on and a new node could fix.
        acted = _fixable(_acted_on(result, policy), kept)
        focused[node] = {
            "pairs_tested": result.pairs_tested,
            "violations": result.violations,
            "exception_violations": result.exception_violations,
            "coverage": result.coverage.get(node),
            "contrasted": result.contrasted.get(node),
            "clean_pairs": result.clean_pairs.get(node),
            "bound": result.bound.get(node),
            "acted_on": [cx.to_dict() for cx in acted],
            "blame": sorted({" & ".join(cx.responsible) for cx in result.counterexamples}),
        }
        note(f"seed {seed}: focus {node}: {focused[node]['pairs_tested']} pairs, "
             f"{result.violations} violations, {len(acted)} acted on")  # fmt: skip
    return {
        "seed": seed,
        "passed": passed,
        "base_states": report.base_states,
        "pairs_tested": report.pairs_tested,
        "violations": report.violations,
        "exception_violations": report.exception_violations,
        "evidence": evidence,
        "unresolved": [cx.to_dict() for cx in unresolved],
        "focused": focused,
        "counters": verifier.counters.snapshot().to_dict(),
    }


def main(argv: list[str] | None = None) -> int:
    """Parse the command line, run both seeds inside a run log, write and print the result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--operator", required=True)
    # Node names contain commas, so they are given as separate (quoted) arguments.
    parser.add_argument("--kept", nargs="*", default=[], help="names of the kept nodes")
    parser.add_argument("--focus", nargs="*", default=[], help="hidden nodes to test alone")
    parser.add_argument("--policy", default="never", choices=("never", "always", "dominated"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--set", nargs="*", default=[], help="dotted overrides key=value")
    args = parser.parse_args(argv)
    with run_log("check_kept_set", args.out, argv):
        cfg = load_config(args.config, parse_overrides(args.set))
        kept = frozenset(args.kept)
        # The configured seed and the held-out one, as in ``reprel.scripts.verify``.
        seeds = (cfg.verification.seed, cfg.verification.seed + HELD_OUT_OFFSET)
        runs = [check(cfg, args.operator, kept, args.policy, args.focus, s) for s in seeds]
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": cfg.to_dict(),
            "operator": args.operator,
            "kept": sorted(kept),
            "policy": args.policy,
            "runs": runs,
        }
        (out / "check.json").write_text(json.dumps(payload, indent=2))
        # One line per seed: the verdict and what it rests on.
        for run in runs:
            print(
                f"{args.operator} kept {sorted(kept)} seed {run['seed']}: "
                f"{'PASSED' if run['passed'] else 'NOT PASSED'}; base states "
                f"{run['base_states']}; pairs {run['pairs_tested']}; violations "
                f"{run['violations']} (exceptions {run['exception_violations']}); unresolved "
                f"{len(run['unresolved'])}; evidence {run['evidence']}; steps "
                f"{run['counters']['simulator_steps']}"
            )
            for node, f in run["focused"].items():
                print(
                    f"   focus {node}: pairs {f['pairs_tested']}, violations {f['violations']} "
                    f"(exceptions {f['exception_violations']}), acted on {len(f['acted_on'])}, "
                    f"clean {f['clean_pairs']}, bound {f['bound']}, coverage {f['coverage']}, "
                    f"blame {f['blame']}"
                )
        code = 0 if all(run["passed"] for run in runs) else 1
        note(f"exit code {code}")
        return code


if __name__ == "__main__":
    raise SystemExit(main())
