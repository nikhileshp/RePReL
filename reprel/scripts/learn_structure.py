"""Learn D-FOCI statements from an exploration log and write them as a spec.

python -m reprel.scripts.learn_structure --log outputs/taxi_explore/seed_0/transitions.parquet \\
    --domain taxi --out reprel/dfoci/taxi_learned.yaml --compare taxi --report compare.md
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import reprel.domains  # noqa: F401  (registers domains)
from reprel.abstraction import load_dfoci
from reprel.core.domain import make_domain
from reprel.logging.metrics import git_info
from reprel.logging.transitions import TransitionRecord, read_transitions
from reprel.structure import compare_specs, export_spec, learn_structure

from .common import operator_specs


def first_episodes(records: list[TransitionRecord], n: int | None) -> list[TransitionRecord]:
    """Keep the records of the first ``n`` distinct episodes (whole episodes, log order)."""
    if n is None:
        return records
    keep: list[tuple[str, int, int]] = []
    out: list[TransitionRecord] = []
    for rec in records:
        key = (rec.run_id, rec.seed, rec.episode)
        if key not in keep:
            if len(keep) == n:
                break
            keep.append(key)
        out.append(rec)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True)
    parser.add_argument("--domain", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--compare", default=None, help="hand spec name or path")
    parser.add_argument("--report", default=None, help="markdown report path")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--max-depth", type=int, default=2)
    args = parser.parse_args(argv)

    domain = make_domain(args.domain)
    operators = operator_specs(args.domain)
    records = first_episodes(read_transitions(args.log), args.episodes)
    episodes = len({(r.run_id, r.seed, r.episode) for r in records})
    result = learn_structure(records, domain, operators, max_depth=args.max_depth)
    spec = export_spec(
        result,
        args.domain,
        operators,
        learned_from={
            "log": str(args.log),
            "episodes": episodes,
            "examples": result.examples,
            "conflicts": result.conflicts,
            "git": git_info()["git_hash"],
        },
        signature=domain.predicates,
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    spec.to_yaml(args.out)
    print(
        f"wrote {args.out}: {len(spec.statements)} statements, {result.examples} examples, "
        f"{result.conflicts} conflicts",
        flush=True,
    )
    if args.compare:
        text = compare_specs(load_dfoci(args.compare), spec).to_markdown()
        print(text, flush=True)
        if args.report:
            Path(args.report).parent.mkdir(parents=True, exist_ok=True)
            Path(args.report).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
