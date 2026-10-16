"""Learn D-FOCI statements from an exploration log and write them as a spec.

python -m reprel.scripts.learn_structure --log outputs/taxi_explore/seed_0/transitions.parquet \\
    --domain taxi --out reprel/dfoci/taxi_learned.yaml --compare taxi --report compare.md

The log is streamed: rows are deduplicated on their raw content and sampled per
(operator, action) context down to ``--max-examples`` before any State is built, so a
million-row log fits in memory and the learner's cost is bounded.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

import reprel.domains  # noqa: F401  (registers domains)
from reprel.abstraction import load_dfoci
from reprel.core.domain import make_domain
from reprel.logging.metrics import git_info
from reprel.logging.transitions import TransitionRecord, iter_rows
from reprel.structure import compare_specs, export_spec, learn_structure

from .common import operator_specs

_RowKey = tuple[Any, ...]


def _row_key(row: dict[str, Any]) -> _RowKey:
    return (
        row["operator"],
        tuple(row["args"]),
        tuple(row["state"]),
        row["action"],
        tuple(row["next_state"]),
        float(row["reward"]),
    )


def load_examples(
    path: str | Path,
    episodes: int | None,
    max_examples: int | None,
    seed: int = 0,
) -> tuple[list[TransitionRecord], int]:
    """Distinct transitions of the first ``episodes`` episodes, at most ``max_examples`` per
    (operator, action) context (reservoir sampling with ``seed``), in log order, and the number
    of episodes read."""
    rng = np.random.default_rng(seed)
    seen: set[_RowKey] = set()
    kept_episodes: list[tuple[str, int, int]] = []
    reservoirs: dict[tuple[str, str], list[tuple[int, dict[str, Any]]]] = {}
    counts: dict[tuple[str, str], int] = {}
    for index, row in enumerate(iter_rows(path)):
        episode = (str(row["run_id"]), int(row["seed"]), int(row["episode"]))
        if episode not in kept_episodes:
            if episodes is not None and len(kept_episodes) == episodes:
                break
            kept_episodes.append(episode)
        key = _row_key(row)
        if key in seen:
            continue
        seen.add(key)
        context = (str(row["operator"]), str(row["action"]))
        counts[context] = counts.get(context, 0) + 1
        reservoir = reservoirs.setdefault(context, [])
        if max_examples is None or len(reservoir) < max_examples:
            reservoir.append((index, row))
            continue
        slot = int(rng.integers(counts[context]))
        if slot < max_examples:
            reservoir[slot] = (index, row)
    rows = sorted((item for items in reservoirs.values() for item in items), key=lambda t: t[0])
    return [TransitionRecord.from_row(row) for _, row in rows], len(kept_episodes)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True)
    parser.add_argument("--domain", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--compare", default=None, help="hand spec name or path")
    parser.add_argument("--report", default=None, help="markdown report path")
    parser.add_argument("--episodes", type=int, default=None, help="use the first N episodes")
    parser.add_argument("--max-examples", type=int, default=4000, help="per context; 0 = all")
    parser.add_argument("--seed", type=int, default=0, help="example sampling seed")
    parser.add_argument("--max-depth", type=int, default=2)
    parser.add_argument(
        "--min-purity",
        type=float,
        default=1.0,
        help="fraction of a rule's covered examples that must carry its label (1.0 = exact)",
    )
    parser.add_argument(
        "--ignore-role-types",
        action="store_true",
        help="never introduce objects of a role's type (the hand Taxi approximation)",
    )
    parser.add_argument(
        "--learner",
        choices=("own", "ndr"),
        default="own",
        help="own: reprel.structure; ndr: tomsilver/ndr via third_party (needs pddlgym)",
    )
    parser.add_argument(
        "--exclude", nargs="*", default=[], help="predicates hidden from the learner"
    )
    args = parser.parse_args(argv)

    domain = make_domain(args.domain)
    operators = operator_specs(args.domain)
    cap = args.max_examples or None
    records, episodes_read = load_examples(args.log, args.episodes, cap, args.seed)
    episodes = len({(r.run_id, r.seed, r.episode) for r in records})
    git = git_info()
    if args.learner == "ndr":
        from reprel.structure.external.ndr_adapter import learn_with_ndr

        result = learn_with_ndr(records, domain, operators, exclude=tuple(args.exclude))
    else:
        if args.exclude:
            raise SystemExit("--exclude is only supported with --learner ndr")
        result = learn_structure(
            records,
            domain,
            operators,
            max_depth=args.max_depth,
            min_purity=args.min_purity,
            ignore_role_types=args.ignore_role_types,
        )
    spec = export_spec(
        result,
        args.domain,
        operators,
        learned_from={
            "log": str(args.log),
            "episodes_read": episodes_read,
            "episodes": episodes,
            "max_examples": args.max_examples,
            "examples": result.examples,
            "conflicts": result.conflicts,
            "noise": result.noise,
            "learner": args.learner,
            "min_purity": args.min_purity,
            "ignore_role_types": args.ignore_role_types,
            "excluded": list(args.exclude),
            "git": git["git_hash"],
            "git_dirty": git["git_dirty"],
        },
        signature=domain.predicates,
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    spec.to_yaml(args.out)
    print(
        f"wrote {args.out}: {len(spec.statements)} statements, {result.examples} examples, "
        f"{result.conflicts} conflicts, {result.noise} noise",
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
