"""Summarise the Office World seed sweep of scripts/run_office_refine_seeds.sh.

For every (task, operator, subtask reward, start) it prints, over verifier seeds 0 to 4:
mean, minimum and maximum of verifier calls and of simulator steps, how many seeds met the
pass rule, the final kept sets with the seeds that gave each, whether the final set is the
same for every seed, how many seeds ended at the same partition of the explored states as
the hand-written D-FOCI, and any pruning order discarded by the final check. The table is
written to results/office_refine/seed_sweep.md.

    uv run python scripts/summarise_office_refine_seeds.py
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from reprel.abstraction import make_abstraction
from reprel.abstraction.node_abstraction import NodeAbstraction
from reprel.config import load_config, parse_overrides
from reprel.scripts.common import build_domain, build_planner, build_verifier, find_operator
from reprel.verification.refine import partitions_agree

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "outputs/office_refine_seeds"
SEEDS = range(5)
# (task, operator) pairs that were run; deliver never occurs in the plan of visit_abcd.
GROUPS = (("deliver_both", "pickup"), ("deliver_both", "deliver"), ("visit_abcd", "pickup"))


def same_partition_as_dfoci(task: str, operator: str, kept: frozenset[str], seed: int) -> bool:
    """True if ``kept`` groups the explored states of ``operator`` as the D-FOCI key does."""
    # The same domain, planner and explored states as the run with this verifier seed.
    overrides = parse_overrides([f"domain.task={task}", f"verification.seed={seed}"])
    cfg = load_config(ROOT / "reprel/configs/office_verify.yaml", overrides)
    domain, planner = build_domain(cfg), build_planner(cfg)
    verifier = build_verifier(cfg, domain, planner)
    spec = find_operator(planner, operator)
    found = NodeAbstraction({spec.name: kept}, verifier.node_sets)
    hand = make_abstraction("dfoci", signature=domain.predicates, spec="office")
    return partitions_agree(verifier.bases(spec.name), [found, hand])


def main() -> None:
    """Read the result files and print and write the table."""
    lines = [
        "| task | operator | subtask reward | start | verifier calls: mean (min to max) | "
        "simulator steps: mean (min to max) | passed | final kept set | same set for all "
        "seeds | same partition as D-FOCI | orders discarded |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    # Partition comparisons already made, keyed by what determines them.
    cache: dict[tuple[str, str, frozenset[str], int], bool] = {}
    for task, op in GROUPS:
        for reward in ("env", "intrinsic"):
            for start in ("empty", "dbn", "all"):
                # One result per verifier seed.
                results = [
                    json.loads(
                        (RUNS / f"{task}_{op}_{reward}_{start}_s{s}" / "refine.json").read_text()
                    )["result"]
                    for s in SEEDS
                ]
                calls = [r["counters"]["verifier_calls"] for r in results]
                steps = [r["counters"]["simulator_steps"] for r in results]
                finals = [tuple(r["final"]) for r in results]
                # Distinct final sets, in order of first seed, with the seeds that gave each.
                groups = {f: [s for s in SEEDS if finals[s] == f] for f in dict.fromkeys(finals)}
                sets = "; ".join(
                    f"{', '.join(f) or '(none)'} [seeds {v}]" for f, v in groups.items()
                )
                # Seeds whose final set induces the D-FOCI partition on that seed's states.
                agree = 0
                for s in SEEDS:
                    key = (task, op, frozenset(finals[s]), s)
                    if key not in cache:
                        cache[key] = same_partition_as_dfoci(*key)
                    agree += cache[key]
                # (seed, order) pairs whose pruned set failed the final check.
                discarded = [
                    f"seed {s}: {o}"
                    for s, r in zip(SEEDS, results, strict=True)
                    for o, ok in r["confirmed_by_order"].items()
                    if not ok
                ]
                lines.append(
                    f"| {task} | {op} | {reward} | {start} | {statistics.mean(calls):.1f} "
                    f"({min(calls)} to {max(calls)}) | {statistics.mean(steps):,.0f} "
                    f"({min(steps):,} to {max(steps):,}) | {sum(r['passed'] for r in results)} "
                    f"of 5 | {sets} | {'yes' if len(groups) == 1 else 'NO'} | {agree} of 5 | "
                    f"{'; '.join(discarded) or 'none'} |"
                )
    text = "\n".join(lines) + "\n"
    print(text)
    out = ROOT / "results/office_refine"
    out.mkdir(parents=True, exist_ok=True)
    (out / "seed_sweep.md").write_text(text)


if __name__ == "__main__":
    main()
