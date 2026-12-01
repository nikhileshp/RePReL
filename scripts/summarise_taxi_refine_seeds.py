"""Summarise the seed sweep of scripts/run_taxi_refine_seeds.sh.

For every (passengers, operator, start) it prints, over verifier seeds 0 to 4: mean, minimum
and maximum of verifier calls and of simulator steps, whether the final kept set is the same
for every seed, how many seeds met the pass rule, and any pruning order that was discarded
by the final check. A markdown table of the same numbers is written to
results/taxi_refine/seed_sweep.md.

    uv run python scripts/summarise_taxi_refine_seeds.py
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "outputs/taxi_refine_seeds"
SEEDS = range(5)


def main() -> None:
    """Read the 60 result files and print and write the table."""
    lines = [
        "| passengers | operator | start | verifier calls: mean (min to max) | simulator steps: "
        "mean (min to max) | passed | final kept set | same set for all seeds | orders "
        "discarded |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for n in (2, 3):
        for op in ("pickup", "drop"):
            for start in ("empty", "dbn", "all"):
                # One result per verifier seed.
                results = [
                    json.loads((RUNS / f"p{n}_{op}_{start}_s{s}" / "refine.json").read_text())[
                        "result"
                    ]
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
                # (seed, order) pairs whose pruned set failed the final check.
                discarded = [
                    f"seed {s}: {o}"
                    for s, r in zip(SEEDS, results, strict=True)
                    for o, ok in r["confirmed_by_order"].items()
                    if not ok
                ]
                lines.append(
                    f"| {n} | {op} | {start} | {statistics.mean(calls):.1f} ({min(calls)} to "
                    f"{max(calls)}) | {statistics.mean(steps):,.0f} ({min(steps):,} to "
                    f"{max(steps):,}) | {sum(r['passed'] for r in results)} of 5 | {sets} | "
                    f"{'yes' if len(groups) == 1 else 'NO'} | {'; '.join(discarded) or 'none'} |"
                )
    text = "\n".join(lines) + "\n"
    print(text)
    (ROOT / "results/taxi_refine/seed_sweep.md").write_text(text)


if __name__ == "__main__":
    main()
