"""Table 1 equivalent: each operator's learned kept set against the hand-written D-FOCI.

Reads the ``kept.json`` of ``largo_run`` for each domain. The hand-written sets are the
atoms of the D-FOCI statements of the operator (``reprel/dfoci/<domain>.yaml``), written as
our node names. Atoms that are constant inside the operator (its own termination literal,
such as in(P,taxi) for pickup) carry nothing as a state feature and are left out of recall.

Per operator and start, over seeds: how often the stop test passed, recall of the hand set,
the extra nodes (with how many seeds kept each), and the a*-drop where coverage >= 90%.

Usage:
    uv run python -m reprel.scripts.largo_compare --runs results/archive/largo/runs \
        --out results/archive/largo/runs/table1.md
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

# Hand-written D-FOCI kept sets in node names, from reprel/dfoci/<domain>.yaml (operator
# statements plus the domain-wide movement/reward statements), and the atoms constant
# inside each operator (precondition / termination literals).
HAND: dict[str, dict[str, set[str]]] = {
    "taxi": {
        "pickup": {"at(taxi,Location)", "at(P,Location)"},
        "drop": {"at(taxi,Location)", "dest(P,Location)"},
    },
    "office": {
        "pickup": {"at(agent,Location)", "at(X,Location)"},
        "deliver": {"at(agent,Location)", "office(Location)"},
    },
    "boxworld": {
        "pick_key": {"agent-at(Sensed)", "direction(K,Dir)", "neighbor(Dir,Sensed)"},
        "unlock": {"agent-at(Sensed)", "direction(L,Dir)", "neighbor(Dir,Sensed)"},
    },
}
CONSTANT = {
    "pickup": "in(P,taxi) / with(X)",
    "drop": "in(P,taxi), delivered(P)",
    "deliver": "with(X), delivered(X)",
    "pick_key": "own(K)",
    "unlock": "open(L)",
}
MIN_COVERAGE = 0.9


def _short(name: str) -> str:
    return name.replace("exists Location. ", "∃L.").replace("Location", "L").replace(" & ", "∧")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", default="results/archive/largo/runs")
    parser.add_argument("--out", default="results/archive/largo/runs/table1.md")
    args = parser.parse_args(argv)
    lines = [
        "# Learned kept sets vs hand-written D-FOCI\n",
        "Kept = model-irrelevant abstraction read off the refined graph (main result). "
        f"Recall leaves out atoms constant inside the operator. a*-drop only where (s,a) "
        f"coverage >= {MIN_COVERAGE:.0%}.\n",
        "| domain | operator | start | seeds | stop test passed | recall of hand set "
        "| extra kept nodes (seeds) | a*-drop (seeds with coverage) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for domain, hand_ops in HAND.items():
        path = Path(args.runs) / domain / "kept.json"
        if not path.exists():
            continue
        records = json.loads(path.read_text())
        for op, hand in hand_ops.items():
            for start in ("empty", "pddl"):
                rows = [r for r in records if r["operator"] == op and r["start"] == start]
                if not rows:
                    continue
                passed = sum(r["no_counterexample_left"] for r in rows)
                rec = [len(hand & set(r["kept"])) / len(hand) for r in rows]
                extra = Counter(x for r in rows for x in set(r["kept"]) - hand)
                drops = Counter(
                    ", ".join(map(_short, r["final"]))
                    for r in rows
                    if r.get("coverage", 0) >= MIN_COVERAGE
                )
                lines.append(
                    f"| {domain} | {op} | {start} | {len(rows)} | {passed}/{len(rows)} | "
                    f"{sum(rec) / len(rec):.2f} | "
                    + (", ".join(f"{_short(x)} ({n})" for x, n in extra.most_common()) or "none")
                    + " | "
                    + (
                        "; ".join(f"{v} ({n})" for v, n in drops.most_common())
                        or "coverage too low"
                    )
                    + " |"
                )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
