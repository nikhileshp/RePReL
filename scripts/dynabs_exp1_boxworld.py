"""Box World runs per tie rule (README 3e), from the stored records. No run, no LLM call.

Reads ``results/dynabs/exp1/boxworld/<rule>/runs/*.json``. Per run:

- kept predicates per operator (the final DBN), edges;
- Q-table size per operator: the abstract (state, action) entries of the final training
  with the domain's schedule (``final_training_domain_schedule.table_sizes``; the fitted
  final training uses the same abstraction and does not store the size);
- final success with the fitted schedule, and the steps at which the fitted final training
  first reached 0.9 of its final success (``None`` when the final success is 0);
- rounds and the stop rule;
- graded against the answer key ``keys/boxworld.json`` when it exists: missing, wrong and
  spurious edges (``dynabs_exp1_edges.of_operator``).

Writes ``boxworld/summary.md`` and ``boxworld/summary.csv``. Usage:
    PYTHONHASHSEED=0 uv run python scripts/dynabs_exp1_boxworld.py
"""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path
from typing import Any

from dynabs_exp1_edges import of_operator

OUT = Path("results/dynabs/exp1/boxworld")
KEY = Path("results/dynabs/exp1/keys/boxworld.json")
RULES = {"persist2": "(i) persist2", "coarsest": "(ii) coarsest", "1c": "(iii) 1c"}


def steps_to_share(evaluations: list[dict[str, Any]], final: float, share: float = 0.9) -> Any:
    """First evaluation step with success at least ``share`` of ``final``."""
    if final <= 0:
        return None
    return next((e["steps"] for e in evaluations if e["success"] >= share * final), None)


def of_run(record: dict[str, Any], rule: str, key: dict[str, Any] | None) -> dict[str, Any]:
    final = record["final_training"]
    row: dict[str, Any] = {
        "rule": rule, "condition": record["condition"], "seed": record["seed"],
        "rounds": len(record["rounds"]), "stop": record["stop"],
        "success": final["final_success"],
        "steps_to_0.9_of_final": steps_to_share(final["evaluations"], final["final_success"]),
        "q_table": sum((record.get("final_training_domain_schedule") or {})
                       .get("table_sizes", {}).values()),
    }  # fmt: skip
    missing = wrong = spurious = 0
    for op, index in record["rounds"][-1]["best"].items():
        candidate = record["candidates"][op][index]
        row[f"kept_{op}"] = "; ".join(record["final"][op]["kept"])
        row[f"edges_{op}"] = record["final"][op]["edges"]
        if key is not None:
            start = record["starting"][op][index]["parents"] if record["starting"] else {}
            graded = of_operator(start, candidate["final"]["parents"], candidate["changes"],
                                 key[op])  # fmt: skip
            missing += len(graded["missing_left"])
            wrong += len(graded["added_wrong"])
            spurious += len(graded["spurious_at_end"])
    row.update({"missing": missing, "wrong": wrong, "spurious": spurious} if key else
               {"missing": None, "wrong": None, "spurious": None})  # fmt: skip
    return row


def main() -> int:
    key = json.loads(KEY.read_text())["operators"] if KEY.exists() else None
    rows = []
    for folder, rule in RULES.items():
        for path in sorted((OUT / folder / "runs").glob("*.json")):
            rows.append(of_run(json.loads(path.read_text()), rule, key))
    graded = "graded by `keys/boxworld.json`" if key else "not graded: no answer key yet"
    lines = ["# Box World runs per tie rule (README 3e)", "",
             f"6 x 6, two locks, fixed colours; patience 3, cap 10; {graded}.", "",
             "| rule | cond. | runs | rounds (median) | Q-table entries (median) | success, "
             "fitted (median; min-max) | steps to 0.9 of final success (median) | missing / "
             "wrong / spurious (total) |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault((r["rule"], r["condition"]), []).append(r)
    for (rule, condition), rs in groups.items():
        steps = [r["steps_to_0.9_of_final"] for r in rs if r["steps_to_0.9_of_final"]]
        success = [r["success"] for r in rs]
        grade = (" / ".join(str(sum(r[k] for r in rs)) for k in ("missing", "wrong", "spurious"))
                 if key else "-")  # fmt: skip
        lines.append(f"| {rule} | {condition} | {len(rs)} | "
                     f"{statistics.median(r['rounds'] for r in rs)} | "
                     f"{statistics.median(r['q_table'] for r in rs):,.0f} | "
                     f"{statistics.median(success)}; {min(success)}-{max(success)} | "
                     f"{statistics.median(steps) if steps else '-'} | {grade} |")  # fmt: skip
    lines += ["", "Kept predicates per run: `summary.csv`."]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    with (OUT / "summary.csv").open("w", newline="") as fh:
        fields = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k)
                        if k in rows[0] else 99)  # fmt: skip
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print("\n".join(lines))  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
