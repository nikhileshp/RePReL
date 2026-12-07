"""Office runs per condition (README 3e): the item predicate's edges, grades and success.

Reads ``results/dynabs/exp1/office/runs/*.json`` and the answer key ``keys/office.json``.
No run, no LLM call. Per run and operator:

- whether the starting DBN of the final candidate holds ``at(X,Location)`` -> reward and
  -> terminated, and whether the final DBN does (and, if removed, the round);
- missing, wrong (added, not needed) and spurious (at the end, not needed) edges,
  ``dynabs_exp1_edges.of_operator``;
- whether ``at(X,Location)`` is kept at the end (in the abstract state the learner sees),
  and the targets it is a parent of in the final DBN;
- per run: rounds, final success and mean return of the last evaluation with the fitted
  schedule.

Writes ``office/summary.md`` and ``office/summary.csv``. Usage:
    PYTHONHASHSEED=0 uv run python scripts/dynabs_exp1_office.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from dynabs_exp1_edges import of_operator

OUT = Path("results/dynabs/exp1/office")
KEY = Path("results/dynabs/exp1/keys/office.json")
ITEM = "at(X,Location)"
TARGETS = ("reward", "terminated")
ORDER = ("1g", "1b", "1d", "1g+static")


def of_run(record: dict[str, Any], key: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    last = record["final_training"]["evaluations"][-1]
    for op, index in record["rounds"][-1]["best"].items():
        candidate = record["candidates"][op][index]
        if record["starting"]:
            start = record["starting"][op][index]["parents"]
        elif record["condition"] == "1g+static":
            # Not stored for non-LLM conditions; the condition's definition (README 3e).
            start = {t: [ITEM] for t in TARGETS}
        else:
            start = {}
        final = candidate["final"]["parents"]
        graded = of_operator(start, final, candidate["changes"], key[op])
        removed = {c["target"]: c["round"] for c in candidate["changes"]
                   if c["action"] == "remove" and c["parent"] == ITEM}  # fmt: skip
        row = {"run": record["run"], "condition": record["condition"], "seed": record["seed"],
               "operator": op, "rounds": len(record["rounds"]),
               "missing": len(graded["missing_left"]), "wrong": len(graded["added_wrong"]),
               "spurious": len(graded["spurious_at_end"]),
               "success": record["final_training"]["final_success"],
               "return": last["return"], "schedule": record["final_training"].get("schedule"),
               "missing_edges": "; ".join(graded["missing_left"])}  # fmt: skip
        row["item_kept"] = ITEM in record["final"][op]["kept"]
        row["item_parent_of"] = "; ".join(sorted(t for t, ps in final.items() if ITEM in ps))
        for target in TARGETS:
            row[f"start_{target}"] = ITEM in start.get(target, [])
            row[f"final_{target}"] = ITEM in final.get(target, [])
            row[f"removed_round_{target}"] = removed.get(target)
        rows.append(row)
    return rows


def main() -> int:
    key = json.loads(KEY.read_text())["operators"]
    records = [json.loads(p.read_text()) for p in sorted((OUT / "runs").glob("*.json"))]
    rows = [r for rec in records for r in of_run(rec, key)]
    rows.sort(key=lambda r: (ORDER.index(r["condition"]) if r["condition"] in ORDER else 9,
                             r["seed"], r["operator"]))  # fmt: skip
    yes = {True: "yes", False: "no"}
    lines = ["# Office runs (README 3e)", "",
             "`at(X,Location)` -> reward / -> terminated: in the start, in the final DBN "
             "(removed in round r). Definitions in `scripts/dynabs_exp1_office.py`.", "",
             "| condition | seed | operator | start: reward / termination | final: reward / "
             "termination | `at(X,Location)` kept; parent of | rounds | missing | wrong | "
             "spurious | success (fitted) | return (last evaluation) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in rows:
        final = " / ".join(
            yes[r[f"final_{t}"]] + (f" (removed r{r[f'removed_round_{t}']})"
                                    if r[f"removed_round_{t}"] is not None else "")
            for t in TARGETS)  # fmt: skip
        lines.append(f"| {r['condition']} | {r['seed']} | {r['operator']} | "
                     f"{yes[r['start_reward']]} / {yes[r['start_terminated']]} | {final} | "
                     f"{yes[r['item_kept']]}; {r['item_parent_of'] or '-'} | "
                     f"{r['rounds']} | {r['missing']} | {r['wrong']} | {r['spurious']} | "
                     f"{r['success']} | {r['return']} |")  # fmt: skip
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    with (OUT / "summary.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("\n".join(lines))  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
