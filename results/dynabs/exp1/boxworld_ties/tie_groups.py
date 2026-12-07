"""Box World: the tie groups of one diagnostic round, and whether they ever split in its log.

The log: ``diagnostic_log/`` (1g, seed 3000, one round of 100,000 steps; a diagnostic, not
a 1g result). For each operator:

1. Tie groups: the suspect sets of every tie the round's ledger and edge check recorded.
2. Never splits: the in-scope rows are bucketed by the values of every variable outside
   the group (the action included). Two rows of a bucket that differ inside the group
   differ either in every variable of the group or only in some. The group splits in the
   log if some pair differs only in some (then a smaller set of suspects could be told
   apart). Counted over all such pairs, whatever their outcome.
3. Alone: for each variable, the pairs of in-scope rows that differ in it and in nothing
   else (the action included), and how many of those have different rewards. A variable
   with none never changes alone in the log, so no pair can name it as the one suspect.
4. Outcome pairs: the pairs of rows with different rewards, bucketed as in 2, by the number
   of variables they differ in.
5. Functions of the positions: the sensor variables (``neighbor``, ``direction``,
   ``agent-at``) are computed by ``BoxWorldDomain._sensors`` from the agent's cell and the
   cells of the objects; in the log each one is checked to be a function of the position
   variables (``at(...)``) of the row.

Run from the repository root (reads the stored rows, no run):
    PYTHONHASHSEED=0 uv run python results/dynabs/exp1/boxworld_ties/tie_groups.py
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

sys.path.insert(0, "scripts")
from dynabs_exp1_coverage import _table  # noqa: E402

HERE = Path(__file__).resolve().parent
LOG = HERE / "diagnostic_log"
SENSORS = ("neighbor(", "direction(", "agent-at(")


def groups_of(record: dict[str, Any], op: str) -> list[tuple[str, tuple[str, ...]]]:
    """(target, suspects) of every tie of round 0 (ledger and edge check)."""
    found: set[tuple[str, tuple[str, ...]]] = set()
    candidate = record["rounds"][0]["candidates"][op][0]
    for tie in candidate["open_ties"]:
        found.add((tie["target"], tuple(sorted(tie["candidates"]))))
    for item in candidate["first_edge_report"]["missing"]:
        if item["status"] == "tie":
            found.add((item["target"], tuple(sorted(item["candidates"]))))
    return sorted(found)


def rows_of(op: str) -> tuple[list[str], list[tuple[Any, ...]]]:
    """The columns and the in-scope rows (now values, the action, then the reward)."""
    table, arrays = _table(LOG / "raw" / record_name() / f"round_0_{op}")
    columns = list(table.columns)
    values = list(table.values)
    actions = arrays["action"]
    rows = [(*values[int(now)], int(a), float(r)) for now, a, r, inside
            in zip(arrays["now"], actions, arrays["reward"], arrays["scope"], strict=True)
            if inside]  # fmt: skip
    return columns, rows


def record_name() -> str:
    return next((LOG / "raw").iterdir()).name


def splits(columns: list[str], rows: list[tuple[Any, ...]], group: tuple[str, ...]
           ) -> dict[str, int]:  # fmt: skip
    inside = [columns.index(v) for v in group]
    outside = [i for i in range(len(columns) + 1) if i not in inside]  # + the action
    buckets: dict[tuple[Any, ...], set[tuple[Any, ...]]] = defaultdict(set)
    for row in rows:
        buckets[tuple(row[i] for i in outside)].add(tuple(row[i] for i in inside))
    whole = part = 0
    for tuples in buckets.values():
        for a, b in combinations(tuples, 2):
            differ = sum(x != y for x, y in zip(a, b, strict=True))
            if differ == len(group):
                whole += 1
            else:
                part += 1
    return {"buckets_with_two_values": sum(len(t) > 1 for t in buckets.values()),
            "pairs_differing_in_all": whole, "pairs_differing_in_some": part}  # fmt: skip


def alone(columns: list[str], rows: list[tuple[Any, ...]]) -> dict[str, list[int]]:
    """Per variable: pairs differing in it only, and those of them with different rewards."""
    width = len(columns) + 1  # the variables and the action
    found = {}
    for i, c in enumerate(columns):
        rest = [j for j in range(width) if j != i]
        buckets: dict[tuple[Any, ...], dict[Any, set[float]]] = defaultdict(dict)
        for row in rows:
            buckets[tuple(row[j] for j in rest)].setdefault(row[i], set()).add(row[-1])
        pairs = rewarded = 0
        for by_value in buckets.values():
            for a, b in combinations(by_value.values(), 2):
                pairs += 1
                rewarded += a != b
        found[c] = [pairs, rewarded]
    return found


def outcome_pairs(columns: list[str], rows: list[tuple[Any, ...]]) -> dict[int, int]:
    """Pairs of distinct (variables, action) with different rewards, by variables differing.

    Pairs are counted among distinct rows that share the action; large logs are sampled by
    their first 4,000 distinct rows per action.
    """
    width = len(columns)
    by_action: dict[Any, dict[tuple[Any, ...], set[float]]] = defaultdict(dict)
    for row in rows:
        by_action[row[width]].setdefault(row[:width], set()).add(row[-1])
    sizes: dict[int, int] = defaultdict(int)
    for distinct in by_action.values():
        items = list(distinct.items())[:4000]
        for (a, ra), (b, rb) in combinations(items, 2):
            if ra != rb:
                sizes[sum(x != y for x, y in zip(a, b, strict=True))] += 1
    return dict(sorted(sizes.items()))


def function_of_positions(columns: list[str], rows: list[tuple[Any, ...]]) -> dict[str, bool]:
    positions = [i for i, c in enumerate(columns) if c.startswith("at(")]
    found = {}
    for i, c in enumerate(columns):
        if not c.startswith(SENSORS):
            continue
        seen: dict[tuple[Any, ...], Any] = {}
        ok = True
        for row in rows:
            key = tuple(row[j] for j in positions)
            if seen.setdefault(key, row[i]) != row[i]:
                ok = False
                break
        found[c] = ok
    return found


def main() -> int:
    record = json.loads(next((LOG / "runs").glob("*.json")).read_text())
    lines = ["# Box World tie groups (diagnostic round: 1g, seed 3000, 100,000 steps)", "",
             "See the docstring of `tie_groups.py` for the definitions.", ""]  # fmt: skip
    data: dict[str, Any] = {}
    for op in record["rounds"][0]["candidates"]:
        columns, rows = rows_of(op)
        found = []
        lines += [f"## {op}: {len(rows):,} rows in scope", "",
                  "| target | suspects | buckets with two values | pairs differing in all | "
                  "pairs differing in some (a split) |", "|---|---|---|---|---|"]  # fmt: skip
        for target, group in groups_of(record, op):
            counts = splits(columns, rows, group)
            found.append({"target": target, "suspects": list(group), **counts})
            lines.append(f"| {target} | {', '.join(group)} | "
                         f"{counts['buckets_with_two_values']} | "
                         f"{counts['pairs_differing_in_all']} | "
                         f"{counts['pairs_differing_in_some']} |")  # fmt: skip
        lone = alone(columns, rows)
        lines += ["", "| variable | pairs differing in it alone | of them with different "
                  "rewards |", "|---|---|---|"]  # fmt: skip
        lines += [f"| {c} | {n} | {r} |" for c, (n, r) in lone.items()]
        sizes = outcome_pairs(columns, rows)
        lines += ["", "Pairs with different rewards, by the number of variables they differ "
                  "in: " + ", ".join(f"{k}: {v:,}" for k, v in sizes.items())]  # fmt: skip
        functions = function_of_positions(columns, rows)
        lines += ["", "Sensor variables as functions of the position variables in the log: "
                  + "; ".join(f"{c}: {'yes' if ok else 'NO'}" for c, ok in functions.items()),
                  ""]  # fmt: skip
        data[op] = {"rows": len(rows), "groups": found, "alone": lone,
                    "reward_pairs_by_variables_differing": sizes,
                    "functions_of_positions": functions}  # fmt: skip
    (HERE / "tie_groups.md").write_text("\n".join(lines) + "\n")
    (HERE / "tie_groups.json").write_text(json.dumps(data, indent=1))
    print("\n".join(lines))  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
