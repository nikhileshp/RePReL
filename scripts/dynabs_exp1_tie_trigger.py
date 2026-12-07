"""When is the LLM asked? The tie {at(P,Location), dest(P,Location)} in Taxi 3 passengers.

Analysis of stored runs, no training, no LLM call (README 3m).

Part 1, per seed (1c at 10,000 steps per round, ``followups/1c/steps_10000``, patience 1):
the rounds 1c ran (each ends with one decision per candidate), its LLM calls, whether its
final DBNs equal those of 1b under the same rule (``sweep/steps_10000``), and, per
round, whether the non-singleton conflict set {at(P,Location), dest(P,Location)} was there
when 1c decided:

- in the model test (``open_ties`` of a candidate: the ledger's non-singleton conflict
  sets left open by the decision, plus those the LLM settled in it, ``tie_llm`` changes;
  these are what ``reprel.dynabs.update.decide`` sends to the LLM);
- in the edge check (``first_edge_report``, status ``tie``; never sent to the LLM).

Next to it, the first round the same conflict set appears in the patience-3 1b run of the
seed (``followups/patience3/steps_10000``).

Part 2, every Taxi 3-passenger run at 10,000 steps per round (1b, 1g under patience 3 and
first quiet round; 1c) in which the conflict set appears: its operator and targets, whether
both predicates are true parents of the target (answer key ``keys/taxi_p3.json``), and
whether a singleton conflict set on that target naming either predicate appears in the
same or a later round (which would decide it, or replace a wrong LLM pick).

Usage:
    uv run python scripts/dynabs_exp1_tie_trigger.py

Writes ``results/dynabs/exp1/tie_trigger/{per_round.csv,after_tie.csv}``.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

from reprel.logging.runlog import note, run_log

OUT = Path("results/dynabs/exp1")
TIE = ("at(P,Location)", "dest(P,Location)")
SEEDS = range(3000, 3005)
FOLDERS = {"1c": "followups/1c/steps_10000", "1b first quiet": "sweep/steps_10000",
           "1b patience 3": "followups/patience3/steps_10000",
           "1g first quiet": "sweep/steps_10000",
           "1g patience 3": "followups/patience3/steps_10000"}  # fmt: skip


def load(label: str, seed: int) -> dict[str, Any]:
    condition = label.split()[0]
    path = OUT / FOLDERS[label] / "runs" / f"{condition}_taxi_p3_{seed}.json"
    return json.loads(path.read_text())


def tie_rounds(record: dict[str, Any]) -> dict[str, dict[int, list[str]]]:
    """Per round, the targets on which the tie stood: in the model test, in the edge check."""
    model: dict[int, list[str]] = {}
    check: dict[int, list[str]] = {}
    for rd in record["rounds"]:
        for op, cands in rd["candidates"].items():
            for c in cands:
                for t in c.get("open_ties") or []:
                    if tuple(t["candidates"]) == TIE:
                        model.setdefault(rd["round"], []).append(f"{op}: {t['target']}")
                for m in (c.get("first_edge_report") or {}).get("missing", []):
                    if tuple(m["candidates"]) == TIE and m["status"] == "tie":
                        check.setdefault(rd["round"], []).append(f"{op}: {m['target']}")
    # A tie the LLM settled is no longer open after the decision: its pick marks it.
    for op, cands in record["candidates"].items():
        for c in cands:
            for ch in c["changes"]:
                if ch["basis"] == "tie_llm" and ch["parent"] in TIE:
                    model.setdefault(ch["round"], []).append(f"{op}: {ch['target']}")
    return {"model test": model, "edge check": check}


def first_round(record: dict[str, Any]) -> int | None:
    found = tie_rounds(record)
    rounds = [*found["model test"], *found["edge check"]]
    return min(rounds) if rounds else None


def part_one() -> list[dict[str, Any]]:
    rows = []
    for seed in SEEDS:
        one_c, one_b = load("1c", seed), load("1b first quiet", seed)
        same = {op: f["dbn"] for op, f in one_c["final"].items()} == \
            {op: f["dbn"] for op, f in one_b["final"].items()}  # fmt: skip
        found = tie_rounds(one_c)
        for rd in one_c["rounds"]:
            r = rd["round"]
            rows.append({
                "seed": seed, "round": r, "rounds_1c": len(one_c["rounds"]),
                "llm_calls_1c": one_c["tie_breaker"]["calls"],
                "final_dbn_equals_1b_first_quiet": same,
                "tie_in_model_test": "; ".join(sorted(set(found["model test"].get(r, []))))
                or "no",
                "tie_in_edge_check": "; ".join(sorted(set(found["edge check"].get(r, []))))
                or "no",
                "first_round_in_1b_patience_3": first_round(load("1b patience 3", seed)),
            })  # fmt: skip
    return rows


def part_two(key: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for label in FOLDERS:
        for seed in SEEDS:
            record = load(label, seed)
            found = tie_rounds(record)
            first: dict[tuple[str, str], int] = {}
            for where in found.values():
                for r, items in where.items():
                    for item in items:
                        op, target = item.split(": ")
                        first[(op, target)] = min(first.get((op, target), r), r)
            for (op, target), r0 in sorted(first.items()):
                parents = set(key[op]["true_parents"].get(
                    {"terminated": "done"}.get(target, target if target == "reward"
                                               else f"next:{target}"), []))  # fmt: skip
                later = sorted({
                    (rd["round"], m["variable"])
                    for rd in record["rounds"] if rd["round"] >= r0
                    for c in rd["candidates"][op]
                    for when in ("first_edge_report", "edge_report")
                    for m in (c.get(when) or {}).get("missing", [])
                    if m["target"] == target and m["status"] == "proven" and m["variable"] in TIE
                })  # fmt: skip
                final = set(record["final"][op]["dbn"]["parents"].get(target, []))
                rows.append({
                    "run": label, "seed": seed, "operator": op, "target": target,
                    "first_round": r0, "rounds": len(record["rounds"]),
                    "true_parents_in_tie": "; ".join(p for p in TIE if p in parents) or "none",
                    "singleton_afterwards": "; ".join(f"r{r} {v}" for r, v in later) or "none",
                    "final_parents_from_tie": "; ".join(p for p in TIE if p in final) or "none",
                })  # fmt: skip
    return rows


def main(argv: list[str] | None = None) -> int:
    folder = OUT / "tie_trigger"
    folder.mkdir(parents=True, exist_ok=True)
    with run_log("dynabs_exp1_tie_trigger", folder, argv):
        key = json.loads((OUT / "keys" / "taxi_p3.json").read_text())["operators"]
        for name, rows in (("per_round.csv", part_one()), ("after_tie.csv", part_two(key))):
            with (folder / name).open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        note(f"wrote {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
