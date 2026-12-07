"""Warm starts across rounds against a fresh learner per round (README 3k). No run.

Variants: (A) fresh learner, the runs of ``followups/patience3``; (B) projection and (C)
offline, ``followups/warm_start/{projection,offline}``. Taxi 2 and 3 passengers, 1b and
1g, 10,000 and 25,000 steps per round, seeds 3000 to 3004, patience 3, cap 10.

Per run: missing edges at the end (the loop's compared set, as ``followups/patience3``,
and among the 13 needed edges of README 3g), rounds, environment steps (all rounds + the
100,000-step final training), last-round success and return (its last evaluation),
fitted final training success, and for (B) the round transitions that fell back to zero.
Per round, 3 passengers at 10,000 steps: new (ground state, action) pairs (not seen in an
earlier round of the run; every recorded row, both operators) and conflicts found (ground
state mismatches in the ledger of the candidate trained in that round, all kinds).

Usage:
    uv run python scripts/dynabs_exp1_warm_summary.py

Writes ``results/dynabs/exp1/followups/warm_start/{runs.csv,per_round.csv}``.
"""

from __future__ import annotations

import csv
import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
from dynabs_exp1_unseen_undecided import edges_of, needed_sets

from reprel.logging.runlog import note, run_log

OUT = Path("results/dynabs/exp1")
FOLDERS = {"A fresh": OUT / "followups/patience3",
           "B projection": OUT / "followups/warm_start/projection",
           "C offline": OUT / "followups/warm_start/offline"}  # fmt: skip
BUDGETS, PASSENGERS, CONDITIONS, SEEDS = (10_000, 25_000), (2, 3), ("1b", "1g"), range(3000, 3005)


def missing(record: dict[str, Any], keys: dict[str, Any]) -> tuple[int, int]:
    """Missing edges at the end: (compared set, among the 13)."""
    compared = among = 0
    for op, final in record["final"].items():
        predicates = set(keys[op]["variables"])
        end = edges_of(final["dbn"]["parents"], predicates)
        relevant, comp = needed_sets(keys[op], end)
        compared += len(comp - end)
        among += len(relevant - end)
    return compared, among


def trained_candidate(rd: dict[str, Any], op: str) -> dict[str, Any]:
    """The candidate the round trained on (its DBN before the round is ``trained_on``)."""
    for c in rd["candidates"][op]:
        if c["before"] == rd["trained_on"][op]:
            return c
    raise ValueError(f"round {rd['round']}: no candidate of {op} was trained on")


def new_pairs(raw: Path, rounds: int, operators: list[str]) -> list[int]:
    """Per round, (ground state, action) pairs of every recorded row not seen before."""
    seen: set[tuple[str, str]] = set()
    out = []
    for r in range(rounds):
        now: set[tuple[str, str]] = set()
        for op in operators:
            path = raw / f"round_{r}_{op}.npz"
            if not path.exists():
                continue
            z = np.load(path)
            meta = pickle.load(path.with_suffix(".pkl").open("rb"))  # noqa: S301 - own files
            ids, actions = meta["ground_ids"], meta["actions"]
            now |= {(ids[g], actions[a]) for g, a in zip(z["ground"], z["action"], strict=True)}
        out.append(len(now - seen))
        seen |= now
    return out


def main(argv: list[str] | None = None) -> int:
    folder = OUT / "followups/warm_start"
    with run_log("dynabs_exp1_warm_summary", folder, argv):
        keys = {p: json.loads((OUT / "keys" / f"taxi_p{p}.json").read_text())["operators"]
                for p in PASSENGERS}  # fmt: skip
        runs, per_round = [], []
        for variant, base in FOLDERS.items():
            for b in BUDGETS:
                for p in PASSENGERS:
                    for c in CONDITIONS:
                        for s in SEEDS:
                            name = f"{c}_taxi_p{p}_{s}"
                            path = base / f"steps_{b}" / "runs" / f"{name}.json"
                            if not path.exists():
                                continue
                            record = json.loads(path.read_text())
                            compared, among = missing(record, keys[p])
                            last = record["rounds"][-1]["evaluations"][-1]
                            warm = [rd.get("warm_start") or {} for rd in record["rounds"][1:]]
                            round_steps = sum(rd["steps"] for rd in record["rounds"])
                            runs.append({
                                "variant": variant, "steps_per_round": b, "passengers": p,
                                "condition": c, "seed": s, "git_hash": record["git_hash"],
                                "missing_compared": compared, "missing_among_13": among,
                                "rounds": len(record["rounds"]),
                                "environment_steps": round_steps
                                + record["final_training"]["steps"],
                                "round_steps": round_steps,
                                "last_round_success": last["success"],
                                "last_round_return": last["return"],
                                "final_training_success": record["final_training"][
                                    "final_success"],
                                "projection_fallbacks": sum(bool(w.get("fallback_operators"))
                                                            for w in warm),
                                "round_transitions": len(warm),
                            })  # fmt: skip
                            if (b, p) != (10_000, 3):
                                continue
                            ops = list(record["final"])
                            fresh = new_pairs(base / f"steps_{b}" / "raw" / name,
                                              len(record["rounds"]), ops)  # fmt: skip
                            for rd, n in zip(record["rounds"], fresh, strict=True):
                                conflicts = sum(sum(trained_candidate(rd, op)["ledger"]["pairs"]
                                                    .values()) for op in ops)  # fmt: skip
                                per_round.append({
                                    "variant": variant, "condition": c, "seed": s,
                                    "round": rd["round"], "new_ground_state_action_pairs": n,
                                    "conflicts_found": conflicts,
                                    "rows": sum(rd["rows"].values()),
                                    "success": rd["evaluations"][-1]["success"],
                                })  # fmt: skip
        for name, rows in (("runs.csv", runs), ("per_round.csv", per_round)):
            with (folder / name).open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        note(f"wrote {folder}: {len(runs)} runs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
