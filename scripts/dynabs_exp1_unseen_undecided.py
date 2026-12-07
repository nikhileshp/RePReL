"""Missing edges at the end: never seen, or seen in a non-singleton conflict set?

For the patience-3 runs (``followups/patience3/steps_10000``, Taxi 3 passengers, 1b and 1g)
that end with missing edges: for each missing edge (parent -> target, operator), every
conflict set on that target, in any round and any candidate, whose predicates include the
parent. Conflict sets come from the stored edge reports of each round (``first_edge_report``,
before the round's update, and ``edge_report``, after it); each entry is one distinct
conflict set on a target, with its status and support (the number of ground state
mismatches that gave it):

- singleton conflict set (stored status ``proven``);
- non-singleton conflict set (``tie``);
- mixed conflict set (``hidden``; its listed predicates are the in-scope ones);
- missing-predicate conflict (``unfixable in scope``; no in-scope predicate listed).

An edge is **target not compared** when its target is not reward, termination or a
predicate the run's final DBN keeps: the loop never checks that target, so no conflict set
on it can appear (the edge is missing because other edges are). Otherwise it is **never
seen** when no conflict set on its target names its parent in any round, **seen,
undecided** when a non-singleton or mixed one does, and **seen, singleton** when a
singleton one does (the update then adds the edge, so a missing edge should not have one;
it is reported if it does).

Missing edges: needed edges among the 13 into reward, termination or a predicate the
check's DBN keeps (as in ``scripts/dynabs_exp1_replay_prefix.py``), and, for comparison
with ``followups/patience3/detail.md``, the loop's compared set.

1c: for the same seeds, the finished 1c runs at 10,000 steps per round
(``followups/1c/steps_10000/runs``; only records present there are used, and listed).
They stop at the first quiet round (patience 1), so they are compared with 1b under the
same rule (``sweep/steps_10000``) as well as with the patience-3 runs: which of these edges
1c's final DBN has, and the LLM's picks (right / wrong by the check: a pick is right when
the picked predicate is a needed parent of the target).

Usage:
    uv run python scripts/dynabs_exp1_unseen_undecided.py

Writes ``results/dynabs/exp1/unseen_undecided/{edges.csv,conflict_sets.csv,picks_1c.csv}``.
No training, no LLM call.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

from dynabs_exp1_starts import dbn_target, kept_of

from reprel.logging.runlog import note, run_log

OUT = Path("results/dynabs/exp1")
PATIENCE = OUT / "followups/patience3/steps_10000/runs"
ONE_C = OUT / "followups/1c/steps_10000/runs"
SETTING = "taxi_p3"
SEEDS = range(3000, 3005)
KINDS = {
    "proven": "singleton conflict set",
    "tie": "non-singleton conflict set",
    "hidden": "mixed conflict set",
    "unfixable in scope": "missing-predicate conflict",
}


def needed_sets(key: dict[str, Any], end: set[tuple[str, str]]) -> tuple[set, set]:
    """The 13-type needed set (check's kept set) and the loop's compared set for ``end``."""
    predicates = set(key["variables"])
    needed = {(p, dbn_target(t)) for t, found in key["true_parents"].items()
              for p in found if p in predicates}  # fmt: skip
    outcome = ("reward", "terminated")
    truth = kept_of(needed, predicates)
    relevant = {(p, t) for p, t in needed if t in outcome or t in truth}
    kept = kept_of(end, predicates)
    compared = {(p, t) for p, t in needed if t in outcome or t in kept}
    return relevant, compared


def edges_of(parents: dict[str, list[str]], predicates: set[str]) -> set[tuple[str, str]]:
    return {(p, t) for t, found in parents.items() for p in found if p in predicates}


def conflict_sets(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Every stored conflict-set entry: round, operator, candidate, when, target, kind,
    predicates, support."""
    out = []
    for rd in record["rounds"]:
        for op, cands in rd["candidates"].items():
            for c in cands:
                for when in ("first_edge_report", "edge_report"):
                    for m in (c.get(when) or {}).get("missing", []):
                        out.append({"round": rd["round"], "operator": op, "candidate": c["index"],
                                    "when": "before update" if when.startswith("first")
                                    else "after update", "target": m["target"],
                                    "kind": KINDS.get(m["status"], m["status"]),
                                    "predicates": list(m["candidates"]),
                                    "support": m["support"]})  # fmt: skip
    return out


def picks_of(record: dict[str, Any], keys: dict[str, Any]) -> list[dict[str, Any]]:
    """The 1c tie-break picks of every candidate, each graded by the check."""
    found = []
    for op, cands in record["candidates"].items():
        key = keys[op]
        needed = {(p, dbn_target(t)) for t, ps in key["true_parents"].items() for p in ps}
        best = record["rounds"][-1]["best"][op]
        for index, c in enumerate(cands):
            for pick in c.get("picks", []):
                found.append({"seed": record["seed"], "operator": op, "candidate": index,
                              "trained_last_round": index == best, "target": pick["target"],
                              "chosen": pick["chosen"],
                              "conflict_set": "; ".join(pick["candidates"]),
                              "status": pick["status"],
                              "right": (pick["chosen"], pick["target"]) in needed})  # fmt: skip
    return found


def main(argv: list[str] | None = None) -> int:
    folder = OUT / "unseen_undecided"
    folder.mkdir(parents=True, exist_ok=True)
    with run_log("dynabs_exp1_unseen_undecided", folder, argv):
        keys = json.loads((OUT / "keys" / f"{SETTING}.json").read_text())["operators"]
        edge_rows, set_rows, used_1c = [], [], []
        for cond in ("1b", "1g"):
            for seed in SEEDS:
                record = json.loads((PATIENCE / f"{cond}_{SETTING}_{seed}.json").read_text())
                sets = conflict_sets(record)
                one_c_path = ONE_C / f"1c_{SETTING}_{seed}.json"
                one_c = json.loads(one_c_path.read_text()) if one_c_path.exists() else None
                for op, final in record["final"].items():
                    key = keys[op]
                    predicates = set(key["variables"])
                    end = edges_of(final["dbn"]["parents"], predicates)
                    relevant, compared = needed_sets(key, end)
                    one_c_end = (edges_of(one_c["final"][op]["dbn"]["parents"], predicates)
                                 if one_c else None)  # fmt: skip
                    kept = kept_of(end, predicates)
                    sweep = json.loads((OUT / "sweep/steps_10000/runs"
                                        / f"1b_{SETTING}_{seed}.json").read_text())  # fmt: skip
                    sweep_end = edges_of(sweep["final"][op]["dbn"]["parents"], predicates)
                    for parent, target in sorted((relevant | compared) - end):
                        hits = [s for s in sets if s["operator"] == op and s["target"] == target
                                and parent in s["predicates"]]  # fmt: skip
                        kinds = {s["kind"] for s in hits}
                        if target not in ("reward", "terminated") and target not in kept:
                            grade = "target not compared"
                        elif "singleton conflict set" in kinds:
                            grade = "seen, singleton"
                        elif kinds:
                            grade = "seen, undecided"
                        else:
                            grade = "never seen"
                        undecided = [s for s in hits if s["kind"] != "singleton conflict set"]
                        others = sorted({p for s in undecided for p in s["predicates"]} - {parent})
                        edge_rows.append({
                            "condition": cond, "seed": seed, "operator": op,
                            "edge": f"{parent} -> {target}",
                            "among_13": (parent, target) in relevant,
                            "in_compared_set": (parent, target) in compared,
                            "grade": grade,
                            "non_singleton_sets": sum(s["kind"] == "non-singleton conflict set"
                                                      for s in hits),
                            "mixed_sets": sum(s["kind"] == "mixed conflict set" for s in hits),
                            "set_sizes": " ".join(sorted({str(len(s["predicates"]))
                                                          for s in undecided})),
                            "other_predicates": "; ".join(others),
                            "support_total": sum(s["support"] for s in undecided),
                            "first_round": min((s["round"] for s in hits), default=""),
                            "rounds": len(record["rounds"]),
                            "1c_run": one_c_path.name if one_c else "not finished",
                            "1c_has_edge": "" if one_c_end is None
                            else (parent, target) in one_c_end,
                            "1b_first_quiet_has_edge": (parent, target) in sweep_end,
                        })  # fmt: skip
                        for s in hits:
                            set_rows.append({"condition": cond, "seed": seed,
                                             "edge": f"{op}: {parent} -> {target}", **s,
                                             "predicates": "; ".join(s["predicates"])})  # fmt: skip
                if one_c and one_c_path.name not in used_1c:
                    used_1c.append(one_c_path.name)
        edge_rows = [r for r in edge_rows if r]
        runs = sorted({(r["condition"], r["seed"]) for r in edge_rows})
        for name, rows in (("edges.csv", edge_rows), ("conflict_sets.csv", set_rows)):
            with (folder / name).open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        picks = [p for name in used_1c
                 for p in picks_of(json.loads((ONE_C / name).read_text()), keys)]  # fmt: skip
        with (folder / "picks_1c.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(picks[0]))
            writer.writeheader()
            writer.writerows(picks)
        note(f"runs with missing edges: {runs}; 1c runs used: {used_1c}")
        note(f"wrote {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
