"""Missing edges under the answer key and its restricted versions (README 3n). No run.

Reads ``results/dynabs/exp1/key_audit/<setting>/{current,A_region,B_reachable,AB}.json``
(``scripts/dynabs_exp1_key_audit.py``). Per run and operator: the final DBN's edges
between predicates; the needed edges under each variant (as in README 3g: needed edges
into reward, termination or a predicate the variant's key keeps); the missing ones; and
the edges missing under the current check that a variant no longer needs.

Usage:
    uv run python scripts/dynabs_exp1_key_audit_summary.py

Writes ``results/dynabs/exp1/key_audit/{missing.csv,moved.csv,current_vs_stored.csv}``.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

from dynabs_exp1_unseen_undecided import edges_of, needed_sets

from reprel.logging.runlog import note, run_log

OUT = Path("results/dynabs/exp1")
FOLDER = OUT / "key_audit"
VARIANTS = ("current", "A_region", "B_reachable", "AB", "B2_same_context", "AB2")
STORED = {"office": "office", "taxi_p2": "taxi_p2", "taxi_p3": "taxi_p3"}


def key_for(audit: dict[str, Any], operator: str, run: str) -> dict[str, Any]:
    entry = audit["operators"][operator]
    found = entry["runs"][run] if "runs" in entry else entry
    return {"variables": entry["variables"], "true_parents": found["true_parents"]}


def label(edge: tuple[str, str]) -> str:
    return f"{edge[0]} -> {edge[1]}"


def main(argv: list[str] | None = None) -> int:
    with run_log("dynabs_exp1_key_audit_summary", FOLDER, argv):
        missing_rows, moved_rows, stored_rows = [], [], []
        for setting in STORED:
            audits = {v: json.loads((FOLDER / setting / f"{v}.json").read_text())
                      for v in VARIANTS if (FOLDER / setting / f"{v}.json").exists()}  # fmt: skip
            if "current" not in audits:
                continue
            stored = json.loads((OUT / "keys" / f"{STORED[setting]}.json").read_text())
            for op, entry in audits["current"]["operators"].items():
                stored_rows.append({"setting": setting, "operator": op,
                                    "current_equals_stored_key": entry["true_parents"] ==
                                    stored["operators"][op]["true_parents"]})  # fmt: skip
            runs = sorted(next(iter(audits["B_reachable"]["operators"].values()))["runs"]) \
                if "B_reachable" in audits else []  # fmt: skip
            for run in runs:
                record = json.loads(Path(run).read_text())
                for op, final in record["final"].items():
                    predicates = set(audits["current"]["operators"][op]["variables"])
                    end = edges_of(final["dbn"]["parents"], predicates)
                    gone: dict[str, set[tuple[str, str]]] = {}
                    base_missing: set[tuple[str, str]] = set()
                    for variant, audit in audits.items():
                        key = key_for(audit, op, run)
                        relevant, _ = needed_sets(key, end)
                        miss = relevant - end
                        if variant == "current":
                            base_missing = miss
                        gone[variant] = relevant
                        missing_rows.append({
                            "setting": setting, "condition": record["condition"],
                            "seed": record["seed"], "operator": op, "variant": variant,
                            "missing": len(miss),
                            "missing_edges": "; ".join(sorted(map(label, miss))),
                        })  # fmt: skip
                    for variant in VARIANTS[1:]:
                        if variant not in gone:
                            continue
                        for edge in sorted(base_missing - gone[variant]):
                            moved_rows.append({
                                "setting": setting, "condition": record["condition"],
                                "seed": record["seed"], "operator": op, "variant": variant,
                                "edge_no_longer_needed": label(edge),
                            })  # fmt: skip
        for name, rows in (("missing.csv", missing_rows), ("moved.csv", moved_rows),
                           ("current_vs_stored.csv", stored_rows)):  # fmt: skip
            if not rows:
                continue
            with (FOLDER / name).open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        note(f"{len(missing_rows)} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
