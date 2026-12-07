"""Spurious edges that change the kept set, in the FINAL DBNs of the stored runs.

For every stored run of 1b, 1c, 1d (``llm/llama3.3-70b/runs``) and 1g (``runs``), in all
five settings, and each operator: the final DBN's edges between variables that the
simulator check does not mark as needed (wrong + spurious), and of those the harmful ones,
whose removal changes the kept set, with the variables each one alone brings into the kept
set (marked "(in check)" when the check's own DBN keeps the variable too). Same grading as
``scripts/dynabs_exp1_replay_prefix.py``. No training, no LLM call.

Usage:
    uv run python scripts/dynabs_exp1_harmful_final.py

Writes ``results/dynabs/exp1/replay_prefix/harmful_final.csv`` (one row per run and
operator) and prints the counts per condition and setting.
"""

from __future__ import annotations

import csv
import json
import sys

from dynabs_exp1_replay_prefix import LLM, OUT, grade

from reprel.logging.runlog import note, run_log

SETTINGS = ("switches", "grabber", "taxi_p1", "taxi_p2", "taxi_p3")
CONDITIONS = {"1b": LLM, "1c": LLM, "1d": LLM, "1g": OUT}


def main(argv: list[str] | None = None) -> int:
    folder = OUT / "replay_prefix"
    with run_log("dynabs_exp1_harmful_final", folder, argv):
        rows = []
        for condition, base in CONDITIONS.items():
            for setting in SETTINGS:
                keys = json.loads((OUT / "keys" / f"{setting}.json").read_text())["operators"]
                for path in sorted((base / "runs").glob(f"{condition}_{setting}_*.json")):
                    record = json.loads(path.read_text())
                    for op, final in record["final"].items():
                        graded = grade({}, final["dbn"]["parents"], keys[op])
                        rows.append({
                            "condition": condition, "setting": setting,
                            "seed": record["seed"], "operator": op,
                            "not_needed": graded["harmful"] + graded["harmless"],
                            "harmful": graded["harmful"],
                            "harmful_key_changing": graded["harmful_key_changing"],
                            "harmful_edges": "; ".join(graded["harmful_edges"]),
                            "missing_among_needed": graded["missing_among_needed"],
                        })  # fmt: skip
        path = folder / "harmful_final.csv"
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        note(f"wrote {path}")
        for condition in CONDITIONS:
            for setting in SETTINGS:
                mine = [r for r in rows if r["condition"] == condition and r["setting"] == setting]
                runs = {r["seed"] for r in mine}
                bad = {r["seed"] for r in mine if r["harmful"]}
                keyed = {r["seed"] for r in mine if r["harmful_key_changing"]}
                print(f"{condition} {setting}: {len(bad)} of {len(runs)} runs with an edge "
                      f"that changes the kept set; {len(keyed)} with one that changes the key")
    return 0


if __name__ == "__main__":
    sys.exit(main())
