"""Warm start (C, offline) per run against D-FOCI's 100,000-step training (README 3m).

Per run of ``followups/warm_start/offline`` (Taxi 2 and 3 passengers, 1b and 1g, 10,000
and 25,000 steps per round): environment steps of the rounds only (no final training), and
the last round's last evaluation (success, return; 20 episodes at the evaluation epsilon).
Next to it, the hand-written D-FOCI abstraction trained for 100,000 steps with the same
seed (``reference_fitted``: fitted schedule, as the loop's final training; its last
evaluation, and the first step at which an evaluation reached success 0.9).

Usage:
    uv run python scripts/dynabs_exp1_offline_vs_dfoci.py

Writes ``results/dynabs/exp1/followups/warm_start/offline_vs_dfoci.csv``. No run.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from reprel.logging.runlog import note, run_log

OUT = Path("results/dynabs/exp1")
BASE = OUT / "followups/warm_start"


def main(argv: list[str] | None = None) -> int:
    with run_log("dynabs_exp1_offline_vs_dfoci", BASE, argv):
        rows = []
        for path in sorted((BASE / "offline").glob("steps_*/runs/*.json")):
            r = json.loads(path.read_text())
            last = r["rounds"][-1]["evaluations"][-1]
            ref = json.loads((OUT / "reference_fitted" /
                              f"dfoci_taxi_p{r['passengers']}_{r['seed']}.json").read_text())
            rows.append({
                "steps_per_round": r["settings"]["steps_per_round"],
                "passengers": r["passengers"], "condition": r["condition"], "seed": r["seed"],
                "rounds": len(r["rounds"]),
                "round_environment_steps": sum(rd["steps"] for rd in r["rounds"]),
                "last_round_success": last["success"], "last_round_return": last["return"],
                "dfoci_steps": ref["steps"], "dfoci_success": ref["final_success"],
                "dfoci_return": ref["final_return"],
                "dfoci_first_step_success_0.9": ref["steps_to_success_0.9"],
            })  # fmt: skip
        with (BASE / "offline_vs_dfoci.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        note(f"{len(rows)} runs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
