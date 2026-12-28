"""Whole-task success of Ours in Taxi and Box World, the mean of the five proposal runs.

    python -m reprel.rddl.proposal_table

Writes results/<domain>/runs/whole_task/proposal_runs/table.md. Reads what ``reprel.viz.exact``
wrote for ``haiku_0`` to ``haiku_4`` (five seeds each).
"""

from __future__ import annotations

import json
from statistics import mean

from .bw_exact import OUT as BW
from .taxi_exact import OUT as TAXI

SETS = {TAXI: ("walls_new_2p", "five_2p", "six_open_2p", "six_walls_2p", "four_open_3p"),
        BW: ("new6", "eight", "three", "four", "five", "ten", "twelve")}


def main() -> int:
    for out, sets in SETS.items():
        root = out / "runs/whole_task/proposal_runs"
        text = ["Success on the whole task: mean of the runs, then each run.", "",
                "| rounds | test set | zero-shot | after 50,000 steps |", "|---|---|---|---|"]
        for rounds in ("3", "6", "3_error", "6_error"):
            for s in sets:
                found = (root / f"{rounds[0]}_rounds{rounds[1:]}").glob(f"{s}__haiku_*.json")
                runs = [json.loads(f.read_text()) for f in sorted(found)]
                if len(runs) != 5:
                    continue
                zero = [mean(r["zero-shot"].values()) for r in runs]
                few = [mean(c[-1] for c in r["few-shot"].values()) for r in runs]
                cells = [f"{mean(v):.3f} ({', '.join(f'{x:.2f}' for x in v)})" for v in (zero, few)]
                text.append(f"| {rounds} | {s} | {cells[0]} | {cells[1]} |")
        (root / "table.md").write_text("\n".join(text) + "\n")
        print("\n".join(text))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
