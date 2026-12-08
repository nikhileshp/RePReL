"""Summary of the Office and Box World reference rows (``dynabs_exp1_reference_grid.py``).

Per domain and abstraction (D-FOCI from Table 1 as printed, ``1a``; full ground state):
fitted final success (last evaluation, 20 episodes), success and mean length over the start
states (Office: all 94; Box World: the fixed sample of 5,000), first evaluation with success
at least 0.9, and Q-table keys. Beside them, the loop's runs of the same seeds (Office:
``results/dynabs/exp1/office/runs``; Box World, coarsest rule:
``results/dynabs/exp1/boxworld/{coarsest,coarsest_1d}/runs``): fitted final success, and
whether the loop's final training has the same evaluation history as D-FOCI's (same seed).

Usage:
    uv run python scripts/summarise_reference_grid.py

Writes ``results/dynabs/exp1/reference_grid/{per_seed.csv,summary.md}``.
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Any

EXP1 = Path("results/dynabs/exp1")
REF = EXP1 / "reference_grid"
SEEDS = range(3000, 3010)
LOOP = {"office": [("1b", EXP1 / "office/runs"), ("1d", EXP1 / "office/runs"),
                   ("1g", EXP1 / "office/runs"), ("1g+static", EXP1 / "office/runs")],
        "boxworld": [("1b", EXP1 / "boxworld/coarsest/runs"),
                     ("1d", EXP1 / "boxworld/coarsest_1d/runs"),
                     ("1g", EXP1 / "boxworld/coarsest/runs")]}  # fmt: skip


def span(vals: list[float]) -> str:
    return f"{statistics.median(vals):.3g} ({min(vals):.3g}-{max(vals):.3g})" if vals else "-"


def main() -> int:
    rows: list[dict[str, Any]] = []
    md = ["# Office and Box World reference rows (no loop): D-FOCI (Table 1) and full state", "",
          "Learner, reward, budget (100,000 steps) and fitted schedule as the loop's final "
          "training; seeds 3000-3009. Start states: Office all 94; Box World a fixed sample "
          "of 5,000 `reset` draws. Box World: 6 x 6, two locks, fixed colours (README 3e).", "",
          "| domain | abstraction | final success, median (min-max) | start-state success, "
          "median (min-max) | mean length over starts, median | reaches 0.9 (runs) | first "
          "0.9 step, median | Q-table keys, median |",
          "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    loops: list[str] = []
    for dom in ("office", "boxworld"):
        dfoci = {}
        for ab in ("dfoci", "none"):
            recs = {s: json.loads((REF / f"{ab}_{dom}_{s}.json").read_text()) for s in SEEDS}
            if ab == "dfoci":
                dfoci = recs
            for s, r in recs.items():
                e = r["start_state_eval"]
                rows.append({"domain": dom, "abstraction": ab, "seed": s,
                             "final_success": r["final_success"],
                             "steps_to_0.9": r["steps_to_success_0.9"],
                             "start_states": e["states"], "start_success": e["success"],
                             "start_mean_length": round(e["mean_length"], 2),
                             "q_keys": sum(r["table_sizes"].values())})  # fmt: skip
            sub = [x for x in rows if (x["domain"], x["abstraction"]) == (dom, ab)]
            t9 = [x["steps_to_0.9"] for x in sub if x["steps_to_0.9"] is not None]
            md.append(
                f"| {dom} | {'D-FOCI (1a)' if ab == 'dfoci' else 'full state'} | "
                f"{span([x['final_success'] for x in sub])} | "
                f"{span([x['start_success'] for x in sub])} | "
                f"{statistics.median(x['start_mean_length'] for x in sub):.1f} | "
                f"{len(t9)}/{len(sub)} | "
                f"{f'{statistics.median(t9):,.0f}' if t9 else '-'} | "
                f"{statistics.median(x['q_keys'] for x in sub):,.0f} |")  # fmt: skip
        loops += ["", f"### {dom}: loop runs of the same seeds", "",
               "| condition | final success, median (min-max) | same history as D-FOCI |",
               "|---|---|---|"]
        for cond, folder in LOOP[dom]:
            found = [(s, json.loads(p.read_text())) for s in SEEDS
                     if (p := folder / f"{cond}_{dom}_{s}.json").exists()]  # fmt: skip
            if not found:
                continue
            succ = [r["final_training"]["final_success"] for _, r in found]
            same = sum(r["final_training"]["evaluations"] == dfoci[s]["evaluations"]
                       for s, r in found)  # fmt: skip
            loops.append(f"| {cond} | {span(succ)} | {same}/{len(found)} |")
    md += loops + [""]
    with (REF / "per_seed.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (REF / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
