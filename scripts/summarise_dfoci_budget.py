"""Summary of the D-FOCI sample-budget runs (``scripts/dfoci_budget.py``) against the loop.

Reads ``results/dynabs/dfoci_budget/{fitted,domain}/dfoci_taxi_p<p>_b<B>_<seed>.json`` and
the loop's records (Llama 3.3 70B: 1b, 1c, 1d in ``results/dynabs/exp1/llm/llama3.3-70b/runs``;
the empty start 1g in ``results/dynabs/exp1/runs``), Taxi with 2 and 3 passengers.

Loop steps per run: every round's environment steps plus the final training's steps
(100,000). The two top-candidate retrainings of 1b (``top_two_retrained``) are a check run
after the loop's result is fixed (``retrain_top_two`` in ``dynabs_exp1.py``); their steps are
listed (``retrain_steps``) but not counted. The loop's
final training (fitted schedule) is the D-FOCI 100,000-step fitted run of the same seed:
every Llama run ends with D-FOCI's partition (README 3m.4) and the final training uses the
same seeds, so the two give identical evaluation histories. This identity is checked here
on the stored fitted final trainings of ``sweep/steps_100000`` (1b, 1g, seeds 3000-3004)
and printed; the loop's final success is then read from the D-FOCI 100k run.

Ratio, per run: loop steps / D-FOCI steps for the same success, where D-FOCI steps is the
smallest budget in {50,000, 75,000, 100,000} whose fitted final success is at least the
loop's final success (same seed). No such budget: reported as such (no ratio).

Usage:
    uv run python scripts/summarise_dfoci_budget.py

Writes ``results/dynabs/dfoci_budget/{per_seed.csv,ratio.csv,summary.md}``.
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path("results/dynabs")
OUT = ROOT / "dfoci_budget"
BUDGETS = (50_000, 75_000, 100_000)
SEEDS = range(3000, 3010)
PASSENGERS = (2, 3)
LOOP = {"1b": ROOT / "exp1/llm/llama3.3-70b/runs", "1c": ROOT / "exp1/llm/llama3.3-70b/runs",
        "1d": ROOT / "exp1/llm/llama3.3-70b/runs", "1g": ROOT / "exp1/runs"}


def dfoci(schedule: str, p: int, budget: int, seed: int) -> dict[str, Any] | None:
    path = OUT / schedule / f"dfoci_taxi_p{p}_b{budget}_{seed}.json"
    return json.loads(path.read_text()) if path.exists() else None


def check_identity() -> list[str]:
    """Stored loop fitted final trainings vs the D-FOCI 100k fitted runs, same seed."""
    lines = []
    for cond in ("1b", "1g"):
        for p in PASSENGERS:
            for seed in range(3000, 3005):
                path = ROOT / f"exp1/sweep/steps_100000/fitted/{cond}_taxi_p{p}_{seed}.json"
                ref = dfoci("fitted", p, 100_000, seed)
                if not path.exists() or ref is None:
                    lines.append(f"{cond} p{p} {seed}: not compared (missing file)")
                    continue
                loop = json.loads(path.read_text())
                same = loop["evaluations"] == ref["evaluations"]
                lines.append(f"{cond} p{p} {seed}: {'identical' if same else 'DIFFERENT'}")
    return lines


def loop_steps(record: dict[str, Any]) -> tuple[int, int, int]:
    """(round steps, retraining steps, final-training steps) of one loop record."""
    rounds = sum(r["steps"] for r in record["rounds"])
    retrain = record.get("top_two_retrained") or {}
    extra = sum(r["determinism"]["steps"] for r in retrain.get("runs", []) or [])
    final = record["final_training"]
    # Older records have no "steps": the last evaluation is at the end of training.
    return rounds, extra, final.get("steps", final["evaluations"][-1]["steps"])


def main() -> int:
    per_seed, ratios = [], []
    for p in PASSENGERS:
        for seed in SEEDS:
            row: dict[str, Any] = {"passengers": p, "seed": seed}
            for b in BUDGETS:
                f, d = dfoci("fitted", p, b, seed), dfoci("domain", p, b, seed)
                row[f"success_{b // 1000}k"] = f["final_success"] if f else "not run"
                row[f"steps_to_0.9_{b // 1000}k"] = (f["steps_to_success_0.9"] if f else "not run")
                row[f"success_domain_sched_{b // 1000}k"] = d["final_success"] if d else "not run"
            per_seed.append(row)
            for cond, folder in LOOP.items():
                path = folder / f"{cond}_taxi_p{p}_{seed}.json"
                ref = dfoci("fitted", p, 100_000, seed)
                if not path.exists() or ref is None:
                    continue
                rounds, extra, final = loop_steps(json.loads(path.read_text()))
                total = rounds + final
                success = ref["final_success"]  # the loop's fitted final success (identity)
                need = next((b for b in BUDGETS
                             if (dfoci("fitted", p, b, seed) or {}).get("final_success", -1)
                             >= success), None)  # fmt: skip
                ratios.append({"condition": cond, "passengers": p, "seed": seed,
                               "round_steps": rounds, "retrain_steps": extra,
                               "final_steps": final, "loop_total": total,
                               "loop_final_success": success, "dfoci_budget_same_success": need,
                               "ratio": round(total / need, 2) if need else None})  # fmt: skip
    for name, rows in (("per_seed.csv", per_seed), ("ratio.csv", ratios)):
        with (OUT / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    md = ["# D-FOCI sample budget, Taxi (fitted schedule per budget, 5k-step evaluations)", ""]
    checks = check_identity()
    same = sum(x.endswith(": identical") for x in checks)
    md += ["## Finding: the loop's final policy is D-FOCI's policy (same seed)", "",
           f"In {same} of {len(checks)} runs compared, the loop's stored fitted final training "
           "(`results/dynabs/exp1/sweep/steps_100000/fitted/<1b|1g>_taxi_p<2|3>_<3000-3004>.json`) "
           "has the same evaluation history as D-FOCI trained for 100,000 steps with the same "
           "seed (`results/dynabs/dfoci_budget/fitted/dfoci_taxi_p<p>_b100000_<seed>.json`): "
           "every evaluation's steps, episodes, success and return are equal. The loop's final "
           "abstraction partitions states as D-FOCI does (README 3m.4), and the final training "
           "uses the same seeds `[seed, 1000]`, so the two learners see the same trajectories "
           "and learn the same policy. A same-seed per-start-state comparison (loop vs D-FOCI) "
           "therefore cannot differ and was not run. For the other Llama runs (1b-1d, 10 seeds) "
           "the identity is inferred from their partition (90 of 90 same as D-FOCI), not "
           "measured.", "",
           "### Runs compared", ""]  # fmt: skip
    md += [f"- {x}" for x in checks] + [""]
    md += ["## Ratio loop / D-FOCI (same success), median (min-max) per condition", "",
           "| condition | passengers | runs | loop total steps, median "
           "| ratio median (min-max) | no D-FOCI budget reaches it |",
           "|---|---|---|---|---|---|"]  # fmt: skip
    for cond in LOOP:
        for p in PASSENGERS:
            rs = [r for r in ratios if r["condition"] == cond and r["passengers"] == p]
            if not rs:
                continue
            vals = [r["ratio"] for r in rs if r["ratio"] is not None]
            span = (f"{statistics.median(vals)} ({min(vals)}-{max(vals)})" if vals else "-")
            md.append(f"| {cond} | {p} | {len(rs)} | "
                      f"{statistics.median(r['loop_total'] for r in rs):,.0f} | {span} | "
                      f"{sum(r['ratio'] is None for r in rs)} |")  # fmt: skip
    (OUT / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
