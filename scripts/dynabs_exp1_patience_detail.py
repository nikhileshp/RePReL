"""Per-run detail of the patience-3 follow-up (README 3c), from stored records and rows.

No run, no LLM call. Writes ``results/dynabs/exp1/followups/patience3/detail.md`` and
``detail.json``:

1. Missing edges at the end per run (mean and max over the 5 seeds), the sweep's rule
   (stop at the first quiet round) next to patience 3 (cap 10).
2. Per run under patience 3: rounds, whether the cap of 10 rounds was hit, environment
   steps (every round's steps plus the final training's), final success with the fitted
   schedule.
3. Taxi 3 passengers at 10,000 steps per round, patience 3: for every edge still missing at
   the end, the rounds whose log holds a singleton conflict set for it: two in-scope rows
   with the same action and the same values of every variable except the edge's parent,
   with different target values (``dynabs_dbn_story.pair_for``, the definition of
   ``dynabs_exp1_coverage``), and the step of the first such pair in each round. Per run
   and operator, per round: distinct (ground state, action) pairs in scope, how many of them
   no earlier round of the run had (new), and completions (in-scope rows with a positive
   reward: the operator's bonus).

Usage:
    PYTHONHASHSEED=0 uv run python scripts/dynabs_exp1_patience_detail.py
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

from dynabs_dbn_story import load as load_pairs
from dynabs_dbn_story import pair_for
from dynabs_exp1_edges import of_operator, setting_of
from dynabs_exp1_sweep import KEYS, of_run

EXP = Path("results/dynabs/exp1")
SWEEP = EXP / "sweep"
PATIENCE = EXP / "followups" / "patience3"
BUDGETS = (10_000, 25_000)
SETTINGS = ("taxi_p2", "taxi_p3")
CAP = 10


def records(folder: Path) -> list[dict[str, Any]]:
    return [json.loads(p.read_text()) for p in sorted((folder / "runs").glob("*.json"))]


def missing_edges(record: dict[str, Any]) -> list[tuple[str, str, str]]:
    """(operator, parent, target) of every edge missing at the end."""
    key = json.loads((KEYS / f"{setting_of(record)}.json").read_text())["operators"]
    found = []
    for op, index in record["rounds"][-1]["best"].items():
        candidate = record["candidates"][op][index]
        start = record["starting"][op][index]["parents"] if record["starting"] else {}
        graded = of_operator(start, candidate["final"]["parents"], candidate["changes"], key[op])
        for edge in graded["missing_left"]:
            parent, target = edge.split(" -> ")
            found.append((op, parent, target))
    return found


def singleton_rounds(record: dict[str, Any], folder: Path, op: str, parent: str,
                     target: str) -> list[dict[str, int]]:  # fmt: skip
    """The rounds whose log holds a singleton conflict set for parent -> target."""
    found = []
    for r in range(len(record["rounds"])):
        rows = load_pairs(folder / "raw" / record["run"] / f"round_{r}_{op}")
        pair = pair_for(rows, target, [parent])
        if pair is not None:
            found.append({"round": r, "first_step": int(rows.step[pair[1]])})
    return found


def per_round(record: dict[str, Any], folder: Path, op: str) -> list[dict[str, int]]:
    """Pairs, new pairs and completions of every round's log (see the module text)."""
    from dynabs_exp1_coverage import _table

    seen: set[tuple[int, int]] = set()
    found = []
    for r in range(len(record["rounds"])):
        _, arrays = _table(folder / "raw" / record["run"] / f"round_{r}_{op}")
        scope = arrays["scope"]
        pairs = set(zip(arrays["ground"][scope].tolist(), arrays["action"][scope].tolist(),
                        strict=True))  # fmt: skip
        found.append({"round": r, "pairs": len(pairs), "new": len(pairs - seen),
                      "completions": int((arrays["reward"][scope] > 0).sum())})
        seen |= pairs
    return found


def main() -> int:
    lines = ["# Patience 3: per-run detail (README 3c)", "",
             "Definitions in `scripts/dynabs_exp1_patience_detail.py`.", "",
             "## 1. Missing edges at the end, per run (5 seeds)", "",
             "| setting | steps per round | cond. | rule | per run: mean | max | total |",
             "|---|---|---|---|---|---|---|"]  # fmt: skip
    data: dict[str, Any] = {"per_run": [], "missing_detail": []}
    runs = {}
    for budget in BUDGETS:
        for rule, folder in (("stop at the first quiet round", SWEEP / f"steps_{budget}"),
                             ("patience 3, cap 10", PATIENCE / f"steps_{budget}")):  # fmt: skip
            runs[(budget, rule)] = [(r, of_run(r, folder), folder) for r in records(folder)]
    for setting in SETTINGS:
        for budget in BUDGETS:
            for condition in ("1b", "1g"):
                for rule in ("stop at the first quiet round", "patience 3, cap 10"):
                    ms = [n["missing"] for r, n, _ in runs[(budget, rule)]
                          if n["setting"] == setting and n["condition"] == condition]  # fmt: skip
                    lines.append(f"| {setting} | {budget:,} | {condition} | {rule} | "
                                 f"{statistics.mean(ms):.1f} | {max(ms)} | {sum(ms)} |")
    lines += ["", "## 2. Patience 3 (cap 10), per run", "",
              "| setting | steps per round | cond. | seed | rounds | cap hit | environment steps "
              "(rounds + final training) | missing at end | success, fitted |",
              "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for setting in SETTINGS:
        for budget in BUDGETS:
            for record, n, _ in runs[(budget, "patience 3, cap 10")]:
                if n["setting"] != setting:
                    continue
                steps = sum(int(rd["steps"]) for rd in record["rounds"])
                final = int(record["final_training"]["steps"])
                row = {"setting": setting, "budget": budget, "condition": n["condition"],
                       "seed": n["seed"], "rounds": n["rounds"], "cap_hit": n["rounds"] >= CAP,
                       "round_steps": steps, "final_steps": final,
                       "environment_steps": steps + final, "missing": n["missing"],
                       "success_fitted": n["success_fitted"]}  # fmt: skip
                data["per_run"].append(row)
                lines.append(f"| {setting} | {budget:,} | {n['condition']} | {n['seed']} | "
                             f"{n['rounds']} | {'yes' if row['cap_hit'] else 'no'} | "
                             f"{steps:,} + {final:,} = {steps + final:,} | {n['missing']} | "
                             f"{n['success_fitted']} |")  # fmt: skip
    lines += ["", "## 3. Taxi 3 passengers, 10,000 steps per round, patience 3: missing edges",
              "", "| run | operator | missing edge | rounds | rounds whose log holds a "
              "singleton conflict set (first step) |", "|---|---|---|---|---|"]  # fmt: skip
    for record, n, folder in runs[(10_000, "patience 3, cap 10")]:
        if n["setting"] != "taxi_p3" or n["missing"] == 0:
            continue
        for op, parent, target in missing_edges(record):
            seen = singleton_rounds(record, folder, op, parent, target)
            data["missing_detail"].append({"run": record["run"], "operator": op,
                                           "edge": f"{parent} -> {target}",
                                           "rounds": n["rounds"], "singleton": seen})
            text = ", ".join(f"r{s['round']} ({s['first_step']:,})" for s in seen) or "none"
            lines.append(f"| {record['run']} | {op} | {parent} -> {target} | {n['rounds']} | "
                         f"{text} |")
    lines += ["", "Per round of the same runs: (ground state, action) pairs in scope / new / "
              "completions.", "", "| run | operator | per round |", "|---|---|---|"]  # fmt: skip
    data["per_round"] = []
    for record, n, folder in runs[(10_000, "patience 3, cap 10")]:
        if n["setting"] != "taxi_p3":
            continue
        for op in record["rounds"][-1]["best"]:
            rounds = per_round(record, folder, op)
            data["per_round"].append({"run": record["run"], "operator": op,
                                      "missing": n["missing"], "rounds": rounds})
            lines.append(f"| {record['run']} (missing {n['missing']}) | {op} | " + "; ".join(
                f"r{x['round']}: {x['pairs']:,} / {x['new']:,} / {x['completions']}"
                for x in rounds) + " |")  # fmt: skip
    (PATIENCE / "detail.md").write_text("\n".join(lines) + "\n")
    (PATIENCE / "detail.json").write_text(json.dumps(data, indent=1))
    print("\n".join(lines))  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
