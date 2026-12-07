"""Tables of the step-budget sweep (README 3b): 1b and 1g per budget, setting and run.

Reads ``<sweep>/steps_<n>/runs/*.json``, their stored rows (``raw/``, for the step of each
added edge's first one-suspect pair), their fitted final trainings (``fitted/``) and the
answer keys (``results/dynabs/exp1/keys``). No run, no LLM call. Per budget, setting and
condition, over the seeds:

- missing edges at the end: needed edges (answer key) between DBN variables whose target is
  compared, absent from the final DBN (``dynabs_exp1_edges.of_operator``), summed over the
  operators;
- ties seen and left open, per final candidate, distinct (target, suspects): seen = a tie
  the update waited on (``ties_seen``) or one in any round's ledger after that round's
  update (``open_ties``); left open = a tie in the last round's ledger. The update does not
  wait on a tie whose target has a single suspect in sight, so a tie can be in a ledger
  without the update having waited on it;
- rounds;
- mismatch pairs by kind on the last round's log under the final DBN (one suspect / several
  suspects / mixed / other-object), summed over the operators;
- the step of each added edge's first one-suspect pair in the round that added it
  (``dynabs_exp1_coverage.of_run``);
- per round: training episodes and the exploration rate of the round's last training
  episode (the domain's schedule, as the round used it);
- final success with the domain's schedule (the record) and with the fitted one.

Usage:
    PYTHONHASHSEED=0 uv run python scripts/dynabs_exp1_sweep.py [--sweep results/dynabs/exp1/sweep]
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from dynabs_exp1 import problem_of
from dynabs_exp1_coverage import of_run as coverage_of_run
from dynabs_exp1_edges import of_operator, setting_of

KEYS = Path("results/dynabs/exp1/keys")
KINDS = {"proven": "one suspect", "tie": "several", "hidden": "mixed",
         "unexplained": "other-object"}  # fmt: skip
SETTINGS = ("taxi_p2", "taxi_p3", "grabber")


def of_run(record: dict[str, Any], folder: Path) -> dict[str, Any]:
    """Every number of one run."""
    key = json.loads((KEYS / f"{setting_of(record)}.json").read_text())["operators"]
    last = record["rounds"][-1]
    best = last["best"]
    missing, ties_seen, ties_open, pairs = 0, 0, 0, Counter()
    for op, index in best.items():
        candidate = record["candidates"][op][index]
        start = (record["starting"][op][index]["parents"] if record["starting"] else {})
        graded = of_operator(start, candidate["final"]["parents"], candidate["changes"], key[op])
        missing += len(graded["missing_left"])
        # Seen: a tie the update waited on, or one in any round's ledger (after the round's
        # update); left open: one in the last round's ledger.
        seen = {(t["target"], tuple(t["candidates"])) for t in candidate["ties_seen"]}
        for rd in record["rounds"]:
            stored = next(c for c in rd["candidates"][op] if c["index"] == index)
            seen |= {(t["target"], tuple(t["candidates"])) for t in stored["open_ties"]}
        ties_seen += len(seen)
        stored = next(c for c in last["candidates"][op] if c["index"] == index)
        ties_open += len(stored["open_ties"])
        pairs.update(stored["ledger"]["pairs"])
    entries = coverage_of_run(record, folder)
    last_round = len(record["rounds"]) - 1
    firsts = [e["first_one_suspect_step"] for entry in entries
              for e in entry["edges"] if e["action"] != "remove"]  # fmt: skip
    schedule = problem_of(record["domain"], record["passengers"] or 1,
                          record["condition"]).schedule  # fmt: skip
    rounds = []
    for rd in record["rounds"]:
        episodes = rd["evaluations"][-1]["episodes"]
        rounds.append({"episodes": episodes,
                       "epsilon_end": round(schedule.value(max(0, episodes - 1)), 3)})
    if record["final_training"].get("schedule") == "fitted":
        # A run with the fitted schedule as its default (README 1.2).
        fitted = record["final_training"]
        domain = (record.get("final_training_domain_schedule") or {}).get("final_success")
    else:
        fitted = json.loads((folder / "fitted" / f"{record['run']}.json").read_text())
        domain = record["final_training"]["final_success"]
    return {
        "run": record["run"], "setting": setting_of(record), "condition": record["condition"],
        "seed": record["seed"], "missing": missing, "ties_seen": ties_seen,
        "ties_open": ties_open, "rounds": len(record["rounds"]),
        "pairs": {KINDS[k]: pairs[k] for k in KINDS},
        "added": len(firsts), "first_steps": firsts, "per_round": rounds,
        "success_domain": domain,
        "success_fitted": fitted["final_success"],
        # The last round's log (each round logs anew; the log does not grow).
        "last_rows": sum(last["rows"].values()),
        "last_pairs": sum(e["ground_state_action_pairs"] for e in entries
                          if e["round"] == last_round),
    }  # fmt: skip


def med(values: list[float]) -> str:
    if not values:
        return "-"
    m = statistics.median(values)
    return f"{m:,.0f}" if m == int(m) else f"{m:.3g}"


def tables(found: dict[int, list[dict[str, Any]]]) -> list[str]:
    lines = []
    for setting in SETTINGS:
        lines += [f"## {setting}", "",
                  "| steps per round | cond. | runs | missing at end (total; runs with any) | "
                  "ties seen / left open (total) | rounds (median; range) | pairs at end, "
                  "median: one suspect / several / mixed / other-object | edges added (total) | "
                  "first one-suspect step of an added edge: median / max (none found) | "
                  "per round, median: episodes, exploration at the round's end | success, "
                  "median: domain schedule / fitted |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for budget in sorted(found):
            for condition in ("1b", "1g"):
                runs = [r for r in found[budget]
                        if r["setting"] == setting and r["condition"] == condition]  # fmt: skip
                if not runs:
                    continue
                steps = [s for r in runs for s in r["first_steps"] if s is not None]
                none = sum(s is None for r in runs for s in r["first_steps"])
                depth = max(r["rounds"] for r in runs)
                per_round = "; ".join(
                    f"r{i}: {med([r['per_round'][i]['episodes'] for r in runs if r['rounds'] > i])}"
                    f", {med([r['per_round'][i]['epsilon_end'] for r in runs if r['rounds'] > i])}"
                    for i in range(depth)
                )
                rounds = [r["rounds"] for r in runs]
                lines.append(
                    f"| {budget:,} | {condition} | {len(runs)} | "
                    f"{sum(r['missing'] for r in runs)}; {sum(r['missing'] > 0 for r in runs)} | "
                    f"{sum(r['ties_seen'] for r in runs)} / {sum(r['ties_open'] for r in runs)} | "
                    f"{med(rounds)}; {min(rounds)}-{max(rounds)} | "
                    + " / ".join(med([r["pairs"][k] for r in runs]) for k in KINDS.values())
                    + f" | {sum(r['added'] for r in runs)} | {med(steps)} / "
                    f"{max(steps) if steps else '-'} ({none}) | {per_round} | "
                    f"{med([r['success_domain'] for r in runs])} / "
                    f"{med([r['success_fitted'] for r in runs])} |"
                )
        lines.append("")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sweep", default="results/dynabs/exp1/sweep")
    args = parser.parse_args(argv)
    sweep = Path(args.sweep)
    found: dict[int, list[dict[str, Any]]] = {}
    for folder in sorted(sweep.glob("steps_*")):
        budget = int(folder.name.split("_")[1])
        found[budget] = [of_run(json.loads(p.read_text()), folder)
                         for p in sorted((folder / "runs").glob("*.json"))]  # fmt: skip
    lines = ["# Step-budget sweep: 1b and 1g (README 3b)", "",
             "5 seeds (3000-3004) per row; final training 100,000 steps. Definitions in "
             "`scripts/dynabs_exp1_sweep.py`.", "", *tables(found)]  # fmt: skip
    (sweep / "summary.md").write_text("\n".join(lines) + "\n")
    (sweep / "summary.json").write_text(json.dumps(found, indent=1))
    print("\n".join(lines))  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
