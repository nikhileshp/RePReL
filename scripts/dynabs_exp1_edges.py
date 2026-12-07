"""Experiment 1, LLM conditions: each run's edges against the simulator check.

Per run and operator, for the candidate the run ends with (the best of the last round):

- **added correct / added wrong**: edges the loop added (or put in by a replacement) that the
  simulator check marks as needed / not needed;
- **removed**, and **removed needed**: removals of an edge the check marks as needed, with
  the number of parent value combinations the removal test had in the log (``coverage``)
  and the groups in which the parent varied (``varied``);
- **spurious left from the start**: edges of the starting DBN that are still there and
  that the check does not mark as needed;
- **missing left**: needed edges into reward, the ending or a kept variable that the final
  DBN does not have.

Only edges between variables count (``action`` is left out), as in
``dynabs_exp1_starts.py``. Reads ``<out>/runs`` and ``<out>/superseded_action_lifting/runs``
(marked "superseded"), the starting candidates under ``<out>/starts`` and the keys under
``<out>/keys`` (``<out>/superseded_action_lifting/keys`` for the superseded runs). Writes
``<out>/edges.json`` and ``<out>/edges.md``.

Usage:
    uv run python scripts/dynabs_exp1_edges.py --out results/dynabs/exp1/llm/llama3.3-70b
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

from dynabs_exp1_starts import dbn_target, kept_of

from reprel.logging.runlog import run_log

SUPERSEDED = "superseded_action_lifting"
# Conditions whose starting DBN is known here: the LLM's stored candidates, or none (1g).
WITH_START = ("1b", "1c", "1d", "1g")
# Generations of 2 distinct DBNs only (Switches g2 of llama3.3-70b): seeds 3002, 3005, 3008.
FLAGGED = {("switches", 2)}


def _edges(parents: dict[str, list[str]], variables: set[str]) -> set[tuple[str, str]]:
    return {(p, t) for t, found in parents.items() for p in found if p in variables}


def _names(edges: set[tuple[str, str]]) -> list[str]:
    return sorted(f"{p} -> {t}" for p, t in edges)


def of_operator(
    start: dict[str, list[str]],
    final: dict[str, list[str]],
    changes: list[dict[str, Any]],
    key: dict[str, Any],
) -> dict[str, Any]:
    """One operator of one run (see the module text)."""
    variables = set(key["variables"])
    needed = {
        (p, dbn_target(t)) for t, found in key["true_parents"].items() for p in found
        if p in variables
    }  # fmt: skip
    begin, end = _edges(start, variables), _edges(final, variables)
    added = {(c["parent"], c["target"]) for c in changes if c["action"] in ("add", "replace")}
    added &= variables_edges(added, variables)
    removed = [c for c in changes if c["action"] == "remove" and c["parent"] in variables]
    kept = kept_of(end, variables)
    compared = {(p, t) for p, t in needed if t in ("reward", "terminated") or t in kept}
    return {
        "added_correct": _names(added & needed),
        "added_wrong": _names(added - needed),
        "removed": _names({(c["parent"], c["target"]) for c in removed}),
        "removed_needed": [
            {
                "edge": f"{c['parent']} -> {c['target']}",
                "coverage": c.get("coverage"),
                "varied": c.get("varied"),
                "round": c.get("round"),
            }
            for c in removed
            if (c["parent"], c["target"]) in needed
        ],  # fmt: skip
        "spurious_left_from_start": _names((begin & end) - needed),
        "spurious_at_end": _names(end - needed),
        "missing_left": _names(compared - end),
    }


def variables_edges(edges: set[tuple[str, str]], variables: set[str]) -> set[tuple[str, str]]:
    """The edges whose parent is a variable."""
    return {(p, t) for p, t in edges if p in variables}


def two_candidates(condition: str, domain: str, seed: int) -> bool:
    """A run of an LLM condition that starts from a generation of 2 distinct DBNs."""
    return condition in ("1b", "1c", "1d") and (domain, seed % 3) in FLAGGED


def setting_of(record: dict[str, Any]) -> str:
    """``taxi_p<n>`` or the domain."""
    domain = record["domain"]
    return f"taxi_p{record['passengers']}" if domain == "taxi" else domain


def of_run(record: dict[str, Any], out: Path, keys: Path) -> dict[str, Any]:
    """Every operator of one run, its success and its flags."""
    domain, seed = record["domain"], record["seed"]
    generation = seed % 3
    key = json.loads((keys / f"{setting_of(record)}.json").read_text())["operators"]
    best = record["rounds"][-1]["best"]
    operators = {}
    for op, index in best.items():
        start_file = out / "starts" / domain / f"g{generation}" / op / f"candidate_{index}.json"
        # 1g starts from a DBN without edges.
        start = {} if record["condition"] == "1g" else json.loads(start_file.read_text())["parents"]
        candidate = record["candidates"][op][index]
        operators[op] = of_operator(start, candidate["final"]["parents"], candidate["changes"],
                                    key[op])  # fmt: skip
    return {
        "run": record["run"], "condition": record["condition"], "setting": setting_of(record),
        "seed": seed, "generation": generation,
        "two_candidates": two_candidates(record["condition"], domain, seed),
        "rounds": len(record["rounds"]),
        "success": record["final_training"]["final_success"],
        "return": record["final_training"]["final_return"], "operators": operators,
    }  # fmt: skip


def collect(out: Path) -> list[dict[str, Any]]:
    """Every run of ``out``, the superseded ones marked."""
    found = []
    for folder, keys, mark in ((out / "runs", out / "keys", ""),
                               (out / SUPERSEDED / "runs", out / SUPERSEDED / "keys",
                                "action-lifting bug, superseded")):  # fmt: skip
        for path in sorted(folder.glob("*.json")) if folder.exists() else []:
            record = json.loads(path.read_text())
            if record["condition"] not in WITH_START:
                continue
            found.append({**of_run(record, out, keys), "superseded": mark})
    return found


def _spread(values: list[float]) -> str:
    if not values:
        return "-"
    return f"{min(values):g} / {statistics.median(values):g} / {max(values):g}"


def tables(runs: list[dict[str, Any]]) -> list[str]:
    """Per condition and setting: the sums over runs and operators."""
    lines = ["# Edges of each run against the simulator check", "",
             "Sums over the runs and operators of a row; success as min / median / max. "
             "Rows marked superseded are the Switches runs with the action-lifting bug. "
             "Seeds 3002, 3005 and 3008 of Switches start from 2 candidates (flag).", "",
             "| condition | setting | runs | added correct | added wrong | removed | "
             "removed needed | spurious left from the start | missing left | final success | "
             "flag |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    rows: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for r in runs:
        rows.setdefault((r["superseded"], r["condition"], r["setting"]), []).append(r)
    for (mark, condition, setting), found in sorted(rows.items()):
        ops = [o for r in found for o in r["operators"].values()]

        def total(name: str, ops: list[dict[str, Any]] = ops) -> int:
            return sum(len(o[name]) for o in ops)

        flagged = sum(r["two_candidates"] for r in found)
        lines.append(
            f"| {condition} | {setting} | {len(found)} | {total('added_correct')} | "
            f"{total('added_wrong')} | {total('removed')} | {total('removed_needed')} | "
            f"{total('spurious_left_from_start')} | {total('missing_left')} | "
            f"{_spread([r['success'] for r in found])} | "
            f"{mark or ''}{'; ' if mark and flagged else ''}"
            f"{f'{flagged} runs from 2 candidates' if flagged else ''} |"
        )
    needed = [(r["run"], op, x) for r in runs for op, o in r["operators"].items()
              for x in o["removed_needed"]]  # fmt: skip
    lines += ["", "## Removed edges that the simulator check calls needed", ""]
    lines += [f"- {run}, {op}: {x['edge']} (round {x['round']}; parent value combinations "
              f"in the log: {x['coverage']}; groups in which the parent varied: {x['varied']})"
              for run, op, x in needed] or ["None."]  # fmt: skip
    return lines


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and write the tables."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    out = Path(args.out)
    with run_log("dynabs_exp1_edges", out, sys.argv[1:] if argv is None else argv):
        runs = collect(out)
        (out / "edges.json").write_text(json.dumps(runs, indent=1))
        (out / "edges.md").write_text("\n".join(tables(runs)) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
