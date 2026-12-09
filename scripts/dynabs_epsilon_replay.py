"""ε-refinement at ε = 0 against the stored runs of Experiment 1 (no training, no LLM).

Plan: ``plan/2026-12-08-epsilon-refinement.md``. For every stored run with stored rows, every
round in order and every candidate DBN, the round's stored rows are fed to the loop's
``feed`` with the run's own settings, the update state carried from round to round exactly
as the loop carries it. This is done twice: ``refinement="exact"`` (the stored rules; a
check that the replay itself is faithful) and ``refinement="epsilon", epsilon=0``. Each
result is compared with the stored DBN after that round (``rounds[r].candidates[op][i]
.after``).

Left out: condition 1c (its tie-breaks are LLM calls, not stored rows), runs without stored
rows, runs whose settings do not use the pair-level rule, and rounds the loop did not decide
on (a log with two outcomes for one full state).

Usage:
    PYTHONHASHSEED=0 uv run python scripts/dynabs_epsilon_replay.py [--workers 16]

Writes ``results/dynabs/epsilon_replay/runs.csv`` (one row per run and mode) and
``summary.md``; the run log goes to ``results/dynabs/epsilon_replay/logs``.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from dynabs_exp1 import problem_of
from dynabs_exp1_coverage import _table

from reprel.abstraction.dbn import DBN, make_dbn
from reprel.abstraction.nodes import NodeSet
from reprel.dynabs.loop import feed
from reprel.dynabs.model import restrict, to_dict
from reprel.dynabs.settings import EPSILON, EXACT, Settings
from reprel.dynabs.update import UpdateState
from reprel.logging.runlog import note, run_log

EXP1 = Path("results/dynabs/exp1")
OUT = Path("results/dynabs/epsilon_replay")
FIELDS = ("run", "mode", "rounds", "decisions", "same", "first_difference")
SETTING_NAMES = {f.name for f in dataclasses.fields(Settings)}


def records() -> list[Path]:
    """Every stored run record with a folder of stored rows, 1c left out."""
    found = []
    for path in sorted(EXP1.glob("**/runs/*.json")):
        name = path.stem
        if name.startswith("1c_") or "superseded" in str(path):
            continue
        if (path.parent.parent / "raw" / name).is_dir():
            found.append(path)
    return found


def rebuild(nodes: NodeSet, stored: dict[str, Any]) -> DBN:
    """The stored starting DBN, on the node set the loop drew it over: the restricted one
    for the LLM's DBNs, the whole one for the empty start. Exactly the stored DBN or an
    error."""
    # Only the targets with parents: the empty start stores a key for every node of the
    # whole set, other-object ones (own(Q)) included, which make_dbn does not take as targets.
    parents = {target: found for target, found in stored["parents"].items() if found}
    for over in (restrict(nodes), nodes):
        dbn = make_dbn(over, parents)
        if to_dict(dbn) == stored:
            return dbn
    raise ValueError(f"cannot rebuild the stored DBN of {stored['operator']}")


def replay(path: Path, mode: str) -> dict[str, Any]:
    """One run under one refinement mode: how many decisions give the stored DBN."""
    record = json.loads(path.read_text())
    stored = {k: v for k, v in record["settings"].items() if k in SETTING_NAMES}
    settings = Settings(**stored)
    row: dict[str, Any] = {"run": str(path.relative_to(EXP1)), "mode": mode, "rounds": 0,
                           "decisions": 0, "same": 0, "first_difference": ""}  # fmt: skip
    if not settings.full_state:
        row["first_difference"] = "skipped: not the pair-level rule"
        return row
    settings = dataclasses.replace(settings, refinement=mode, epsilon=0.0)
    problem = problem_of(record["domain"], record.get("passengers") or 1, record["condition"])
    nodes = problem.node_sets()
    raw = path.parent.parent / "raw" / path.stem
    first = record["rounds"][0]["candidates"]
    current = {op: [rebuild(nodes[op], c["before"]) for c in cands]
               for op, cands in first.items()}  # fmt: skip
    states = {op: [UpdateState() for _ in cands] for op, cands in current.items()}
    for r, rnd in enumerate(record["rounds"]):
        if not rnd["candidates"]:
            continue
        row["rounds"] += 1
        for op, cands in rnd["candidates"].items():
            table, arrays = _table(raw / f"round_{r}_{op}")
            rows = arrays["scope"] if settings.in_scope_only else np.ones(len(table), bool)
            for i, cand in enumerate(cands):
                result = feed(table, arrays, rows, current[op][i], settings,
                              state=states[op][i], round_index=r)  # fmt: skip
                current[op][i], states[op][i] = result.dbn, result.state
                row["decisions"] += 1
                if to_dict(result.dbn) == cand["after"]:
                    row["same"] += 1
                elif not row["first_difference"]:
                    got = to_dict(result.dbn)["parents"]
                    want = cand["after"]["parents"]
                    diff = {t: (sorted(set(got.get(t, [])) ^ set(want.get(t, []))))
                            for t in set(got) | set(want)
                            if set(got.get(t, [])) != set(want.get(t, []))}  # fmt: skip
                    row["first_difference"] = f"round {r} {op} candidate {i}: {diff}"
    return row


def job(args: tuple[Path, str]) -> dict[str, Any]:
    """One (run, mode); errors are reported in the row, not raised."""
    path, mode = args
    try:
        return replay(path, mode)
    except Exception as error:  # noqa: BLE001 - reported per run, the others go on
        return {"run": str(path.relative_to(EXP1)), "mode": mode, "rounds": 0, "decisions": 0,
                "same": 0, "first_difference": f"error: {type(error).__name__}: {error}"}


def summary(rows: list[dict[str, Any]]) -> str:
    """Totals per mode and folder, and every run that differs."""
    lines = ["# ε-refinement at ε = 0 against the stored runs", "",
             "Plan: `plan/2026-12-08-epsilon-refinement.md`. Script: "
             "`scripts/dynabs_epsilon_replay.py`.", "",
             "| folder | mode | runs | decisions | same as stored | runs with a difference |",
             "|---|---|---|---|---|---|"]  # fmt: skip
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((row["run"].split("/runs/")[0], row["mode"]), []).append(row)
    for (folder, mode), found in sorted(groups.items()):
        decisions = sum(r["decisions"] for r in found)
        same = sum(r["same"] for r in found)
        differ = sum(1 for r in found if r["same"] != r["decisions"] or r["first_difference"])
        lines.append(f"| {folder} | {mode} | {len(found)} | {decisions} | {same} | {differ} |")
    odd = [r for r in rows if r["first_difference"]]
    lines += ["", f"Runs with a difference, an error or a skip: {len(odd)}", ""]
    lines += [f"- `{r['run']}` ({r['mode']}): {r['first_difference']}" for r in odd]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None, help="first N runs only (a check)")
    parser.add_argument("--rerun-errors", action="store_true",
                        help="replay only the runs that errored in runs.csv; keep the rest")
    args = parser.parse_args(argv)
    paths = records()[: args.limit] if args.limit else records()
    kept: list[dict[str, Any]] = []
    if args.rerun_errors:
        with (OUT / "runs.csv").open() as f:
            # The CSV gives text; the counts are numbers again for the summary.
            old = [{**r, **{k: int(r[k]) for k in ("rounds", "decisions", "same")}}
                   for r in csv.DictReader(f)]  # fmt: skip
        failed = {r["run"] for r in old if r["first_difference"].startswith("error")}
        kept = [r for r in old if r["run"] not in failed]
        paths = [p for p in paths if str(p.relative_to(EXP1)) in failed]
    with run_log("dynabs_epsilon_replay", OUT, sys.argv[1:] if argv is None else argv):
        jobs = [(p, mode) for p in paths for mode in (EXACT, EPSILON)]
        note(f"{len(paths)} runs, {len(jobs)} replays")
        with ProcessPoolExecutor(args.workers) as pool:
            rows = kept + list(pool.map(job, jobs))
        OUT.mkdir(parents=True, exist_ok=True)
        with (OUT / "runs.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        (OUT / "summary.md").write_text(summary(rows))
        note(f"wrote {OUT / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
