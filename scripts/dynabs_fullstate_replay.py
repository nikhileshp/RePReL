"""Refinement with ``full_state`` off, replayed on the stored rows of the current-protocol runs.

No training and no LLM call. For every run of the given folders (default: the Table 2
protocol runs, ``exp1/warm_c``, ``pddl_start``, ``empty_action``, ``office_random``), every
round in order and every candidate DBN, the round's stored rows are fed to the loop's
``feed`` with the run's own settings, the update state carried from round to round as the
loop carries it (as ``dynabs_epsilon_replay.py``). Two modes:

- ``on``: the stored settings (``full_state=True``). A check that the replay is faithful:
  every DBN must equal the stored one;
- ``off``: the same with ``full_state=False`` (the earlier rule: rows compared in scope
  only; atoms about other objects of a role's type are ignored).

What a replay can and cannot say. Round 0's log does not depend on the rule (it comes from
the start DBN), so round 0's decision under ``off`` is exactly what the loop would have
decided. Later rounds are replayed on the logs the stored run collected, under the
abstraction the ``on`` rule chose; a real ``off`` run would have trained on its own DBN and
collected other logs, may have stopped at another round, and its candidates may have been
ranked differently. The replay keeps the stored best candidate of each round and the
stored number of rounds.

Usage:
    PYTHONHASHSEED=0 uv run python scripts/dynabs_fullstate_replay.py [--workers 16]

Writes ``results/dynabs/fullstate_replay/{on,off}/<folder>/<run>.json`` (the replayed DBNs,
in the layout of a run record's ``rounds``, ``final`` and ``starting`` fields; no
evaluation) and ``check.csv`` (per run and mode: decisions, equal to stored).
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from dynabs_epsilon_replay import rebuild
from dynabs_exp1 import problem_of
from dynabs_exp1_coverage import _table

from reprel.dynabs.loop import feed
from reprel.dynabs.model import to_dict
from reprel.dynabs.settings import Settings
from reprel.dynabs.update import UpdateState
from reprel.logging.runlog import note, run_log

DYNABS = Path("results/dynabs")
OUT = DYNABS / "fullstate_replay"
FOLDERS = ("exp1/warm_c", "pddl_start", "empty_action", "office_random")
SETTING_NAMES = {f.name for f in dataclasses.fields(Settings)}
MODES = {"on": True, "off": False}


def replay(path: Path, mode: str) -> dict[str, Any]:
    """One run under one mode; writes the replayed DBNs and returns the check row."""
    record = json.loads(path.read_text())
    folder = str(path.parent.parent.relative_to(DYNABS))
    config = record.get("domain_config") or {}
    # The domain variant is chosen by environment variables (dynabs_problems.py).
    if record["domain"] == "office":
        os.environ["DYNABS_OFFICE"] = "random_items" if config.get("random_items") else "fixed"
    stored = {k: v for k, v in record["settings"].items() if k in SETTING_NAMES}
    settings = dataclasses.replace(Settings(**stored), full_state=MODES[mode])
    problem = problem_of(record["domain"], record.get("passengers") or 1, record["condition"])
    nodes = problem.node_sets()
    raw = path.parent.parent / "raw" / path.stem
    first = record["rounds"][0]["candidates"]
    current = {op: [rebuild(nodes[op], c["before"]) for c in cands]
               for op, cands in first.items()}  # fmt: skip
    states = {op: [UpdateState() for _ in cands] for op, cands in current.items()}
    rounds_out: list[dict[str, Any]] = []
    decisions = same = 0
    first_difference = ""
    for r, rnd in enumerate(record["rounds"]):
        if not rnd["candidates"]:  # a round the loop did not decide on
            continue
        out: dict[str, Any] = {"round": r, "best": rnd["best"], "trained_on": {}, "candidates": {}}
        for op, cands in rnd["candidates"].items():
            befores = [to_dict(d) for d in current[op]]
            # Round 0 trains on the stored start; later rounds on the last round's best.
            if not rounds_out:
                out["trained_on"][op] = rnd["trained_on"][op]
            else:
                prev = rounds_out[-1]
                out["trained_on"][op] = prev["candidates"][op][prev["best"][op]]["after"]
            table, arrays = _table(raw / f"round_{r}_{op}")
            rows = arrays["scope"] if settings.in_scope_only else np.ones(len(table), bool)
            found = []
            for i, cand in enumerate(cands):
                result = feed(table, arrays, rows, current[op][i], settings,
                              state=states[op][i], round_index=r)  # fmt: skip
                current[op][i], states[op][i] = result.dbn, result.state
                after = to_dict(result.dbn)
                found.append({"index": cand["index"], "before": befores[i], "after": after})
                decisions += 1
                if after == cand["after"]:
                    same += 1
                elif not first_difference:
                    first_difference = f"round {r} {op} candidate {i}"
            out["candidates"][op] = found
        rounds_out.append(out)
    last = rounds_out[-1]
    final = {op: {"dbn": last["candidates"][op][last["best"][op]]["after"]} for op in last["best"]}
    result_record = {
        "run": path.stem, "folder": folder, "mode": mode, "replay": True,
        "domain": record["domain"], "passengers": record.get("passengers"),
        "domain_config": config, "condition": record["condition"], "seed": record["seed"],
        "settings": {**record["settings"], "full_state": MODES[mode]},
        "rounds": rounds_out, "final": final, "stored_from": str(path),
    }  # fmt: skip
    target = OUT / mode / folder / f"{path.stem}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result_record))
    return {"run": f"{folder}/{path.stem}", "mode": mode, "decisions": decisions, "same": same,
            "first_difference": first_difference}  # fmt: skip


def job(args: tuple[Path, str]) -> dict[str, Any]:
    """One (run, mode); errors are reported in the row, not raised."""
    path, mode = args
    try:
        return replay(path, mode)
    except Exception as error:  # noqa: BLE001 - reported per run, the others go on
        return {"run": str(path), "mode": mode, "decisions": 0, "same": 0,
                "first_difference": f"error: {type(error).__name__}: {error}"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--folders", nargs="*", default=list(FOLDERS))
    parser.add_argument("--limit", type=int, default=None, help="first N runs only (a check)")
    args = parser.parse_args(argv)
    paths = [p for f in args.folders for p in sorted((DYNABS / f / "runs").glob("*.json"))]
    paths = paths[: args.limit] if args.limit else paths
    with run_log("dynabs_fullstate_replay", OUT, sys.argv[1:] if argv is None else argv):
        jobs = [(p, mode) for p in paths for mode in MODES]
        note(f"{len(paths)} runs, {len(jobs)} replays")
        with ProcessPoolExecutor(args.workers) as pool:
            rows = list(pool.map(job, jobs))
        with (OUT / "check.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        bad = [r for r in rows
               if r["mode"] == "on" and (r["same"] != r["decisions"] or r["first_difference"])]
        errors = [r for r in rows if r["first_difference"].startswith("error")]
        note(f"on-mode replays not equal to stored: {len(bad)}; errors: {len(errors)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
