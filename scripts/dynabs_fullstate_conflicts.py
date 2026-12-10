# ruff: noqa: E501
"""Conflicts left at every stage of every run, with ``full_state`` on (stored) and off (replay).

No training. For each run of ``results/dynabs/fullstate_replay/{on,off}`` and each operator,
every stage of the DBN viewer (initial, switch, after each iteration) is model-tested on the
stored log of the round it belongs to (the initial DBN and round r's DBNs on round r's log),
with the rows the run used. Each DBN is tested under both rules:

- ``pair`` (``full_state`` on): groups per status (unfixable in scope, open (tie), open
  (hidden), resolved);
- ``scope`` (``full_state`` off, the earlier rule): groups with a conflict of each status
  (explained, tie, unexplained; a group with conflicts of several statuses counts in each).

``groups`` is the number of (abstract state, action) groups whose rows disagree on any target
(with the run's ``min_support``); it does not depend on the rule. ``conflicts`` counts
(group, target).

Usage:
    PYTHONHASHSEED=0 uv run python scripts/dynabs_fullstate_conflicts.py [--workers 12]

Writes ``results/dynabs/fullstate_replay/conflicts/{on,off}/<folder>/<run>.json`` and
``conflicts/summary.md``.
"""

from __future__ import annotations

import argparse
import collections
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
from dynabs_fullstate_compare import setting_of

from reprel.dynabs.evaluate import model_test
from reprel.dynabs.rows import view_of
from reprel.dynabs.settings import Settings
from reprel.logging.runlog import note, run_log

OUT = Path("results/dynabs/fullstate_replay")
SETTING_NAMES = {f.name for f in dataclasses.fields(Settings)}


def stage_list(record: dict[str, Any], op: str) -> list[tuple[str, int, dict[str, Any]]]:
    """(label, round, DBN dict) in the order of the viewer's stages (``make_graphs.stages``)."""
    rounds = [rd for rd in record["rounds"] if rd.get("candidates")]
    first = rounds[0]
    seq = [("Initial", first.get("round", 0), first["trained_on"][op])]
    for i, rd in enumerate(rounds):
        r = rd.get("round", i)
        best = {c["index"]: c for c in rd["candidates"][op]}[rd["best"][op]]
        if best["before"] != rd["trained_on"][op]:
            seq.append((f"Iteration {i + 1}: switch", r, best["before"]))
        seq.append((f"Iteration {i + 1}", r, best["after"]))
    seq.append(("Final", seq[-1][1], record["final"][op]["dbn"]))
    return seq


def counts(view: Any, dbn: Any, settings: Settings) -> dict[str, Any]:
    m = settings.min_support
    pair = model_test(view, dbn, full_state=True, limit=settings.joint_search)
    scope = model_test(view, dbn, full_state=False, limit=settings.joint_search)
    groups = {(c.abstract_key, c.action) for c in scope.supported(m)}
    by_status: dict[str, int] = collections.Counter()
    for status in ("explained", "tie", "unexplained"):
        by_status[status] = len(scope.groups(m, (status,)))
    return {
        "groups": len(groups), "conflicts": len(scope.supported(m)),
        "pair": pair.group_counts(m), "pair_pairs": pair.pair_counts(m),
        "scope": dict(by_status),
    }  # fmt: skip


def job(path: Path) -> str:
    rec = json.loads(path.read_text())
    mode = path.relative_to(OUT).parts[0]
    stored = json.loads(Path(rec["stored_from"]).read_text())
    config = stored.get("domain_config") or {}
    if stored["domain"] == "office":
        os.environ["DYNABS_OFFICE"] = "random_items" if config.get("random_items") else "fixed"
    settings = Settings(**{k: v for k, v in stored["settings"].items() if k in SETTING_NAMES})
    problem = problem_of(stored["domain"], stored.get("passengers") or 1, stored["condition"])
    nodes = problem.node_sets()
    raw = Path(rec["stored_from"]).parent.parent / "raw" / Path(rec["stored_from"]).stem
    out: dict[str, Any] = {"run": rec["run"], "folder": rec["folder"], "mode": mode,
                           "setting": setting_of(stored), "condition": stored["condition"],
                           "seed": stored["seed"], "stages": {}}  # fmt: skip
    for op in rec["final"]:
        cache: dict[int, Any] = {}
        found = []
        for label, r, d in stage_list(rec, op):
            if r not in cache:
                table, arrays = _table(raw / f"round_{r}_{op}")
                rows = arrays["scope"] if settings.in_scope_only else np.ones(len(table), bool)
                cache = {r: view_of(table, arrays, rows, list(table.columns))}
            found.append({"label": label, "round": r, **counts(cache[r], rebuild(nodes[op], d), settings)})
        out["stages"][op] = found
    target = OUT / "conflicts" / mode / rec["folder"] / f"{rec['run']}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out))
    return str(target)


def summary() -> str:
    agg: dict[tuple, list] = collections.defaultdict(list)
    for p in sorted((OUT / "conflicts").glob("*/**/*.json")):
        d = json.loads(p.read_text())
        for op, st in d["stages"].items():
            # Initial and after each iteration (switch stages left out, so columns line up).
            agg[(d["folder"], d["setting"], d["condition"], op, d["mode"])].append(
                [x for x in st if x["label"] == "Initial" or x["label"].startswith("Iteration") and "switch" not in x["label"]] + [st[-1]])
    lines = [
        "# Conflicts left at each stage, `full_state` on (stored runs) and off (replay)",
        "",
        "Script: `scripts/dynabs_fullstate_conflicts.py`. Each stage's DBN is model-tested on the stored log of its round. "
        "Groups = (abstract state, action) whose rows disagree on any target (rule-independent). "
        "Pair rule (`full_state` on): unfixable / open (hidden) / open (tie). Earlier rule (off): groups with an unexplained / tie conflict. "
        "Means over runs. Off-mode stages after round 0 reuse the logs of the stored run (see the replay script).",
        "",
        "| experiment | setting | start | operator | rule run | runs | groups: initial → after iteration 1 → … | after last: unfixable / hidden / tie (pair rule) | after last: unexplained / tie / explained (earlier rule) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for (folder, setting, cond, op, mode), runs in sorted(agg.items()):
        n = len(runs)
        depth = max(len(s) for s in runs)
        seq = []
        for i in range(depth - 1):  # the last stage is Final
            vals = [s[i]["groups"] for s in runs if i < len(s) - 1]
            seq.append(f"{np.mean(vals):.1f}" + ("" if len(vals) == n else f" ({len(vals)})"))
        last = [s[-1] for s in runs]
        mean = lambda f, last=last: np.mean([f(x) for x in last])  # noqa: E731
        lines.append(
            f"| {folder} | {setting} | {cond} | {op} | {mode} | {n} | {' → '.join(seq)} | "
            f"{mean(lambda x: x['pair']['unfixable in scope']):.1f} / {mean(lambda x: x['pair']['open (hidden)']):.1f} / {mean(lambda x: x['pair']['open (tie)']):.1f} | "
            f"{mean(lambda x: x['scope']['unexplained']):.1f} / {mean(lambda x: x['scope']['tie']):.1f} / {mean(lambda x: x['scope']['explained']):.1f} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)
    paths = [p for mode in ("on", "off") for p in sorted((OUT / mode).glob("**/*.json"))]
    paths = paths[: args.limit] if args.limit else paths
    with run_log("dynabs_fullstate_conflicts", OUT / "conflicts", sys.argv[1:] if argv is None else argv):
        note(f"{len(paths)} replays")
        with ProcessPoolExecutor(args.workers) as pool:
            done = list(pool.map(job, paths))
        note(f"wrote {len(done)}")
        (OUT / "conflicts" / "summary.md").write_text(summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
