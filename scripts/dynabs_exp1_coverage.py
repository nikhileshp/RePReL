"""Experiment 1: what each round's log covered, and when each added edge first had evidence.

Per run, round and operator, from the stored rows (``<out>/raw/<run>/round_<r>_<op>``):

- learners trained in the round (one: the round trains on the best DBN only), steps,
  training episodes in the round;
- rows logged, rows in scope (the rows the update reads), trajectories (operator
  executions), distinct ground states and distinct (ground state, action) pairs in scope;
- for each edge the final candidate added in that round: the first step at which the
  round's rows held a one-suspect pair for it, under any DBN the round passed through
  before that change (edges of one decision share the DBN before the decision). Found by bisection over prefixes
  of the round's log; ``None`` when the full log holds no such pair under those DBNs (an edge-check
  addition, a several-suspects tie settled by data, or an LLM pick).

The stored step of an edge change is the end of the log (decisions are made on the whole
log under the edge check), so it cannot answer this; the bisection does.

Usage:
    PYTHONHASHSEED=0 uv run python scripts/dynabs_exp1_coverage.py \
        --out results/dynabs/exp1/llm/llama3.3-70b --conditions 1b [--settings taxi_p3]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from dynabs_exp1 import problem_of

from reprel.abstraction.dbn import DBN, make_dbn
from reprel.data_driven.coded import CodedRows
from reprel.data_driven.stored import load_rows
from reprel.dynabs.evaluate import model_test
from reprel.dynabs.ledger import SINGLE
from reprel.dynabs.model import restrict, without_edge
from reprel.dynabs.rows import LiftedActionRows, view_of
from reprel.logging.runlog import run_log

JOINT_SEARCH = 300


def first_true(points: Sequence[int], holds: Callable[[int], bool]) -> int | None:
    """The first point at which a monotone ``holds`` is true; ``None`` if it never is."""
    if not points or not holds(points[-1]):
        return None
    lo, hi = 0, len(points) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if holds(points[mid]):
            hi = mid
        else:
            lo = mid + 1
    return points[lo]


def _table(path: Path) -> tuple[LiftedActionRows, dict[str, np.ndarray]]:
    stored, arrays, extra = load_rows(path)
    values = {tuple(tuple(a) for a in part) if not isinstance(part, tuple) else part: i
              for i, part in enumerate(extra["hidden_values"])}  # fmt: skip
    fields = {f.name: getattr(stored, f.name) for f in dataclasses.fields(CodedRows)}
    table = LiftedActionRows(**fields, hidden=arrays["hidden"].tolist(), hidden_values=values)
    return table, arrays


def _has_single(view: Any, dbn: DBN, parent: str, target: str) -> bool:
    ledger = model_test(view, dbn, full_state=True, limit=JOINT_SEARCH)
    return any(e.kind == SINGLE and e.target == target and e.variables == (parent,)
               and e.support >= 1 for e in ledger.evidence)  # fmt: skip


def _apply(dbn: DBN, change: dict[str, Any]) -> DBN:
    parent, target = change["parent"], change["target"]
    if change["action"] == "remove":
        return without_edge(dbn, parent, target)
    if change["action"] == "replace":
        dbn = without_edge(dbn, change["replaced"], target)
    return dbn.with_edges([(parent, target)])


def of_run(record: dict[str, Any], out: Path) -> list[dict[str, Any]]:
    """One entry per round and operator (see the module text)."""
    problem = problem_of(record["domain"], record["passengers"] or 1, record["condition"])
    nodes = {op: restrict(n) for op, n in problem.node_sets().items()}
    best = record["rounds"][-1]["best"]
    found = []
    for op, index in best.items():
        candidate = record["candidates"][op][index]
        if record["condition"] == "1g":
            parents: dict[str, list[str]] = {}
        else:
            start = (out / "starts" / record["domain"] / f"g{record['seed'] % 3}" / op
                     / f"candidate_{index}.json")  # fmt: skip
            parents = json.loads(start.read_text())["parents"]
        dbn = make_dbn(nodes[op], parents)
        for r, round_record in enumerate(record["rounds"]):
            table, arrays = _table(out / "raw" / record["run"] / f"round_{r}_{op}")
            scope = arrays["scope"]
            steps = np.unique(arrays["step"][scope])
            pairs = {(int(g), int(a)) for g, a in zip(arrays["ground"][scope],
                                                     arrays["action"][scope], strict=True)}
            edges = []
            # The DBNs the round passed through; several edges can come from one decision,
            # so each edge is tested under every DBN before it and the earliest step kept.
            passed = [dbn]
            for change in [c for c in candidate["changes"] if c["round"] == r]:
                first = None
                if change["action"] in ("add", "replace"):
                    for d in passed:
                        def holds(n: int, d: DBN = d, c: dict[str, Any] = change) -> bool:
                            view = view_of(table, arrays, scope & (arrays["step"] < n),
                                           table.columns)  # fmt: skip
                            return _has_single(view, d, c["parent"], c["target"])

                        found_at = first_true([int(s) + 1 for s in steps], holds)
                        if found_at is not None and (first is None or found_at - 1 < first):
                            first = found_at - 1
                edges.append({"edge": f"{change['parent']} -> {change['target']}",
                              "action": change["action"], "basis": change["basis"],
                              "first_one_suspect_step": first})  # fmt: skip
                dbn = _apply(dbn, change)
                passed.append(dbn)
            found.append({
                "run": record["run"], "operator": op, "round": r, "learners": 1,
                "steps": int(round_record["steps"]),
                "training_episodes": round_record["evaluations"][-1]["episodes"],
                "rows": int(len(scope)), "rows_in_scope": int(scope.sum()),
                "trajectories": int(len(np.unique(arrays["trajectory"]))),
                "ground_states": int(len(np.unique(arrays["ground"][scope]))),
                "ground_state_action_pairs": len(pairs), "edges": edges,
            })  # fmt: skip
    return found


def lines_of(entries: list[dict[str, Any]]) -> list[str]:
    """A table per entry list, then the edges."""
    lines = ["| run | operator | round | learners | steps | training episodes | rows | in scope | "
             "trajectories | ground states | (ground state, action) | edges added: first "
             "one-suspect step |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for e in entries:
        edges = "; ".join(f"{x['edge']} ({x['basis']}): {x['first_one_suspect_step']}"
                          for x in e["edges"] if x["action"] != "remove") or "-"  # fmt: skip
        lines.append(f"| {e['run']} | {e['operator']} | {e['round']} | {e['learners']} | "
                     f"{e['steps']} | {e['training_episodes']} | {e['rows']} | {e['rows_in_scope']} "
                     f"| {e['trajectories']} | {e['ground_states']} | "
                     f"{e['ground_state_action_pairs']} | {edges} |")  # fmt: skip
    return lines


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and write ``<out>/coverage_<conditions>.json|.md``."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--conditions", nargs="+", required=True)
    parser.add_argument("--settings", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    args = parser.parse_args(argv)
    out = Path(args.out)
    name = "coverage_" + "_".join(args.conditions)
    with run_log("dynabs_exp1_coverage", out, sys.argv[1:] if argv is None else argv):
        entries = []
        for path in sorted((out / "runs").glob("*.json")):
            record = json.loads(path.read_text())
            domain = record["domain"]
            setting = f"taxi_p{record['passengers']}" if domain == "taxi" else domain
            if record["condition"] not in args.conditions:
                continue
            if args.settings and setting not in args.settings:
                continue
            if args.seeds and record["seed"] not in args.seeds:
                continue
            entries += of_run(record, out)
        (out / f"{name}.json").write_text(json.dumps(entries, indent=1))
        (out / f"{name}.md").write_text("\n".join(lines_of(entries)) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
