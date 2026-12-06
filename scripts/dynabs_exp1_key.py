"""Answer key of Experiment 1 for one domain setting. Never used in a decision.

THIS SCRIPT SETS STATE: it lists every state of the domain and steps the simulator from
each one (``reprel.data_driven.truth`` and ``reprel.data_driven.exact``). The loop never
does this; the key only says afterwards what the right answer was.

Per operator, over the node variables in scope:

- the true parents of the reward, the ending and every variable's next value
  (``derive_truth``; a variable is a parent if changing it alone changes the outcome);
- which edges of the file's starting DBN the key marks as needed (condition 1e takes each
  of these away in turn);
- for the kept set of the file's DBN and for every final kept set found in the stored
  runs of this setting: the groups, the violating groups (with their names) and the share
  of in-scope ground states that lie in a violating group.

Usage (one setting per process; the 3-passenger Taxi key needs several GB):
    PYTHONHASHSEED=0 uv run python scripts/dynabs_exp1_key.py --domain taxi --passengers 1 \
        [--out results/dynabs/exp1]

Writes ``<out>/keys/<setting>.json``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
from dynabs_problems import DOMAINS, make_problem, setting_name

from reprel.core.state import State
from reprel.data_driven.exact import ExactTable, build_table
from reprel.data_driven.instrument import DONE, NEXT, REWARD
from reprel.data_driven.truth import derive_truth
from reprel.domains.taxi_adapter import TaxiAdapter
from reprel.dynabs.generate import FileGenerator
from reprel.dynabs.model import state_parents
from reprel.dynabs.problem import Problem
from reprel.dynabs.unroll import unroll
from reprel.logging.runlog import _git_hash, note, run_log, traced
from tests.synthetic_domains import GrabberAdapter, SwitchesAdapter


def all_states(problem: Problem) -> Iterable[State]:
    """Every legal state of the problem's domain."""
    if problem.name == "taxi":
        return TaxiAdapter(problem.domain).enumerate_states()  # type: ignore[arg-type]
    if problem.name == "switches":
        return SwitchesAdapter(problem.domain).enumerate_states()  # type: ignore[arg-type]
    return GrabberAdapter(problem.domain).enumerate_states()  # type: ignore[arg-type]


def key_target(target: str) -> str:
    """The answer key's name of a DBN target."""
    if target == "reward":
        return REWARD
    return DONE if target == "terminated" else NEXT + target


def shares(table: ExactTable, kept: tuple[str, ...], violating: set[Any]) -> dict[str, Any]:
    """How much of the in-scope ground MDP lies in a violating group.

    A ground state is an (instance, state) pair with at least one in-scope entry.
    """
    positions = [table.columns.index(c) for c in kept]
    inside = np.array(
        [
            (tuple(table.values[now][i] for i in positions), table.actions[action]) in violating
            for now, action in zip(table.now.tolist(), table.action.tolist(), strict=True)
        ]
    )
    scope = table.in_scope
    states = np.unique(table.state[scope])
    hit = np.unique(table.state[scope & inside])
    return {
        "ground_states_in_scope": len(states),
        "ground_states_in_violating": len(hit),
        "share_of_ground_states": round(len(hit) / len(states), 5) if len(states) else None,
    }


def with_lifted_actions(table: ExactTable, lifter: Any) -> ExactTable:
    """The table with its actions written as the rows of the loop write them.

    ``build_table`` codes the ground action. In a domain whose actions name an object
    (``flip_s1`` in Switches) the rows of the loop name the role instead, so that the
    instances of an operator share their groups. The same is done here.
    """
    names = [name for name, _ in lifter.spec.params]
    codes: dict[str, int] = {}
    lifted = np.empty(len(table.action), dtype=np.int64)
    pairs = zip(table.action.tolist(), table.state.tolist(), strict=True)
    for i, (action, state) in enumerate(pairs):
        roles = dict(zip(table.states[state][1], names, strict=True))
        name = lifter.hints.lift_action(table.actions[action], roles)
        lifted[i] = codes.setdefault(name, len(codes))
    return dataclasses.replace(table, actions=tuple(codes), action=lifted)


def kept_sets_of_runs(out: Path, setting: str, operator: str) -> set[tuple[str, ...]]:
    """Every kept set an operator ends or starts a round with in the stored runs."""
    found: set[tuple[str, ...]] = set()
    for path in sorted((out / "runs").glob(f"*_{setting}_*.json")):
        record = json.loads(path.read_text())
        for candidate in record["candidates"].get(operator, []):
            found.add(tuple(candidate["kept"]))
        for rnd in record["rounds"]:
            for candidate in rnd["candidates"].get(operator, []):
                found.add(tuple(candidate["ledger"]["kept"]))
    return found


@traced
def operator_key(problem: Problem, operator: str, out: Path, setting: str) -> dict[str, Any]:
    """The answer key of one operator."""
    node_sets = problem.node_sets()
    lifter = problem.lifters(node_sets)[operator]
    truth = derive_truth(problem.domain, lifter, all_states(problem), in_scope=True)
    parents = {target: sorted(found) for target, found in truth.extended().items()}
    assert problem.dbn_dir is not None
    (dbn,) = FileGenerator(problem.dbn_dir, node_sets).propose(operator)
    variables = set(lifter.columns)
    file_edges = sorted(
        (parent, target)
        for target in dbn.parents
        for parent in state_parents(dbn, target)
        if parent in variables
    )
    needed = [(p, t) for p, t in file_edges if p in parents.get(key_target(t), ())]
    table = with_lifted_actions(build_table(problem.domain, lifter, all_states(problem)), lifter)
    wanted = {tuple(c for c in lifter.columns if c in unroll(dbn))}
    wanted |= {tuple(c for c in lifter.columns if c in kept) for kept in
               kept_sets_of_runs(out, setting, operator)}  # fmt: skip
    wanted.add(tuple(lifter.columns))
    sets = []
    for kept in sorted(wanted):
        count = table.count(kept)
        sets.append(
            {"kept": list(kept), "groups": count.cells, "violating": len(count.violating),
             "violating_groups": sorted(repr(cell) for cell in count.violating),
             **shares(table, kept, set(count.violating))}
        )  # fmt: skip
    note(f"{operator}: {len(needed)} needed of {len(file_edges)} file edges; {len(sets)} kept sets")
    return {
        "variables": list(lifter.columns),
        "true_parents": parents,
        "not_a_function_of_the_variables": sorted(truth.not_a_function),
        "constant": sorted(truth.constant),
        "never_alone": sorted(truth.never_alone),
        "file_kept": sorted(unroll(dbn)),
        "file_edges": [list(e) for e in file_edges],
        "file_edges_needed": [list(e) for e in needed],
        "entries": len(table.now),
        "kept_sets": sets,
    }


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run inside a run log."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--domain", choices=DOMAINS, required=True)
    parser.add_argument("--passengers", type=int, default=1)
    parser.add_argument("--out", default="results/dynabs/exp1")
    args = parser.parse_args(argv)
    out = Path(args.out)
    setting = setting_name(args.domain, args.passengers)
    with run_log("dynabs_exp1_key", out, sys.argv[1:] if argv is None else argv):
        problem = make_problem(args.domain, args.passengers)
        began = time.monotonic()
        operators = {op: operator_key(problem, op, out, setting) for op in problem.operators}
        record = {"setting": setting, "git_hash": _git_hash(), "operators": operators,
                  "seconds": round(time.monotonic() - began, 1)}  # fmt: skip
        path = out / "keys" / f"{setting}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=1))
        note(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
