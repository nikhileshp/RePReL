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

With ``--stored-p3`` nothing is enumerated: the 3-passenger Taxi key of ``pickup`` is
taken from the stored key of the earlier experiment (``results/data_driven/e1/truth``),
which holds the violating groups of one kept set. The file is marked ``partial``: it has
no true parents, so edges cannot be marked against it.
"""

from __future__ import annotations

import argparse
import ast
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
from reprel.domains.boxworld_adapter import BoxWorldAdapter
from reprel.domains.office_adapter import OfficeAdapter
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
    if problem.name == "office":
        return OfficeAdapter(problem.domain).enumerate_states()  # type: ignore[arg-type]
    if problem.name == "boxworld":
        return BoxWorldAdapter(problem.domain).enumerate_states()  # type: ignore[arg-type]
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
    # Distinct (abstract state, action) among the in-scope entries: what a log of in-scope
    # rows can show at most.
    groups = {
        (tuple(table.values[now][i] for i in positions), action)
        for now, action in zip(table.now[scope].tolist(), table.action[scope].tolist(), strict=True)
    }
    return {
        "groups_in_scope": len(groups),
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
    # Office World and Box World have no hand-written DBN: no file edges, no file kept set.
    dbn = (FileGenerator(problem.dbn_dir, node_sets).propose(operator)[0]
           if problem.dbn_dir is not None else None)  # fmt: skip
    variables = set(lifter.columns)
    file_edges = sorted(
        (parent, target)
        for target in (dbn.parents if dbn is not None else {})
        for parent in state_parents(dbn, target)
        if parent in variables
    )
    needed = [(p, t) for p, t in file_edges if p in parents.get(key_target(t), ())]
    table = with_lifted_actions(build_table(problem.domain, lifter, all_states(problem)), lifter)
    wanted = ({tuple(c for c in lifter.columns if c in unroll(dbn))} if dbn is not None
              else set())  # fmt: skip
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
        "file_kept": sorted(unroll(dbn)) if dbn is not None else None,
        "file_edges": [list(e) for e in file_edges],
        "file_edges_needed": [list(e) for e in needed],
        "entries": len(table.now),
        "kept_sets": sets,
    }


STORED_TRUTH = Path("results/data_driven/e1/truth/truth.json")
# The kept set of the stored key, and the one of the file's DBN of ``pickup``. In scope
# (the passenger waits) ``in(P,taxi)`` is always false, so the groups of the two sets are
# the same groups, named with and without that constant third part.
STORED_KEPT = ["at(taxi,Location)", "at(P,Location)", "in(P,taxi)"]
PICKUP_KEPT = ["at(taxi,Location)", "at(P,Location)"]


@traced
def stored_p3_key(out: Path) -> Path:
    """Write the partial 3-passenger key from the stored key (nothing is computed)."""
    truth = json.loads(STORED_TRUTH.read_text())
    problem = make_problem("taxi", 3)
    settings = problem.executor
    # The entry with the learner's reward, failure rule and reading of the precondition.
    (entry,) = [
        e for e in truth["exact"]
        if e["passengers"] == 3 and e["reward"] == settings.subtask_reward
        and e["failure"] == settings.fail_on_precondition_break and e["on_cell"] == "required"
    ]  # fmt: skip
    same_task = (truth["layout"], truth["terminal_reward"], truth["step_cost"]) == (
        "eight", 11.0, settings.step_cost,
    )  # fmt: skip
    hand = entry["sets"]["hand (taxi.yaml)"]
    if not same_task or hand["kept"] != STORED_KEPT:
        raise ValueError(f"{STORED_TRUTH} is not the key of this task and kept set")
    groups = []
    for name in hand["violating_cells"]:
        values, action = ast.literal_eval(name)
        if values[2] != ():
            raise ValueError(f"{name}: in(P,taxi) is not false, the two kept sets differ here")
        groups.append(repr((values[:2], action)))
    columns = list(problem.lifters(problem.node_sets())["pickup"].columns)
    if len(set(groups)) != hand["violating"] or columns[:2] != PICKUP_KEPT:
        raise ValueError(f"{STORED_TRUTH}: the violating pairs or the variables do not fit")
    path = out / "keys" / "taxi_p3.json"
    if path.exists() and not json.loads(path.read_text()).get("partial"):
        raise ValueError(f"{path} holds a full simulator check; it is not replaced")
    record = {
        "setting": "taxi_p3", "partial": True, "git_hash": _git_hash(),
        "source": str(STORED_TRUTH), "source_git_hash": truth["git_hash"],
        "operators": {"pickup": {
            "partial": True, "variables": columns, "true_parents": None,
            "file_edges_needed": None, "entries": entry["entries"],
            "kept_sets": [{
                "kept": PICKUP_KEPT, "groups": hand["cells"], "violating": hand["violating"],
                "violating_groups": sorted(groups), "groups_in_scope": hand["cells"],
                "ground_states_in_scope": entry["pairs_in_scope"],
                "ground_states_in_violating": None, "share_of_ground_states": None,
            }],
        }},
    }  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1))
    return path


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run inside a run log."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--domain", choices=DOMAINS, default="taxi")
    parser.add_argument("--stored-p3", action="store_true", help="partial key from the store")
    parser.add_argument("--passengers", type=int, default=1)
    parser.add_argument("--out", default="results/dynabs/exp1")
    args = parser.parse_args(argv)
    out = Path(args.out)
    setting = setting_name(args.domain, args.passengers)
    with run_log("dynabs_exp1_key", out, sys.argv[1:] if argv is None else argv):
        if args.stored_p3:
            note(f"wrote {stored_p3_key(out)}")
            return 0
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
