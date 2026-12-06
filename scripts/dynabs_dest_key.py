"""Answer key: does ``dest(P,Location)`` belong in the abstract state of Taxi ``pickup``?

THIS SCRIPT SETS STATE, through ``reprel.data_driven.exact`` (every legal state is listed
and stepped once), exactly as ``scripts/data_driven_e1_truth.py`` does. It is an answer key
only; nothing in the loop reads it. For the learner's setting (intrinsic reward, failure
rule on) it counts the true violating groups of kept sets with and without the destination.

    uv run python scripts/dynabs_dest_key.py [--out results/dynabs/stage0_hidden] \
        [--passengers 2 3]

Writes ``<out>/answer_key_dest.json``. Domain type: deterministic.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

# The answer-key script lies next to this one; running a script puts its folder on the path.
from data_driven_e1_truth import OPERATOR, P_AT, P_IN, STEP_COST, TAXI_AT, ControlLifter, make

from reprel.abstraction.nodes import build_node_sets
from reprel.data_driven.exact import build_table
from reprel.data_driven.taxi import taxi_hints
from reprel.domains.taxi_adapter import TaxiAdapter
from reprel.execution.subtask import SubtaskSemantics
from reprel.logging.runlog import _git_hash, note, run_log, traced

DEST, DELIVERED = "dest(P,Location)", "delivered(P)"
# The stored table's name of the summary variable of the earlier experiments (answer key
# only: it shows what the destination is being compared with).
ON_CELL = "others:on_agent_cell"
HAND = (TAXI_AT, P_AT, P_IN)
KEPT: dict[str, tuple[str, ...]] = {
    "hand": HAND,
    "hand + dest": (*HAND, DEST),
    "every node variable": (*HAND, DEST, DELIVERED),
    "hand + on_agent_cell": (*HAND, ON_CELL),
    "hand + on_agent_cell + dest": (*HAND, ON_CELL, DEST),
}


def shares(table: Any, kept: tuple[str, ...], violating: set[Any]) -> dict[str, Any]:
    """How much of the in-scope ground MDP lies in a violating group.

    The number of groups grows with any finer kept set, so it is also given as a share: of
    the in-scope entries (one per instance, ground state and action), and of the in-scope
    (instance, ground state) pairs that have at least one such entry.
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
        "entries_in_scope": int(scope.sum()),
        "entries_in_violating": int((scope & inside).sum()),
        "share_of_entries": round(float((scope & inside).sum() / scope.sum()), 5),
        "states_in_scope": len(states),
        "states_in_violating": len(hit),
        "share_of_states": round(len(hit) / len(states), 5),
    }


@traced
def key(passengers: int) -> dict[str, Any]:
    """True violating groups of every kept set, in scope, for one number of passengers."""
    domain, planner = make(passengers)
    spec = next(s for s in planner.operator_specs if s.name == OPERATOR)
    nodes = build_node_sets(domain, planner.operator_specs)[spec.name]
    semantics = SubtaskSemantics(
        reward="intrinsic", step_cost=STEP_COST, fail_on_precondition_break=True
    )
    lifter = ControlLifter(domain, spec, nodes, semantics, taxi_hints(), on_cell="required")
    table = build_table(domain, lifter, TaxiAdapter(domain).enumerate_states())
    sets = {}
    for name, kept in KEPT.items():
        count = table.count(kept)
        sets[name] = {
            "kept": list(kept), "groups": count.cells, "violating": len(count.violating),
            **shares(table, kept, set(count.violating)),
        }  # fmt: skip
        note(f"{passengers} passengers, {name}: {sets[name]}")
    return {"passengers": passengers, "sets": sets}


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run inside a run log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/dynabs/stage0_hidden")
    parser.add_argument("--passengers", type=int, nargs="+", default=[2, 3])
    args = parser.parse_args(argv)
    out = Path(args.out)
    with run_log("dynabs_dest_key", out, argv):
        records = [key(n) for n in args.passengers]
        name = "answer_key_dest_" + "_".join(map(str, args.passengers)) + ".json"
        (out / name).write_text(json.dumps({"git_hash": _git_hash(), "records": records}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
