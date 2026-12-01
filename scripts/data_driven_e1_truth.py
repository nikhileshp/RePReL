"""Answer key of experiment E1 (Taxi, ``pickup``), made before any log is collected.

THIS SCRIPT SETS STATE, through ``reprel.data_driven.exact`` (every legal state is listed
and stepped once). It is the answer key only. Two parts, per number of passengers:

1. Step 0. Which states can a log from ``reset`` visit? A search from every start state by
   stepping only, compared with the legal in-scope states the exact check lists.
2. The true violating cells of several kept sets, in scope and over all reachable states,
   for each subtask setting, with the column ``others:on_agent_cell`` under both rules.

    uv run python scripts/data_driven_e1_truth.py [--out results/data_driven/e1/truth] \
        [--passengers 2 3] [--workers 8]

Writes ``<out>/truth.json``.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import time
from pathlib import Path
from typing import Any

from reprel.abstraction.nodes import build_node_sets
from reprel.core.state import State
from reprel.data_driven.exact import CachedLifter, Witness, build_table
from reprel.data_driven.reach import check_reset_states, reachable, taxi_reset_states
from reprel.data_driven.rows import OTHERS_COUNT, OTHERS_ON_CELL, OTHERS_REQUIRED
from reprel.data_driven.taxi import OTHERS_IN_TAXI, TaxiControlLifter, taxi_hints
from reprel.domains.taxi import TaxiDomain
from reprel.domains.taxi_adapter import TaxiAdapter
from reprel.domains.taxi_planning import make_taxi_planner
from reprel.execution.subtask import SubtaskSemantics
from reprel.logging.runlog import _git_hash, note, run_log, traced

LAYOUT = "eight"
TERMINAL_REWARD = 11.0
STEP_COST = -0.1
OPERATOR = "pickup"
TAXI_AT, P_AT, P_IN = "at(taxi,Location)", "at(P,Location)", "in(P,taxi)"
# Kept sets that are counted. The first two are the hand-written candidates.
KEPT: dict[str, tuple[str, ...]] = {
    "hand (taxi.yaml)": (TAXI_AT, P_AT, P_IN),
    "hand (pickup.json)": (TAXI_AT, P_AT),
    "at(P) masked": (TAXI_AT, P_IN),
    "hand + on_agent_cell": (TAXI_AT, P_AT, P_IN, OTHERS_ON_CELL),
    "hand + on_agent_cell + required": (TAXI_AT, P_AT, P_IN, OTHERS_ON_CELL, OTHERS_REQUIRED),
    "hand + all three summary columns": (
        TAXI_AT, P_AT, P_IN, OTHERS_REQUIRED, OTHERS_ON_CELL, OTHERS_COUNT,
    ),
    # A column outside the three fixed ones, for the control of the out-of-scope table.
    "hand + others:in_taxi": (TAXI_AT, P_AT, P_IN, OTHERS_IN_TAXI),
}  # fmt: skip
# The episode cap of the short logs of source (a).
SHORT_CAP = 50
# Draws from ``reset`` used to compare the listed start states with the real ones.
RESET_DRAWS = 400_000
Task = tuple[int, str, bool, str]


class ControlLifter(CachedLifter, TaxiControlLifter):
    """The cached lifter with the extra control column."""


def make(passengers: int) -> tuple[TaxiDomain, Any]:
    """The Taxi domain of E1 and its planner."""
    domain = TaxiDomain(
        num_passengers=passengers, layout=LAYOUT, max_steps=1000, distinct_pickups=True
    )
    return domain, make_taxi_planner(terminal_reward=TERMINAL_REWARD)


def show(state: State) -> list[str]:
    """The non-static atoms of a state, as sorted text."""
    return sorted(str(a) for a in state.atoms if a.pred != "wall")


def witness_data(w: Witness) -> dict[str, Any]:
    """A witness step as plain data."""
    return {
        "instance": f"{OPERATOR}({','.join(w.args)})", "state": show(w.state),
        "in_scope": w.in_scope, "reward": w.reward, "done": w.done, "next": repr(w.next_values),
    }  # fmt: skip


def step_zero(passengers: int) -> dict[str, Any]:
    """Step 0 for one number of passengers (see the module docstring)."""
    domain, planner = make(passengers)
    starts = taxi_reset_states(domain)
    not_listed, never_drawn = check_reset_states(domain, starts, RESET_DRAWS, seed=0)
    depth = reachable(domain, starts)
    legal = set(TaxiAdapter(domain).enumerate_states())
    spec = next(s for s in planner.operator_specs if s.name == OPERATOR)
    nodes = build_node_sets(domain, planner.operator_specs)[spec.name]
    lifter = CachedLifter(domain, spec, nodes, SubtaskSemantics(), taxi_hints())
    # (state, instance) pairs in which the precondition holds.
    pairs = [(s, op.args) for s in legal for op in lifter.instances(s, in_scope=True)]
    missing = [(s, args) for s, args in pairs if s not in depth]
    depths = [depth[s] for s, _ in pairs if s in depth]
    return {
        "passengers": passengers, "reset_states": len(starts), "reset_draws": RESET_DRAWS,
        "drawn_not_listed": not_listed, "listed_never_drawn": never_drawn,
        "reached_states": len(depth), "legal_states": len(legal),
        "reached_not_legal": sum(s not in legal for s in depth),
        "legal_not_reached": sum(s not in depth for s in legal),
        "in_scope_pairs": len(pairs), "in_scope_pairs_not_reached": len(missing),
        "example_not_reached": [
            {"instance": f"{OPERATOR}({','.join(a)})", "state": show(s)} for s, a in missing[:3]
        ],
        "max_depth_in_scope": max(depths), "in_scope_deeper_than_50": sum(d > 50 for d in depths),
        "in_scope_deeper_than_1000": sum(d > 1000 for d in depths),
    }  # fmt: skip


def exact(task: Task) -> dict[str, Any]:
    """Violating cells of every kept set for one setting."""
    passengers, reward, failing, on_cell = task
    started = time.monotonic()
    domain, planner = make(passengers)
    spec = next(s for s in planner.operator_specs if s.name == OPERATOR)
    nodes = build_node_sets(domain, planner.operator_specs)[spec.name]
    semantics = SubtaskSemantics(
        reward=reward, step_cost=STEP_COST, fail_on_precondition_break=failing
    )
    lifter = ControlLifter(domain, spec, nodes, semantics, taxi_hints(), on_cell=on_cell)
    table = build_table(domain, lifter, TaxiAdapter(domain).enumerate_states())
    reached = reachable(domain, taxi_reset_states(domain))
    from_reset = table.entries_of(lambda s: s in reached)
    # States at most SHORT_CAP steps from a start state: what a log with that cap can visit.
    near = table.entries_of(lambda s: reached.get(s, SHORT_CAP + 1) <= SHORT_CAP - 1)
    everything = table.in_scope | ~table.in_scope
    sets: dict[str, Any] = {}
    for name, kept in KEPT.items():
        scope = table.count(kept)
        all_reachable = table.count(kept, everything)
        scope_reset = table.count(kept, table.in_scope & from_reset)
        all_reset = table.count(kept, from_reset)
        scope_near = table.count(kept, table.in_scope & near)
        per_instance = {}
        for args in sorted({a for _, a in table.states}):
            mine = table.entries_of(lambda s: True) & _of_instance(table, args)
            count = table.count(kept, table.in_scope & mine)
            per_instance[",".join(args)] = [count.cells, len(count.violating)]
        sets[name] = {
            "kept": list(kept), "cells": scope.cells, "violating": len(scope.violating),
            "cells_all_reachable": all_reachable.cells,
            "violating_all_reachable": len(all_reachable.violating),
            "violating_from_reset": len(scope_reset.violating),
            "violating_all_reachable_from_reset": len(all_reset.violating),
            "violating_within_short_cap": len(scope_near.violating),
            "in_scope_entries_beyond_short_cap": int((table.in_scope & ~near).sum()),
            "per_instance": per_instance,
            "violating_cells": sorted(repr(c) for c in scope.violating),
            "violating_cells_all_reachable": sorted(repr(c) for c in all_reachable.violating),
            "examples": [
                {"cell": repr(c), "a": witness_data(a), "b": witness_data(b)}
                for c, (a, b) in list(all_reachable.violating.items())[:3]
            ],
        }  # fmt: skip
    return {
        "passengers": passengers, "reward": reward, "failure": failing, "on_cell": on_cell,
        "columns": list(table.columns), "entries": int(len(table.now)),
        "pairs_in_scope": int(table.in_scope.sum()) // len(table.actions),
        "pairs_all_reachable": len(table.states), "sets": sets,
        "seconds": round(time.monotonic() - started, 1),
    }  # fmt: skip


def _of_instance(table: Any, args: tuple[str, ...]) -> Any:
    """Boolean array over the entries: the entry belongs to the instance ``args``."""
    import numpy as np

    mine = np.array([a == args for _, a in table.states], dtype=bool)
    return mine[table.state]


@traced
def run(out: Path, passengers: list[int], workers: int) -> int:
    """Both parts for every number of passengers."""
    tasks: list[Task] = [
        (n, reward, failing, on_cell)
        for n in passengers
        # The environment reward is only needed for the table of the four settings (2).
        for reward in (("env", "intrinsic") if n == 2 else ("intrinsic",))
        for failing in (False, True)
        for on_cell in ("any", "required")
    ]
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        zero = pool.map_async(step_zero, passengers)
        records = pool.map(exact, tasks, chunksize=1)
        steps = zero.get()
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "git_hash": _git_hash(), "layout": LAYOUT, "distinct_pickups": True,
        "terminal_reward": TERMINAL_REWARD, "step_cost": STEP_COST, "operator": OPERATOR,
        "command": "uv run python scripts/data_driven_e1_truth.py",
        "step_zero": steps, "exact": records,
    }  # fmt: skip
    (out / "truth.json").write_text(json.dumps(payload, indent=1))
    note(f"wrote {out / 'truth.json'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run inside a run log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/data_driven/e1/truth")
    parser.add_argument("--passengers", type=int, nargs="*", default=[2, 3])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    with run_log("data_driven_e1_truth", args.out, argv):
        return run(Path(args.out), args.passengers, args.workers)


if __name__ == "__main__":
    raise SystemExit(main())
