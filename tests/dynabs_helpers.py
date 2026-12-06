"""Shared fixtures of the dynabs tests: hand-made rows and the Switches toy domain."""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence

import numpy as np

from reprel.abstraction.dbn import DBN, make_dbn
from reprel.abstraction.nodes import NodeSet, build_node_sets
from reprel.agents.schedules import ConstantSchedule
from reprel.core.state import State
from reprel.data_driven.coded import CodedRows
from reprel.data_driven.coded_check import View
from reprel.data_driven.rows import GroundStep, LiftedRow, collect_random
from reprel.data_driven.synthetic import SWITCHES_HINTS
from reprel.dynabs.model import restrict
from reprel.dynabs.problem import Problem
from reprel.dynabs.replay import stored_nodes
from reprel.dynabs.rows import Hidden, LiftedActionRows, NodeLifter, out_of_scope, view_of
from reprel.execution.executor import ExecutorConfig
from tests.synthetic_domains import Noisy, Switches, SwitchesPlanner

ON, LOCKED, DUSTY = "on(S)", "locked(S)", "dusty(S)"
# The true DBN of ``turn_on`` over the variables in scope (see ``Switches.step``).
TRUE_SWITCHES: dict[str, list[str]] = {
    "reward": [ON, LOCKED, "action"],
    "terminated": [ON, LOCKED, "action"],
    ON: [ON, LOCKED, "action"],
    LOCKED: [LOCKED],
    DUSTY: [DUSTY, "action"],
}
# An empty state for hand-made rows: only the lifted values matter in those tests.
NOWHERE = State(frozenset(), frozenset())

# One hand-made row: (trajectory, values now, action, values next, reward, ending).
Spec = tuple[int, tuple[Hashable, ...], str, tuple[Hashable, ...], float, str]


def hand_rows(
    variables: Sequence[str],
    specs: Sequence[Spec],
    actions: Sequence[str] = ("a", "b"),
    hidden: Sequence[Hidden] | None = None,
) -> tuple[View, NodeSet]:
    """A view of hand-made rows and a stand-in node set over ``variables``.

    Rows get the step numbers 0, 1, 2, ... in the order given. ``hidden`` gives the
    out-of-scope part of each row's ground state; by default it is the same for all rows.
    """
    table = LiftedActionRows(tuple(variables), tuple(variables), tuple(actions))
    for step, (trajectory, now, action, nxt, reward, done) in enumerate(specs):
        ground = GroundStep(trajectory, step, NOWHERE, action, NOWHERE, reward, False)
        lifted = LiftedRow(trajectory, step, "op", ("x",), now, action, nxt, reward, done, ground)
        table.add(lifted, True, hidden[step] if hidden else ())
    view = view_of(table, table.arrays(), np.ones(len(table), dtype=bool), tuple(variables))
    return view, stored_nodes("op", variables)


def dbn_of(nodes: NodeSet, parents: Mapping[str, Sequence[str]]) -> DBN:
    """A DBN over ``nodes`` from a child -> parents map."""
    return make_dbn(nodes, parents)


def switches_executor(failing: bool = True) -> ExecutorConfig:
    """Intrinsic step cost of -1, as in the toy-domain experiments."""
    return ExecutorConfig(
        subtask_reward="intrinsic", step_cost=-1.0, fail_on_precondition_break=failing
    )


def switches_problem(noisy: bool = False) -> Problem:
    """The Switches toy domain (or its noisy variant) set up for the loop."""
    domain = Noisy() if noisy else Switches()
    return Problem(
        name="switches",
        domain=domain,
        planner=SwitchesPlanner(),
        hints=SWITCHES_HINTS,
        executor=switches_executor(),
        alpha=0.1,
        gamma=0.99,
        schedule=ConstantSchedule(0.3),
        eval_every=1000,
        eval_episodes=5,
        eval_epsilon=0.0,
    )


def switches_rows(n: int = 3000, seed: int = 0) -> tuple[CodedRows, View, NodeSet]:
    """Coded rows of ``turn_on`` from a random log, with the node set in scope."""
    problem = switches_problem()
    full = problem.node_sets()["turn_on"]
    lifter = problem.lifters({"turn_on": full})["turn_on"]
    assert isinstance(lifter, NodeLifter)
    rows = lifter.rows(collect_random(problem.domain, n, np.random.default_rng(seed)))
    table = LiftedActionRows(lifter.columns, lifter.own_columns, ())
    static = problem.domain.static_predicates
    spec = lifter.spec
    for row in rows:
        op = spec.instantiate(row.args)
        table.add(row, True, out_of_scope(row.step.state, op, static))
    view = view_of(table, table.arrays(), np.ones(len(table), dtype=bool), lifter.columns)
    return table, view, restrict(full)


def switches_nodes() -> NodeSet:
    """The node set in scope of ``turn_on``."""
    problem = switches_problem()
    return restrict(build_node_sets(problem.domain, problem.planner.operator_specs)["turn_on"])
