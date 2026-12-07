"""Restricted answer-key comparisons (``reprel.data_driven.restricted``): options A and B."""

from __future__ import annotations

import numpy as np

from reprel.core.atoms import Atom
from reprel.core.state import State
from reprel.data_driven.restricted import (
    CONTEXT,
    ContextLifter,
    RestrictedLifter,
    both,
    extra_for,
    reachable,
    region,
    without_context,
)
from reprel.data_driven.rows import GroundStep
from reprel.data_driven.truth import derive_truth
from reprel.domains.office_adapter import OfficeAdapter
from reprel.dynabs.office import office_problem
from reprel.dynabs.rows import ground_digest
from tests.dynabs_helpers import switches_problem
from tests.synthetic_domains import SwitchesAdapter


def office_lifter(operator: str):  # type: ignore[no-untyped-def]
    problem = office_problem()
    return problem, problem.lifters(problem.node_sets())[operator]


def office_state(*extra: str) -> State:
    """An Office start state (agent somewhere free) with the given atoms added."""
    problem = office_problem()
    state = problem.domain.reset(np.random.default_rng(0))
    return state.with_atoms(add={Atom.parse(t) for t in extra}, remove=set())


def test_a_lifter_that_keeps_everything_gives_the_default_truth() -> None:
    problem = switches_problem()
    lifter = problem.lifters(problem.node_sets())["turn_on"]
    states = list(SwitchesAdapter(problem.domain).enumerate_states())  # type: ignore[arg-type]
    default = derive_truth(problem.domain, lifter, states, in_scope=True)
    wrapped = RestrictedLifter(lifter, lambda s, op: True)
    same = derive_truth(problem.domain, wrapped, states, in_scope=True)
    assert same == default
    assert wrapped.dropped == 0 and wrapped.kept > 0


def test_region_drops_delivered_items_in_office_pickup_and_deliver() -> None:
    problem, pickup = office_lifter("pickup")
    keep = region(problem.domain, extra_for("office", "pickup"))
    state = office_state("delivered(mail)")
    ops = {op.args[0]: op for op in pickup.instances(state, in_scope=True)}
    assert not keep(state, ops["mail"])  # not delivered(X) fails
    assert keep(state, ops["coffee"])
    _, deliver = office_lifter("deliver")
    keep_d = region(problem.domain, extra_for("office", "deliver"))
    held = office_state("with(mail)", "with(coffee)", "delivered(mail)")
    found = {op.args[0]: op for op in deliver.instances(held, in_scope=True)}
    assert not keep_d(held, found["mail"]) and keep_d(held, found["coffee"])


def test_region_without_extra_literals_only_drops_terminated_instances() -> None:
    problem, deliver = office_lifter("deliver")
    keep = region(problem.domain)
    held = office_state("with(mail)", "delivered(mail)")
    op = next(o for o in deliver.instances(held, in_scope=True) if o.args == ("mail",))
    assert not keep(held, op)  # deliver(mail) has terminated
    assert extra_for("taxi", "pickup") == ()


def test_reachable_keeps_only_recorded_pairs_and_both_needs_every_filter() -> None:
    problem, pickup = office_lifter("pickup")
    state = office_state()
    ops = pickup.instances(state, in_scope=True)
    recorded = {ground_digest(state, ops[0].args)}
    keep = reachable(recorded, ground_digest)
    assert keep(state, ops[0]) and not any(keep(state, op) for op in ops[1:])
    assert not both(keep, lambda s, op: False)(state, ops[0])


def test_the_office_enumerator_yields_delivered_items_without_with() -> None:
    # The reason option A matters in Office: the key's states include delivered items.
    problem = office_problem()
    states = OfficeAdapter(problem.domain).enumerate_states()  # type: ignore[arg-type]
    assert any(s.holds(Atom.parse("delivered(mail)")) and not s.holds(Atom.parse("with(mail)"))
               for s in states)  # fmt: skip


def test_context_lifter_adds_one_column_and_without_context_drops_it() -> None:
    problem, pickup = office_lifter("pickup")
    wrapped = ContextLifter(pickup, lambda state, op: "ctx")
    assert wrapped.columns == (*pickup.columns, CONTEXT)
    state = office_state()
    op = pickup.instances(state, in_scope=True)[0]
    tr = problem.domain.step(state, problem.domain.actions[0], np.random.default_rng(0))
    row = wrapped.lift(GroundStep(0, 0, state, problem.domain.actions[0], tr.next_state,
                                  tr.reward, tr.done), op)  # fmt: skip
    assert row.now[-1] == "ctx" and len(row.now) == len(pickup.columns) + 1
    assert without_context({"reward": [CONTEXT, "a"], "next:" + CONTEXT: ["a"]}) == {
        "reward": ["a"]}
