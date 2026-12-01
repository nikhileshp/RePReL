"""Tests of the E1 answer key: the column rule, the exact cells and the search from reset."""

from __future__ import annotations

import numpy as np

from reprel.abstraction.nodes import build_node_sets
from reprel.data_driven.exact import CachedLifter, build_table
from reprel.data_driven.reach import check_reset_states, reachable, taxi_reset_states
from reprel.data_driven.rows import OTHERS_ON_CELL, Lifter, collect_random
from reprel.data_driven.synthetic import grabber_hints
from reprel.data_driven.taxi import taxi_hints
from reprel.domains.taxi import TaxiDomain
from reprel.domains.taxi_adapter import TaxiAdapter
from reprel.domains.taxi_planning import make_taxi_planner
from reprel.execution.subtask import SubtaskSemantics
from tests.synthetic_domains import Grabber, GrabberPlanner

HAND = ("at(taxi,Location)", "at(P,Location)", "in(P,taxi)")


def taxi_table(layout: str, passengers: int, failing: bool, on_cell: str):  # type: ignore[no-untyped-def]
    """The exact table of ``pickup`` under the intrinsic reward."""
    domain = TaxiDomain(num_passengers=passengers, layout=layout, distinct_pickups=True)
    planner = make_taxi_planner(terminal_reward=11.0)
    spec = next(s for s in planner.operator_specs if s.name == "pickup")
    nodes = build_node_sets(domain, planner.operator_specs)[spec.name]
    semantics = SubtaskSemantics(reward="intrinsic", fail_on_precondition_break=failing)
    lifter = CachedLifter(domain, spec, nodes, semantics, taxi_hints(), on_cell=on_cell)
    return domain, build_table(domain, lifter, TaxiAdapter(domain).enumerate_states())


def test_exact_cells_match_the_existing_exact_check() -> None:
    """Two passengers on ``eight``: 12 of 1320 with failure on, 0 in scope and 4 over all
    reachable states with failure off (``results/taxi_ground/README.md``)."""
    _, on = taxi_table("eight", 2, True, "any")
    count = on.count(HAND)
    assert (count.cells, len(count.violating)) == (1320, 12)
    assert all(action == "pickup" for _, action in count.violating)
    _, off = taxi_table("eight", 2, False, "any")
    assert len(off.count(HAND).violating) == 0
    assert len(off.count(HAND, np.ones(len(off.now), dtype=bool)).violating) == 4


def test_a_violating_cell_comes_with_two_different_outcomes() -> None:
    """The two witness steps of a violating cell differ in reward, ending or next values."""
    _, table = taxi_table("five", 2, True, "any")
    for a, b in table.count(HAND).violating.values():
        assert (a.reward, a.done, a.next_values) != (b.reward, b.done, b.next_values)


def test_on_cell_rules_differ_only_when_an_other_is_not_in_the_required_state() -> None:
    """Grabber ``put``: the held item is the only one in the required state, so the
    ``required`` rule is always false; ``get`` with distinct items: the two rules agree."""
    domain, planner = Grabber(n_items=3, distinct=True), GrabberPlanner()
    steps = collect_random(domain, 2000, np.random.default_rng(0))
    nodes = build_node_sets(domain, planner.operator_specs)
    for spec in planner.operator_specs:
        args = (domain, spec, nodes[spec.name], SubtaskSemantics(reward="intrinsic"))
        new = Lifter(*args, grabber_hints(), on_cell="required")
        old = Lifter(*args, grabber_hints(), on_cell="any")
        position = new.columns.index(OTHERS_ON_CELL)
        pairs = [
            (a.now[position], b.now[position])
            for a, b in zip(new.rows(steps), old.rows(steps), strict=True)
        ]
        assert pairs
        if spec.name == "put":
            assert not any(a for a, _ in pairs) and any(b for _, b in pairs)
        else:
            assert all(a == b for a, b in pairs)


def test_reset_states_are_the_states_reset_returns() -> None:
    """The listed start states of Taxi equal the states drawn from ``reset``."""
    for distinct in (True, False):
        domain = TaxiDomain(num_passengers=2, layout="five", distinct_pickups=distinct)
        assert check_reset_states(domain, taxi_reset_states(domain), 60_000, seed=0) == (0, 0)


def test_search_from_reset_reaches_only_legal_states_and_every_in_scope_one() -> None:
    """Two passengers on ``five``: every reached state is legal, every state in which a
    ``pickup`` instance is applicable is reached."""
    domain, table = taxi_table("five", 2, True, "any")
    depth = reachable(domain, taxi_reset_states(domain))
    adapter = TaxiAdapter(domain)
    assert all(adapter.is_valid(s) for s in depth)
    assert all(s in depth for s, _ in table.states)


def test_control_column_says_whether_another_passenger_rides() -> None:
    """``others:in_taxi`` is true exactly when a passenger other than P is in the taxi."""
    from reprel.core.atoms import Atom
    from reprel.data_driven.taxi import OTHERS_IN_TAXI, TaxiControlLifter

    domain = TaxiDomain(num_passengers=2, layout="five", distinct_pickups=True)
    planner = make_taxi_planner(terminal_reward=11.0)
    spec = next(s for s in planner.operator_specs if s.name == "pickup")
    nodes = build_node_sets(domain, planner.operator_specs)[spec.name]
    lifter = TaxiControlLifter(domain, spec, nodes, SubtaskSemantics(), taxi_hints())
    assert lifter.columns[-1] == OTHERS_IN_TAXI
    state = taxi_reset_states(domain)[0]
    p1, p2 = spec.instantiate(("p1",)), spec.instantiate(("p2",))
    assert lifter.values(state, p1)[-1] is False
    where = next(a for a in state.atoms_with("at") if a.args[0] == "p2")
    riding = state.with_atoms(add=[Atom("in", ("p2", "taxi"))], remove=[where])
    assert lifter.values(riding, p1)[-1] is True
    assert lifter.values(riding, p2)[-1] is False
