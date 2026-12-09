"""Condition 1p: the starting DBN read off the operator's planning definition."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import dynabs_exp1 as exp1  # noqa: E402
from dynabs_problems import make_problem  # noqa: E402

from reprel.dynabs.pddl_start import pddl_starts  # noqa: E402


def test_taxi_pickup_effects_have_the_preconditions_and_the_action_as_parents() -> None:
    start = pddl_starts(make_problem("taxi"))["pickup"]
    pre = {"action", "at(taxi,Location)", "at(P,Location)", "in(P,taxi)", "delivered(P)"}
    for target in ("in(P,taxi)", "at(taxi,Location)", "at(P,Location)"):
        assert set(start.dbn.parents[target]) == pre
    # R_o and beta_o depend on the effect atoms at t+1: their current-step parents.
    assert set(start.dbn.parents["reward"]) == pre
    assert set(start.dbn.parents["terminated"]) == pre
    assert not start.dbn.parents.get("dest(P,Location)")  # not an effect
    assert start.unmatched == ()


def test_a_free_variable_keeps_its_type_across_the_definition() -> None:
    start = pddl_starts(make_problem("boxworld"))["unlock"]
    assert start.preconditions["color(K2,Col)"] == ("color(Key,Sensed)",)
    assert start.preconditions["color(L,Col)"] == ("color(L,Sensed)",)
    assert start.effects["-locked(K)"] == ("locked(Key)",)


def test_an_effect_about_an_object_out_of_scope_is_reported() -> None:
    start = pddl_starts(make_problem("office"))["deliver"]
    assert start.unmatched == ("+with(office)",)
    assert "office(Location)" in start.dbn.parents["delivered(X)"]


def test_condition_1p_starts_from_the_pddl_dbns_with_removal() -> None:
    problem = make_problem("office")
    starts = exp1.starting(problem, "", "1p", Path("unused"), 3000)
    expected = pddl_starts(problem)
    assert {op: found[0] for op, found in starts.items()} == {
        op: s.dbn for op, s in expected.items()}  # fmt: skip
    assert exp1.CONDITIONS["1p"] == exp1.CONDITIONS["1d"]
