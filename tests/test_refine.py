from functools import cache

import pytest

from reprel.execution.subtask import SubtaskSemantics
from reprel.verification.exceptions import ExceptionPolicy
from reprel.verification.refine import RefineResult, partitions_agree, refine
from tests.synthetic_domains import GET, TURN_ON, Grabber, SwitchesJoint, SwitchesMirror
from tests.verification_helpers import abstraction_for, make_verifier

MINIMAL = frozenset({"locked(S)"})  # on(S) is constant where turn_on(S) runs


def all_nodes(verifier: object, operator: str) -> frozenset[str]:
    return frozenset(n.name for n in verifier.node_sets[operator].state_nodes())  # type: ignore[attr-defined]


PAIRS = 320  # enough for the 1% bound when every pair differs in the node under test


@cache
def run(start: str | frozenset[str] = "empty", **kw: object) -> RefineResult:
    """Refine turn_on(S) on Switches; results are shared between tests (they are immutable)."""
    v = make_verifier(pairs=PAIRS)
    if start == "all":
        initial = all_nodes(v, "turn_on")
    else:
        initial = frozenset() if start == "empty" else frozenset(start)
    return refine(v, TURN_ON, initial, **kw)  # type: ignore[arg-type]


# ------------------------------------------------------------------ A6a: add phase
def test_from_nothing_the_planted_node_is_added() -> None:
    result = run("empty")
    assert result.grown == MINIMAL and result.initial == frozenset()
    adds = [s for s in result.steps if s.action == "add"]
    assert [s.node for s in adds] == ["locked(S)"]
    assert adds[0].counterexample is not None and adds[0].reason == "violation"
    assert adds[0].counterexample.responsible == ("locked(S)",)


def test_from_a_correct_set_nothing_is_added() -> None:
    result = run(MINIMAL)
    assert result.grown == MINIMAL and not [s for s in result.steps if s.action == "add"]


def test_both_causes_of_a_joint_violation_end_up_kept() -> None:
    v = make_verifier(SwitchesJoint(), pairs=PAIRS)
    result = refine(v, TURN_ON, frozenset())
    assert result.grown == {"locked(S)", "jammed(S)"} == result.final


def test_reaching_max_iters_raises_with_the_pending_counterexample() -> None:
    v = make_verifier(SwitchesJoint(), pairs=PAIRS)
    with pytest.raises(RuntimeError, match=r"max_iters.*(locked|jammed)\(S\)"):
        refine(v, TURN_ON, frozenset(), max_iters=1)


# ------------------------------------------------------------------ A6b: pruning
def test_from_everything_pruning_reaches_the_planted_minimal_set() -> None:
    result = run("all")
    assert len(result.grown) == 6 and result.final == MINIMAL
    by_node = {s.node: s for s in result.steps if s.action in ("prune", "keep")}  # last decision
    dusty = by_node["dusty(S)"]
    assert dusty.action == "prune" and dusty.reason == "no new violation"
    assert by_node["on(S)"].action == "prune" and by_node["on(S)"].reason == "fixed"
    assert by_node["locked(S)"].action == "keep" and by_node["locked(S)"].counterexample is not None


def test_node_without_enough_evidence_is_kept_with_the_reason() -> None:
    v = make_verifier(pairs=20)
    result = refine(v, TURN_ON, frozenset({"locked(S)", "dusty(S)"}))
    kept = {s.node: s.reason for s in result.steps if s.action == "keep"}
    assert kept["dusty(S)"] == "under_sampled" and "dusty(S)" in result.final


def test_node_needed_only_while_another_is_kept_goes_in_a_later_pass() -> None:
    # with on(Q) kept, locked(Q) predicts its next value; once on(Q) is gone it is idle
    v = make_verifier(pairs=PAIRS)
    result = refine(v, TURN_ON, frozenset({"locked(S)", "locked(Q)", "on(Q)"}))
    assert result.final_by_order["reverse"] == MINIMAL == result.final


# ------------------------------------------------------------------ A6c: several orders
def test_all_orders_agree_on_switches() -> None:
    result = run("all")
    assert set(result.final_by_order) == {"generation", "reverse", "shuffle_1"}
    assert result.order_invariant and result.partition_invariant
    assert set(result.final_by_order.values()) == {MINIMAL}


def test_fewer_than_three_orders_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least 3"):
        refine(make_verifier(pairs=PAIRS), TURN_ON, frozenset(), prune_orders=1)


def test_interchangeable_variables_give_different_sets_with_the_same_partition() -> None:
    v = make_verifier(SwitchesMirror(), pairs=PAIRS)
    result = refine(v, TURN_ON, all_nodes(v, "turn_on"))
    finals = set(result.final_by_order.values())
    assert finals == {frozenset({"locked(S)"}), frozenset({"sealed(S)"})}
    assert not result.order_invariant and result.partition_invariant


def test_partition_comparison_tells_different_groupings_apart() -> None:
    v = make_verifier()
    bases = v.bases("turn_on")
    coarse = abstraction_for(v, "turn_on", frozenset({"locked(S)"}))
    same = abstraction_for(v, "turn_on", frozenset({"locked(S)", "on(S)"}))
    finer = abstraction_for(v, "turn_on", frozenset({"locked(S)", "dusty(S)"}))
    assert partitions_agree(bases, [coarse, same])
    assert not partitions_agree(bases, [coarse, finer])


# ------------------------------------------------------------------ A6d: record and cost
def test_last_step_carries_the_final_counters() -> None:
    result = run("all")
    assert result.steps[-1].counters == result.counters
    calls = [s.counters.verifier_calls for s in result.steps]
    assert calls == sorted(calls) and result.counters.verifier_calls >= len(result.steps)


def test_result_serialises() -> None:
    data = run("empty").to_dict()
    assert data["final"] == ["locked(S)"] and data["order_invariant"] is True
    assert data["steps"][0]["action"] == "add" and "counters" in data


# ------------------------------------------------------------------ A7b: policies in the loop
def grabber_run(policy: ExceptionPolicy, **sem: object) -> RefineResult:
    v = make_verifier(
        Grabber(n_items=3), pairs=PAIRS, semantics=SubtaskSemantics(**sem)  # type: ignore[arg-type]
    )
    return refine(v, GET, frozenset(), policy=policy)


def test_never_leaves_wrong_object_violations_as_residual() -> None:
    result = grabber_run(ExceptionPolicy("never"))
    assert result.final == {"at(hand,Pos)", "at(X,Pos)"}
    assert result.residual and all(cx.in_exception_set for cx in result.residual)
    assert {cx.responsible for cx in result.residual} >= {("at(Q,Pos)",)}
    report = result.report
    assert not report.sound and report.violations == report.exception_violations
    assert any(s.action == "skip" for s in result.steps)


def test_always_adds_the_other_object_node_and_ends_without_violations() -> None:
    result = grabber_run(ExceptionPolicy("always"))
    assert "at(Q,Pos)" in result.final and {"at(hand,Pos)", "at(X,Pos)"} <= result.final
    assert result.residual == () and result.report.violations == 0
