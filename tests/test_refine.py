"""Tests of ``refine``, the automatic add-and-prune loop (the baseline for the LLM loop).

The loop first adds every node a counterexample blames, then tries to remove each kept node
and leaves it out if nothing breaks and the verifier saw enough evidence. Most tests run on
Switches, where the right answer for ``turn_on(S)`` is known in advance.
"""

from dataclasses import replace
from functools import cache
from typing import Any

import pytest

from reprel.execution.subtask import SubtaskSemantics
from reprel.verification.exceptions import ExceptionPolicy
from reprel.verification.refine import RefineResult, partitions_agree, refine
from reprel.verification.report import COVERED, OperatorReport
from reprel.verification.verifier import Verifier
from tests.synthetic_domains import GET, TURN_ON, Grabber, SwitchesJoint, SwitchesMirror
from tests.verification_helpers import abstraction_for, make_verifier

# The known answer for turn_on(S) in Switches.
MINIMAL = frozenset({"locked(S)"})  # on(S) is constant where turn_on(S) runs


def all_nodes(verifier: object, operator: str) -> frozenset[str]:
    """Names of all state nodes of ``operator``: the largest possible kept set."""
    return frozenset(n.name for n in verifier.node_sets[operator].state_nodes())  # type: ignore[attr-defined]


# Same-key pairs tested per verifier call.
PAIRS = 320  # enough for the 1% bound when every pair differs in the node under test


@cache
def run(start: str | frozenset[str] = "empty", **kw: object) -> RefineResult:
    """Refine turn_on(S) on Switches; results are shared between tests (they are immutable)."""
    # a fresh verifier per distinct call, so its cost counters belong to this run alone
    v = make_verifier(pairs=PAIRS)
    # "all" and "empty" are shorthands; anything else is the starting kept set itself
    if start == "all":
        initial = all_nodes(v, "turn_on")
    else:
        initial = frozenset() if start == "empty" else frozenset(start)
    return refine(v, TURN_ON, initial, **kw)  # type: ignore[arg-type]


# ------------------------------------------------------------------ A6a: add phase
def test_from_nothing_the_planted_node_is_added() -> None:
    """Starting with an empty key, the loop finds and adds the one node that matters."""
    result = run("empty")
    # grown is the kept set after the add phase, before any pruning
    assert result.grown == MINIMAL and result.initial == frozenset()
    # exactly one add step, for locked(S)
    adds = [s for s in result.steps if s.action == "add"]
    assert [s.node for s in adds] == ["locked(S)"]
    # the step records why: a counterexample that blames locked(S)
    assert adds[0].counterexample is not None and adds[0].reason == "violation"
    assert adds[0].counterexample.responsible == ("locked(S)",)


def test_from_a_correct_set_nothing_is_added() -> None:
    """A kept set that is already right gives no counterexample and therefore no add step."""
    result = run(MINIMAL)
    assert result.grown == MINIMAL and not [s for s in result.steps if s.action == "add"]


def test_both_causes_of_a_joint_violation_end_up_kept() -> None:
    """When two nodes matter only together, both are added and both survive pruning."""
    # in SwitchesJoint a switch is blocked only if it is locked and jammed at once, so
    # changing either one alone need not change anything
    v = make_verifier(SwitchesJoint(), pairs=PAIRS)
    result = refine(v, TURN_ON, frozenset())
    assert result.grown == {"locked(S)", "jammed(S)"} == result.final


def test_reaching_max_iters_raises_with_the_pending_counterexample() -> None:
    """The guard on the add phase fails loudly and says what was still to be added."""
    v = make_verifier(SwitchesJoint(), pairs=PAIRS)
    # two nodes have to be added but only one add step is allowed
    with pytest.raises(RuntimeError, match=r"max_iters.*(locked|jammed)\(S\)"):
        refine(v, TURN_ON, frozenset(), max_iters=1)


# ------------------------------------------------------------------ A6b: pruning
def test_from_everything_pruning_reaches_the_planted_minimal_set() -> None:
    """Starting with every node kept, pruning removes all but the one that matters."""
    result = run("all")
    # nothing to add (all six nodes are kept), and pruning ends at the known answer
    assert len(result.grown) == 6 and result.final == MINIMAL
    by_node = {s.node: s for s in result.steps if s.action in ("prune", "keep")}  # last decision
    # dusty(S) was varied and never changed an outcome
    dusty = by_node["dusty(S)"]
    assert dusty.action == "prune" and dusty.reason == "no new violation"
    # on(S) could not be varied at all: it is always false where turn_on(S) runs ("fixed")
    assert by_node["on(S)"].action == "prune" and by_node["on(S)"].reason == "fixed"
    # hiding locked(S) gave a counterexample, so it stays, with the evidence attached
    assert by_node["locked(S)"].action == "keep" and by_node["locked(S)"].counterexample is not None


def test_node_without_enough_evidence_is_kept_with_the_reason() -> None:
    """A node is pruned only on sufficient evidence; "found nothing" on few pairs is not it."""
    # 20 pairs are too few to bound the violation rate at 1%
    v = make_verifier(pairs=20)
    result = refine(v, TURN_ON, frozenset({"locked(S)", "dusty(S)"}))
    kept = {s.node: s.reason for s in result.steps if s.action == "keep"}
    # dusty(S) does not matter, but the loop cannot claim that here, and says why it stays
    assert kept["dusty(S)"] == "under_sampled" and "dusty(S)" in result.final


def test_node_needed_only_while_another_is_kept_goes_in_a_later_pass() -> None:
    """Pruning repeats until a pass removes nothing, so chains of idle nodes are cleared."""
    # with on(Q) kept, locked(Q) predicts its next value; once on(Q) is gone it is idle
    v = make_verifier(pairs=PAIRS)
    result = refine(v, TURN_ON, frozenset({"locked(S)", "locked(Q)", "on(Q)"}))
    # the reverse order tries locked(Q) before on(Q): the first pass has to keep it, and
    # only a second pass can remove it
    assert result.final_by_order["reverse"] == MINIMAL == result.final


# ------------------------------------------------------------------ A6c: several orders
def test_all_orders_agree_on_switches() -> None:
    """Pruning is run in three orders; on Switches they all end at the same set."""
    result = run("all")
    assert set(result.final_by_order) == {"generation", "reverse", "shuffle_1"}
    # same set for every order, and (trivially then) the same grouping of states
    assert result.order_invariant and result.partition_invariant
    assert set(result.final_by_order.values()) == {MINIMAL}


def test_fewer_than_three_orders_is_rejected() -> None:
    """Asking for fewer than three pruning orders is an error, not a silent shortcut."""
    with pytest.raises(ValueError, match="at least 3"):
        refine(make_verifier(pairs=PAIRS), TURN_ON, frozenset(), prune_orders=1)


def test_interchangeable_variables_give_different_sets_with_the_same_partition() -> None:
    """Two different minimal sets can be the same abstraction, and the result says so."""
    # in SwitchesMirror sealed(S) always equals locked(S): either one is enough, and which
    # one survives depends on the order of pruning
    v = make_verifier(SwitchesMirror(), pairs=PAIRS)
    result = refine(v, TURN_ON, all_nodes(v, "turn_on"))
    finals = set(result.final_by_order.values())
    assert finals == {frozenset({"locked(S)"}), frozenset({"sealed(S)"})}
    # the sets differ, but they group the explored states identically
    assert not result.order_invariant and result.partition_invariant


def test_partition_comparison_tells_different_groupings_apart() -> None:
    """``partitions_agree`` compares how abstractions group states, not their kept sets."""
    v = make_verifier()
    # the recorded (state, operator instance) pairs of turn_on
    bases = v.bases("turn_on")
    coarse = abstraction_for(v, "turn_on", frozenset({"locked(S)"}))
    # on(S) is constant on these states, so adding it splits nothing
    same = abstraction_for(v, "turn_on", frozenset({"locked(S)", "on(S)"}))
    # dusty(S) varies, so adding it splits the groups
    finer = abstraction_for(v, "turn_on", frozenset({"locked(S)", "dusty(S)"}))
    assert partitions_agree(bases, [coarse, same])
    assert not partitions_agree(bases, [coarse, finer])


# ------------------------------------------------------------------ A6d: record and cost
def test_steps_carry_the_cumulative_cost() -> None:
    """Each step records the cumulative cost so far; the result holds the total."""
    result = run("all")
    # the total also pays for the pruning orders that are not logged step by step
    assert result.steps[-1].counters.verifier_calls <= result.counters.verifier_calls
    # verifier calls never decrease from one step to the next
    calls = [s.counters.verifier_calls for s in result.steps]
    assert calls == sorted(calls) and result.counters.verifier_calls >= len(result.steps)


def test_result_serialises() -> None:
    """``to_dict`` gives plain data that can be written as JSON."""
    data = run("empty").to_dict()
    # sets become sorted lists and flags stay booleans
    assert data["final"] == ["locked(S)"] and data["order_invariant"] is True
    assert data["steps"][0]["action"] == "add" and "counters" in data


# ------------------------------------------------------------------ A7b: policies in the loop
def grabber_run(policy: ExceptionPolicy, **sem: object) -> RefineResult:
    """Refine ``get`` on a three-item Grabber from an empty kept set under ``policy``.

    ``sem`` are fields of the subtask semantics; with none given the defaults apply.
    """
    v = make_verifier(
        Grabber(n_items=3), pairs=PAIRS, semantics=SubtaskSemantics(**sem)  # type: ignore[arg-type]
    )
    return refine(v, GET, frozenset(), policy=policy)


def test_never_leaves_wrong_object_violations_as_residual() -> None:
    """Under ``never`` the loop stops at the role nodes and reports the exceptions it left."""
    result = grabber_run(ExceptionPolicy("never"))
    # the position of the hand and of the own item; nothing about other items
    assert result.final == {"at(hand,Pos)", "at(X,Pos)"}
    # what is left unfixed is listed, and all of it is in the exception set
    assert result.residual and all(cx.in_exception_set for cx in result.residual)
    # among the causes is the position of another item (a grab that takes the wrong item)
    assert {cx.responsible for cx in result.residual} >= {("at(Q,Pos)",)}
    report = result.report
    # the final report is honest: not sound, and every violation it counts is an exception
    assert not report.sound and report.violations == report.exception_violations
    # the decision to leave a counterexample alone is itself recorded as a step
    assert any(s.action == "skip" for s in result.steps)


def test_always_adds_the_other_object_node_and_ends_without_violations() -> None:
    """Under ``always`` exceptions are refined on like any other violation."""
    result = grabber_run(ExceptionPolicy("always"))
    # the key now also holds where the other items are
    assert "at(Q,Pos)" in result.final and {"at(hand,Pos)", "at(X,Pos)"} <= result.final
    # and nothing is left: the larger key is fully predictable
    assert result.residual == () and result.report.violations == 0


# ------------------------------------------------------------------ every order is confirmed
def lying_verifier(trigger: str | None) -> Verifier:
    """A Switches verifier whose focused test of ``locked(S)`` wrongly finds nothing.

    It stands in for a sampling miss: the call that hides ``locked(S)`` and tests only pairs
    differing in it returns "covered, no violation". With ``trigger`` set, it lies only while
    the node ``trigger`` is still kept, which happens in some pruning orders and not others;
    with ``None`` it lies in every order. Unfocused calls stay honest.
    """
    v = make_verifier(pairs=PAIRS)
    honest = v.verify

    def verify(spec: Any, abstraction: Any, kept: Any = None, focus: Any = None) -> OperatorReport:
        """The honest report, or a falsely clean one for the call described above."""
        report = honest(spec, abstraction, kept, focus)
        current = abstraction.kept[spec.name]
        # Lie only in a pruning trial of locked(S): focus on it while it is hidden.
        lie = focus == frozenset({"locked(S)"}) and "locked(S)" not in current
        if lie and (trigger is None or trigger in current):
            clean = {**report.coverage, "locked(S)": COVERED}
            return replace(report, counterexamples=(), coverage=clean)
        return report

    v.verify = verify  # type: ignore[method-assign]
    return v


def test_order_that_pruned_a_needed_node_is_discarded() -> None:
    """Every order's result gets the final check; an order that fails it does not count."""
    # on(S) is still kept when the reverse order tries locked(S), and already pruned when
    # the generation order does: only the reverse order is misled.
    v = lying_verifier("on(S)")
    result = refine(v, TURN_ON, all_nodes(v, "turn_on"))
    # the raw result of the misled order is still on record, and it is wrong
    assert "locked(S)" not in result.final_by_order["reverse"]
    assert result.confirmed_by_order["generation"] and not result.confirmed_by_order["reverse"]
    # the reported set comes from a confirmed order and the verdict stands
    assert result.final == MINIMAL and result.final_order == "generation" and result.passed
    # agreement is judged among the confirmed orders only
    assert result.order_invariant
    assert result.to_dict()["confirmed_by_order"]["reverse"] is False


def test_final_set_comes_from_a_confirmed_order_when_generation_fails() -> None:
    """If the generation order's result fails the check, a confirmed order's result is used."""
    # dusty(S) is still kept when the generation order tries locked(S); the reverse order
    # has pruned it by then.
    v = lying_verifier("dusty(S)")
    result = refine(v, TURN_ON, all_nodes(v, "turn_on"))
    assert not result.confirmed_by_order["generation"]
    assert result.confirmed_by_order["reverse"] and result.final_order != "generation"
    assert result.final == MINIMAL and result.passed


def test_no_confirmed_order_means_not_passed() -> None:
    """With every order's result failing the check, the run reports that it did not pass."""
    v = lying_verifier(None)
    result = refine(v, TURN_ON, all_nodes(v, "turn_on"))
    assert not any(result.confirmed_by_order.values())
    # the generation order's set is reported, marked as not passed, with what was found
    assert result.final == result.final_by_order["generation"] and not result.passed
    assert result.unresolved and "locked(S)" in result.unresolved[0].responsible
