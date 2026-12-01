import numpy as np
import pytest

from reprel.core.atoms import Atom
from reprel.core.state import State
from reprel.execution.subtask import subtask_step
from reprel.verification.exceptions import (
    ExceptionPolicy,
    is_exception,
    other_effects,
    touches_other,
)
from reprel.verification.report import Counterexample
from tests.synthetic_domains import GET, Grabber
from tests.verification_helpers import make_verifier, verify_kept

DOM = Grabber(n_items=3)
OBJECTS = DOM.reset(np.random.default_rng(0)).objects
OP = GET.instantiate(("i2",))
RNG = np.random.default_rng(0)


def state(*texts: str) -> State:
    return State(frozenset(Atom.parse(t) for t in ("at(m1,x4)", *texts)), OBJECTS)


def pair(a: State, b: State, action: str = "grab") -> Counterexample:
    out_a = subtask_step(DOM, OP, a, action, RNG)
    out_b = subtask_step(DOM, OP, b, action, RNG)
    return Counterexample("get", ("i2",), action, a, b, out_a, out_b, ("reward",), ("x",))


# ------------------------------------------------------------------ A7a: classification
def test_other_effects_lists_only_atoms_about_objects_the_operator_is_not_about() -> None:
    s = state("at(hand,x2)", "at(i1,x2)", "at(i2,x3)", "at(i3,x1)")
    nxt = DOM.step(s, "grab", RNG).next_state
    added, removed = other_effects(OP, s, nxt)
    assert added == {Atom.parse("held(i1)")} and removed == {Atom.parse("at(i1,x2)")}
    assert touches_other(OP, s, nxt)
    moved = DOM.step(s, "left", RNG).next_state
    assert not touches_other(OP, s, moved)  # the hand is not of the operator's type
    own = state("at(hand,x3)", "at(i1,x2)", "at(i2,x3)", "at(i3,x1)")
    assert not touches_other(OP, own, DOM.step(own, "grab", RNG).next_state)


def test_sides_that_affect_different_other_objects_are_an_exception() -> None:
    a = state("at(hand,x2)", "at(i1,x2)", "at(i2,x3)", "at(i3,x1)")
    b = state("at(hand,x2)", "at(i1,x4)", "at(i2,x3)", "at(i3,x1)")
    assert is_exception(OP, pair(a, b))


def test_sides_that_affect_the_same_other_object_identically_are_not() -> None:
    a = state("at(hand,x2)", "at(i1,x2)", "at(i2,x3)", "at(i3,x1)")
    b = state("at(hand,x2)", "at(i1,x2)", "at(i2,x4)", "at(i3,x1)")  # differ in the role item
    assert not is_exception(OP, pair(a, b))


def test_verifier_marks_wrong_object_violations_and_only_those() -> None:
    v = make_verifier(DOM)
    report = verify_kept(v, "get", frozenset({"at(hand,Pos)"}))  # at(X,Pos) is hidden too
    own = [cx for cx in report.counterexamples if cx.responsible == ("at(X,Pos)",)]
    other = [cx for cx in report.counterexamples if cx.responsible == ("at(Q,Pos)",)]
    assert own and other
    # a missing fact about the operator's own item is ordinary, even in the pairs where the
    # grab then lands on another item on one side only
    assert not any(cx.in_exception_set for cx in own)
    assert any(is_exception(GET.instantiate(cx.args), cx) for cx in own)
    assert all(cx.in_exception_set for cx in other)
    assert 0 < report.exception_violations < report.violations


def test_violation_about_the_operators_own_object_is_not_an_exception() -> None:
    report = verify_kept(make_verifier(), "turn_on", frozenset({"on(S)"}))
    assert report.violations > 0 and report.exception_violations == 0


# ------------------------------------------------------------------ A7b: policy
def test_policy_decides_which_counterexamples_are_acted_on() -> None:
    a = state("at(hand,x2)", "at(i1,x2)", "at(i2,x3)", "at(i3,x1)")
    b = state("at(hand,x2)", "at(i1,x4)", "at(i2,x3)", "at(i3,x1)")
    ordinary = pair(a, b)
    exception = Counterexample(**{**ordinary.__dict__, "in_exception_set": True})
    assert ExceptionPolicy("never").acts_on(ordinary)
    assert not ExceptionPolicy("never").acts_on(exception)
    assert ExceptionPolicy("always").acts_on(exception)
    harmless = ExceptionPolicy("dominated", dominated=lambda cx: True)
    harmful = ExceptionPolicy("dominated", dominated=lambda cx: False)
    assert not harmless.acts_on(exception) and harmful.acts_on(exception)
    assert harmless.acts_on(ordinary)


def test_dominated_policy_without_a_test_and_unknown_modes_are_errors() -> None:
    with pytest.raises(ValueError, match="dominated"):
        ExceptionPolicy("dominated")
    with pytest.raises(ValueError, match="sometimes"):
        ExceptionPolicy("sometimes")
