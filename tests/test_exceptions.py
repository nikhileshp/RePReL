"""Tests of the exception set and of the policy that decides what to do with it.

In Grabber the ``grab`` action takes the lowest-numbered item under the hand, whichever item
the subtask is about. So while the operator is ``get(i2)``, a grab can pick up ``i1``
instead. A counterexample caused by that (the step did different things to *another* item on
the two sides) is called an exception; it is labelled, and a policy decides whether the
refinement loops act on it.
"""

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

# Grabber with three items, so that there are other items besides the operator's own.
DOM = Grabber(n_items=3)
# The typed objects of the domain, needed to build states by hand.
OBJECTS = DOM.reset(np.random.default_rng(0)).objects
# The operator instance under test: fetch item i2. Items i1 and i3 are "other" objects.
OP = GET.instantiate(("i2",))
# Grabber is deterministic, so this generator is only there to satisfy the step signature.
RNG = np.random.default_rng(0)


def state(*texts: str) -> State:
    """A Grabber state from atom texts; the marker's fixed position is always added."""
    return State(frozenset(Atom.parse(t) for t in ("at(m1,x4)", *texts)), OBJECTS)


def pair(a: State, b: State, action: str = "grab") -> Counterexample:
    """A counterexample record for ``get(i2)`` built by stepping both states with ``action``.

    ``differs_in`` and ``responsible`` are placeholders; the functions under test read only
    the states, the outcomes and the exception flag.
    """
    out_a = subtask_step(DOM, OP, a, action, RNG)
    out_b = subtask_step(DOM, OP, b, action, RNG)
    return Counterexample("get", ("i2",), action, a, b, out_a, out_b, ("reward",), ("x",))


# ------------------------------------------------------------------ A7a: classification
def test_other_effects_lists_only_atoms_about_objects_the_operator_is_not_about() -> None:
    """``other_effects`` reports what a step did to items other than the operator's own."""
    # the hand is over i1 (an other item); the operator's item i2 lies elsewhere
    s = state("at(hand,x2)", "at(i1,x2)", "at(i2,x3)", "at(i3,x1)")
    nxt = DOM.step(s, "grab", RNG).next_state
    added, removed = other_effects(OP, s, nxt)
    # the grab took i1: i1 became held and left its position
    assert added == {Atom.parse("held(i1)")} and removed == {Atom.parse("at(i1,x2)")}
    assert touches_other(OP, s, nxt)
    # moving changes only the hand's position
    moved = DOM.step(s, "left", RNG).next_state
    assert not touches_other(OP, s, moved)  # the hand is not of the operator's type
    # with the hand over i2, the grab takes the operator's own item: no other item changes
    own = state("at(hand,x3)", "at(i1,x2)", "at(i2,x3)", "at(i3,x1)")
    assert not touches_other(OP, own, DOM.step(own, "grab", RNG).next_state)


def test_sides_that_affect_different_other_objects_are_an_exception() -> None:
    """A pair in which the grab takes another item on one side only is an exception."""
    # A: i1 is under the hand and gets grabbed. B: i1 is elsewhere, the grab takes nothing.
    a = state("at(hand,x2)", "at(i1,x2)", "at(i2,x3)", "at(i3,x1)")
    b = state("at(hand,x2)", "at(i1,x4)", "at(i2,x3)", "at(i3,x1)")
    assert is_exception(OP, pair(a, b))


def test_sides_that_affect_the_same_other_object_identically_are_not() -> None:
    """Touching another item is not enough: the two sides must differ in how they do it."""
    # the grab takes i1 on both sides; the states differ only in where i2 lies
    a = state("at(hand,x2)", "at(i1,x2)", "at(i2,x3)", "at(i3,x1)")
    b = state("at(hand,x2)", "at(i1,x2)", "at(i2,x4)", "at(i3,x1)")  # differ in the role item
    assert not is_exception(OP, pair(a, b))


def test_verifier_marks_wrong_object_violations_and_only_those() -> None:
    """The verifier flags a counterexample as an exception only if an other-item node caused it.

    Two conditions must both hold: the sides differ in their effect on another item, and
    every responsible node is about other items.
    """
    v = make_verifier(DOM)
    report = verify_kept(v, "get", frozenset({"at(hand,Pos)"}))  # at(X,Pos) is hidden too
    # split the counterexamples by cause: the operator's own item, or another item Q
    own = [cx for cx in report.counterexamples if cx.responsible == ("at(X,Pos)",)]
    other = [cx for cx in report.counterexamples if cx.responsible == ("at(Q,Pos)",)]
    # both kinds must occur, otherwise the assertions below would hold for empty lists
    assert own and other
    # a missing fact about the operator's own item is ordinary, even in the pairs where the
    # grab then lands on another item on one side only
    assert not any(cx.in_exception_set for cx in own)
    assert any(is_exception(GET.instantiate(cx.args), cx) for cx in own)
    # every counterexample blamed on another item's position is flagged
    assert all(cx.in_exception_set for cx in other)
    # the report counts exceptions separately; here they are some but not all violations
    assert 0 < report.exception_violations < report.violations


def test_violation_about_the_operators_own_object_is_not_an_exception() -> None:
    """In Switches every action names its switch, so no violation can be an exception."""
    # hiding locked(S) gives violations, all about the operator's own switch
    report = verify_kept(make_verifier(), "turn_on", frozenset({"on(S)"}))
    assert report.violations > 0 and report.exception_violations == 0


# ------------------------------------------------------------------ A7b: policy
def test_policy_decides_which_counterexamples_are_acted_on() -> None:
    """Each policy mode acts on the right counterexamples."""
    a = state("at(hand,x2)", "at(i1,x2)", "at(i2,x3)", "at(i3,x1)")
    b = state("at(hand,x2)", "at(i1,x4)", "at(i2,x3)", "at(i3,x1)")
    # the same pair twice: once unflagged, once flagged as being in the exception set
    ordinary = pair(a, b)
    exception = Counterexample(**{**ordinary.__dict__, "in_exception_set": True})
    # "never" acts on ordinary counterexamples and leaves exceptions alone
    assert ExceptionPolicy("never").acts_on(ordinary)
    assert not ExceptionPolicy("never").acts_on(exception)
    # "always" treats an exception like any other counterexample
    assert ExceptionPolicy("always").acts_on(exception)
    # "dominated" leaves an exception alone only if the supplied test says the action is
    # dominated (cannot change what an optimal agent does)
    harmless = ExceptionPolicy("dominated", dominated=lambda cx: True)
    harmful = ExceptionPolicy("dominated", dominated=lambda cx: False)
    assert not harmless.acts_on(exception) and harmful.acts_on(exception)
    # the dominance test is never asked about an ordinary counterexample
    assert harmless.acts_on(ordinary)


def test_dominated_policy_without_a_test_and_unknown_modes_are_errors() -> None:
    """A policy that could not work is refused when it is built, not when it is first used."""
    # "dominated" needs the function that says whether an action is dominated
    with pytest.raises(ValueError, match="dominated"):
        ExceptionPolicy("dominated")
    # a mode that does not exist is named in the message
    with pytest.raises(ValueError, match="sometimes"):
        ExceptionPolicy("sometimes")
