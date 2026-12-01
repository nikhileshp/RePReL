"""Tests of ``NodeAbstraction``: the state key defined by a set of kept nodes.

The key of a state for an operator instance is the set of the state's atoms that match a
kept node, with the operator's own object renamed to its role (``i2`` becomes ``?X``). The
examples use ``get(X)`` in Grabber with three items.
"""

import numpy as np
import pytest

from reprel.abstraction import make_abstraction
from reprel.abstraction.node_abstraction import NodeAbstraction
from reprel.abstraction.nodes import NodeSet, generate_nodes, observed_slot_types
from reprel.core.atoms import Atom
from reprel.core.state import State
from tests.synthetic_domains import GET, PUT, Grabber
from tests.test_nodes import rollout_states

# Grabber with three items: one is the operator's own, two are "other" items.
DOM = Grabber(n_items=3)
# The typed objects of the domain, needed to build states by hand.
OBJECTS = DOM.reset(np.random.default_rng(0)).objects
# A kept set with facts about the hand and the operator's own item only.
ROLE_ONLY = frozenset({"at(hand,Pos)", "at(X,Pos)", "held(X)"})


def node_sets() -> dict[str, NodeSet]:
    """Node set of ``get``, the only operator these tests use."""
    # Grabber's at(object,pos) is typed too broadly for the generator, so the types really
    # seen in each slot are read from random play first
    slots = observed_slot_types(rollout_states(DOM, 200), DOM.predicates)
    types = {o.name: o.type for o in OBJECTS}
    return {"get": generate_nodes(GET, DOM.predicates, types, slot_types=slots)}


def state(*texts: str) -> State:
    """A Grabber state from atom texts; the marker's fixed position is always added."""
    return State(frozenset(Atom.parse(t) for t in ("at(m1,x4)", *texts)), OBJECTS)


def key(*texts: str) -> frozenset[Atom]:
    """The expected key, written as atom texts (``?X`` stands for the role object)."""
    return frozenset(Atom.parse(t) for t in texts)


def make(kept: frozenset[str] = ROLE_ONLY, **kw: str) -> NodeAbstraction:
    """The abstraction of ``get`` that keeps ``kept``."""
    return NodeAbstraction({"get": kept}, node_sets(), **kw)


def test_key_holds_the_kept_atoms_with_the_role_object_lifted() -> None:
    """The key contains exactly the atoms of kept nodes, and names the item by its role."""
    s = state("at(hand,x2)", "at(i1,x2)", "at(i2,x3)", "at(i3,x1)")
    # for get(i2): the hand's position and i2's position, with i2 written ?X; the positions
    # of i1 and i3 and of the marker are dropped
    assert make().abstract(s, GET.instantiate(("i2",))) == key("at(hand,x2)", "at(?X,x3)")


def test_two_groundings_in_mirrored_states_share_a_key() -> None:
    """``get(i1)`` and ``get(i2)`` in matching situations give the same key.

    This is what lets one Q-table serve every instance of an operator.
    """
    # in a the item to fetch is i1 at x3; in b it is i2 at x3; the hand is at x2 in both
    a = state("at(hand,x2)", "at(i1,x3)", "at(i2,x1)", "at(i3,x1)")
    b = state("at(hand,x2)", "at(i1,x1)", "at(i2,x3)", "at(i3,x4)")
    abstraction = make()
    assert abstraction.abstract(a, GET.instantiate(("i1",))) == abstraction.abstract(
        b, GET.instantiate(("i2",))
    )


def test_keeping_an_other_node_separates_states_that_differ_in_another_object() -> None:
    """Adding ``at(Q,Pos)`` to the kept set makes the positions of the other items visible."""
    # the two states differ only in where i1 lies (under the hand, or elsewhere)
    a = state("at(hand,x2)", "at(i1,x2)", "at(i2,x3)", "at(i3,x1)")
    b = state("at(hand,x2)", "at(i1,x4)", "at(i2,x3)", "at(i3,x1)")
    op = GET.instantiate(("i2",))
    # with role nodes only they look the same
    assert make().abstract(a, op) == make().abstract(b, op)
    # with the other-item node they do not
    with_other = make(ROLE_ONLY | {"at(Q,Pos)"})
    assert with_other.abstract(a, op) != with_other.abstract(b, op)
    assert with_other.abstract(a, op) == key(
        "at(hand,x2)", "at(?X,x3)", "at(i1,x2)", "at(i3,x1)"
    )  # other objects keep their names; the role object is never matched by the other node


def test_erased_names_make_other_objects_interchangeable() -> None:
    """With ``other_names="erased"`` the key says a position is occupied, not by which item."""
    # i1 and i3 have swapped positions between the two states
    a = state("at(hand,x2)", "at(i1,x1)", "at(i2,x3)", "at(i3,x4)")
    b = state("at(hand,x2)", "at(i1,x4)", "at(i2,x3)", "at(i3,x1)")
    op = GET.instantiate(("i2",))
    named = make(ROLE_ONLY | {"at(Q,Pos)"})
    erased = make(ROLE_ONLY | {"at(Q,Pos)"}, other_names="erased")
    # with names kept the swap changes the key; with names erased it does not
    assert named.abstract(a, op) != named.abstract(b, op)
    assert erased.abstract(a, op) == erased.abstract(b, op)
    # other items appear as "?", so the key does not grow with their names
    assert erased.abstract(a, op) == key("at(hand,x2)", "at(?X,x3)", "at(?,x1)", "at(?,x4)")


def test_with_kept_returns_a_new_abstraction_and_leaves_the_original() -> None:
    """``with_kept`` does not modify the abstraction it is called on."""
    original = make()
    grown = original.with_kept("get", ROLE_ONLY | {"at(Q,Pos)"})
    s = state("at(hand,x2)", "at(i1,x2)", "at(i2,x3)", "at(i3,x1)")
    op = GET.instantiate(("i2",))
    # a different object with a different (finer) key
    assert grown is not original and grown.abstract(s, op) != original.abstract(s, op)
    # the original still has its old kept set
    assert original.kept["get"] == ROLE_ONLY


def test_unknown_node_or_operator_is_an_error() -> None:
    """Misuse is reported with the offending name instead of giving a wrong key silently."""
    # a kept name that is not a node of the operator
    with pytest.raises(KeyError, match="fuel"):
        make(frozenset({"fuel(X)"}))
    # a key requested for an operator the abstraction has no kept set for
    with pytest.raises(KeyError, match="put"):
        make().abstract(state("at(hand,x0)", "held(i1)"), PUT.instantiate(("i1",)))
    # an other_names mode that does not exist
    with pytest.raises(ValueError, match="other_names"):
        make(other_names="hashed")


def test_registered_under_the_name_nodes() -> None:
    """The abstraction can be built by its registry name, as the config loader does."""
    made = make_abstraction("nodes", kept={"get": ROLE_ONLY}, node_sets=node_sets())
    assert isinstance(made, NodeAbstraction)
