import numpy as np
import pytest

from reprel.abstraction import make_abstraction
from reprel.abstraction.node_abstraction import NodeAbstraction
from reprel.abstraction.nodes import NodeSet, generate_nodes, observed_slot_types
from reprel.core.atoms import Atom
from reprel.core.state import State
from tests.synthetic_domains import GET, PUT, Grabber
from tests.test_nodes import rollout_states

DOM = Grabber(n_items=3)
OBJECTS = DOM.reset(np.random.default_rng(0)).objects
ROLE_ONLY = frozenset({"at(hand,Pos)", "at(X,Pos)", "held(X)"})


def node_sets() -> dict[str, NodeSet]:
    slots = observed_slot_types(rollout_states(DOM, 200), DOM.predicates)
    types = {o.name: o.type for o in OBJECTS}
    return {"get": generate_nodes(GET, DOM.predicates, types, slot_types=slots)}


def state(*texts: str) -> State:
    return State(frozenset(Atom.parse(t) for t in ("at(m1,x4)", *texts)), OBJECTS)


def key(*texts: str) -> frozenset[Atom]:
    return frozenset(Atom.parse(t) for t in texts)


def make(kept: frozenset[str] = ROLE_ONLY, **kw: str) -> NodeAbstraction:
    return NodeAbstraction({"get": kept}, node_sets(), **kw)


def test_key_holds_the_kept_atoms_with_the_role_object_lifted() -> None:
    s = state("at(hand,x2)", "at(i1,x2)", "at(i2,x3)", "at(i3,x1)")
    assert make().abstract(s, GET.instantiate(("i2",))) == key("at(hand,x2)", "at(?X,x3)")


def test_two_groundings_in_mirrored_states_share_a_key() -> None:
    a = state("at(hand,x2)", "at(i1,x3)", "at(i2,x1)", "at(i3,x1)")
    b = state("at(hand,x2)", "at(i1,x1)", "at(i2,x3)", "at(i3,x4)")
    abstraction = make()
    assert abstraction.abstract(a, GET.instantiate(("i1",))) == abstraction.abstract(
        b, GET.instantiate(("i2",))
    )


def test_keeping_an_other_node_separates_states_that_differ_in_another_object() -> None:
    a = state("at(hand,x2)", "at(i1,x2)", "at(i2,x3)", "at(i3,x1)")
    b = state("at(hand,x2)", "at(i1,x4)", "at(i2,x3)", "at(i3,x1)")
    op = GET.instantiate(("i2",))
    assert make().abstract(a, op) == make().abstract(b, op)
    with_other = make(ROLE_ONLY | {"at(Q,Pos)"})
    assert with_other.abstract(a, op) != with_other.abstract(b, op)
    assert with_other.abstract(a, op) == key(
        "at(hand,x2)", "at(?X,x3)", "at(i1,x2)", "at(i3,x1)"
    )  # other objects keep their names; the role object is never matched by the other node


def test_erased_names_make_other_objects_interchangeable() -> None:
    a = state("at(hand,x2)", "at(i1,x1)", "at(i2,x3)", "at(i3,x4)")
    b = state("at(hand,x2)", "at(i1,x4)", "at(i2,x3)", "at(i3,x1)")
    op = GET.instantiate(("i2",))
    named = make(ROLE_ONLY | {"at(Q,Pos)"})
    erased = make(ROLE_ONLY | {"at(Q,Pos)"}, other_names="erased")
    assert named.abstract(a, op) != named.abstract(b, op)
    assert erased.abstract(a, op) == erased.abstract(b, op)
    assert erased.abstract(a, op) == key("at(hand,x2)", "at(?X,x3)", "at(?,x1)", "at(?,x4)")


def test_with_kept_returns_a_new_abstraction_and_leaves_the_original() -> None:
    original = make()
    grown = original.with_kept("get", ROLE_ONLY | {"at(Q,Pos)"})
    s = state("at(hand,x2)", "at(i1,x2)", "at(i2,x3)", "at(i3,x1)")
    op = GET.instantiate(("i2",))
    assert grown is not original and grown.abstract(s, op) != original.abstract(s, op)
    assert original.kept["get"] == ROLE_ONLY


def test_unknown_node_or_operator_is_an_error() -> None:
    with pytest.raises(KeyError, match="fuel"):
        make(frozenset({"fuel(X)"}))
    with pytest.raises(KeyError, match="put"):
        make().abstract(state("at(hand,x0)", "held(i1)"), PUT.instantiate(("i1",)))
    with pytest.raises(ValueError, match="other_names"):
        make(other_names="hashed")


def test_registered_under_the_name_nodes() -> None:
    made = make_abstraction("nodes", kept={"get": ROLE_ONLY}, node_sets=node_sets())
    assert isinstance(made, NodeAbstraction)
