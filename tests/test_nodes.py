"""Tests of node generation: the candidate state variables of an operator, built by rule.

A node is a lifted atom pattern seen from one operator. Its kind says whose fact it is:
``role`` (the operator's own objects), ``other`` (another object of a role's type) or
``global`` (neither). The node list is derived from the operator's parameters and the
predicate signature alone, so these tests compare it with lists written out by hand.
"""

import numpy as np
import pytest

from reprel.abstraction.nodes import Node, NodeSet, generate_nodes, observed_slot_types
from reprel.core.atoms import Atom, Literal
from reprel.core.domain import Domain
from reprel.core.state import State
from reprel.planning.operators import OperatorSpec
from tests.synthetic_domains import GET, TURN_ON, Grabber, Switches


def rollout_states(dom: Domain, n: int = 500, seed: int = 0) -> list[State]:
    """``n`` states of uniformly random play in ``dom`` (also used by other test files)."""
    rng = np.random.default_rng(seed)
    states: list[State] = []
    s = dom.reset(rng)
    while len(states) < n:
        states.append(s)
        tr = dom.step(s, dom.actions[int(rng.integers(dom.n_actions))], rng)
        # restart at the end of an episode, and also at random with probability 0.05 so
        # that start states are well represented
        s = dom.reset(rng) if tr.done or rng.random() < 0.05 else tr.next_state
    return states


def names(nodes: tuple[Node, ...]) -> list[str]:
    """The node names, in order."""
    return [n.name for n in nodes]


def switches_nodes() -> NodeSet:
    """Node set of ``turn_on(S)`` in Switches (every slot is typed ``switch``)."""
    dom = Switches()
    s = dom.reset(np.random.default_rng(0))
    return generate_nodes(TURN_ON, dom.predicates, s.types())


def grabber_nodes(n_items: int = 2) -> NodeSet:
    """Node set of ``get(X)`` in Grabber."""
    dom = Grabber(n_items=n_items)
    # at(object,pos) has a slot typed more broadly than any object; the concrete types that
    # occur there are read from random play
    slots = observed_slot_types(rollout_states(dom, 200), dom.predicates)
    s = dom.reset(np.random.default_rng(0))
    return generate_nodes(GET, dom.predicates, s.types(), slot_types=slots)


def test_switches_nodes_kinds_and_order() -> None:
    """Each predicate gives one node for the role S and one for other switches Q."""
    ns = switches_nodes()
    assert (ns.operator, ns.roles) == ("turn_on", ("S",))
    # Now slice: role nodes, then other nodes, each in predicate order, then the action
    assert names(ns.now) == [
        "on(S)", "locked(S)", "dusty(S)", "on(Q)", "locked(Q)", "dusty(Q)", "action",
    ]  # fmt: skip
    assert [n.kind for n in ns.now] == ["role"] * 3 + ["other"] * 3 + ["action"]
    # Next slice: the same state nodes, with reward and terminated in place of the action
    assert names(ns.next) == names(ns.now)[:-1] + ["reward", "terminated"]
    # Q is recorded as a variable that binds every switch except the operator's own
    assert ns.get("on(Q)").other_vars == ("Q",)


def test_object_slot_expands_and_a_singleton_type_becomes_a_constant() -> None:
    """A slot typed ``object`` is split by the types seen in it; a one-object type is named."""
    ns = grabber_nodes()
    # at(object,pos) becomes four nodes: the hand and the marker as constants (one object of
    # each type), the role item X, and other items Q. Order: global, role, other, action.
    assert names(ns.now) == [
        "at(hand,Pos)", "at(m1,Pos)",
        "at(X,Pos)", "held(X)", "stored(X)",
        "at(Q,Pos)", "held(Q)", "stored(Q)",
        "action",
    ]  # fmt: skip
    # nodes that mention no item at all are global
    assert [n.kind for n in ns.now[:2]] == ["global", "global"]
    # there are several positions, so the position slot is a free variable
    assert ns.get("at(hand,Pos)").free_vars == ("Pos",)
    # lookup by name ignores whitespace
    assert ns.get(" at( Q , Pos ) ").kind == "other"


def test_observed_slot_types_lists_the_types_seen_in_each_slot() -> None:
    """``observed_slot_types`` reports, per predicate slot, the object types met in play."""
    dom = Grabber()
    slots = observed_slot_types(rollout_states(dom, 200), dom.predicates)
    # the first argument of at is a hand, an item or the marker
    assert slots[("at", 0)] == ("hand", "item", "marker")
    assert slots[("at", 1)] == ("pos",) and slots[("held", 0)] == ("item",)


def test_object_slot_without_observed_types_is_an_error() -> None:
    """Without observed types a broadly typed slot cannot be expanded; the error names it."""
    dom = Grabber()
    s = dom.reset(np.random.default_rng(0))
    # no slot_types argument: slot 0 of at is typed "object", a type no object has
    with pytest.raises(ValueError, match=r"at.*slot 0"):
        generate_nodes(GET, dom.predicates, s.types())


def _spec(name: str, *params: tuple[str, str]) -> OperatorSpec:
    """A bare operator with the given (role, type) parameters; only the parameters matter.

    The termination literal is a placeholder, because an ``OperatorSpec`` must have one.
    """
    return OperatorSpec(name, params, (), (), (), (Literal.parse("done(Z)"),))


def test_two_roles_of_one_type_and_two_other_slots() -> None:
    """Two roles of the same type: every slot can hold either role or another object."""
    objects = {"i1": "item", "i2": "item", "i3": "item"}
    spec = _spec("swap", ("A", "item"), ("B", "item"))
    ns = generate_nodes(spec, {"rel": ("item", "item")}, objects)
    # 3 choices per slot (A, B, other) give 9 nodes: the four role-only ones first, then
    # those with an other variable
    assert names(ns.now)[:-1] == [
        "rel(A,A)", "rel(A,B)", "rel(B,A)", "rel(B,B)",
        "rel(A,Q)", "rel(B,Q)", "rel(Q,A)", "rel(Q,B)", "rel(Q1,Q2)",
    ]  # fmt: skip
    # two other variables in one node are numbered so they can bind different objects
    assert ns.get("rel(Q1,Q2)").other_vars == ("Q1", "Q2")


def test_roles_of_two_types_get_typed_other_variables() -> None:
    """With roles of different types, the other variable carries its type in its name."""
    objects = {"i1": "item", "i2": "item", "h1": "hand", "h2": "hand"}
    spec = _spec("use", ("X", "item"), ("H", "hand"))
    ns = generate_nodes(spec, {"has": ("hand", "item")}, objects)
    # Q_hand and Q_item instead of a bare Q, which would not say what kind of object it is
    expected = ["has(H,X)", "has(H,Q_item)", "has(Q_hand,X)", "has(Q_hand,Q_item)"]
    assert names(ns.now)[:-1] == expected


def test_static_predicates_are_listed_last_and_have_no_next_node() -> None:
    """A predicate that never changes can influence others but is not itself predicted."""
    objects = {"i1": "item", "i2": "item", "x0": "pos", "x1": "pos"}
    # link is declared before held, yet its node comes after the dynamic ones
    preds = {"link": ("pos", "pos"), "held": ("item",)}
    ns = generate_nodes(_spec("get", ("X", "item")), preds, objects, static=frozenset({"link"}))
    assert names(ns.now) == ["held(X)", "held(Q)", "link(Pos,Pos2)", "action"]
    assert ns.get("link(Pos,Pos2)").static
    # no Next node for link, and it is not among the candidates for the state key
    assert names(ns.next) == ["held(X)", "held(Q)", "reward", "terminated"]
    assert names(ns.state_nodes()) == ["held(X)", "held(Q)"]


def test_unknown_node_name_lists_the_valid_ones() -> None:
    """Looking up a name that is not a node fails with a message listing the valid names."""
    with pytest.raises(KeyError, match=r"fuel.*on\(S\)"):
        switches_nodes().get("fuel(S)")


# Checked on both made-up domains: one with boolean facts, one with positions.
@pytest.mark.parametrize("which", ["switches", "grabber"])
def test_every_atom_matches_exactly_one_now_node(which: str) -> None:
    """The nodes partition the atoms of a state: none is lost and none is counted twice.

    If an atom matched no node it could never enter a key; if it matched two, hiding one of
    them would not hide the atom.
    """
    # pick the domain, its node set and one operator instance
    if which == "switches":
        dom: Domain = Switches()
        ns, op = switches_nodes(), TURN_ON.instantiate(("s2",))
    else:
        dom = Grabber(n_items=3)
        ns, op = grabber_nodes(3), GET.instantiate(("i2",))
    # every atom of 500 randomly reached states is matched by exactly one node
    for s in rollout_states(dom, 500):
        for atom in s.atoms:
            hits = [n.name for n in ns.now if n.matches(atom, op.binding, s.types())]
            assert len(hits) == 1, (str(atom), hits)


def test_other_variable_never_matches_the_role_object() -> None:
    """An ``other`` node is about every object of the type except the operator's own."""
    ns = grabber_nodes()
    types = Grabber().reset(np.random.default_rng(0)).types()
    other = ns.get("held(Q)")
    # with X bound to i2: held(i1) is a fact about another item, held(i2) is not
    assert other.matches(Atom.parse("held(i1)"), {"X": "i2"}, types)
    assert not other.matches(Atom.parse("held(i2)"), {"X": "i2"}, types)
    # Q is typed item, so the hand's position does not match at(Q,Pos) either
    assert not ns.get("at(Q,Pos)").matches(Atom.parse("at(hand,x1)"), {"X": "i2"}, types)
