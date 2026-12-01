import numpy as np
import pytest

from reprel.abstraction.nodes import Node, NodeSet, generate_nodes, observed_slot_types
from reprel.core.atoms import Atom, Literal
from reprel.core.domain import Domain
from reprel.core.state import State
from reprel.planning.operators import OperatorSpec
from tests.synthetic_domains import GET, TURN_ON, Grabber, Switches


def rollout_states(dom: Domain, n: int = 500, seed: int = 0) -> list[State]:
    rng = np.random.default_rng(seed)
    states: list[State] = []
    s = dom.reset(rng)
    while len(states) < n:
        states.append(s)
        tr = dom.step(s, dom.actions[int(rng.integers(dom.n_actions))], rng)
        s = dom.reset(rng) if tr.done or rng.random() < 0.05 else tr.next_state
    return states


def names(nodes: tuple[Node, ...]) -> list[str]:
    return [n.name for n in nodes]


def switches_nodes() -> NodeSet:
    dom = Switches()
    s = dom.reset(np.random.default_rng(0))
    return generate_nodes(TURN_ON, dom.predicates, s.types())


def grabber_nodes(n_items: int = 2) -> NodeSet:
    dom = Grabber(n_items=n_items)
    slots = observed_slot_types(rollout_states(dom, 200), dom.predicates)
    s = dom.reset(np.random.default_rng(0))
    return generate_nodes(GET, dom.predicates, s.types(), slot_types=slots)


def test_switches_nodes_kinds_and_order() -> None:
    ns = switches_nodes()
    assert (ns.operator, ns.roles) == ("turn_on", ("S",))
    assert names(ns.now) == [
        "on(S)", "locked(S)", "dusty(S)", "on(Q)", "locked(Q)", "dusty(Q)", "action",
    ]  # fmt: skip
    assert [n.kind for n in ns.now] == ["role"] * 3 + ["other"] * 3 + ["action"]
    assert names(ns.next) == names(ns.now)[:-1] + ["reward", "terminated"]
    assert ns.get("on(Q)").other_vars == ("Q",)


def test_object_slot_expands_and_a_singleton_type_becomes_a_constant() -> None:
    ns = grabber_nodes()
    assert names(ns.now) == [
        "at(hand,Pos)", "at(m1,Pos)",
        "at(X,Pos)", "held(X)", "stored(X)",
        "at(Q,Pos)", "held(Q)", "stored(Q)",
        "action",
    ]  # fmt: skip
    assert [n.kind for n in ns.now[:2]] == ["global", "global"]
    assert ns.get("at(hand,Pos)").free_vars == ("Pos",)
    assert ns.get(" at( Q , Pos ) ").kind == "other"


def test_observed_slot_types_lists_the_types_seen_in_each_slot() -> None:
    dom = Grabber()
    slots = observed_slot_types(rollout_states(dom, 200), dom.predicates)
    assert slots[("at", 0)] == ("hand", "item", "marker")
    assert slots[("at", 1)] == ("pos",) and slots[("held", 0)] == ("item",)


def test_object_slot_without_observed_types_is_an_error() -> None:
    dom = Grabber()
    s = dom.reset(np.random.default_rng(0))
    with pytest.raises(ValueError, match=r"at.*slot 0"):
        generate_nodes(GET, dom.predicates, s.types())


def _spec(name: str, *params: tuple[str, str]) -> OperatorSpec:
    return OperatorSpec(name, params, (), (), (), (Literal.parse("done(Z)"),))


def test_two_roles_of_one_type_and_two_other_slots() -> None:
    objects = {"i1": "item", "i2": "item", "i3": "item"}
    spec = _spec("swap", ("A", "item"), ("B", "item"))
    ns = generate_nodes(spec, {"rel": ("item", "item")}, objects)
    assert names(ns.now)[:-1] == [
        "rel(A,A)", "rel(A,B)", "rel(B,A)", "rel(B,B)",
        "rel(A,Q)", "rel(B,Q)", "rel(Q,A)", "rel(Q,B)", "rel(Q1,Q2)",
    ]  # fmt: skip
    assert ns.get("rel(Q1,Q2)").other_vars == ("Q1", "Q2")


def test_roles_of_two_types_get_typed_other_variables() -> None:
    objects = {"i1": "item", "i2": "item", "h1": "hand", "h2": "hand"}
    spec = _spec("use", ("X", "item"), ("H", "hand"))
    ns = generate_nodes(spec, {"has": ("hand", "item")}, objects)
    expected = ["has(H,X)", "has(H,Q_item)", "has(Q_hand,X)", "has(Q_hand,Q_item)"]
    assert names(ns.now)[:-1] == expected


def test_static_predicates_are_listed_last_and_have_no_next_node() -> None:
    objects = {"i1": "item", "i2": "item", "x0": "pos", "x1": "pos"}
    preds = {"link": ("pos", "pos"), "held": ("item",)}
    ns = generate_nodes(_spec("get", ("X", "item")), preds, objects, static=frozenset({"link"}))
    assert names(ns.now) == ["held(X)", "held(Q)", "link(Pos,Pos2)", "action"]
    assert ns.get("link(Pos,Pos2)").static
    assert names(ns.next) == ["held(X)", "held(Q)", "reward", "terminated"]
    assert names(ns.state_nodes()) == ["held(X)", "held(Q)"]


def test_unknown_node_name_lists_the_valid_ones() -> None:
    with pytest.raises(KeyError, match=r"fuel.*on\(S\)"):
        switches_nodes().get("fuel(S)")


@pytest.mark.parametrize("which", ["switches", "grabber"])
def test_every_atom_matches_exactly_one_now_node(which: str) -> None:
    if which == "switches":
        dom: Domain = Switches()
        ns, op = switches_nodes(), TURN_ON.instantiate(("s2",))
    else:
        dom = Grabber(n_items=3)
        ns, op = grabber_nodes(3), GET.instantiate(("i2",))
    for s in rollout_states(dom, 500):
        for atom in s.atoms:
            hits = [n.name for n in ns.now if n.matches(atom, op.binding, s.types())]
            assert len(hits) == 1, (str(atom), hits)


def test_other_variable_never_matches_the_role_object() -> None:
    ns = grabber_nodes()
    types = Grabber().reset(np.random.default_rng(0)).types()
    other = ns.get("held(Q)")
    assert other.matches(Atom.parse("held(i1)"), {"X": "i2"}, types)
    assert not other.matches(Atom.parse("held(i2)"), {"X": "i2"}, types)
    assert not ns.get("at(Q,Pos)").matches(Atom.parse("at(hand,x1)"), {"X": "i2"}, types)
