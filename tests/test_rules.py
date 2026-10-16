from reprel.core.atoms import Atom, Literal
from reprel.structure.rules import (
    REWARD,
    Context,
    Example,
    Rule,
    constants_of,
    covers,
    is_pure,
    lift_effect,
    neighbourhood,
    pattern_of,
    type_of_variable,
    variable_name,
)
from tests.chain import SIGNATURE, chain_records, chain_state


def test_variable_names_round_trip_their_type() -> None:
    assert variable_name("location", 2) == "Location2"
    assert type_of_variable("Location2") == "location"
    assert type_of_variable("Dir1") == "dir"
    assert type_of_variable("Object0") == "object"


def test_constants_are_the_singleton_type_objects() -> None:
    assert constants_of(chain_state("c0", "c1")) == frozenset({"a", "k"})


def test_pattern_of_keeps_bound_variables_and_constants() -> None:
    inverse = {"k": "K", "east": "Dir1"}
    assert pattern_of(Atom("at", ("a", "c0")), inverse, frozenset({"a"})) == Atom("at", ("a", "_"))
    assert pattern_of(Atom("at", ("k", "c0")), inverse, frozenset({"a"})) == Atom("at", ("K", "_"))
    assert pattern_of(Atom("wall", ("c2", "east")), inverse, frozenset()) == Atom(
        "wall", ("_", "Dir1")
    )


def test_lift_effect_labels_added_and_removed_atoms_of_the_target() -> None:
    rec = next(
        r for r in chain_records() if r.action == "east" and r.state == chain_state("c0", "c1")
    )
    label = lift_effect(rec, {"K": "k", "Dir1": "east"}, frozenset({"a"}), Atom("at", ("a", "_")))
    assert label == frozenset(
        {Literal(Atom("at", ("a", "_")), True), Literal(Atom("at", ("a", "_")), False)}
    )
    assert lift_effect(rec, {"K": "k"}, frozenset({"a"}), Atom("at", ("K", "_"))) == frozenset()


def test_neighbourhood_depth1_lifts_atoms_touching_bound_objects() -> None:
    ex = Example(
        chain_state("c2", "c1"), {"K": "k", "Dir1": "east"}, frozenset({"a"}), frozenset()
    )
    shown = {str(lit) for lit in neighbourhood(ex, 1, SIGNATURE)}
    # introduced objects are named in sorted order: c1 -> Cell1, c2 -> Cell2
    assert "at(a,Cell2)" in shown
    assert "wall(Cell2,Dir1)" in shown  # wall east of c2 is positive
    assert "not hold(K)" in shown  # negative over bound objects
    assert "at(K,Cell1)" in shown  # key cell introduced as its own variable
    assert "not wall(Cell1,Dir1)" in shown  # absent wall over reached objects


def test_neighbourhood_depth2_reaches_atoms_of_introduced_objects() -> None:
    # No action variable here, so walls are only reachable through the cells (depth 2).
    ex = Example(chain_state("c0", "c2"), {"K": "k"}, frozenset({"a"}), frozenset())
    d1 = {str(lit) for lit in neighbourhood(ex, 1, SIGNATURE)}
    d2 = {str(lit) for lit in neighbourhood(ex, 2, SIGNATURE)}
    assert not any(s.startswith("wall(") for s in d1)
    assert any(s.startswith("wall(") for s in d2)
    assert d1 <= d2


def test_covers_and_is_pure_use_the_context_binding() -> None:
    ctx = Context("get", Atom("move", ("Dir1",)))
    blocked = Rule(
        ctx,
        (Literal(Atom("at", ("a", "Cell1"))), Literal(Atom("wall", ("Cell1", "Dir1")))),
        frozenset(),
    )
    ex_blocked = Example(
        chain_state("c2", "c1"), {"Dir1": "east", "K": "k"}, frozenset({"a"}), frozenset()
    )
    ex_free = Example(
        chain_state("c1", "c1"),
        {"Dir1": "east", "K": "k"},
        frozenset({"a"}),
        frozenset({Literal(Atom("at", ("a", "_"))), Literal(Atom("at", ("a", "_")), False)}),
    )
    assert covers(blocked, ex_blocked, SIGNATURE)
    assert not covers(blocked, ex_free, SIGNATURE)
    assert is_pure(blocked, [ex_blocked, ex_free], SIGNATURE)
    too_general = Rule(ctx, (Literal(Atom("at", ("a", "Cell1"))),), frozenset())
    assert not is_pure(too_general, [ex_blocked, ex_free], SIGNATURE)


def test_reward_label_is_a_float_and_rules_hash() -> None:
    ctx = Context("get", Atom("pick", ()))
    r = Rule(ctx, (), -1.0)
    assert r.label == -1.0 and REWARD == "R"
    assert hash(r) == hash(Rule(ctx, (), -1.0))


def test_neighbourhood_only_introduces_uniquely_determined_objects() -> None:
    # Taxi: with the direction bound, every wall(l,north) atom would otherwise introduce its
    # own location variable (one per wall in the grid) and matching would backtrack over all
    # of them. Only objects uniquely determined by reached ones may be introduced.
    import numpy as np

    from reprel.domains.taxi import TaxiConfig, TaxiDomain
    from reprel.structure.rules import lift_action

    dom = TaxiDomain(TaxiConfig(num_passengers=2))
    s = dom.reset(np.random.default_rng(0))
    _, theta = lift_action(dom, "north", s)
    theta["P"] = "p1"
    ex = Example(s, theta, constants_of(s), frozenset())
    d1 = neighbourhood(ex, 1, dom.predicates)
    locations = {v for lit in d1 for v in lit.atom.variables() if v.startswith("Location")}
    assert len(locations) <= 3  # taxi cell, passenger cell, destination
    d2 = {str(lit) for lit in neighbourhood(ex, 2, dom.predicates)}
    assert any(("wall(" in text) and "Dir1" in text for text in d2)


def test_neighbourhood_reaches_an_object_sharing_a_cell_with_a_reached_one() -> None:
    # Taxi and p2 are at the same cell; p2 is uniquely determined by at(?,cell) once the
    # taxi's own atom (already reached) is discounted.
    from reprel.core.atoms import Obj
    from reprel.core.state import State

    objects = frozenset(
        [Obj("taxi", "taxi"), Obj("p1", "passenger"), Obj("p2", "passenger"),
         Obj("l_0_0", "location"), Obj("l_1_1", "location"), Obj("north", "dir")]
    )
    atoms = [
        Atom("at", ("taxi", "l_1_1")),
        Atom("at", ("p2", "l_1_1")),
        Atom("at", ("p1", "l_0_0")),
    ]
    s = State(frozenset(atoms), objects)
    sig = {"at": ("object", "location"), "delivered": ("passenger",)}
    ex = Example(s, {"P": "p1"}, constants_of(s), frozenset())
    d2 = {str(lit) for lit in neighbourhood(ex, 2, sig)}
    assert "at(Passenger1,Location2)" in d2 or "at(Passenger1,Location1)" in d2
    assert any(text.startswith("not delivered(Passenger1)") for text in d2)


def test_covers_binds_existentials_only_to_objects_of_their_type() -> None:
    # at's first slot is `object`, so slot typing alone would let Passenger1 bind to the taxi.
    from reprel.core.atoms import Obj
    from reprel.core.state import State

    objects = frozenset(
        [Obj("taxi", "taxi"), Obj("p1", "passenger"), Obj("p2", "passenger"),
         Obj("l_0_0", "location"), Obj("l_1_1", "location")]
    )
    sig = {"at": ("object", "location")}
    alone = State(frozenset([Atom("at", ("taxi", "l_1_1")), Atom("at", ("p1", "l_0_0")),
                             Atom("at", ("p2", "l_0_0"))]), objects)
    shared = State(frozenset([Atom("at", ("taxi", "l_1_1")), Atom("at", ("p1", "l_0_0")),
                              Atom("at", ("p2", "l_1_1"))]), objects)
    rule = Rule(Context("pickup", Atom("pickup", ())),
                (Literal(Atom("at", ("Passenger1", "Location2"))),
                 Literal(Atom("at", ("taxi", "Location2")))), frozenset())
    ex_alone = Example(alone, {"P": "p1"}, constants_of(alone), frozenset())
    ex_shared = Example(shared, {"P": "p1"}, constants_of(shared), frozenset())
    assert not covers(rule, ex_alone, sig)
    assert covers(rule, ex_shared, sig)
