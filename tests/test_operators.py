import pytest

from reprel.core.atoms import Atom, Literal, Obj
from reprel.core.state import State
from reprel.planning.operators import OperatorInstance, OperatorSpec

OBJECTS = frozenset(
    {
        Obj("taxi", "taxi"),
        Obj("p1", "passenger"),
        Obj("p2", "passenger"),
        Obj("l_0_0", "location"),
        Obj("l_0_1", "location"),
    }
)
SIGNATURE = {
    "at": ("object", "location"),
    "in": ("passenger", "taxi"),
    "dest": ("passenger", "location"),
    "delivered": ("passenger",),
}


def make_state(*atoms: str) -> State:
    return State(frozenset(Atom.parse(a) for a in atoms), OBJECTS)


PICKUP = OperatorSpec(
    name="pickup",
    params=(("P", "passenger"),),
    preconditions=tuple(
        Literal.parse(t) for t in ["at(taxi,L0)", "at(P,L)", "not in(P,taxi)", "not delivered(P)"]
    ),
    add=(Atom.parse("in(P,taxi)"), Atom.parse("at(taxi,L)")),
    delete=(Atom.parse("at(P,L)"), Atom.parse("at(taxi,L0)")),
    termination=(Literal.parse("in(P,taxi)"),),
    terminal_reward=10.0,
)


def test_spec_roles_and_instantiate() -> None:
    assert PICKUP.roles == ("P",)
    inst = PICKUP.instantiate(("p1",))
    assert inst.name == "pickup" and inst.args == ("p1",)
    assert inst.binding == {"P": "p1"}
    assert str(inst) == "pickup(p1)"
    assert inst.key == ("pickup", ("p1",))
    assert hash(inst) == hash(PICKUP.instantiate(("p1",)))
    with pytest.raises(ValueError):
        PICKUP.instantiate(("p1", "p2"))


def test_applicable_binds_existential_variables() -> None:
    s = make_state("at(taxi,l_0_1)", "at(p1,l_0_0)", "at(p2,l_0_1)")
    theta = PICKUP.applicable(s, {"P": "p1"}, signature=SIGNATURE)
    assert theta == {"P": "p1", "L0": "l_0_1", "L": "l_0_0"}
    boarded = s.with_atoms(add=[Atom.parse("in(p1,taxi)")])
    assert PICKUP.applicable(boarded, {"P": "p1"}, signature=SIGNATURE) is None


def test_apply_uses_the_found_binding() -> None:
    s = make_state("at(taxi,l_0_1)", "at(p1,l_0_0)", "at(p2,l_0_1)")
    nxt = PICKUP.apply(s, {"P": "p1"}, signature=SIGNATURE)
    assert nxt is not None
    assert nxt.atoms == frozenset(
        Atom.parse(a) for a in ["in(p1,taxi)", "at(taxi,l_0_0)", "at(p2,l_0_1)"]
    )
    assert PICKUP.apply(s, {"P": "taxi"}, signature=SIGNATURE) is None


def test_apply_when_delete_and_add_overlap_keeps_added_atom() -> None:
    s = make_state("at(taxi,l_0_0)", "at(p1,l_0_0)")
    nxt = PICKUP.apply(s, {"P": "p1"}, signature=SIGNATURE)
    assert nxt is not None and nxt.holds(Atom.parse("at(taxi,l_0_0)"))


def test_instance_termination_and_subtask_reward() -> None:
    inst = PICKUP.instantiate(("p1",))
    before = make_state("at(taxi,l_0_0)", "at(p1,l_0_0)")
    after = make_state("at(taxi,l_0_0)", "in(p1,taxi)")
    assert not inst.is_terminated(before, signature=SIGNATURE)
    assert inst.is_terminated(after, signature=SIGNATURE)
    assert inst.subtask_reward(-0.1, before, signature=SIGNATURE) == pytest.approx(-0.1)
    assert inst.subtask_reward(9.9, after, signature=SIGNATURE) == pytest.approx(19.9)


def test_instance_is_frozen() -> None:
    inst = OperatorInstance(PICKUP, ("p1",))
    with pytest.raises(AttributeError):
        inst.args = ("p2",)  # type: ignore[misc]


def test_spec_rejects_effect_variables_that_are_never_bound() -> None:
    with pytest.raises(ValueError):
        OperatorSpec(
            name="bad",
            params=(("P", "passenger"),),
            preconditions=(),
            add=(Atom.parse("at(P,L)"),),
            delete=(),
            termination=(),
        )


def test_applicable_rejects_unknown_object_even_for_untyped_role() -> None:
    spec = OperatorSpec(
        name="noop",
        params=(("X", "object"),),
        preconditions=(),
        add=(),
        delete=(),
        termination=(),
    )
    s = make_state("at(taxi,l_0_0)")
    assert spec.applicable(s, {"X": "ghost"}, signature=SIGNATURE) is None
    assert spec.applicable(s, {"X": "taxi"}, signature=SIGNATURE) == {"X": "taxi"}


# A pickup operator whose precondition says where the subtask makes sense (its scope): the
# taxi is somewhere, P is waiting somewhere, nobody is aboard, and P is not yet delivered.
# In "not in(Q,taxi)" the variable Q is not a parameter, so the literal means "there is no
# passenger at all in the taxi". The executor's failure rule and the verifier both evaluate
# this precondition on single states.
PICKUP_WITH_SCOPE = OperatorSpec(
    name="pickup",
    params=(("P", "passenger"),),
    preconditions=(
        Literal.parse("at(taxi,L0)"),
        Literal.parse("at(P,L)"),
        Literal.parse("not in(Q,taxi)"),
        Literal.parse("not delivered(P)"),
    ),
    add=(Atom.parse("in(P,taxi)"),),
    delete=(Atom.parse("at(P,L)"),),
    termination=(Literal.parse("in(P,taxi)"),),
)


def test_precondition_holds_while_nobody_is_aboard() -> None:
    """``precondition_holds`` is true when every precondition literal can be satisfied."""
    op = PICKUP_WITH_SCOPE.instantiate(("p1",))
    # p1 waits at one cell, p2 waits at the taxi's cell, and the taxi is empty
    s = make_state("at(taxi,l_0_0)", "at(p1,l_0_1)", "at(p2,l_0_0)")
    assert op.precondition_holds(s, signature=SIGNATURE)


def test_precondition_fails_when_another_passenger_is_aboard() -> None:
    """A negated literal with a free variable fails as soon as any object satisfies it."""
    op = PICKUP_WITH_SCOPE.instantiate(("p1",))
    # p2 rides: "not in(Q,taxi)" is false with Q = p2, although the operator is about p1
    s = make_state("at(taxi,l_0_0)", "at(p1,l_0_1)", "in(p2,taxi)")
    assert not op.precondition_holds(s, signature=SIGNATURE)


def test_precondition_fails_when_the_role_object_is_delivered() -> None:
    """A negated literal about the operator's own object is checked for that object."""
    op = PICKUP_WITH_SCOPE.instantiate(("p1",))
    # p1 is already delivered, so picking it up is out of scope
    s = make_state("at(taxi,l_0_0)", "at(p1,l_0_1)", "delivered(p1)")
    assert not op.precondition_holds(s, signature=SIGNATURE)
