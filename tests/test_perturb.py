from collections.abc import Iterator, Sequence

import numpy as np

from reprel.abstraction.node_abstraction import NodeAbstraction
from reprel.abstraction.nodes import Node, NodeSet, generate_nodes, observed_slot_types
from reprel.core.atoms import Atom
from reprel.core.state import State
from reprel.planning.operators import OperatorInstance
from reprel.verification.adapter import make_adapter
from reprel.verification.perturb import (
    DefaultPerturber,
    Perturbation,
    perturber_for,
    transplant,
)
from tests.synthetic_domains import GET, Grabber, GrabberAdapter
from tests.test_nodes import rollout_states

DOM = Grabber(n_items=3)
OBJECTS = DOM.reset(np.random.default_rng(0)).objects
ADAPTER = make_adapter(DOM)
OP = GET.instantiate(("i2",))
KEPT_NAMES = frozenset({"at(hand,Pos)", "at(X,Pos)", "held(X)"})


def node_set() -> NodeSet:
    slots = observed_slot_types(rollout_states(DOM, 200), DOM.predicates)
    return generate_nodes(GET, DOM.predicates, {o.name: o.type for o in OBJECTS}, slot_types=slots)


NODES = node_set()
KEPT = [n for n in NODES.state_nodes() if n.name in KEPT_NAMES]
HIDDEN = [n for n in NODES.state_nodes() if n.name not in KEPT_NAMES]
ABSTRACTION = NodeAbstraction({"get": KEPT_NAMES}, {"get": NODES})


def state(*texts: str) -> State:
    return State(frozenset(Atom.parse(t) for t in ("at(m1,x4)", *texts)), OBJECTS)


BASE = state("at(hand,x2)", "at(i1,x1)", "at(i2,x3)", "at(i3,x4)")
DONOR = state("at(hand,x0)", "at(i1,x2)", "at(i2,x1)", "held(i3)")
EXPECTED = state("at(hand,x2)", "at(i1,x2)", "at(i2,x3)", "held(i3)")


def others() -> list[Node]:
    return [n for n in HIDDEN if n.kind == "other"]


def run(p: DefaultPerturber, n: int = 40, seed: int = 0, base: State = BASE) -> list[Perturbation]:
    return list(p.perturb(base, OP, HIDDEN, KEPT, np.random.default_rng(seed), n))


# ------------------------------------------------------------------ A4b: transplant, donors
def test_transplant_replaces_only_the_atoms_of_the_named_nodes() -> None:
    assert transplant(BASE, DONOR, OP, others()) == EXPECTED
    only_position = transplant(BASE, DONOR, OP, [NODES.get("at(Q,Pos)")])
    assert only_position == state("at(hand,x2)", "at(i1,x2)", "at(i2,x3)")


def test_donor_proposals_for_a_known_base_are_the_expected_states() -> None:
    p = DefaultPerturber(ADAPTER, [(BASE, OP), (DONOR, OP)], kinds=("donor",))
    found = run(p)
    assert {x.state for x in found} == {EXPECTED}  # partial transplants are illegal and dropped
    assert found[0].kind == "donor"
    assert found[0].changed == frozenset({"at(Q,Pos)", "held(Q)"})


def test_perturbed_states_keep_the_key_and_report_exactly_what_changed() -> None:
    pool = [(s, OP) for s in rollout_states(DOM, 300) if OP.precondition_holds(s)]
    p = DefaultPerturber(ADAPTER, pool, kinds=("donor",))
    found = run(p, n=60)
    assert len(found) > 10
    for x in found:
        assert ABSTRACTION.abstract(x.state, OP) == ABSTRACTION.abstract(BASE, OP)
        differing = {
            n.name for n in HIDDEN
            if {a for a in x.state.atoms if n.matches(a, OP.binding, BASE.types())}
            != {a for a in BASE.atoms if n.matches(a, OP.binding, BASE.types())}
        }  # fmt: skip
        assert x.changed == differing and differing


def test_donor_from_another_operator_instance_is_never_used() -> None:
    p = DefaultPerturber(ADAPTER, [(DONOR, GET.instantiate(("i1",)))], kinds=("donor",))
    assert run(p) == [] and p.no_donor > 0


# ------------------------------------------------------------------ A4c: edits, collisions
def big_pool() -> list[tuple[State, OperatorInstance]]:
    return [(s, OP) for s in rollout_states(DOM, 300) if OP.precondition_holds(s)]


def test_every_yielded_state_is_valid_for_all_kinds() -> None:
    p = DefaultPerturber(ADAPTER, big_pool())
    for seed in range(5):
        found = run(p, n=50, seed=seed)
        assert found and all(ADAPTER.is_valid(x.state) and x.state != BASE for x in found)
    assert {x.kind for x in run(p, n=200)} == {"donor", "edit", "collision"}


def test_node_whose_range_has_one_value_gets_no_edit() -> None:
    p = DefaultPerturber(ADAPTER, [], kinds=("edit",))
    run(p, n=200)
    assert p.proposals[("edit", "at(m1,Pos)")] == 0
    assert p.proposals[("edit", "at(Q,Pos)")] > 0


def test_collision_moves_another_object_onto_a_value_the_key_holds() -> None:
    p = DefaultPerturber(ADAPTER, [], kinds=("collision",))
    found = run(p, n=30)
    assert found and all(x.kind == "collision" for x in found)
    for x in found:
        moved = x.state.atoms - BASE.atoms
        assert all(a.pred == "at" and a.args[0] in ("i1", "i3") for a in moved)
        assert {a.args[1] for a in moved} <= {"x2", "x3"}  # hand position, role item position


def test_same_seed_gives_the_same_sequence() -> None:
    first = run(DefaultPerturber(ADAPTER, big_pool()), seed=7)
    second = run(DefaultPerturber(ADAPTER, big_pool()), seed=7)
    assert first == second


def test_counts_add_up() -> None:
    p = DefaultPerturber(ADAPTER, big_pool())
    found = run(p, n=80)
    assert sum(p.accepted.values()) >= len(found)
    assert all(p.accepted[k] <= p.proposals[k] for k in p.accepted)
    assert p.invalid + len(found) <= p.attempts


def test_adapter_supplied_perturber_replaces_the_default() -> None:
    class Fixed:
        def perturb(
            self, state: State, op: OperatorInstance, hidden: Sequence[Node],
            kept: Sequence[Node], rng: np.random.Generator, n: int,
        ) -> Iterator[Perturbation]:  # fmt: skip
            yield Perturbation(EXPECTED, "donor", frozenset({"held(Q)"}))

    class Custom(GrabberAdapter):
        def perturber(self, pool: Sequence[tuple[State, OperatorInstance]]) -> Fixed:
            return Fixed()

    assert isinstance(perturber_for(Custom(DOM), []), Fixed)
    assert isinstance(perturber_for(ADAPTER, []), DefaultPerturber)
