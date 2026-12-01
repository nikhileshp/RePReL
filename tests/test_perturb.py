"""Tests of the perturber: making a second state that differs from a base in hidden nodes only.

The verifier needs pairs of states with the same key. It gets them by taking a recorded base
state and changing only atoms of hidden nodes, in three ways: ``donor`` (copy the hidden part
of another recorded state), ``edit`` (change one hidden atom) and ``collision`` (an edit that
moves something onto a value a kept node holds). The examples use ``get(i2)`` in Grabber.
"""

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

# Grabber with three items: i2 is the operator's own, i1 and i3 are "other" items.
DOM = Grabber(n_items=3)
# The typed objects of the domain, needed to build states by hand.
OBJECTS = DOM.reset(np.random.default_rng(0)).objects
# The adapter decides which proposed states are legal.
ADAPTER = make_adapter(DOM)
# The operator instance every test perturbs for.
OP = GET.instantiate(("i2",))
# The kept set: facts about the hand and the operator's own item. Everything else is hidden.
KEPT_NAMES = frozenset({"at(hand,Pos)", "at(X,Pos)", "held(X)"})


def node_set() -> NodeSet:
    """Node set of ``get`` for the three-item Grabber."""
    # the broadly typed slot of at(object,pos) is resolved from random play
    slots = observed_slot_types(rollout_states(DOM, 200), DOM.predicates)
    return generate_nodes(GET, DOM.predicates, {o.name: o.type for o in OBJECTS}, slot_types=slots)


# The nodes of get, split into the kept ones and the hidden ones (the ones to perturb).
NODES = node_set()
KEPT = [n for n in NODES.state_nodes() if n.name in KEPT_NAMES]
HIDDEN = [n for n in NODES.state_nodes() if n.name not in KEPT_NAMES]
# The abstraction for the kept set, used to check that a perturbed state has the same key.
ABSTRACTION = NodeAbstraction({"get": KEPT_NAMES}, {"get": NODES})


def state(*texts: str) -> State:
    """A Grabber state from atom texts; the marker's fixed position is always added."""
    return State(frozenset(Atom.parse(t) for t in ("at(m1,x4)", *texts)), OBJECTS)


# A worked example. BASE supplies the kept part (hand at x2, i2 at x3); DONOR supplies the
# facts about the other items (i1 at x2, i3 held); EXPECTED is the combination of the two.
BASE = state("at(hand,x2)", "at(i1,x1)", "at(i2,x3)", "at(i3,x4)")
DONOR = state("at(hand,x0)", "at(i1,x2)", "at(i2,x1)", "held(i3)")
EXPECTED = state("at(hand,x2)", "at(i1,x2)", "at(i2,x3)", "held(i3)")


def others() -> list[Node]:
    """The hidden nodes about other items: ``at(Q,Pos)``, ``held(Q)`` and ``stored(Q)``."""
    return [n for n in HIDDEN if n.kind == "other"]


def run(p: DefaultPerturber, n: int = 40, seed: int = 0, base: State = BASE) -> list[Perturbation]:
    """Up to ``n`` perturbations of ``base`` from perturber ``p``, with a seeded generator."""
    return list(p.perturb(base, OP, HIDDEN, KEPT, np.random.default_rng(seed), n))


# ------------------------------------------------------------------ A4b: transplant, donors
def test_transplant_replaces_only_the_atoms_of_the_named_nodes() -> None:
    """``transplant`` swaps in the donor's atoms for the given nodes and nothing else."""
    # all other-item nodes: the base keeps its hand and i2, and gets the donor's i1 and i3
    assert transplant(BASE, DONOR, OP, others()) == EXPECTED
    # the position node alone: i1 moves to x2 and i3 loses its position (the donor has no
    # at atom for it) without becoming held. transplant does not check legality; the
    # perturber does that afterwards.
    only_position = transplant(BASE, DONOR, OP, [NODES.get("at(Q,Pos)")])
    assert only_position == state("at(hand,x2)", "at(i1,x2)", "at(i2,x3)")


def test_donor_proposals_for_a_known_base_are_the_expected_states() -> None:
    """With one possible donor, the only state that comes out is the hand-computed one."""
    # the pool holds the base and the donor, both recorded under get(i2); donors only
    p = DefaultPerturber(ADAPTER, [(BASE, OP), (DONOR, OP)], kinds=("donor",))
    found = run(p)
    assert {x.state for x in found} == {EXPECTED}  # partial transplants are illegal and dropped
    assert found[0].kind == "donor"
    # the perturbation reports the hidden nodes in which it differs from the base
    assert found[0].changed == frozenset({"at(Q,Pos)", "held(Q)"})


def test_perturbed_states_keep_the_key_and_report_exactly_what_changed() -> None:
    """Donor perturbations leave the kept part alone, and ``changed`` is accurate.

    The verifier relies on ``changed`` to know which hidden node a pair contrasts.
    """
    # a realistic donor pool: states of random play in which get(i2) can run
    pool = [(s, OP) for s in rollout_states(DOM, 300) if OP.precondition_holds(s)]
    p = DefaultPerturber(ADAPTER, pool, kinds=("donor",))
    found = run(p, n=60)
    # enough perturbations for the loop below to mean something
    assert len(found) > 10
    for x in found:
        # same key as the base: the kept atoms were not touched
        assert ABSTRACTION.abstract(x.state, OP) == ABSTRACTION.abstract(BASE, OP)
        # recompute, independently of the perturber, which hidden nodes have different atoms
        differing = {
            n.name for n in HIDDEN
            if {a for a in x.state.atoms if n.matches(a, OP.binding, BASE.types())}
            != {a for a in BASE.atoms if n.matches(a, OP.binding, BASE.types())}
        }  # fmt: skip
        # the reported set equals the recomputed one, and something did change
        assert x.changed == differing and differing


def test_donor_from_another_operator_instance_is_never_used() -> None:
    """Donors are taken only from states recorded under the same operator instance."""
    # the only state in the pool was recorded under get(i1), not get(i2)
    p = DefaultPerturber(ADAPTER, [(DONOR, GET.instantiate(("i1",)))], kinds=("donor",))
    # nothing is produced, and the perturber counted the attempts that found no donor
    assert run(p) == [] and p.no_donor > 0


# ------------------------------------------------------------------ A4c: edits, collisions
def big_pool() -> list[tuple[State, OperatorInstance]]:
    """A donor pool from random play: the states in which ``get(i2)`` can run."""
    return [(s, OP) for s in rollout_states(DOM, 300) if OP.precondition_holds(s)]


def test_every_yielded_state_is_valid_for_all_kinds() -> None:
    """Whatever the kind of proposal, only legal states different from the base come out."""
    # default kinds: donor, edit and collision mixed
    p = DefaultPerturber(ADAPTER, big_pool())
    for seed in range(5):
        found = run(p, n=50, seed=seed)
        assert found and all(ADAPTER.is_valid(x.state) and x.state != BASE for x in found)
    # in a larger sample all three kinds occur
    assert {x.kind for x in run(p, n=200)} == {"donor", "edit", "collision"}


def test_node_whose_range_has_one_value_gets_no_edit() -> None:
    """A fact that cannot take another value is never proposed for an edit."""
    # edits only, with an empty donor pool
    p = DefaultPerturber(ADAPTER, [], kinds=("edit",))
    run(p, n=200)
    # the marker always stands on the last position, so there is nothing to change it to
    assert p.proposals[("edit", "at(m1,Pos)")] == 0
    # the position of another item can change, and edits of it were proposed
    assert p.proposals[("edit", "at(Q,Pos)")] > 0


def test_collision_moves_another_object_onto_a_value_the_key_holds() -> None:
    """A collision puts another item exactly where the hand or the role item is.

    Such states are the ones where another object can interfere (in Grabber, the grab takes
    the wrong item), and they are rare under random edits, so they are proposed on purpose.
    """
    p = DefaultPerturber(ADAPTER, [], kinds=("collision",))
    found = run(p, n=30)
    assert found and all(x.kind == "collision" for x in found)
    for x in found:
        # the atoms the perturbed state has and the base does not: the moved item's position
        moved = x.state.atoms - BASE.atoms
        # only another item (i1 or i3) was moved
        assert all(a.pred == "at" and a.args[0] in ("i1", "i3") for a in moved)
        assert {a.args[1] for a in moved} <= {"x2", "x3"}  # hand position, role item position


def test_same_seed_gives_the_same_sequence() -> None:
    """The perturber is deterministic given its seed, so a verifier run can be repeated."""
    first = run(DefaultPerturber(ADAPTER, big_pool()), seed=7)
    second = run(DefaultPerturber(ADAPTER, big_pool()), seed=7)
    assert first == second


def test_counts_add_up() -> None:
    """The perturber's own statistics are consistent with what it yielded."""
    p = DefaultPerturber(ADAPTER, big_pool())
    found = run(p, n=80)
    # accepted is counted per changed node, so one state may count more than once
    assert sum(p.accepted.values()) >= len(found)
    # a (kind, node) pair cannot be accepted more often than it was proposed
    assert all(p.accepted[k] <= p.proposals[k] for k in p.accepted)
    # each attempt ends in at most one of: an illegal state, a yielded state
    assert p.invalid + len(found) <= p.attempts


def test_adapter_supplied_perturber_replaces_the_default() -> None:
    """A domain can bring its own perturber by giving its adapter a ``perturber`` method."""

    class Fixed:
        """A perturber that always proposes the same state."""

        def perturb(
            self, state: State, op: OperatorInstance, hidden: Sequence[Node],
            kept: Sequence[Node], rng: np.random.Generator, n: int,
        ) -> Iterator[Perturbation]:  # fmt: skip
            """Yield one fixed perturbation, whatever the arguments."""
            yield Perturbation(EXPECTED, "donor", frozenset({"held(Q)"}))

    class Custom(GrabberAdapter):
        """The Grabber adapter with a ``perturber`` factory added."""

        def perturber(self, pool: Sequence[tuple[State, OperatorInstance]]) -> Fixed:
            """Return the fixed perturber; the donor pool is not needed."""
            return Fixed()

    # the adapter's own perturber is used when there is one, the default otherwise
    assert isinstance(perturber_for(Custom(DOM), []), Fixed)
    assert isinstance(perturber_for(ADAPTER, []), DefaultPerturber)
