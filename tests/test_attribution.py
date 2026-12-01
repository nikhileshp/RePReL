import numpy as np

from reprel.core.atoms import Atom
from reprel.core.state import State
from reprel.verification.attribution import attribute
from tests.synthetic_domains import Switches

OBJECTS = Switches().reset(np.random.default_rng(0)).objects


def marked(names: frozenset[str]) -> State:
    """A state that simply records which nodes were changed."""
    return State(frozenset(Atom("changed", (n,)) for n in names), OBJECTS)


def changed_in(state: State) -> frozenset[str]:
    return frozenset(a.args[0] for a in state.atoms)


def test_single_changed_node_is_responsible_without_any_retest() -> None:
    calls: list[State] = []

    def retest(state: State) -> bool:
        calls.append(state)
        return True

    out = attribute(marked(frozenset({"a"})), frozenset({"a"}), retest, marked)
    assert [(x.responsible, x.minimal) for x in out] == [(("a",), True)] and calls == []


def test_the_node_that_suffices_is_named_and_the_pair_is_reduced_to_it() -> None:
    all_three = frozenset({"a", "b", "c"})
    out = attribute(marked(all_three), all_three, lambda s: "b" in changed_in(s), marked)
    assert [x.responsible for x in out] == [("b",)]
    assert changed_in(out[0].state) == {"b"}


def test_every_node_that_suffices_alone_gets_its_own_attribution() -> None:
    both = frozenset({"a", "b"})
    out = attribute(marked(both), both, lambda s: True, marked)
    assert [x.responsible for x in out] == [("a",), ("b",)]


def test_joint_cause_is_reduced_to_the_nodes_that_are_needed_together() -> None:
    all_three = frozenset({"a", "b", "c"})
    out = attribute(marked(all_three), all_three, lambda s: {"a", "c"} <= changed_in(s), marked)
    assert [(x.responsible, x.minimal) for x in out] == [(("a", "c"), True)]
    assert changed_in(out[0].state) == {"a", "c"}


def test_a_subset_that_is_not_legal_is_skipped_and_the_result_marked_not_minimal() -> None:
    all_three = frozenset({"a", "b", "c"})

    def apply(names: frozenset[str]) -> State | None:
        return None if names == {"a", "c"} else marked(names)

    out = attribute(marked(all_three), all_three, lambda s: {"a", "c"} <= changed_in(s), apply)
    assert out[0].responsible == ("a", "b", "c") or not out[0].minimal
    assert not out[0].minimal
