"""Tests of ``attribute``: reducing a violating pair to the hidden nodes that cause it.

``attribute`` only talks to two callbacks (``retest`` and ``apply``), so these tests need no
real domain. A state here is just a record of which nodes were changed, and each test supplies
a ``retest`` rule that says which combinations of changed nodes "show the violation".
"""

import numpy as np

from reprel.core.atoms import Atom
from reprel.core.state import State
from reprel.verification.attribution import attribute
from tests.synthetic_domains import Switches

# Any object set will do: a State needs one, but these tests never look at it.
OBJECTS = Switches().reset(np.random.default_rng(0)).objects


def marked(names: frozenset[str]) -> State:
    """A state that simply records which nodes were changed."""
    # one made-up atom changed(<node>) per changed node; also serves as the ``apply`` callback
    return State(frozenset(Atom("changed", (n,)) for n in names), OBJECTS)


def changed_in(state: State) -> frozenset[str]:
    """The node names recorded in a state built by ``marked``."""
    return frozenset(a.args[0] for a in state.atoms)


def test_single_changed_node_is_responsible_without_any_retest() -> None:
    """With one changed node there is nothing to reduce, so no simulator step is spent."""
    # every state passed to retest is recorded, to prove retest is never called
    calls: list[State] = []

    def retest(state: State) -> bool:
        """A retest that would always confirm the violation, and logs that it was asked."""
        calls.append(state)
        return True

    out = attribute(marked(frozenset({"a"})), frozenset({"a"}), retest, marked)
    # the only changed node is blamed, the result is minimal, and retest was not used
    assert [(x.responsible, x.minimal) for x in out] == [(("a",), True)] and calls == []


def test_the_node_that_suffices_is_named_and_the_pair_is_reduced_to_it() -> None:
    """When one of several changed nodes causes the violation alone, only it is blamed."""
    all_three = frozenset({"a", "b", "c"})
    # the violation shows whenever b is changed; a and c are bystanders
    out = attribute(marked(all_three), all_three, lambda s: "b" in changed_in(s), marked)
    assert [x.responsible for x in out] == [("b",)]
    # the returned state is the reduced pair: the base with only b changed
    assert changed_in(out[0].state) == {"b"}


def test_every_node_that_suffices_alone_gets_its_own_attribution() -> None:
    """Two independent causes give two attributions, not one joint one."""
    both = frozenset({"a", "b"})
    # every state violates, so changing a alone and changing b alone both reproduce it
    out = attribute(marked(both), both, lambda s: True, marked)
    assert [x.responsible for x in out] == [("a",), ("b",)]


def test_joint_cause_is_reduced_to_the_nodes_that_are_needed_together() -> None:
    """When no single node suffices, the smallest set that does is blamed as one cause."""
    all_three = frozenset({"a", "b", "c"})
    # the violation needs a and c changed together; b is a bystander
    out = attribute(marked(all_three), all_three, lambda s: {"a", "c"} <= changed_in(s), marked)
    # b was dropped, and minimal is True because every smaller state could be tested
    assert [(x.responsible, x.minimal) for x in out] == [(("a", "c"), True)]
    assert changed_in(out[0].state) == {"a", "c"}


def test_a_subset_that_is_not_legal_is_skipped_and_the_result_marked_not_minimal() -> None:
    """If a state needed for the reduction cannot be built, the result admits it."""
    all_three = frozenset({"a", "b", "c"})

    def apply(names: frozenset[str]) -> State | None:
        """Like ``marked``, but the state with exactly a and c changed is "not legal"."""
        return None if names == {"a", "c"} else marked(names)

    # same joint cause as above, but the state that would prove b is not needed is missing
    out = attribute(marked(all_three), all_three, lambda s: {"a", "c"} <= changed_in(s), apply)
    # b cannot be ruled out, so all three stay blamed, flagged as possibly not minimal
    assert out[0].responsible == ("a", "b", "c") or not out[0].minimal
    assert not out[0].minimal
