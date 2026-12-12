"""Reduce a violating pair to the hidden nodes responsible for the violation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from reprel.core.state import State


@dataclass(frozen=True)
class Attribution:
    """One minimal explanation of a violation.

    Attributes:
        responsible: Names of the nodes that, changed together, reproduce the violation.
        state: The base state with only those nodes changed.
        minimal: False when a smaller set could not be ruled out because the state it
            would need cannot be used: it is not legal, lies outside the operator's
            precondition, or has another key. The reduction is one greedy pass, so True
            means that no single node could be removed in that pass.
    """

    responsible: tuple[str, ...]
    state: State
    minimal: bool


# This function never touches the simulator itself. The caller passes ``retest`` and
# ``apply``, which do the stepping and the state building, so the search below is pure logic.
def attribute(
    other: State,
    changed: frozenset[str],
    retest: Callable[[State], bool],
    apply: Callable[[frozenset[str]], State | None],
) -> list[Attribution]:
    """Find which of the ``changed`` nodes cause the violation between a base and ``other``.

    Args:
        other: The second state of the violating pair.
        changed: Hidden nodes in which it differs from the base.
        retest: True if the given state, paired with the base, still shows a violation.
        apply: The base with only the given nodes changed, or None if that state is not
            legal, not in scope, or has another key.

    Returns:
        One attribution per node that reproduces the violation alone. If no single node
        does, one attribution with a subset from which no single node can be removed.
    """
    # Only one node differs, so it is the cause and the pair is already minimal.
    if len(changed) == 1:
        return [Attribution(tuple(changed), other, True)]
    # First pass: try every changed node on its own. ``single`` collects the nodes that
    # reproduce the violation alone.
    single: list[Attribution] = []
    # Set when some state that had to be tried could not be built, so that the answer
    # cannot be called minimal with certainty.
    skipped = False
    # Sorted, so the result does not depend on the arbitrary order of a frozenset.
    for name in sorted(changed):
        # The base with this one node taken from ``other``.
        state = apply(frozenset({name}))
        # The state cannot be used (illegal, out of scope, or another key): this node
        # could not be tested alone. Otherwise step it and see if the violation remains.
        if state is None:
            skipped = True
        elif retest(state):
            single.append(Attribution((name,), state, True))
    # At least one node is enough alone. Each is reported separately, as one cause each;
    # a single node cannot be reduced further, so these are minimal.
    if single:
        return single
    # Second pass: no node suffices alone, so the cause is a combination. Start from all
    # changed nodes (``other`` itself) and try to drop them one at a time.
    subset = set(changed)
    state = other
    for name in sorted(changed):
        # One node left: it cannot be dropped, since changing nothing gives the base.
        if len(subset) == 1:
            break
        # The base with every node still in the subset changed, except this one.
        candidate = apply(frozenset(subset - {name}))
        # If that state cannot be built the node stays, though it may not be needed. If the
        # violation remains without the node, the node is not needed: drop it for good.
        if candidate is None:
            skipped = True
        elif retest(candidate):
            subset.discard(name)
            state = candidate
    # What is left still reproduces the violation. Each node in it was needed at the moment
    # it was tried (removing it made the violation disappear) or could not be tried. The
    # result is called minimal only if nothing was skipped, in either pass.
    return [Attribution(tuple(sorted(subset)), state, not skipped)]
