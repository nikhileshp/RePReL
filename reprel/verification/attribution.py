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
            would need is not legal.
    """

    responsible: tuple[str, ...]
    state: State
    minimal: bool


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
    if len(changed) == 1:
        return [Attribution(tuple(changed), other, True)]
    single: list[Attribution] = []
    skipped = False
    for name in sorted(changed):
        state = apply(frozenset({name}))
        if state is None:
            skipped = True
        elif retest(state):
            single.append(Attribution((name,), state, True))
    if single:
        return single
    subset = set(changed)
    state = other
    for name in sorted(changed):
        if len(subset) == 1:
            break
        candidate = apply(frozenset(subset - {name}))
        if candidate is None:
            skipped = True
        elif retest(candidate):
            subset.discard(name)
            state = candidate
    return [Attribution(tuple(sorted(subset)), state, not skipped)]
