"""Run the new evaluate and update on rows an earlier experiment stored.

The earlier loop worked on a list of variable names and had no DBN. To feed its stored
rows to the new code, this module draws a DBN over the variables *of the stored table*,
whatever they are: one stand-in node per variable. It is used for the reproduction gate
only; the pipeline itself draws its DBNs over the nodes of the node generator.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np

from reprel.abstraction.dbn import DBN, make_dbn
from reprel.abstraction.nodes import ACTION, REWARD, TERMINATED, Node, NodeSet
from reprel.core.atoms import Atom
from reprel.legacy.data_driven.coded import CodedRows

from .settings import Settings
from .update import ADD, REPLACE, UpdateState

if TYPE_CHECKING:
    from .loop import FeedResult

# Predicate of the stand-in pattern of a stored variable (a node needs some pattern).
STAND_IN = "stored_variable"


def stored_nodes(operator: str, variables: Sequence[str]) -> NodeSet:
    """A node set with one stand-in node per stored variable, plus the special nodes."""
    state = tuple(Node(name, "global", Atom(STAND_IN, (name,))) for name in variables)
    return NodeSet(
        operator,
        (),
        (*state, Node(ACTION, ACTION)),
        (*state, Node(REWARD, REWARD), Node(TERMINATED, TERMINATED)),
    )


def start_dbn(nodes: NodeSet, kept: Sequence[str]) -> DBN:
    """A DBN whose unrolling is exactly ``kept``.

    The reward and the ending depend on every kept variable and the action; a kept variable
    depends on itself. The earlier loop had no parents per target, so this is the plainest
    DBN that keeps the same variables.
    """
    parents: dict[str, list[str]] = {REWARD: [*kept, ACTION], TERMINATED: [*kept, ACTION]}
    parents.update({name: [name] for name in kept})
    return make_dbn(nodes, parents)


def additions(state: UpdateState) -> list[tuple[str, int | None]]:
    """(variable, step) of the first edge added from each variable, in order.

    This is what the earlier loop recorded: it added a variable to the kept list once.
    """
    seen: list[tuple[str, int | None]] = []
    for change in state.changes:
        if change.action in (ADD, REPLACE) and change.parent not in [v for v, _ in seen]:
            seen.append((change.parent, change.step))
    return seen


def replay(
    table: CodedRows,
    arrays: Mapping[str, np.ndarray],
    start: Sequence[str],
    variables: Sequence[str],
    settings: Settings,
    operator: str = "",
) -> FeedResult:
    """Feed the in-scope rows of a stored log to evaluate and update.

    Args:
        table: The stored coded rows.
        arrays: The table's row arrays (with ``scope``).
        start: The variables the earlier loop started from.
        variables: The variables the earlier loop could add (and see).
        settings: See :class:`Settings`.
        operator: Name written into the stand-in node set.
    """
    # Imported here: the loop module's tests import this one for its starting DBNs.
    from .loop import feed

    nodes = stored_nodes(operator, [c for c in table.columns if c in variables])
    return feed(
        table, arrays, arrays["scope"], start_dbn(nodes, start), settings, variables=variables
    )


def first_difference(
    stored: Sequence[tuple[str, int | None]], found: Sequence[tuple[str, int | None]]
) -> str | None:
    """The first place where two lists of (variable, step) differ, in words; else ``None``."""
    for position, (old, new) in enumerate(zip(stored, found, strict=False)):
        if old != new:
            return f"addition {position}: stored {old}, new {new}"
    if len(stored) != len(found):
        longer, name = (stored, "stored") if len(stored) > len(found) else (found, "new")
        position = min(len(stored), len(found))
        return f"addition {position}: only the {name} loop has {longer[position]}"
    return None
