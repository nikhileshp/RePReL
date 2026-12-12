"""Substitution: replace a group of kept atoms by one bounded feature, tested exactly.

A proposer (an LLM or a grammar; here a fixed candidate) offers a feature phi to stand in
for a set R of kept atoms. phi is accepted when, on D:

(a) every target that had a parent in R is a function of (its other parents, phi, action);
(b) phi is closed: phi's next value is a function of (phi, the given closure columns, action).

Both are the same "no counterexample left" check as the refinement's stop test, on small
parent sets, so they need each parent configuration to occur, not each joint state. When
they pass, R leaves the kept set and the model stays exact.

``offset`` is the spatial candidate: the grid offset of a role object from the agent,
read from cell names ``l_<row>_<col>`` (the grid arithmetic the signature does not give).
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from reprel.abstraction.abstraction import Abstraction
from reprel.core.state import State
from reprel.planning.operators import OperatorInstance

from .deterministic import is_function
from .graph import LiftedGraph
from .table import Column, PooledTable


def _cell(state: State, obj: str) -> tuple[int, int] | None:
    for atom in state.atoms_with("at"):
        if atom.args[0] == obj:
            _, r, c = atom.args[1].split("_")
            return int(r), int(c)
    return None


def offset_column(role: str, agent: str = "agent") -> Column:
    """offset(role) = cell(role object) - cell(agent), or None when it is on no cell."""

    def value(state: State, binding: Mapping[str, str]) -> Hashable:
        a, o = _cell(state, agent), _cell(state, binding[role])
        return None if a is None or o is None else (o[0] - a[0], o[1] - a[1])

    return Column(f"offset({role})", value)


@dataclass
class Substitution:
    phi: str
    replaced: list[str]
    targets_ok: dict[str, bool] = field(default_factory=dict)
    closed: bool = False

    @property
    def accepted(self) -> bool:
        return self.closed and all(self.targets_ok.values())


def test_substitution(
    table: PooledTable,
    graph: LiftedGraph,
    phi: Column,
    replaced: Iterable[str],
    closure: Sequence[str],
) -> Substitution:
    """(a) and (b) above; adds ``phi`` to the table if it is not there."""
    if phi.name not in table.column_names():
        table.add_column(phi)
    rep = set(replaced)
    out = Substitution(phi.name, sorted(rep))
    for t in [*graph.parents]:
        pa = graph.pa(t) - {"action"}
        if pa & rep and t not in rep:
            out.targets_ok[t] = is_function(table, t, sorted((pa - rep) | {phi.name}))
    out.closed = is_function(table, phi.name, sorted({phi.name, *closure}))
    return out


class FeatureAbstraction(Abstraction):
    """The learner's key: the values of given columns for the operator's grounding."""

    def __init__(self, columns: Mapping[str, Sequence[Column]]) -> None:
        self.columns = {op: list(cols) for op, cols in columns.items()}

    def abstract(self, state: State, op: OperatorInstance) -> Hashable:
        b = op.binding
        return (op.name, *(c.fn(state, b) for c in self.columns[op.name]))
