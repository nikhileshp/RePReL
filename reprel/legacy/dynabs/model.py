"""The model object of every stage: one DBN per operator.

The DBN class of ``reprel.abstraction.dbn`` is used as it is. This module adds what the
stages need around it without changing it: the node set restricted to the variables in
scope, a set of DBNs by operator, and small helpers (remove an edge, compare, count, print).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from reprel.abstraction.dbn import DBN, make_dbn
from reprel.abstraction.nodes import ACTION, REWARD, TERMINATED, NodeSet

# Kinds of node that are variables here: about the operator's own objects, or about none.
VARIABLE_KINDS = ("role", "global")
# The two targets that are not the next value of a variable.
SPECIAL_TARGETS = (REWARD, TERMINATED)


def restrict(nodes: NodeSet) -> NodeSet:
    """The node set without nodes about other objects of a role's type.

    Everything the new code builds is drawn over this set, so a DBN that names a node about
    another object is rejected by ``make_dbn`` instead of being accepted silently.
    """
    keep = (*VARIABLE_KINDS, ACTION, REWARD, TERMINATED)
    return replace(
        nodes,
        now=tuple(n for n in nodes.now if n.kind in keep),
        next=tuple(n for n in nodes.next if n.kind in keep),
    )


def variables(nodes: NodeSet) -> tuple[str, ...]:
    """Names of the variables of a node set: its non-static state nodes, in order."""
    return tuple(n.name for n in nodes.state_nodes())


def state_parents(dbn: DBN, target: str) -> frozenset[str]:
    """The parents of ``target`` that are variables (the action and static nodes left out)."""
    return dbn.parents.get(target, frozenset()) & set(variables(dbn.nodes))


def without_edge(dbn: DBN, parent: str, target: str) -> DBN:
    """A DBN without the edge ``parent -> target``; the given DBN is not changed."""
    parents = {child: set(ps) for child, ps in dbn.parents.items()}
    parents.get(target, set()).discard(parent)
    return make_dbn(dbn.nodes, parents)


def edge_count(dbn: DBN) -> int:
    """Number of edges of a DBN."""
    return len(dbn.edges())


def same(a: DBN, b: DBN) -> bool:
    """True when two DBNs have the same edges."""
    return a.edges() == b.edges()


def to_dict(dbn: DBN) -> dict[str, Any]:
    """A DBN as plain data, in the form ``load_dbn`` reads."""
    operator = f"{dbn.nodes.operator}({','.join(dbn.nodes.roles)})"
    return {"operator": operator, "parents": {t: sorted(ps) for t, ps in dbn.parents.items()}}


@dataclass(frozen=True)
class ModelSet:
    """One DBN per operator name."""

    dbns: Mapping[str, DBN]

    def __getitem__(self, operator: str) -> DBN:
        """The DBN of ``operator``."""
        return self.dbns[operator]

    def with_dbn(self, operator: str, dbn: DBN) -> ModelSet:
        """A copy in which ``operator`` has ``dbn``."""
        return ModelSet({**self.dbns, operator: dbn})

    def same(self, other: ModelSet) -> bool:
        """True when both sets have the same operators with the same edges."""
        return self.dbns.keys() == other.dbns.keys() and all(
            same(dbn, other.dbns[op]) for op, dbn in self.dbns.items()
        )

    def to_dict(self) -> dict[str, Any]:
        """The set as plain data."""
        return {op: to_dict(dbn) for op, dbn in self.dbns.items()}
