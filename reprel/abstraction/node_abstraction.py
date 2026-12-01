"""Abstraction defined by a set of kept nodes per operator."""

from __future__ import annotations

from collections.abc import Hashable, Mapping

from reprel.core.atoms import Atom
from reprel.core.state import State
from reprel.planning.operators import OperatorInstance

from .abstraction import Abstraction, register_abstraction
from .nodes import Node, NodeSet

OTHER_NAMES = ("kept", "erased")
ANONYMOUS = "?"


@register_abstraction("nodes")
class NodeAbstraction(Abstraction):
    """The key is the set of state atoms that match a kept node, with role objects lifted.

    Args:
        kept: Operator name -> names of the kept state nodes.
        node_sets: Operator name -> its node set.
        other_names: ``"kept"`` leaves objects bound by an "other" variable under their own
            names (the key grows with the number of objects). ``"erased"`` replaces them by
            ``?``, so the key says that some other object has the property, not which one.
    """

    def __init__(
        self,
        kept: Mapping[str, frozenset[str]],
        node_sets: Mapping[str, NodeSet],
        *,
        other_names: str = "kept",
    ) -> None:
        if other_names not in OTHER_NAMES:
            raise ValueError(f"other_names must be one of {OTHER_NAMES}, got {other_names!r}")
        self.node_sets = dict(node_sets)
        self.other_names = other_names
        self.kept: dict[str, frozenset[str]] = {}
        self._by_pred: dict[str, dict[str, tuple[Node, ...]]] = {}
        for operator, names in kept.items():
            if operator not in self.node_sets:
                raise KeyError(f"no node set for operator {operator!r}")
            nodes = [self.node_sets[operator].get(name) for name in sorted(names)]
            grouped: dict[str, list[Node]] = {}
            for node in nodes:
                if node.pattern is None:
                    raise KeyError(f"{node.name!r} is not a state node")
                grouped.setdefault(node.pattern.pred, []).append(node)
            self.kept[operator] = frozenset(n.name for n in nodes)
            self._by_pred[operator] = {pred: tuple(ns) for pred, ns in grouped.items()}

    def with_kept(self, operator: str, kept: frozenset[str]) -> NodeAbstraction:
        """A copy in which ``operator`` keeps ``kept``; this object is not changed."""
        return NodeAbstraction(
            {**self.kept, operator: kept}, self.node_sets, other_names=self.other_names
        )

    def abstract(self, state: State, op: OperatorInstance) -> Hashable:
        by_pred = self._by_pred.get(op.name)
        if by_pred is None:
            raise KeyError(f"no kept nodes for operator {op.name!r}")
        binding = op.binding
        types = state.types()
        lift = {obj: f"?{role}" for role, obj in binding.items()}
        erase = self.other_names == "erased"
        key: set[Atom] = set()
        for pred, nodes in by_pred.items():
            for atom in state.atoms_with(pred):
                for node in nodes:
                    if not node.matches(atom, binding, types):
                        continue
                    key.add(_lifted(atom, node, lift, erase))
                    break
        return frozenset(key)


def _lifted(atom: Atom, node: Node, lift: Mapping[str, str], erase: bool) -> Atom:
    pattern = node.pattern
    assert pattern is not None
    if not erase or not node.other_vars:
        return atom.substitute(lift)
    args = tuple(
        ANONYMOUS if p in node.other_vars else lift.get(g, g)
        for p, g in zip(pattern.args, atom.args, strict=True)
    )
    return Atom(atom.pred, args)
