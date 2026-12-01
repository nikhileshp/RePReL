"""Abstraction defined by a set of kept nodes per operator."""

from __future__ import annotations

from collections.abc import Hashable, Mapping

from reprel.core.atoms import Atom
from reprel.core.state import State
from reprel.planning.operators import OperatorInstance

from .abstraction import Abstraction, register_abstraction
from .nodes import Node, NodeSet

# Allowed values of ``other_names``: what to do with objects bound by an "other" variable.
OTHER_NAMES = ("kept", "erased")
# Placeholder written in place of such an object when its name is erased.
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
        """Resolve the kept node names and index the kept nodes by predicate."""
        # Reject a misspelt mode at construction, not at the first key computed.
        if other_names not in OTHER_NAMES:
            raise ValueError(f"other_names must be one of {OTHER_NAMES}, got {other_names!r}")
        # Own copies, so later changes to the caller's mappings cannot affect this object.
        self.node_sets = dict(node_sets)
        self.other_names = other_names
        # Operator -> kept node names in canonical (whitespace-free) form.
        self.kept: dict[str, frozenset[str]] = {}
        # Operator -> predicate -> kept nodes over that predicate. ``abstract`` uses it to
        # test an atom only against the nodes that could match it.
        self._by_pred: dict[str, dict[str, tuple[Node, ...]]] = {}
        for operator, names in kept.items():
            # A kept set is meaningless without the node set its names refer to.
            if operator not in self.node_sets:
                raise KeyError(f"no node set for operator {operator!r}")
            # Turn names into nodes (raises KeyError for an unknown name). Sorting fixes
            # the order in which nodes are tried, so keys are reproducible.
            nodes = [self.node_sets[operator].get(name) for name in sorted(names)]
            grouped: dict[str, list[Node]] = {}
            for node in nodes:
                # ``action`` has no pattern and cannot be part of a state key.
                if node.pattern is None:
                    raise KeyError(f"{node.name!r} is not a state node")
                grouped.setdefault(node.pattern.pred, []).append(node)
            # Store the canonical names and the per-predicate index as immutable values.
            self.kept[operator] = frozenset(n.name for n in nodes)
            self._by_pred[operator] = {pred: tuple(ns) for pred, ns in grouped.items()}

    def with_kept(self, operator: str, kept: frozenset[str]) -> NodeAbstraction:
        """A copy in which ``operator`` keeps ``kept``; this object is not changed."""
        # The other operators keep their sets; refinement changes one operator at a time.
        return NodeAbstraction(
            {**self.kept, operator: kept}, self.node_sets, other_names=self.other_names
        )

    def abstract(self, state: State, op: OperatorInstance) -> Hashable:
        """State key of ``state`` for the subtask ``op``: the lifted atoms matching kept nodes."""
        # The kept nodes of this operator, grouped by predicate.
        by_pred = self._by_pred.get(op.name)
        if by_pred is None:
            raise KeyError(f"no kept nodes for operator {op.name!r}")
        # Role -> object for this grounding, and object -> type for matching variables.
        binding = op.binding
        types = state.types()
        # Object -> "?role": the operator's own objects are renamed to their roles, so that
        # pickup(p1) and pickup(p2) produce the same keys and share one Q-table.
        lift = {obj: f"?{role}" for role, obj in binding.items()}
        erase = self.other_names == "erased"
        key: set[Atom] = set()
        # Only atoms of predicates that have a kept node can enter the key.
        for pred, nodes in by_pred.items():
            for atom in state.atoms_with(pred):
                for node in nodes:
                    # Try the next kept node until one accepts the atom.
                    if not node.matches(atom, binding, types):
                        continue
                    # The first matching node decides how the atom is written; an atom is
                    # added at most once, so stop looking.
                    key.add(_lifted(atom, node, lift, erase))
                    break
        # A frozenset is hashable and order-free: usable directly as a Q-table key.
        return frozenset(key)


def _lifted(atom: Atom, node: Node, lift: Mapping[str, str], erase: bool) -> Atom:
    """``atom`` as it appears in a key: role objects as ``?role``, other objects erased or kept."""
    pattern = node.pattern
    # Callers pass only state nodes; the assert tells the type checker so.
    assert pattern is not None
    # Names are kept, or the node binds no "other" object: only the roles are renamed.
    if not erase or not node.other_vars:
        return atom.substitute(lift)
    # Erased names: walk pattern and atom together. A slot filled by an "other" variable
    # becomes "?", a role object becomes "?role", anything else stays as it is.
    args = tuple(
        ANONYMOUS if p in node.other_vars else lift.get(g, g)
        for p, g in zip(pattern.args, atom.args, strict=True)
    )
    return Atom(atom.pred, args)
