"""The lifted two-slice graph of one operator, with a prior on every edge, and Unroll.

Spec (Figure 1): "The starting graph only sets PA and pi; after that every start runs the
same tests." A graph is parents per target plus pi per (parent, target). Unroll keeps the
parents of reward and termination, and "new kept atom Y => Y' becomes a target".
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from reprel.abstraction.nodes import ACTION, REWARD, TERMINATED

SPECIAL = (REWARD, TERMINATED)
# Prior of an edge that no source proposed (spec, Figure 2 caption).
NO_PRIOR = 0.1


@dataclass
class LiftedGraph:
    """Parents per target and the prior of every edge.

    Attributes:
        parents: Target (``reward``, ``terminated`` or a column name for its next value)
            -> parent names (column names and possibly ``action``).
        priors: (parent, target) -> pi. Missing edges get ``default_prior``.
        default_prior: pi of an edge nobody proposed.
        untested: Edges kept because the data could not test them (minimum support).
    """

    parents: dict[str, set[str]] = field(default_factory=dict)
    priors: dict[tuple[str, str], float] = field(default_factory=dict)
    default_prior: float = NO_PRIOR
    untested: set[tuple[str, str]] = field(default_factory=set)
    # The operator's own arguments (its parameters), for the tie-break preference.
    roles: frozenset[str] = frozenset()
    # Lifted atoms of the operator's preconditions and effects, as (pred, args) with args
    # that are roles kept and other variables as None: columns matching them come first.
    definition: frozenset[tuple[str, tuple[str | None, ...]]] = frozenset()

    @classmethod
    def from_edges(
        cls,
        edges: Iterable[tuple[str, str]],
        priors: Mapping[tuple[str, str], float] | None = None,
        default_prior: float = NO_PRIOR,
        roles: Iterable[str] = (),
        definition: Iterable[tuple[str, tuple[str | None, ...]]] = (),
    ) -> LiftedGraph:
        """A graph from (parent, target) pairs."""
        g = cls(default_prior=default_prior, priors=dict(priors or {}), roles=frozenset(roles),
                definition=frozenset(definition))  # fmt: skip
        for p, t in edges:
            g.parents.setdefault(t, set()).add(p)
        for t in SPECIAL:
            g.parents.setdefault(t, set())
        return g

    def prior(self, parent: str, target: str) -> float:
        """pi of an edge."""
        return self.priors.get((parent, target), self.default_prior)

    def node_prior(self, node: str) -> float:
        """The highest prior of any edge out of ``node``: whether the start names it at all."""
        return max((p for (a, _), p in self.priors.items() if a == node),
                   default=self.default_prior)  # fmt: skip

    def pa(self, target: str) -> set[str]:
        """Current parents of a target (a new set)."""
        return set(self.parents.get(target, set()))

    def add(self, parent: str, target: str) -> None:
        self.parents.setdefault(target, set()).add(parent)

    def remove(self, parent: str, target: str) -> None:
        self.parents.get(target, set()).discard(parent)
        self.untested.discard((parent, target))

    def edges(self) -> list[tuple[str, str]]:
        """All edges, sorted."""
        return sorted((p, t) for t, ps in self.parents.items() for p in ps)

    def kept(
        self, statics: Iterable[str] = (), derived: Mapping[str, Sequence[str]] | None = None
    ) -> frozenset[str]:
        """Unroll: the closure from reward and termination over next-value parents.

        ``action`` is followed but not returned. Static columns are returned (they can
        be in the abstract state) but have no parents of their own. A derived (logical)
        node, such as a join, is a function of the current state: it has no next value of
        its own, and keeping it keeps its base atoms, whose next values are then targets.
        """
        static = set(statics)
        bases = dict(derived or {})
        relevant: set[str] = set()
        frontier = [*self.pa(REWARD), *self.pa(TERMINATED)]
        while frontier:
            name = frontier.pop()
            if name in relevant or name == ACTION:
                continue
            relevant.add(name)
            if name in bases:
                frontier.extend(bases[name])
            elif name not in static:
                frontier.extend(self.pa(name))
        return frozenset(relevant)

    def targets(
        self, statics: Iterable[str] = (), derived: Mapping[str, Sequence[str]] | None = None
    ) -> list[str]:
        """Reward, termination and the next value of every kept dynamic, non-derived column."""
        static = set(statics)
        skip = static | set(derived or {})
        return [*SPECIAL, *sorted(k for k in self.kept(static, derived) if k not in skip)]

    def copy(self) -> LiftedGraph:
        return LiftedGraph(
            {t: set(ps) for t, ps in self.parents.items()},
            dict(self.priors),
            self.default_prior,
            set(self.untested),
            self.roles,
            self.definition,
        )
