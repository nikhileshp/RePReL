"""The lifted two-slice graph of one operator, with a prior on every edge, and Unroll.

Spec (Figure 1): "The starting graph only sets PA and pi; after that every start runs the
same tests." A graph is parents per target plus pi per (parent, target). Unroll keeps the
parents of reward and termination, and "new kept atom Y => Y' becomes a target".
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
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

    @classmethod
    def from_edges(
        cls,
        edges: Iterable[tuple[str, str]],
        priors: Mapping[tuple[str, str], float] | None = None,
        default_prior: float = NO_PRIOR,
    ) -> LiftedGraph:
        """A graph from (parent, target) pairs."""
        g = cls(default_prior=default_prior, priors=dict(priors or {}))
        for p, t in edges:
            g.parents.setdefault(t, set()).add(p)
        for t in SPECIAL:
            g.parents.setdefault(t, set())
        return g

    def prior(self, parent: str, target: str) -> float:
        """pi of an edge."""
        return self.priors.get((parent, target), self.default_prior)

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

    def kept(self, statics: Iterable[str] = ()) -> frozenset[str]:
        """Unroll: the closure from reward and termination over next-value parents.

        ``action`` is followed but not returned. Static columns are returned (they can
        be in the abstract state) but have no parents of their own.
        """
        static = set(statics)
        relevant: set[str] = set()
        frontier = [*self.pa(REWARD), *self.pa(TERMINATED)]
        while frontier:
            name = frontier.pop()
            if name in relevant or name == ACTION:
                continue
            relevant.add(name)
            if name not in static:
                frontier.extend(self.pa(name))
        return frozenset(relevant)

    def targets(self, statics: Iterable[str] = ()) -> list[str]:
        """Reward, termination and the next value of every kept non-static column."""
        static = set(statics)
        return [*SPECIAL, *sorted(k for k in self.kept(static) if k not in static)]

    def copy(self) -> LiftedGraph:
        return LiftedGraph(
            {t: set(ps) for t, ps in self.parents.items()},
            dict(self.priors),
            self.default_prior,
            set(self.untested),
        )
