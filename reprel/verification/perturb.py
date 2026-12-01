"""Manufacture states that differ from a base state only in hidden nodes.

Three kinds of proposal, each filtered by the adapter's ``is_valid``:

- ``donor``: copy the hidden nodes' atoms (all, or a random subset) from another recorded
  state, the donor, into the base. The base keeps its kept part and receives the donor's
  hidden part. Donors are states recorded under the same operator instance.
- ``edit``: change one hidden atom to another allowed value, or toggle a hidden atom that
  has no free argument.
- ``collision``: an edit whose new value is one that a kept node currently holds.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from typing import Protocol

import numpy as np

from reprel.abstraction.nodes import Node
from reprel.core.atoms import Atom
from reprel.core.state import State
from reprel.planning.operators import OperatorInstance

from .adapter import DomainAdapter

KINDS = ("donor", "donor", "edit", "collision")
Pool = Sequence[tuple[State, OperatorInstance]]


@dataclass(frozen=True)
class Perturbation:
    """A state proposed as the second member of a pair.

    Attributes:
        state: The perturbed state (valid, different from the base).
        kind: ``donor``, ``edit`` or ``collision``.
        changed: Names of the hidden nodes whose atoms differ from the base.
    """

    state: State
    kind: str
    changed: frozenset[str]


class Perturber(Protocol):
    def perturb(
        self,
        state: State,
        op: OperatorInstance,
        hidden: Sequence[Node],
        kept: Sequence[Node],
        rng: np.random.Generator,
        n: int,
    ) -> Iterator[Perturbation]:
        """Yield up to ``n`` valid states equal to ``state`` on ``kept``."""


def node_atoms(node: Node, state: State, binding: Mapping[str, str]) -> frozenset[Atom]:
    """Atoms of ``state`` that are instances of ``node`` for the operator ``binding``."""
    if node.pattern is None:
        return frozenset()
    types = state.types()
    return frozenset(
        a for a in state.atoms_with(node.pattern.pred) if node.matches(a, binding, types)
    )


def groundings(node: Node, state: State, binding: Mapping[str, str]) -> list[Atom]:
    """Every ground atom the node could stand for in ``state`` (true or not).

    Role variables take the operator's objects, "other" variables every other object of
    their type, free variables every object of their type.
    """
    if node.pattern is None:
        return []
    var_types = dict(node.var_types)
    role_objects = set(binding.values())
    choices: list[Sequence[str]] = []
    for arg in node.pattern.args:
        if arg in binding:
            choices.append((binding[arg],))
        elif arg in var_types:
            candidates = state.objects_of_type(var_types[arg])
            if arg in node.other_vars:
                candidates = tuple(c for c in candidates if c not in role_objects)
            choices.append(candidates)
        else:
            choices.append((arg,))
    return [Atom(node.pattern.pred, combo) for combo in product(*choices)]


def transplant(
    state: State, donor: State, op: OperatorInstance, nodes: Sequence[Node]
) -> State:
    """``state`` with the atoms of ``nodes`` replaced by the donor's atoms of those nodes."""
    binding = op.binding
    remove: set[Atom] = set()
    add: set[Atom] = set()
    for node in nodes:
        remove |= node_atoms(node, state, binding)
        add |= node_atoms(node, donor, binding)
    return state.with_atoms(add=add, remove=remove)


def changed_nodes(
    base: State, other: State, op: OperatorInstance, nodes: Sequence[Node]
) -> frozenset[str]:
    """Names of the ``nodes`` whose atoms differ between ``base`` and ``other``."""
    binding = op.binding
    return frozenset(
        n.name for n in nodes if node_atoms(n, base, binding) != node_atoms(n, other, binding)
    )


class DefaultPerturber:
    """Donor transplants, single edits and collisions, filtered by ``adapter.is_valid``.

    Args:
        adapter: Supplies legality and argument ranges.
        pool: Recorded (state, operator instance) pairs to draw donors from.
        kinds: Kinds to draw from, uniformly; repeat a kind to make it more likely.

    Attributes:
        proposals, accepted: Counts per (kind, node name).
        attempts, invalid, no_donor: Totals.
    """

    def __init__(
        self, adapter: DomainAdapter, pool: Pool, kinds: Sequence[str] = KINDS
    ) -> None:
        self.adapter = adapter
        self.kinds = tuple(kinds)
        self._donors: dict[tuple[str, tuple[str, ...]], list[State]] = {}
        for state, op in pool:
            self._donors.setdefault(op.key, []).append(state)
        self.proposals: Counter[tuple[str, str]] = Counter()
        self.accepted: Counter[tuple[str, str]] = Counter()
        self.attempts = 0
        self.invalid = 0
        self.no_donor = 0

    def perturb(
        self,
        state: State,
        op: OperatorInstance,
        hidden: Sequence[Node],
        kept: Sequence[Node],
        rng: np.random.Generator,
        n: int,
    ) -> Iterator[Perturbation]:
        if not hidden:
            return
        seen: set[State] = set()
        yielded = 0
        for _ in range(6 * n):
            if yielded >= n:
                break
            self.attempts += 1
            kind = self.kinds[int(rng.integers(len(self.kinds)))]
            if kind == "donor":
                proposal = self._donor(state, op, hidden, rng)
            else:
                proposal = self._edit(state, op, hidden, kept, rng, kind == "collision")
            if proposal is None:
                continue
            candidate, touched = proposal
            for name in touched:
                self.proposals[(kind, name)] += 1
            if candidate == state or candidate in seen:
                continue
            if not self.adapter.is_valid(candidate):
                self.invalid += 1
                continue
            changed = changed_nodes(state, candidate, op, hidden)
            if not changed:
                continue
            seen.add(candidate)
            for name in changed:
                self.accepted[(kind, name)] += 1
            yielded += 1
            yield Perturbation(candidate, kind, changed)

    # ------------------------------------------------------------------ proposals
    def _donor(
        self, state: State, op: OperatorInstance, hidden: Sequence[Node], rng: np.random.Generator
    ) -> tuple[State, list[str]] | None:
        donors = self._donors.get(op.key, [])
        if not donors:
            self.no_donor += 1
            return None
        donor = donors[int(rng.integers(len(donors)))]
        nodes = list(hidden)
        if len(nodes) > 1 and rng.random() < 0.5:
            mask = rng.random(len(nodes)) < 0.5
            subset = [node for node, keep in zip(nodes, mask, strict=True) if keep]
            nodes = subset or [nodes[int(rng.integers(len(nodes)))]]
        return transplant(state, donor, op, nodes), [n.name for n in nodes]

    def _edit(
        self,
        state: State,
        op: OperatorInstance,
        hidden: Sequence[Node],
        kept: Sequence[Node],
        rng: np.random.Generator,
        collide: bool,
    ) -> tuple[State, list[str]] | None:
        node = hidden[int(rng.integers(len(hidden)))]
        pattern = node.pattern
        if pattern is None:
            return None
        binding = op.binding
        if not node.free_vars:
            if collide:
                return None
            options = groundings(node, state, binding)
            if not options:
                return None
            atom = options[int(rng.integers(len(options)))]
            if state.holds(atom):
                return state.with_atoms(remove=[atom]), [node.name]
            return state.with_atoms(add=[atom]), [node.name]
        present = sorted(node_atoms(node, state, binding), key=str)
        if not present:
            return None
        atom = present[int(rng.integers(len(present)))]
        slots = [i for i, arg in enumerate(pattern.args) if arg in node.free_vars]
        index = slots[int(rng.integers(len(slots)))]
        values = [
            v for v in self.adapter.argument_values(state, atom, index) if v != atom.args[index]
        ]
        if collide:
            held = _kept_values(state, binding, kept)
            values = [v for v in values if v in held]
        if not values:
            return None
        value = values[int(rng.integers(len(values)))]
        args = (*atom.args[:index], value, *atom.args[index + 1 :])
        return state.with_atoms(add=[Atom(atom.pred, args)], remove=[atom]), [node.name]


def _kept_values(state: State, binding: Mapping[str, str], kept: Sequence[Node]) -> set[str]:
    """Objects standing at a free-variable position of a kept node's atom in ``state``."""
    values: set[str] = set()
    for node in kept:
        if node.pattern is None:
            continue
        slots = [i for i, arg in enumerate(node.pattern.args) if arg in node.free_vars]
        for atom in node_atoms(node, state, binding):
            values |= {atom.args[i] for i in slots}
    return values


def perturber_for(adapter: DomainAdapter, pool: Pool) -> Perturber:
    """The adapter's own perturber when it defines ``perturber(pool)``, else the default."""
    custom = getattr(adapter, "perturber", None)
    if callable(custom):
        made: Perturber = custom(pool)
        return made
    return DefaultPerturber(adapter, pool)
