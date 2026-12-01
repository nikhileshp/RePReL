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

# Kinds the default perturber draws from, uniformly. "donor" is listed twice so that half of
# the proposals are donor transplants and a quarter each are edits and collisions.
KINDS = ("donor", "donor", "edit", "collision")
# Recorded (state, operator instance) pairs from exploration; the source of donor states.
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


# A Protocol: the verifier accepts any object with this method, so an adapter can supply a
# perturber of its own (see ``perturber_for`` at the end of this module).
class Perturber(Protocol):
    """Anything that can propose second states for a base state."""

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
    # The special nodes (action, reward, terminated) have no pattern and so no atoms.
    if node.pattern is None:
        return frozenset()
    # Object -> type; ``matches`` needs it to check the types of the node's variables.
    types = state.types()
    # Only atoms of the node's predicate can match, so only those are looked at.
    return frozenset(
        a for a in state.atoms_with(node.pattern.pred) if node.matches(a, binding, types)
    )


def groundings(node: Node, state: State, binding: Mapping[str, str]) -> list[Atom]:
    """Every ground atom the node could stand for in ``state`` (true or not).

    Role variables take the operator's objects, "other" variables every other object of
    their type, free variables every object of their type.
    """
    # The special nodes have no pattern and therefore no groundings.
    if node.pattern is None:
        return []
    # Variable -> type for the node's own ("other" and free) variables.
    var_types = dict(node.var_types)
    # The operator's own objects, which an "other" variable must not take.
    role_objects = set(binding.values())
    # One entry per argument position: the objects allowed at that position.
    choices: list[Sequence[str]] = []
    for arg in node.pattern.args:
        # A role name: only the object the operator instance binds to it.
        if arg in binding:
            choices.append((binding[arg],))
        # A variable of the node: every object of its type, and for an "other" variable
        # without the operator's own objects.
        elif arg in var_types:
            candidates = state.objects_of_type(var_types[arg])
            if arg in node.other_vars:
                candidates = tuple(c for c in candidates if c not in role_objects)
            choices.append(candidates)
        # Anything else is a constant (the only object of its type) and stands for itself.
        else:
            choices.append((arg,))
    # One ground atom per combination. If a position has no allowed object (for example an
    # "other" variable when the problem has one object of that type) the list is empty.
    return [Atom(node.pattern.pred, combo) for combo in product(*choices)]


def can_change(
    node: Node, state: State, binding: Mapping[str, str], adapter: DomainAdapter
) -> bool:
    """Whether the domain's own ranges allow ``node`` to take other atoms in ``state``.

    A node without free variables is a yes/no fact about fixed objects and can always be
    toggled in principle. A node with free variables can change only if one of its atoms has
    another allowed value at a free position (``adapter.argument_values``). False therefore
    means: constant by the domain's own description, such as a landmark that never moves.
    """
    pattern = node.pattern
    if pattern is None:
        return False
    # Yes/no facts: any grounding could be switched on or off.
    if not node.free_vars:
        return bool(groundings(node, state, binding))
    # Positions of the free variables in the pattern.
    slots = [i for i, arg in enumerate(pattern.args) if arg in node.free_vars]
    for atom in node_atoms(node, state, binding):
        for index in slots:
            # Another value than the current one is allowed at this position.
            if any(v != atom.args[index] for v in adapter.argument_values(state, atom, index)):
                return True
    return False


def transplant(
    state: State, donor: State, op: OperatorInstance, nodes: Sequence[Node]
) -> State:
    """``state`` with the atoms of ``nodes`` replaced by the donor's atoms of those nodes."""
    # Role name -> object of this operator instance; decides which atoms belong to a node.
    binding = op.binding
    # Atoms to take out of ``state`` and atoms to put in from ``donor``.
    remove: set[Atom] = set()
    add: set[Atom] = set()
    # For each node, its atoms in ``state`` go and its atoms in the donor come.
    for node in nodes:
        remove |= node_atoms(node, state, binding)
        add |= node_atoms(node, donor, binding)
    # Everything outside these nodes is left as it is in ``state``.
    return state.with_atoms(add=add, remove=remove)


def changed_nodes(
    base: State, other: State, op: OperatorInstance, nodes: Sequence[Node]
) -> frozenset[str]:
    """Names of the ``nodes`` whose atoms differ between ``base`` and ``other``."""
    # Role name -> object of this operator instance.
    binding = op.binding
    # A node has changed when the set of its atoms is not the same in the two states.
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
        """Index the pool by operator instance and set all counts to zero."""
        self.adapter = adapter
        # A tuple, so the caller's sequence cannot change under this object.
        self.kinds = tuple(kinds)
        # Donor states grouped by operator instance (name and arguments). A donor recorded
        # under the same instance satisfies the same precondition, so its hidden part is
        # likely to give a state that is in scope for this instance.
        self._donors: dict[tuple[str, tuple[str, ...]], list[State]] = {}
        for state, op in pool:
            self._donors.setdefault(op.key, []).append(state)
        # Per (kind, node name): how often a proposal touched the node, and how often such a
        # proposal was accepted with that node really changed. The verifier reads
        # ``proposals`` to tell "never tried" from "tried, but always illegal".
        self.proposals: Counter[tuple[str, str]] = Counter()
        self.accepted: Counter[tuple[str, str]] = Counter()
        # Totals over all calls: draws made, proposals rejected by ``is_valid``, and donor
        # draws that found no recorded state for the operator instance.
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
        """Yield up to ``n`` distinct valid states that differ from ``state`` in hidden nodes."""
        # With nothing hidden there is nothing that may be changed.
        if not hidden:
            return
        # States already yielded for this base, so the same pair is not tested twice.
        seen: set[State] = set()
        yielded = 0
        # Many proposals fail (no donor, illegal state, nothing changed), so up to 6 draws
        # are allowed per requested state before giving up.
        for _ in range(6 * n):
            if yielded >= n:
                break
            # Count the draw, then pick one of the kinds uniformly.
            self.attempts += 1
            kind = self.kinds[int(rng.integers(len(self.kinds)))]
            # Build the proposal. Edit and collision share one method; the last argument
            # says whether the new value must be one held by a kept node.
            if kind == "donor":
                proposal = self._donor(state, op, hidden, rng)
            else:
                proposal = self._edit(state, op, hidden, kept, rng, kind == "collision")
            # This kind could not make a proposal here; draw again.
            if proposal is None:
                continue
            # An attempt to vary a node is counted only when the proposal really gives that
            # node other atoms than the base has. A donor with the same atoms, for instance,
            # is not an attempt: counting it would make "we tried and it could not vary"
            # true after no real try at all. Counted before the legality filter, so the
            # count means "real attempts to vary this node".
            candidate, _ = proposal
            differing = changed_nodes(state, candidate, op, hidden)
            for name in differing:
                self.proposals[(kind, name)] += 1
            # Skip a proposal that changed nothing or repeats one already yielded.
            if candidate == state or candidate in seen:
                continue
            # Skip states the domain could never be in, and count them.
            if not self.adapter.is_valid(candidate):
                self.invalid += 1
                continue
            # The nodes that really differ (computed above, before the legality filter).
            changed = differing
            # The states differ, but in no hidden node: not a usable second state.
            if not changed:
                continue
            # Accept: remember the state, count it for every node it changed, hand it out.
            seen.add(candidate)
            for name in changed:
                self.accepted[(kind, name)] += 1
            yielded += 1
            yield Perturbation(candidate, kind, changed)

    # ------------------------------------------------------------------ proposals
    def _donor(
        self, state: State, op: OperatorInstance, hidden: Sequence[Node], rng: np.random.Generator
    ) -> tuple[State, list[str]] | None:
        """``state`` with hidden nodes copied from a random donor, and the nodes copied."""
        # Donors are states recorded under the same operator instance. Without any, this
        # kind cannot propose; count the miss and let the caller draw again.
        donors = self._donors.get(op.key, [])
        if not donors:
            self.no_donor += 1
            return None
        # One donor, uniformly; by default all hidden nodes are copied from it.
        donor = donors[int(rng.integers(len(donors)))]
        nodes = list(hidden)
        # Half of the time copy only a random subset (each node with probability 1/2).
        # Copying everything often gives an illegal state or one that differs in many nodes
        # at once; small subsets give pairs that isolate single nodes.
        if len(nodes) > 1 and rng.random() < 0.5:
            mask = rng.random(len(nodes)) < 0.5
            subset = [node for node, keep in zip(nodes, mask, strict=True) if keep]
            # An empty subset would change nothing, so fall back to one random node.
            nodes = subset or [nodes[int(rng.integers(len(nodes)))]]
        # The new state, and the names of the nodes that were copied.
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
        """``state`` with one atom of one random hidden node changed, and that node's name.

        With ``collide`` the new value must be one a kept node holds. None if no such edit
        exists for the node drawn.
        """
        # One hidden node, uniformly. (Hidden nodes are state nodes and have a pattern; the
        # None check is there for the type checker and for safety.)
        node = hidden[int(rng.integers(len(hidden)))]
        pattern = node.pattern
        if pattern is None:
            return None
        # Role name -> object of this operator instance.
        binding = op.binding
        # Case 1: the node has no free variable, so each grounding is a plain true/false
        # fact (for example about the operator's own object, or about another object).
        if not node.free_vars:
            # There is no value to collide with, so a collision is not possible here.
            if collide:
                return None
            # Every ground atom the node can stand for; none if no object fits.
            options = groundings(node, state, binding)
            if not options:
                return None
            # Pick one grounding and toggle it: remove it if it holds, add it otherwise.
            atom = options[int(rng.integers(len(options)))]
            if state.holds(atom):
                return state.with_atoms(remove=[atom]), [node.name]
            return state.with_atoms(add=[atom]), [node.name]
        # Case 2: the node has a free variable (a value such as a location). Take one of
        # its atoms that hold in the state; sorted by text so the draw is reproducible.
        present = sorted(node_atoms(node, state, binding), key=str)
        # No atom of the node holds, so there is no value to change.
        if not present:
            return None
        atom = present[int(rng.integers(len(present)))]
        # Argument positions holding a free variable; one of them is edited.
        slots = [i for i, arg in enumerate(pattern.args) if arg in node.free_vars]
        index = slots[int(rng.integers(len(slots)))]
        # Values the domain allows at that position, without the current one.
        values = [
            v for v in self.adapter.argument_values(state, atom, index) if v != atom.args[index]
        ]
        # A collision keeps only the values that some kept node currently holds, for example
        # moving a hidden object onto the location the key already mentions. Interactions
        # between a hidden and a kept node happen at such values and are rare by chance.
        if collide:
            held = _kept_values(state, binding, kept)
            values = [v for v in values if v in held]
        # No other value is allowed: the argument cannot vary here.
        if not values:
            return None
        # Replace the argument by a random other value: the old atom goes, the new one comes.
        value = values[int(rng.integers(len(values)))]
        args = (*atom.args[:index], value, *atom.args[index + 1 :])
        return state.with_atoms(add=[Atom(atom.pred, args)], remove=[atom]), [node.name]


def _kept_values(state: State, binding: Mapping[str, str], kept: Sequence[Node]) -> set[str]:
    """Objects standing at a free-variable position of a kept node's atom in ``state``."""
    values: set[str] = set()
    for node in kept:
        # Kept nodes are state nodes and have a pattern; the check satisfies the type checker.
        if node.pattern is None:
            continue
        # Positions of the node's free variables, then the objects found at those
        # positions in the node's atoms that hold in ``state``.
        slots = [i for i, arg in enumerate(node.pattern.args) if arg in node.free_vars]
        for atom in node_atoms(node, state, binding):
            values |= {atom.args[i] for i in slots}
    return values


def perturber_for(adapter: DomainAdapter, pool: Pool) -> Perturber:
    """The adapter's own perturber when it defines ``perturber(pool)``, else the default."""
    # ``perturber`` is an optional method, not part of the DomainAdapter protocol, so it is
    # looked up by name.
    custom = getattr(adapter, "perturber", None)
    # The adapter knows its domain better (for example which edits stay legal); use its
    # perturber. The annotation tells the type checker what the untyped call returns.
    if callable(custom):
        made: Perturber = custom(pool)
        return made
    # Otherwise the generic perturber defined above.
    return DefaultPerturber(adapter, pool)
