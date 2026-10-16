"""Lifted examples and rules for deterministic structure learning.

A logged transition becomes an :class:`Example` under a *context*: the operator whose
subtask it was logged in (its ``args`` bound to the operator's roles) and the lifted action
atom (its arguments bound to typed variables). The example's *label* is what happened to one
target: the lifted set of added/removed atoms matching the target pattern, or the reward.
A :class:`Rule` is a conjunction of lifted preconditions that predicts one label.

Variable naming: roles keep the operator's names (``P``); every other variable is
``type.capitalize() + index`` (``Dir1``, ``Location2``). Action variables are numbered from 1
per type; neighbourhood existentials continue the per-type count after them.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from typing import Final

from reprel.core.atoms import Atom, Literal, type_compatible
from reprel.core.domain import Domain
from reprel.core.query import Signature, matches
from reprel.core.state import State
from reprel.logging.transitions import TransitionRecord

REWARD: Final = "R"
WILDCARD: Final = "_"
Label = Hashable
Target = Atom | str


@dataclass(frozen=True)
class Context:
    operator: str
    action: Atom


@dataclass(frozen=True)
class Example:
    state: State
    theta: Mapping[str, str]
    constants: frozenset[str]
    label: Label

    def inverse(self) -> dict[str, str]:
        return {obj: var for var, obj in self.theta.items()}


@dataclass(frozen=True)
class Rule:
    context: Context
    preconditions: tuple[Literal, ...]
    label: Label
    conflict: bool = False

    def without(self, lit: Literal) -> Rule:
        return Rule(self.context, tuple(p for p in self.preconditions if p != lit), self.label)


# ---------------------------------------------------------------- variable naming
def variable_name(type_name: str, index: int) -> str:
    return f"{type_name.capitalize()}{index}"


def type_of_variable(name: str) -> str:
    return name.rstrip("0123456789").lower()


class _Namer:
    """Fresh typed variable names with per-type counters."""

    def __init__(self, start: Mapping[str, int] | None = None) -> None:
        self.counts: dict[str, int] = dict(start or {})

    def fresh(self, type_name: str) -> str:
        self.counts[type_name] = self.counts.get(type_name, 0) + 1
        return variable_name(type_name, self.counts[type_name])


def _used_counts(theta: Mapping[str, str]) -> dict[str, int]:
    """Highest index already used per type by the typed variables in ``theta``."""
    counts: dict[str, int] = {}
    for var in theta:
        digits = var[len(var.rstrip("0123456789")) :]
        if digits:
            t = type_of_variable(var)
            counts[t] = max(counts.get(t, 0), int(digits))
    return counts


# ---------------------------------------------------------------- lifting
def constants_of(state: State) -> frozenset[str]:
    """Objects that are the only instance of their type (kept as constants when lifting)."""
    return frozenset(o.name for o in state.objects if len(state.objects_of_type(o.type)) == 1)


def lift_action(domain: Domain, action: str, state: State) -> tuple[Atom, dict[str, str]]:
    """``move(north)`` -> (``move(Dir1)``, ``{"Dir1": "north"}``)."""
    ground = domain.action_atom(action)
    namer = _Namer()
    theta: dict[str, str] = {}
    args: list[str] = []
    for obj in ground.args:
        var = namer.fresh(state.type_of(obj))
        theta[var] = obj
        args.append(var)
    return Atom(ground.pred, tuple(args)), theta


def pattern_of(atom: Atom, inverse: Mapping[str, str], constants: frozenset[str]) -> Atom:
    return Atom(
        atom.pred, tuple(inverse.get(a, a if a in constants else WILDCARD) for a in atom.args)
    )


def lift_effect(
    record: TransitionRecord,
    theta: Mapping[str, str],
    constants: frozenset[str],
    target: Atom,
) -> frozenset[Literal]:
    inverse = {obj: var for var, obj in theta.items()}
    added, removed = record.effects()
    label = {
        Literal(target, True) for a in added if pattern_of(a, inverse, constants) == target
    }
    label |= {
        Literal(target, False) for a in removed if pattern_of(a, inverse, constants) == target
    }
    return frozenset(label)


def neighbourhood(
    example: Example,
    depth: int,
    signature: Signature,
    ignore_types: frozenset[str] = frozenset(),
) -> tuple[Literal, ...]:
    """Lifted literals within ``depth`` object hops of the bound objects and constants.

    Positive literals are the state atoms over reached objects, plus the *deictic* atoms that
    mention a reached object and introduce new ones, provided the new objects are uniquely
    determined by the reached ones (exactly one atom of that predicate shares the reached
    arguments in those positions; the atom ``wall(l,north)`` does not qualify when ``north``
    alone is reached, ``at(taxi,l)`` does). Introduced objects are reached at the next level.
    Negative literals are the absent atoms whose arguments are all reached objects (typed by
    ``signature``). Objects whose type is in ``ignore_types`` are never introduced (the hand
    Taxi abstraction's approximation that other passengers do not exist).
    """
    state = example.state
    namer = _Namer(_used_counts(example.theta))
    names: dict[str, str] = {c: c for c in example.constants} | example.inverse()
    reached: set[str] = set(names)
    positive: list[Atom] = []
    for _ in range(depth):
        new_objects: set[str] = set()
        for atom in sorted(state.atoms, key=str):
            if atom in positive or not any(a in reached for a in atom.args):
                continue
            unreached = [a for a in atom.args if a not in reached]
            if any(state.type_of(a) in ignore_types for a in unreached):
                continue
            if unreached and not _unique_deictic(atom, reached, state):
                continue
            positive.append(atom)
            new_objects.update(unreached)
        for obj in sorted(new_objects):
            names[obj] = namer.fresh(state.type_of(obj))
        reached |= new_objects
        if not new_objects:
            break
    lits = [Literal(Atom(a.pred, tuple(names[x] for x in a.args))) for a in positive]
    types = state.types()
    for pred, arg_types in sorted(signature.items()):
        for objs in product(sorted(reached), repeat=len(arg_types)):
            if not all(type_compatible(types[o], t) for o, t in zip(objs, arg_types, strict=True)):
                continue
            if not state.holds(Atom(pred, objs)):
                lits.append(Literal(Atom(pred, tuple(names[o] for o in objs)), False))
    return tuple(lits)


def _unique_deictic(atom: Atom, reached: set[str], state: State) -> bool:
    """True if ``atom`` is the only atom of its predicate that agrees with it on the reached
    arguments and introduces an unreached object (atoms over reached objects only, such as the
    taxi's own ``at`` when another object shares its cell, do not compete)."""
    mask = tuple(a if a in reached else None for a in atom.args)
    matching = sum(
        1
        for other in state.atoms_with(atom.pred)
        if all(m is None or m == x for m, x in zip(mask, other.args, strict=True))
        and any(x not in reached for x in other.args)
    )
    return matching == 1


# ---------------------------------------------------------------- coverage
def covers(rule: Rule, example: Example, signature: Signature) -> bool:
    """True if some binding of the rule's existentials satisfies its preconditions.

    Predicate slots typed ``object`` accept anything, so a binding is also required to respect
    each existential's own type (``Passenger1`` may not bind the taxi), the same typing the
    abstraction applies when it projects a learned statement.
    """
    types = example.state.types()
    for binding in matches(rule.preconditions, example.state, example.theta, signature=signature):
        if all(
            v in example.theta or type_compatible(types[obj], type_of_variable(v))
            for v, obj in binding.items()
        ):
            return True
    return False


def is_pure(
    rule: Rule, examples: Sequence[Example], signature: Signature, min_purity: float = 1.0
) -> bool:
    """True if the covered examples carrying the rule's label make up at least ``min_purity``.

    At 1.0 every covered example must carry the label (exact structure). Below 1.0 rare
    deviations are tolerated as noise, which is what the noisy rule learner's likelihood
    score does; it reproduces hand abstractions that ignore rare interactions.
    """
    if min_purity >= 1.0:
        return all(ex.label == rule.label for ex in examples if covers(rule, ex, signature))
    covered = matching = 0
    for ex in examples:
        if covers(rule, ex, signature):
            covered += 1
            matching += ex.label == rule.label
    return covered == 0 or matching / covered >= min_purity
