"""Deterministic rule learning: the noise-free case of Pasula et al.'s rule-set search.

For each (context, target) the learner repeatedly seeds a rule from an uncovered example
(its full depth-``k`` neighbourhood) and drops preconditions while the rule stays *pure*
(every covered example has the rule's label) and still covers its seed. Seeds whose
neighbourhood cannot determine the label at ``max_depth`` are kept whole and flagged
``conflict``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from reprel.core.atoms import Atom
from reprel.core.domain import Domain
from reprel.core.query import Signature
from reprel.logging.transitions import TransitionRecord
from reprel.planning.operators import OperatorSpec

from .rules import (
    REWARD,
    Context,
    Example,
    Rule,
    Target,
    constants_of,
    covers,
    is_pure,
    lift_action,
    lift_effect,
    neighbourhood,
    pattern_of,
)

_Item = tuple[TransitionRecord, dict[str, str], frozenset[str]]


@dataclass(frozen=True)
class StructureResult:
    rules: Mapping[Context, Mapping[Target, tuple[Rule, ...]]]
    examples: int
    conflicts: int
    noise: int = 0  # examples left to the default rule under min_purity < 1


def drop_literals(
    rule: Rule,
    seed: Example,
    examples: Sequence[Example],
    signature: Signature,
    min_purity: float = 1.0,
) -> Rule:
    """Greedily remove preconditions while the rule stays pure and still covers ``seed``.

    Negatives are tried first. The seed condition stops a rule from shrinking to one that
    covers nothing (which is vacuously pure); such a rule would never retire its seed.
    """
    changed = True
    while changed:
        changed = False
        ordered = sorted(rule.preconditions, key=lambda lit: (lit.positive, str(lit)))
        for lit in ordered:
            candidate = rule.without(lit)
            if covers(candidate, seed, signature) and is_pure(
                candidate, examples, signature, min_purity
            ):
                rule = candidate
                changed = True
    return rule


def drop_redundant(rule: Rule, examples: Sequence[Example], signature: Signature) -> Rule:
    """Remove preconditions that do not change which examples the rule covers.

    Used for conflict rules, whose label cannot be made pure: their full neighbourhood would
    otherwise be exported literally, including every always-true negative literal.
    """
    covered = [covers(rule, ex, signature) for ex in examples]
    changed = True
    while changed:
        changed = False
        for lit in sorted(rule.preconditions, key=lambda lit: (lit.positive, str(lit))):
            candidate = rule.without(lit)
            if [covers(candidate, ex, signature) for ex in examples] == covered:
                rule = candidate
                changed = True
    return Rule(rule.context, rule.preconditions, rule.label, conflict=True)


def learn_rules(
    context: Context,
    examples: Sequence[Example],
    signature: Signature,
    max_depth: int = 2,
    min_purity: float = 1.0,
    ignore_types: frozenset[str] = frozenset(),
) -> tuple[tuple[Rule, ...], int]:
    """Rules for every example whose label is not the default (the most common label).

    The default label needs no rule (Pasula et al.'s default rule has no preconditions);
    whatever separates the other labels from it is exactly the set of influences.
    """
    rules: list[Rule] = []
    default = Counter(ex.label for ex in examples).most_common(1)[0][0] if examples else None
    remaining = [ex for ex in examples if ex.label != default]
    noise_budget = int((1.0 - min_purity) * len(examples))
    noise = 0
    while remaining:
        seed = remaining[0]
        rule: Rule | None = None
        for depth in range(1, max_depth + 1):
            candidate = Rule(
                context, neighbourhood(seed, depth, signature, ignore_types), seed.label
            )
            if is_pure(candidate, examples, signature, min_purity):
                rule = drop_literals(candidate, seed, examples, signature, min_purity)
                break
        if rule is None and noise < noise_budget:
            noise += 1  # left to the default rule, as the noisy learner would
            remaining = remaining[1:]
            continue
        if rule is None:
            whole = Rule(
                context, neighbourhood(seed, max_depth, signature, ignore_types), seed.label
            )
            rule = drop_redundant(whole, examples, signature)
        rules.append(rule)
        remaining = [ex for ex in remaining if not covers(rule, ex, signature)]
    return tuple(rules), noise


def _group(
    records: Sequence[TransitionRecord], domain: Domain, roles: Mapping[str, tuple[str, ...]]
) -> tuple[dict[Context, list[_Item]], int]:
    seen: set[tuple[object, ...]] = set()
    groups: dict[Context, list[_Item]] = {}
    for rec in records:
        key = (rec.operator, rec.args, rec.state, rec.action, rec.next_state, rec.reward)
        if key in seen:
            continue
        seen.add(key)
        action, theta = lift_action(domain, rec.action, rec.state)
        theta.update(zip(roles[rec.operator], rec.args, strict=True))
        groups.setdefault(Context(rec.operator, action), []).append(
            (rec, theta, constants_of(rec.state))
        )
    return groups, len(seen)


def _targets(items: Sequence[_Item]) -> list[Atom]:
    targets: set[Atom] = set()
    for rec, theta, consts in items:
        inverse = {obj: var for var, obj in theta.items()}
        added, removed = rec.effects()
        targets |= {pattern_of(a, inverse, consts) for a in (*added, *removed)}
    return sorted(targets, key=str)


def learn_structure(
    records: Sequence[TransitionRecord],
    domain: Domain,
    operators: Sequence[OperatorSpec],
    max_depth: int = 2,
    min_purity: float = 1.0,
    ignore_role_types: bool = False,
) -> StructureResult:
    """Learn rule sets for every (context, target) in the log, plus a reward target each.

    ``min_purity`` below 1.0 tolerates that fraction of label deviations inside a rule.
    ``ignore_role_types`` never introduces objects of a role's type (other passengers), the
    approximation the hand Taxi statements make; combined with tolerance, the few cases that
    then cannot be explained are left to the default rule.
    """
    roles = {op.name: op.roles for op in operators}
    ignore: frozenset[str] = frozenset()
    if ignore_role_types:
        ignore = frozenset(t for op in operators for _, t in op.params)
    signature = domain.predicates
    groups, n_examples = _group(records, domain, roles)
    rules: dict[Context, dict[Target, tuple[Rule, ...]]] = {}
    conflicts = noise = 0
    for ctx, items in groups.items():
        per_target: dict[Target, tuple[Rule, ...]] = {}
        for target in _targets(items):
            examples = [
                Example(rec.state, theta, consts, lift_effect(rec, theta, consts, target))
                for rec, theta, consts in items
            ]
            per_target[target], n = learn_rules(
                ctx, examples, signature, max_depth, min_purity, ignore
            )
            noise += n
        reward_examples = [
            Example(rec.state, theta, consts, round(rec.reward, 6)) for rec, theta, consts in items
        ]
        per_target[REWARD], n = learn_rules(
            ctx, reward_examples, signature, max_depth, min_purity, ignore
        )
        noise += n
        conflicts += sum(r.conflict for rs in per_target.values() for r in rs)
        rules[ctx] = per_target
    return StructureResult(rules, n_examples, conflicts, noise)
