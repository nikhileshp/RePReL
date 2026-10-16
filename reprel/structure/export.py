"""Turn learned rule sets into a D-FOCI spec the abstraction can load.

One statement per rule: ``influences`` are the rule's preconditions plus the context's action
atom, ``target`` the target pattern with its wildcard slots turned into typed variables.
A rule learned identically (after canonical renaming) in every operator's slice and
mentioning no role is emitted once, globally; anything else is operator-scoped. Reward rules
become ``reward_parents`` the same way; termination parents are copied from the operators.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from reprel.abstraction.dfoci import DFOCISpec, OperatorParents, Statement
from reprel.core.atoms import Atom, Literal, is_variable
from reprel.core.query import Signature
from reprel.planning.operators import OperatorSpec

from .learn import StructureResult
from .rules import REWARD, WILDCARD, Rule, type_of_variable, variable_name

_RuleKey = tuple[Atom, Atom, tuple[Literal, ...], object]
_RewardKey = tuple[Atom, tuple[Literal, ...]]


def _fixed(rule: Rule, roles: frozenset[str]) -> set[str]:
    """Variables that keep their names: action variables and operator roles.

    ``roles`` comes from the operator specs; without it, any variable not ending in a digit is
    assumed to be a role (the learner's own existentials always end in their index).
    """
    fixed = set(rule.context.action.variables()) | set(roles)
    if not roles:
        for lit in rule.preconditions:
            fixed.update(v for v in lit.atom.variables() if not v[-1].isdigit())
    return fixed


def canonical(rule: Rule, roles: frozenset[str] = frozenset()) -> Rule:
    """Renumber existential variables per type in a fixed order; roles/action vars untouched."""
    fixed = _fixed(rule, roles)

    def mask(lit: Literal) -> tuple[str, bool, tuple[str, ...]]:
        args = tuple(
            type_of_variable(a) if is_variable(a) and a not in fixed else a for a in lit.atom.args
        )
        return (lit.atom.pred, not lit.positive, args)

    ordered = sorted(rule.preconditions, key=mask)
    renaming: dict[str, str] = {}
    counts: dict[str, int] = {}
    for lit in ordered:
        for v in lit.atom.variables():
            if v in fixed or v in renaming:
                continue
            t = type_of_variable(v)
            counts[t] = counts.get(t, 0) + 1
            renaming[v] = variable_name(t, counts[t])
    renamed = tuple(lit.substitute(renaming) for lit in ordered)
    return Rule(rule.context, renamed, rule.label, rule.conflict)


def _target_literal(target: Atom, signature: Signature) -> Literal:
    arg_types = signature.get(target.pred, ("object",) * len(target.args))
    args = tuple(
        variable_name(arg_types[i], 0) if a == WILDCARD else a for i, a in enumerate(target.args)
    )
    return Literal(Atom(target.pred, args))


def _uses_roles(lits: Iterable[Literal], roles: set[str]) -> bool:
    return any(v in roles for lit in lits for v in lit.atom.variables())


def _record_types(lits: Iterable[Literal], roles: set[str], types: dict[str, str]) -> None:
    for lit in lits:
        for v in lit.atom.variables():
            if v not in roles:
                types[v] = type_of_variable(v)


def _collect(
    result: StructureResult, roles: frozenset[str]
) -> tuple[dict[_RuleKey, list[str]], dict[_RewardKey, list[str]]]:
    """Group rules across operator slices by their canonical form."""
    seen: dict[_RuleKey, list[str]] = {}
    reward: dict[_RewardKey, list[str]] = {}
    for ctx, per_target in result.rules.items():
        for target, rules in per_target.items():
            if target == REWARD:
                lits = {lit for r in rules for lit in canonical(r, roles).preconditions}
                key = (ctx.action, tuple(sorted(lits, key=str)))
                reward.setdefault(key, []).append(ctx.operator)
                continue
            assert isinstance(target, Atom)
            for rule in rules:
                c = canonical(rule, roles)
                key_r = (ctx.action, target, c.preconditions, c.label)
                seen.setdefault(key_r, []).append(ctx.operator)
    return seen, reward


def export_spec(
    result: StructureResult,
    domain_name: str,
    operators: Sequence[OperatorSpec],
    learned_from: Mapping[str, Any] | None = None,
    signature: Signature | None = None,
) -> DFOCISpec:
    signature = signature or {}
    specs = {op.name: op for op in operators}
    all_roles = {r for op in operators for r in op.roles}
    op_names = {op.name for op in operators}
    seen, reward = _collect(result, frozenset(all_roles))
    types: dict[str, str] = {}
    statements: list[Statement] = []
    for (action, target, pre, _label), ops in seen.items():
        influences = (*pre, Literal(action))
        tgt = _target_literal(target, signature)
        _record_types((*influences, tgt), all_roles, types)
        if set(ops) == op_names and not _uses_roles(influences, all_roles):
            statements.append(Statement(influences, tgt))
        else:
            statements.extend(Statement(influences, tgt, op, specs[op].roles) for op in ops)
    reward_parents: list[Literal] = []
    op_reward: dict[str, list[Literal]] = {op: [] for op in op_names}
    for (action, lits), ops in reward.items():
        parents = (*lits, Literal(action))
        _record_types(parents, all_roles, types)
        if set(ops) == op_names and not _uses_roles(parents, all_roles):
            reward_parents.extend(p for p in parents if p not in reward_parents)
        else:
            for op in ops:
                op_reward[op].extend(p for p in parents if p not in op_reward[op])
    for spec in operators:
        for role, t in spec.params:
            types[role] = t
    ops_out = {
        spec.name: OperatorParents(
            spec.roles, tuple(op_reward[spec.name]), tuple(spec.termination)
        )
        for spec in operators
    }
    return DFOCISpec(
        domain=domain_name,
        statements=tuple(statements),
        operators=ops_out,
        reward_parents=tuple(reward_parents),
        types=types,
        source="learned",
        learned_from=dict(learned_from or {}),
    )
