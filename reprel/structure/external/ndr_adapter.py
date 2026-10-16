"""Bridge to Tom Silver's NDR learner (github.com/tomsilver/ndr), used for an agreement check.

The clone lives in ``third_party/ndr`` (gitignored; the repository has no licence file and
nothing from it is redistributed) and needs ``pddlgym`` (extra ``external``). Everything is
imported lazily so the package works without either.

Mapping: one reference "action" per (operator, action) context, whose parameters are the
operator's roles followed by the action's arguments, so the reference learner's ``?x0..``
variables line up with our role and action variables. Every entity gets the single PDDLGym
type ``object``; our own typed variable names are recovered from the predicate signature.
The reference learner has no reward target, so no ``R`` rules are produced.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np

from reprel.core.atoms import Atom, Literal
from reprel.core.domain import Domain
from reprel.logging.transitions import TransitionRecord
from reprel.planning.operators import OperatorSpec

from ..learn import StructureResult
from ..rules import WILDCARD, Context, Rule, Target, constants_of, lift_action, variable_name

THIRD_PARTY = Path(__file__).resolve().parents[3] / "third_party"
NOISE = "noiseoutcome"


def available() -> bool:
    if not (THIRD_PARTY / "ndr" / "learn.py").exists():
        return False
    try:
        import_module("pddlgym.structs")
    except ImportError:
        return False
    return True


def _modules() -> tuple[Any, Any]:
    if str(THIRD_PARTY) not in sys.path:
        sys.path.insert(0, str(THIRD_PARTY))
    return import_module("ndr.learn"), import_module("pddlgym.structs")


class _Bridge:
    """Builds PDDLGym literals over a single entity type."""

    def __init__(self, structs: Any) -> None:
        self.structs = structs
        self.obj = structs.Type("object")
        self.preds: dict[str, Any] = {}

    def literal(self, atom: Atom) -> Any:
        if atom.pred not in self.preds:
            self.preds[atom.pred] = self.structs.Predicate(
                atom.pred, len(atom.args), [self.obj] * len(atom.args)
            )
        return self.preds[atom.pred](*[self.obj(a) for a in atom.args])


def _param_names(roles: Sequence[str], action: Atom) -> list[str]:
    return [*roles, *action.args]


def _from_literal(
    lit: Any, params: Sequence[str], signature: dict[str, tuple[str, ...]]
) -> Literal:
    """Reference literal (``?xN`` variables, object names) -> our Literal with typed names."""
    name = lit.predicate.name
    arg_types = signature.get(name, ("object",) * len(lit.variables))
    args: list[str] = []
    for i, v in enumerate(lit.variables):
        text = str(getattr(v, "name", v))
        if text.startswith("?x"):
            idx = int(text[2:])
            if idx < len(params):
                args.append(params[idx])
            else:
                args.append(variable_name(arg_types[i], idx))
        else:
            args.append(text)
    positive = not bool(getattr(lit, "is_negative", False))
    return Literal(Atom(name, tuple(args)), positive)


def learn_with_ndr(
    records: Sequence[TransitionRecord],
    domain: Domain,
    operators: Sequence[OperatorSpec],
    seed: int = 0,
    max_node_expansions: int = 1000,
    exclude: Sequence[str] = (),
) -> StructureResult:
    """Run the reference learner; ``exclude`` drops predicates from the states it sees.

    PDDLGym's assignment search does not terminate in practical time on full Taxi states
    (the static ``wall`` atoms give its nearby-object step dozens of free variables), so the
    agreement check is run with ``exclude=("wall",)`` and says so.
    """
    learn, structs = _modules()
    bridge = _Bridge(structs)
    roles = {op.name: op.roles for op in operators}
    signature = dict(domain.predicates)
    dataset: dict[Any, list[tuple[set[Any], Any, set[Any]]]] = {}
    contexts: dict[str, Context] = {}
    constants: dict[str, frozenset[str]] = {}
    seen: set[tuple[object, ...]] = set()
    for rec in records:
        key = (rec.operator, rec.args, rec.state, rec.action, rec.next_state)
        if key in seen:
            continue
        seen.add(key)
        lifted, theta = lift_action(domain, rec.action, rec.state)
        ctx_name = f"{rec.operator}_{lifted.pred}"
        contexts.setdefault(ctx_name, Context(rec.operator, lifted))
        constants.setdefault(ctx_name, constants_of(rec.state))
        act_args = (*rec.args, *(theta[v] for v in lifted.args))
        action_lit = bridge.literal(Atom(ctx_name, act_args))
        state_lits = {bridge.literal(a) for a in rec.state.atoms if a.pred not in exclude}
        added, removed = rec.effects()
        effects = {bridge.literal(a) for a in added}
        effects |= {structs.Anti(bridge.literal(a)) for a in removed}
        dataset.setdefault(action_lit.predicate, []).append((state_lits, action_lit, effects))
    rule_sets = learn.run_main_search(
        dataset,
        rng=np.random.RandomState(seed),
        search_method="greedy",
        max_node_expansions=max_node_expansions,
    )
    rules: dict[Context, dict[Target, tuple[Rule, ...]]] = {}
    for action_pred, ndr_set in rule_sets.items():
        ctx = contexts[action_pred.name]
        params = _param_names(roles[ctx.operator], ctx.action)
        bound = set(params) | constants[action_pred.name]
        per_target: dict[Target, list[Rule]] = {}
        for ndr in ndr_set:
            if not ndr.preconditions:  # the default rule
                continue
            pre = tuple(_from_literal(lit, params, signature) for lit in ndr.preconditions)
            outcome = ndr.effects[int(np.argmax(ndr.effect_probs))]
            by_target: dict[Atom, set[Literal]] = {}
            for eff in outcome:
                if eff.predicate.name == NOISE:
                    continue
                lit = _from_literal(eff, params, signature)
                target = Atom(
                    lit.atom.pred, tuple(a if a in bound else WILDCARD for a in lit.atom.args)
                )
                by_target.setdefault(target, set()).add(
                    Literal(target, not bool(getattr(eff, "is_anti", False)))
                )
            for target, label in by_target.items():
                per_target.setdefault(target, []).append(Rule(ctx, pre, frozenset(label)))
        rules[ctx] = {t: tuple(rs) for t, rs in per_target.items()}
    return StructureResult(rules, len(seen), 0)
