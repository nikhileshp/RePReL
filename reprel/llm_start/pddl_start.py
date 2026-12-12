"""PDDL start: an operator's starting DBN read off its planning definition, with no LLM call.

For an operator ``<name(params), pre, add, delete, beta>`` (``OperatorSpec``) the DBN is:

- targets: every effect atom (add and delete) at t+1;
- parents of each target: every precondition atom (positive or negative) and the action;
- reward R_o and termination beta_o: the effect atoms at t+1.

The DBNs of this code have current-step parents only, so "R_o depends on the effect atoms at
t+1" is written as R_o (and beta_o) having the current-step parents of those effect atoms:
the union of their parents, which is every precondition atom and the action. This is the
reading Table 1 uses for D-FOCI's next-step reward parents (``scripts/dynabs_dfoci_recall.py
--rule function``): R_o sees everything the DBN uses to predict the effect atoms.

Atoms are matched to the operator's nodes (``restrict``: the variables in scope, as the LLM
starts) by predicate, arity and argument:

- an operator argument (``P``, ``X``, ``K``, ``L``) matches only the same role variable;
- a constant (``taxi``, ``agent``, ``office``) matches the same constant, or a node variable
  of the constant's type that is not a role variable;
- any other variable of the definition (``L0``, ``Q``, ``C``, ``K2``, ``Col``) is
  existentially bound and matches a node variable, a role variable included, of a type it
  can take in every atom it occurs in (Box World's ``K2`` is a key, as ``own(K2)`` shows, so
  ``color(K2,Col)`` matches ``color(Key,Sensed)`` and not the lock's ``color(L,Sensed)``).

An atom with no matching node (e.g. Office's ``with(office)``, about another item, which is
out of scope) is reported in ``unmatched`` and contributes nothing.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from reprel.abstraction.dbn import DBN, make_dbn
from reprel.abstraction.nodes import REWARD, TERMINATED, Node, NodeSet, build_node_sets
from reprel.core.atoms import Atom
from reprel.core.domain import Domain
from reprel.planning.operators import OperatorSpec
from reprel.planning.planner import Planner

from .model import restrict


@dataclass(frozen=True)
class PddlStart:
    """The starting DBN of one operator and how it was read.

    Attributes:
        dbn: The DBN, over the operator's variables in scope.
        preconditions: Precondition literal (as text) -> the nodes it matched.
        effects: Effect atom (as text, ``+`` add, ``-`` delete) -> the Next nodes it matched.
        unmatched: Atoms of the definition that matched no node.
    """

    dbn: DBN
    preconditions: Mapping[str, tuple[str, ...]]
    effects: Mapping[str, tuple[str, ...]]
    unmatched: tuple[str, ...]


def _is_variable(name: str) -> bool:
    """Variables start with an upper-case letter (as in the planner's and the nodes' atoms)."""
    return name[:1].isupper()


def _bindings(
    atom: Atom, node: Node, roles: Mapping[str, str], kinds: Mapping[str, str]
) -> dict[str, str | None] | None:
    """The types the definition's free variables take if ``atom`` is about the same predicate
    instance as ``node`` (``None``: no type known), or ``None`` if it is not."""
    pattern = node.pattern
    if pattern is None or pattern.pred != atom.pred or len(pattern.args) != len(atom.args):
        return None
    node_types = dict(node.var_types)
    found: dict[str, str | None] = {}
    for a, n in zip(atom.args, pattern.args, strict=True):
        if a in roles:  # the operator's own argument
            if n != a:
                return None
        elif not _is_variable(a):  # a constant
            if _is_variable(n):
                if n in roles or node_types.get(n) not in (None, kinds.get(a)):
                    return None
            elif n != a:
                return None
        elif not _is_variable(n):  # a free variable against a node constant
            return None
        else:  # a free variable: the type of the node variable it binds
            found[a] = roles[n] if n in roles else node_types.get(n)
    return found


def _free_types(
    atoms: list[Atom], nodes: list[Node], roles: Mapping[str, str], kinds: Mapping[str, str]
) -> dict[str, set[str | None]]:
    """Free variable -> the types it can take: in every atom it occurs in, a type of some
    node that atom matches (a free variable stands for one object throughout the definition)."""
    allowed: dict[str, set[str | None]] = {}
    for atom in atoms:
        here: dict[str, set[str | None]] = {}
        for node in nodes:
            found = _bindings(atom, node, roles, kinds)
            for var, kind in (found or {}).items():
                here.setdefault(var, set()).add(kind)
        for var, kinds_here in here.items():
            allowed[var] = allowed[var] & kinds_here if var in allowed else kinds_here
    return allowed


def _matches(
    atom: Atom,
    node: Node,
    roles: Mapping[str, str],
    kinds: Mapping[str, str],
    allowed: Mapping[str, set[str | None]],
) -> bool:
    """Whether ``atom`` matches ``node`` with every free variable of an allowed type."""
    found = _bindings(atom, node, roles, kinds)
    return found is not None and all(k in allowed.get(v, {k}) for v, k in found.items())


def _text(atom: Atom) -> str:
    return f"{atom.pred}({','.join(atom.args)})"


def pddl_start(spec: OperatorSpec, nodes: NodeSet, kinds: Mapping[str, str]) -> PddlStart:
    """The PDDL start of one operator (module docstring); ``kinds``: object -> type."""
    scope = restrict(nodes)
    roles = dict(spec.params)
    now = [n for n in scope.now if n.pattern is not None]
    nxt = {n.name for n in scope.next}
    pre: dict[str, tuple[str, ...]] = {}
    eff: dict[str, tuple[str, ...]] = {}
    unmatched: list[str] = []
    every = [lit.atom for lit in spec.preconditions] + [*spec.add, *spec.delete]
    allowed = _free_types(every, now, roles, kinds)
    for lit in spec.preconditions:
        text = ("" if lit.positive else "not ") + _text(lit.atom)
        pre[text] = tuple(n.name for n in now if _matches(lit.atom, n, roles, kinds, allowed))
        if not pre[text]:
            unmatched.append(text)
    for sign, atoms in (("+", spec.add), ("-", spec.delete)):
        for atom in atoms:
            text = sign + _text(atom)
            eff[text] = tuple(n.name for n in now if n.name in nxt
                              and _matches(atom, n, roles, kinds, allowed))  # fmt: skip
            if not eff[text]:
                unmatched.append(text)
    parents = sorted({name for found in pre.values() for name in found} | {"action"})
    targets = sorted({name for found in eff.values() for name in found})
    edges: dict[str, list[str]] = {t: parents for t in targets}
    # R_o and beta_o depend on the effect atoms at t+1: their current-step parents.
    for special in (REWARD, TERMINATED):
        edges[special] = sorted({p for t in targets for p in edges[t]})
    return PddlStart(make_dbn(scope, edges), pre, eff, tuple(unmatched))


def object_kinds(domain: Domain) -> dict[str, str]:
    """Object -> type, from one reset state of the domain (the objects do not change)."""
    state = domain.reset(np.random.default_rng(0))
    return {o.name: o.type for o in state.objects}


def pddl_starts(domain: Domain, planner: Planner) -> dict[str, PddlStart]:
    """The PDDL start of every operator of the planner."""
    kinds = object_kinds(domain)
    specs = planner.operator_specs
    node_sets = build_node_sets(domain, specs)
    return {s.name: pddl_start(s, node_sets[s.name], kinds) for s in specs}
