"""Relational candidate nodes built from the predicate signature alone (no domain knowledge).

Join nodes: for two scope nodes that each have one free variable of the same type, the
boolean ``exists V. n1(V) and n2(V)``. In Taxi ``pickup(P)`` this gives "the taxi is on
P's cell" from ``at(taxi,Location)`` and ``at(P,Location)``, and "the taxi is on P's
destination" from ``at(taxi,Location)`` and ``dest(P,Location)``. The rule names no
predicate and no domain, so nothing about the answer is put in by hand: the tests decide
which joins matter. A join is a test feature with df 1 in place of an equality spelled
out over every value; Unroll still keeps the atoms it is built from when its next value
depends on them.
"""

from __future__ import annotations

from collections.abc import Mapping
from itertools import combinations

from reprel.abstraction.nodes import Node, NodeSet
from reprel.core.state import State

from .table import Column, node_column


def _single_free(node: Node) -> tuple[int, str] | None:
    """(argument index, type) of the node's only free variable, or ``None``."""
    if node.pattern is None or len(node.free_vars) != 1:
        return None
    var = node.free_vars[0]
    return node.pattern.args.index(var), dict(node.var_types)[var]


def join_name(a: Node, b: Node, var: str) -> str:
    return f"exists {var}. {a.name} & {b.name}"


def join_columns(nodes: NodeSet) -> list[Column]:
    """Every join of two scope nodes over one shared free-variable type (at most one of
    them about other objects, e.g. "another passenger on the taxi's cell")."""
    cache: dict[int, Mapping[str, str]] = {}

    def types_of(state: State) -> Mapping[str, str]:
        key = id(state)
        if key not in cache:
            if len(cache) > 4:
                cache.clear()
            cache[key] = state.types()
        return cache[key]

    usable = [
        (n, f)
        for n in nodes.now
        if n.kind in ("role", "global", "other") and (f := _single_free(n)) is not None
    ]
    out: list[Column] = []
    for (a, (_, ta)), (b, (_, tb)) in combinations(usable, 2):
        if ta != tb or (a.static and b.static) or (a.kind == "other" and b.kind == "other"):
            continue
        fa, fb = node_column(a, types_of), node_column(b, types_of)

        def value(state: State, binding: Mapping[str, str], fa=fa, fb=fb) -> bool:  # noqa: ANN001
            va, vb = fa(state, binding), fb(state, binding)
            assert isinstance(va, tuple) and isinstance(vb, tuple)
            return bool(set(va) & set(vb))

        out.append(
            Column(join_name(a, b, a.free_vars[0]), value, derived=True, bases=(a.name, b.name))
        )
    return out


def conditioned_join_columns(nodes: NodeSet) -> list[Column]:
    """Joins with another object that also has (or lacks) one of its own unary properties:
    ``exists Q, V. a(Q,V) & b(V) & [not] u(Q)`` for an other node ``a`` with one free
    variable, a scope node ``b`` of the same type, and an other node ``u(Q)`` with no free
    variable. In Taxi pickup this gives "a passenger that is not delivered waits on the
    taxi's cell" from at(Q,Location), at(taxi,Location) and delivered(Q). Built from the
    signature only, like the pairwise joins."""
    cache: dict[int, Mapping[str, str]] = {}

    def types_of(state: State) -> Mapping[str, str]:
        key = id(state)
        if key not in cache:
            if len(cache) > 4:
                cache.clear()
            cache[key] = state.types()
        return cache[key]

    def shape(n: Node) -> tuple[int, int] | None:
        """(index of Q, index of the free variable) for an other node a(Q, V)."""
        if n.pattern is None or len(n.free_vars) != 1 or len(n.pattern.args) != 2:
            return None
        q = [i for i, x in enumerate(n.pattern.args) if x not in n.free_vars]
        return (q[0], 1 - q[0]) if q else None

    others = [n for n in nodes.now if n.kind == "other" and n.pattern is not None]
    unary = [n for n in others if not n.free_vars and len(n.pattern.args) == 1]
    scope = [(n, f) for n in nodes.now if n.kind in ("role", "global")
             and (f := _single_free(n)) is not None]
    out: list[Column] = []
    for a in others:
        sh = shape(a)
        if sh is None:
            continue
        qi, vi = sh
        qtype = dict(a.var_types)[a.pattern.args[qi]]
        vtype = dict(a.var_types)[a.free_vars[0]]
        for b, (_, tb) in scope:
            if tb != vtype or (a.static and b.static):
                continue
            fb = node_column(b, types_of)
            for u in unary:
                if dict(u.var_types)[u.pattern.args[0]] != qtype:
                    continue
                for neg in (False, True):

                    def value(state: State, binding: Mapping[str, str], a=a, u=u, fb=fb,
                              qi=qi, vi=vi, qtype=qtype, neg=neg) -> bool:  # noqa: ANN001
                        types = types_of(state)
                        roles = set(binding.values())
                        vb = {v[0] for v in fb(state, binding)}  # type: ignore[union-attr]
                        has_u = {x.args[0] for x in state.atoms_with(u.pattern.pred)}
                        for x in state.atoms_with(a.pattern.pred):
                            q = x.args[qi]
                            if q in roles or types.get(q) != qtype or x.args[vi] not in vb:
                                continue
                            if (q in has_u) != neg:
                                return True
                        return False

                    name = (f"exists Q,{a.free_vars[0]}. {a.name} & {b.name} & "
                            f"{'not ' if neg else ''}{u.name}")
                    out.append(Column(name, value, derived=True, bases=(a.name, b.name, u.name)))
    return out
