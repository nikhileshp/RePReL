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
