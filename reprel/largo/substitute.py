"""Substitution: replace a group of kept atoms by one bounded feature, tested exactly.

A proposer (an LLM or a grammar; here a fixed candidate) offers a feature phi to stand in
for a set R of kept atoms. phi is accepted when, on D:

(a) every target that had a parent in R is a function of (its other parents, phi, action);
(b) phi is closed: phi's next value is a function of (phi, the given closure columns, action).

Both are the same "no counterexample left" check as the refinement's stop test, on small
parent sets, so they need each parent configuration to occur, not each joint state. When
they pass, R leaves the kept set and the model stays exact.

``offset`` is the spatial candidate: the grid offset of a role object from the agent,
read from cell names ``l_<row>_<col>`` (the grid arithmetic the signature does not give).
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from reprel.abstraction.abstraction import Abstraction
from reprel.abstraction.nodes import ACTION, NodeSet
from reprel.core.atoms import Atom
from reprel.core.state import State
from reprel.planning.operators import OperatorInstance

from .compress import DropReport, drop_test
from .deterministic import is_function
from .graph import LiftedGraph
from .stats import conditional_entropy
from .table import Column, PooledTable


def _cell(state: State, obj: str) -> tuple[int, int] | None:
    for atom in state.atoms_with("at"):
        if atom.args[0] == obj:
            _, r, c = atom.args[1].split("_")
            return int(r), int(c)
    return None


def offset_column(role: str, agent: str = "agent") -> Column:
    """offset(role) = cell(role object) - cell(agent), or None when it is on no cell."""

    def value(state: State, binding: Mapping[str, str]) -> Hashable:
        a, o = _cell(state, agent), _cell(state, binding[role])
        return None if a is None or o is None else (o[0] - a[0], o[1] - a[1])

    return Column(f"offset({role})", value)


def nearest_columns(signature: Mapping[str, tuple[str, ...]], located_types: Iterable[str],
                    agent: str = "agent") -> list[Column]:
    """``nearest(T)``: the grid offset from the agent to the closest object of type T (Manhattan
    distance, ties by offset), or None when no T is on a cell; and ``nearest(T, not u)`` for
    every unary predicate u over T (the closest T for which u does not hold). One column per
    type in the signature, bounded by the grid whatever the number of objects. Uses the same
    grid arithmetic on cell names as ``offset`` (not given by the signature)."""
    unary = {t: [p for p, args in signature.items() if args == (t,)] for t in located_types}

    def make(t: str, neg: str | None) -> Column:
        def value(state: State, binding: Mapping[str, str]) -> Hashable:
            a = _cell(state, agent)
            if a is None:
                return None
            best = None
            for obj in state.objects_of_type(t):
                if neg is not None and state.holds(Atom(neg, (obj,))):
                    continue
                c = _cell(state, obj)
                if c is None:
                    continue
                d = (c[0] - a[0], c[1] - a[1])
                key = (abs(d[0]) + abs(d[1]), d)
                if best is None or key < best:
                    best = key
            return None if best is None else best[1]

        name = f"nearest({t})" if neg is None else f"nearest({t}, not {neg})"
        return Column(name, value, derived=True)

    out = []
    for t in sorted(located_types):
        out.append(make(t, None))
        out.extend(make(t, u) for u in unary[t])
    return out


@dataclass
class Substitution:
    phi: str
    replaced: list[str]
    targets_ok: dict[str, bool] = field(default_factory=dict)
    closed: bool = False

    @property
    def accepted(self) -> bool:
        return self.closed and all(self.targets_ok.values())


def test_substitution(
    table: PooledTable,
    graph: LiftedGraph,
    phi: Column,
    replaced: Iterable[str],
    closure: Sequence[str],
) -> Substitution:
    """(a) and (b) above; adds ``phi`` to the table if it is not there."""
    if phi.name not in table.column_names():
        table.add_column(phi)
    rep = set(replaced)
    out = Substitution(phi.name, sorted(rep))
    for t in [*graph.parents]:
        pa = graph.pa(t) - {"action"}
        if pa & rep and t not in rep:
            out.targets_ok[t] = is_function(table, t, sorted((pa - rep) | {phi.name}))
    out.closed = is_function(table, phi.name, sorted({phi.name, *closure}))
    return out


class FeatureAbstraction(Abstraction):
    """The learner's key: the values of given columns for the operator's grounding."""

    def __init__(self, columns: Mapping[str, Sequence[Column]]) -> None:
        self.columns = {op: list(cols) for op, cols in columns.items()}

    def abstract(self, state: State, op: OperatorInstance) -> Hashable:
        b = op.binding
        return (op.name, *(c.fn(state, b) for c in self.columns[op.name]))


# --- fixed-size substitutes for other-object columns ------------------------------------


def object_types(node_sets: Mapping[str, NodeSet]) -> set[str]:
    """Types whose number of objects varies with the instance: the types of ``other``
    variables (passenger, key, lock): the only types the planner binds to roles."""
    out: set[str] = set()
    for ns in node_sets.values():
        for n in ns.now:
            if n.kind == "other":
                out |= {t for v, t in n.var_types if v not in n.free_vars}
    return out


def variable_size(nodes: NodeSet, objects: set[str]) -> set[str]:
    """Node names whose value grows with the number of objects: name-free sets over other
    objects, and global nodes with a free variable of an object type."""
    out = set()
    for n in nodes.now:
        if n.pattern is None:
            continue
        types = dict(n.var_types)
        if n.kind == "other" or any(types[v] in objects for v in n.free_vars):
            out.add(n.name)
    return out


def any_columns(nodes: NodeSet, objects: set[str], domain_size: Mapping[str, int],
                max_domain: int = 8) -> list[Column]:
    """``any <other node>``: the SET (not multiset) of free-variable bindings of an other
    node, when its free variables range over a small, fixed type (e.g. Dir): "which
    directions hold some other key". Bounded by 2^|domain|, whatever the number of objects.
    Logical (current state only), like the joins."""
    from .table import node_column

    cache: dict[int, Mapping[str, str]] = {}

    def types_of(state: State) -> Mapping[str, str]:
        if id(state) not in cache:
            if len(cache) > 4:
                cache.clear()
            cache[id(state)] = state.types()
        return cache[id(state)]

    out = []
    for n in nodes.now:
        if n.kind != "other" or n.pattern is None or not n.free_vars:
            continue
        types = dict(n.var_types)
        size = 1
        for v in n.free_vars:
            size *= domain_size.get(types[v], 10**6)
        if any(types[v] in objects for v in n.free_vars) or size > max_domain:
            continue
        fn = node_column(n, types_of)

        def value(state: State, binding: Mapping[str, str], fn=fn) -> Hashable:  # noqa: ANN001
            v = fn(state, binding)
            assert isinstance(v, tuple)
            return tuple(sorted(set(v)))

        out.append(Column(f"any {n.name}", value, derived=True))
    return out


@dataclass
class SubstituteReport:
    """Replace the variable-size kept columns by bounded candidates."""

    replaced: list[str]
    added: list[str] = field(default_factory=list)
    residual: dict[str, float] = field(default_factory=dict)  # H(T | new parents, a) per target
    exact: bool = False
    a_star: DropReport | None = None
    candidates: list[str] = field(default_factory=list)

    @property
    def accepted(self) -> bool:
        return self.exact or (self.a_star is not None and self.a_star.a_star_irrelevant)


def substitute(
    table: PooledTable,
    graph: LiftedGraph,
    kept: Sequence[str],
    variable: set[str],
    candidates: Sequence[str],
    gamma: float,
    max_added: int = 6,
) -> SubstituteReport:
    """Greedy cover with bounded candidates.

    Targets: every kept target (``reward``, ``terminated``, next values of kept bounded
    columns) whose parents include a variable-size column. Their new parent set is
    (parents minus the variable columns) plus the chosen candidates; a candidate is added
    while it lowers the summed H(T | new parents, a), most first (ties: fewest values).
    Exact when every target becomes a function again; otherwise the a*-test on the joint
    model decides (merge states that differ only in the replaced columns).
    """
    from reprel.abstraction.nodes import REWARD, TERMINATED

    rep = sorted(set(kept) & variable)
    out = SubstituteReport(rep, candidates=list(candidates))
    if not rep:
        out.exact = True
        return out
    keep = set(kept) - set(rep)
    targets = [
        t for t in [REWARD, TERMINATED, *sorted(keep)]
        if t in graph.parents and (graph.pa(t) - {ACTION}) & set(rep)
        and t in table.target_names()
    ]
    base = {t: sorted((graph.pa(t) - {ACTION}) - set(rep)) for t in targets}

    def total(extra: list[str]) -> dict[str, float]:
        return {
            t: conditional_entropy(
                table.target(t), [table.now(n) for n in [ACTION, *base[t], *extra]]
            )
            for t in targets
        }

    chosen: list[str] = []
    h = total(chosen)
    while sum(h.values()) > 1e-12 and len(chosen) < max_added:
        best = None
        for c in candidates:
            if c in chosen:
                continue
            hc = total([*chosen, c])
            key = (round(sum(hc.values()), 12), len(table.values(c)), c)
            if best is None or key < best[0]:
                best = (key, c, hc)
        if best is None or best[0][0] >= round(sum(h.values()), 12) - 1e-12:
            break
        chosen.append(best[1])
        h = best[2]
    out.added, out.residual = chosen, h
    out.exact = sum(h.values()) <= 1e-12
    if not out.exact:
        model_cols = sorted(set(kept) | set(chosen))
        out.a_star = drop_test(table, model_cols, rep, gamma)
    return out


def prune_state(
    table: PooledTable,
    state: Sequence[str],
    targets: Sequence[str],
    variable: set[str] = frozenset(),  # type: ignore[assignment]
) -> list[str]:
    """Drop state columns that no target needs: a column goes when every target that is a
    function of (state, a) stays one without it (the remove step, on the learner's state).
    A logical node keeps its bounded base atoms (its value at t+1 needs them), so a base
    of a kept logical node is never dropped and a missing one is added first. Columns with
    more values are tried first."""
    from reprel.abstraction.nodes import REWARD, TERMINATED

    derived = table.derived()
    cur = list(state)
    for d in list(cur):
        for b in derived.get(d, ()):
            if b not in variable and b not in cur and b in table.column_names():
                cur.append(b)
    exact = [
        t for t in targets
        if t in (REWARD, TERMINATED) or t in table.target_names()
        if is_function(table, t, cur)
    ]
    for c in sorted(cur, key=lambda c: (-len(table.values(c)), c)):
        rest = [x for x in cur if x != c]
        needed_as_base = any(c in derived.get(d, ()) for d in rest)
        if rest and not needed_as_base and all(
            is_function(table, t, rest) for t in exact if t != c
        ):
            cur = rest
    return cur


def unclosed(table: PooledTable, state: Sequence[str]) -> dict[str, float]:
    """Model-irrelevance check of the learner's state itself: reward, termination and the
    next value of every non-logical, non-static state column must be a function of
    (state, a). Returns the targets that are not, with H(T | state, a)."""
    from reprel.abstraction.nodes import REWARD, TERMINATED

    derived = table.derived()
    static = {c.name for c in table.columns if c.static}
    targets = [REWARD, TERMINATED, *[s for s in state if s not in derived and s not in static]]
    cols = [table.now(n) for n in [ACTION, *state]]
    out = {}
    for t in targets:
        h = conditional_entropy(table.target(t), cols)
        if h > 1e-12:
            out[t] = h
    return out
