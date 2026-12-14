"""Deterministic mode: counterexamples decide, no threshold.

LARGO draft, Method: "A counterexample whose two steps differ in a single predicate p shows
that p influences the target, provided the domain is deterministic." Score (iv): an edge
is unsupported when "without the edge, the target is still a function of its other parents
on D".

Per target T with parents PA(T):

- Counterexamples: pairs of rows in one (PA(T), action) cell with different T. For each,
  Delta is the set of scope columns whose values differ between the two rows.
- Add: the column p of a singleton Delta = {p} with support >= ``min_support`` (number of
  distinct pairs showing it). Tie rule: a Delta made of one derived node and only the
  columns it is computed from adds the derived node (fewest values). Otherwise, with
  ``cmi_fallback``, the member of the observed Deltas with the largest 2N CMI passing its
  bar is added; else the conflict stays a tie.
- Singleton means the two rows differ in p and nothing else, objects outside the scope
  included (``PooledTable.others``): a pair that also differs in another passenger is not
  proof that p matters (Proposition 2 needs the whole state equal but p).
- Unexplained: two rows equal on every scope column with different T, so only objects
  outside the scope differ. No column can fix it; it goes to the derived-node (resolve)
  step.
- Remove: p in PA(T) when T is a function of (PA(T) \\ p, action) on D.
- Done: no counterexample left for any target, i.e. H(T | kept, a) = 0 on D.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from reprel.abstraction.nodes import ACTION

from .cmi import CISettings, score_edge
from .graph import LiftedGraph
from .stats import conditional_entropy, joint_codes
from .table import PooledTable


@dataclass(frozen=True)
class DeterministicSettings:
    """Knobs of the counterexample rule.

    Attributes:
        min_support: Distinct pairs a singleton Delta needs before its edge is added.
        pairs_per_cell: Most conflicting pairs inspected in one cell.
        cmi_fallback: Use 2N CMI to pick among Delta members when no singleton exists.
        cover: With no singleton and no tie, add the Delta member that leaves the least
            mixing (fewest values on ties), before any CMI fallback.
        hold_others: Require a proof pair to agree on everything outside the scope (other
            objects and name order). False compares the lifted scope columns only, as the
            legacy refinement did: role variables are skolemized to the operator's own
            objects, so a pair differing only in at(P,L) is evidence for at(P,L).
        ci: Settings of that fallback test.
    """

    min_support: int = 2
    pairs_per_cell: int = 20
    cmi_fallback: bool = True
    cover: bool = True
    # How cover ranks Delta members that lower H(T | PA, a): "definition" = atoms of the
    # operator's preconditions and effects first, then least H(T | PA + p, a) (deterministic
    # default, Nick Dec 13); "entropy" = least H first; "mdl" = least N*H + (k/2) log N,
    # k = new (PA, p) cells observed (for the stochastic setting).
    cover_score: str = "definition"
    hold_others: bool = True
    ci: CISettings = CISettings()
    # Bound-first (opt-in, Box World only; Nick Dec 14): columns with multiple groundings
    # (logical variable not bound by the operator's parameters, e.g. at(Key,Location) in
    # unlock(L)). The add step first looks for a parent as if these columns did not exist,
    # and uses them only when no other column fixes a counterexample. Without it a
    # multi-grounding column that also carries a bound atom's information (named key cells
    # reveal at(L)) wins, and the bound atom, which survives the later drop, is lost.
    # Not used in Taxi: there it adds a false dest(P) (pairs differing in other passengers).
    defer: frozenset[str] = frozenset()


@dataclass
class Counterexamples:
    """What the counterexamples of one target show."""

    target: str
    singletons: Counter[str] = field(default_factory=Counter)
    deltas: Counter[frozenset[str]] = field(default_factory=Counter)
    unexplained: int = 0
    mixed_rows: int = 0
    derived_ties: Counter[str] = field(default_factory=Counter)


def _codes(table: PooledTable, names: Sequence[str]) -> np.ndarray:
    return joint_codes([table.now(n) for n in names], table.n_in_scope)


def counterexamples(
    table: PooledTable, graph: LiftedGraph, target: str, settings: DeterministicSettings,
    hide: frozenset[str] = frozenset(),
) -> Counterexamples:
    """Counterexamples of ``target`` under its current parents, with their Deltas.
    Columns in ``hide`` (not parents) are treated as unobserved."""
    out = Counterexamples(target)
    y = table.target(target)
    cell = _codes(table, [ACTION, *sorted(graph.pa(target) - {ACTION})])
    scope = [c for c in table.column_names() if c not in hide or c in graph.pa(target)]
    values = np.stack([table.now(c) for c in scope], axis=1) if scope else None
    # The part of the state no column shows must be equal in a proof pair. When other
    # objects are columns themselves, they are compared as columns (Delta includes them).
    if not settings.hold_others or any(c.other for c in table.columns):
        others = np.zeros(len(y), dtype=np.int64)
    else:
        others = table.others()
    # Identical scope values and identical out-of-scope part share a code.
    full = joint_codes([*(table.now(c) for c in scope), others], len(y))
    same_scope = _codes(table, scope)
    order = np.argsort(cell, kind="stable")
    bounds = np.flatnonzero(np.diff(cell[order])) + 1
    for rows in np.split(order, bounds):
        ys = y[rows]
        if np.unique(ys).size < 2:
            continue
        out.mixed_rows += len(rows)
        # Distinct (full state, outcome) representatives keep pairs distinct.
        _, first = np.unique(np.stack([full[rows], ys], axis=1), axis=0, return_index=True)
        reps = rows[np.sort(first)]
        seen = 0
        for i in range(len(reps)):
            if seen >= settings.pairs_per_cell:
                break
            for j in range(i + 1, len(reps)):
                a, b = reps[i], reps[j]
                if y[a] == y[b]:
                    continue
                if others[a] != others[b]:
                    # Objects outside the scope differ too: no proof about scope columns.
                    continue
                seen += 1
                if values is None or same_scope[a] == same_scope[b]:
                    # Equal on every scope column: only objects outside the scope differ.
                    out.unexplained += 1
                else:
                    diff = frozenset(np.asarray(scope)[values[a] != values[b]].tolist())
                    out.deltas[diff] += 1
                if seen >= settings.pairs_per_cell:
                    break
    # Singletons exactly (not from the sampled pairs): for each column p not a parent,
    # group rows by (every other scope column, action). Rows of one group differ at most
    # in p; the group holds a counterexample on p when it has two values of p and two of
    # T (then some pair differs in both). Support = number of such groups.
    out.singletons = Counter()
    for p in scope:
        if p in graph.pa(target):
            continue
        # The out-of-scope part is held fixed too: a pair must differ in p alone.
        z = joint_codes(
            [table.now(ACTION), *(table.now(c) for c in scope if c != p), others], len(y)
        )
        x = table.now(p)
        size = int(z.max()) + 1
        t_per = np.bincount(
            z[np.unique(joint_codes([z, y], len(y)), return_index=True)[1]], minlength=size
        )
        x_per = np.bincount(
            z[np.unique(joint_codes([z, x], len(y)), return_index=True)[1]], minlength=size
        )
        groups = int(((t_per > 1) & (x_per > 1)).sum())
        if groups:
            out.singletons[p] = groups
    # Derived ties exactly, the same way: a derived node d with bases B in the scope; group
    # by every column outside {d} and B; a group with two values of d and two of T holds a
    # pair that differs only in d and (some of) its bases.
    by_name = {c.name: c for c in table.columns}
    for c in table.columns:
        if not c.derived or c.name in graph.pa(target):
            continue
        # Bases already in PA are held fixed like any parent; the tie is between d and
        # the bases not yet in PA (a join of a parent and a new atom is still a candidate).
        group = {c.name, *[b for b in c.bases if b in by_name and b not in graph.pa(target)]}
        if len(group) < 2:
            continue
        z = joint_codes(
            [table.now(ACTION), *(table.now(n) for n in scope if n not in group), others], len(y)
        )
        x = table.now(c.name)
        size = int(z.max()) + 1
        t_per = np.bincount(
            z[np.unique(joint_codes([z, y], len(y)), return_index=True)[1]], minlength=size
        )
        x_per = np.bincount(
            z[np.unique(joint_codes([z, x], len(y)), return_index=True)[1]], minlength=size
        )
        groups = int(((t_per > 1) & (x_per > 1)).sum())
        if not groups:
            continue
        # The tie is between d and its bases. A base b is the cause, not d, when the data
        # also hold pairs that differ in b with d unchanged and a different T: group by
        # (everything outside the tie, d) and look for b varying with T. Otherwise d is
        # credited (it explains the conflict with the fewest values).
        zd = joint_codes([z, x], len(y))
        best, evidence = c.name, 0
        for b in sorted(group - {c.name} - graph.pa(target)):
            xb = table.now(b)
            tb = np.bincount(
                zd[np.unique(joint_codes([zd, y], len(y)), return_index=True)[1]],
                minlength=int(zd.max()) + 1,
            )
            bb = np.bincount(
                zd[np.unique(joint_codes([zd, xb], len(y)), return_index=True)[1]],
                minlength=int(zd.max()) + 1,
            )
            n_b = int(((tb > 1) & (bb > 1)).sum())
            if n_b >= settings.min_support and n_b > evidence:
                best, evidence = b, n_b
        out.derived_ties[best] = max(out.derived_ties[best], groups)
    return out


def derived_tie(table: PooledTable, delta: frozenset[str]) -> str | None:
    """The derived node of a Delta made of it and only its own base columns."""
    by_name = {c.name: c for c in table.columns}
    derived = [d for d in delta if by_name[d].derived]
    if len(derived) != 1:
        return None
    d = by_name[derived[0]]
    rest = delta - {d.name}
    return d.name if rest and rest <= set(d.bases) else None


def is_function(table: PooledTable, target: str, given: Sequence[str]) -> bool:
    """True when the target is a function of ``given`` and the action on D."""
    cols = [table.now(n) for n in [ACTION, *given]]
    return conditional_entropy(table.target(target), cols) <= 1e-12


@dataclass
class StepReport:
    """What one deterministic step did to one target."""

    target: str
    added: list[tuple[str, str]] = field(default_factory=list)  # (column, reason)
    removed: list[str] = field(default_factory=list)
    ties: list[frozenset[str]] = field(default_factory=list)
    unexplained: int = 0


_VAR = re.compile(r"[A-Z][A-Za-z0-9]*")


def _cells(cols: Sequence) -> int:
    """Number of distinct value combinations observed in ``cols``."""
    return int(np.unique(joint_codes(cols, len(cols[0]))).size) if cols else 1


def in_definition(name: str, graph: LiftedGraph) -> bool:
    """Whether column ``name`` is an atom of the operator's preconditions or effects (a role
    argument must match that role; any other variable matches any variable)."""
    if "(" not in name or name.startswith("exists"):
        return False
    pred, rest = name.split("(", 1)
    cargs = tuple(a.strip() for a in rest.rstrip(")").split(","))
    for dpred, dargs in graph.definition:
        if dpred != pred or len(dargs) != len(cargs):
            continue
        pairs = zip(dargs, cargs, strict=True)
        if all((d is None and c[:1].isupper()) or d == c for d, c in pairs):
            return True
    return False


def preference(table: PooledTable, graph: LiftedGraph, name: str) -> tuple:
    """How much to prefer keeping column ``name`` when the data cannot choose (smaller is
    preferred): an atom of the operator's preconditions or effects, named by the start (node
    prior), about the operator's own arguments, a role column rather than other objects,
    fewest values. Replaces name order as the tie-break."""
    col = next((c for c in table.columns if c.name == name), None)
    args = set(_VAR.findall(name[name.find("("):])) if "(" in name else set()
    return (
        0 if in_definition(name, graph) else 1,
        -graph.node_prior(name),
        0 if args & graph.roles else 1,
        int(col.other) if col is not None else 1,
        len(table.values(name)),
    )


def remove_unsupported(
    table: PooledTable, graph: LiftedGraph, target: str, keep_priors: bool = False
) -> list[str]:
    """Drop every parent whose removal creates no new counterexample on D.

    Score (iv) of the draft ("without the edge, the target is still a function of its other
    parents") when the parents explain the target; while conflicts are still open (an
    out-of-scope cause not yet resolved), the same idea read as: without p, T is mixed in
    no more rows than with it, i.e. H(T | PA minus p, a) = H(T | PA, a) on D.
    """
    removed = []
    y = table.target(target)
    static = {c.name for c in table.columns if c.static}
    # Least preferred first, so of two interchangeable parents the preferred one stays.
    order = sorted(graph.pa(target) - {ACTION}, key=lambda q: (preference(table, graph, q), q))
    for p in reversed(order):
        if keep_priors and graph.prior(p, target) > graph.default_prior:
            # Before anything is added, a prior parent may look useless only because its
            # partner (e.g. the agent's cell) is not a parent yet: test it after the add step.
            continue
        if p in static and np.unique(table.now(p)).size < 2:
            # A static of this one instance (office(L), walls) never varies in D, so D
            # cannot test it; it varies across instances, so a prior's edge stays, untested.
            graph.untested.add((p, target))
            continue
        rest = sorted(graph.pa(target) - {p, ACTION})
        with_p = conditional_entropy(y, [table.now(n) for n in [ACTION, *rest, p]])
        without = conditional_entropy(y, [table.now(n) for n in [ACTION, *rest]])
        if without - with_p <= 1e-12:
            graph.remove(p, target)
            removed.append(p)
    return removed


def add_from_counterexamples(
    table: PooledTable, graph: LiftedGraph, target: str, settings: DeterministicSettings
) -> StepReport:
    """Add parents until no counterexample of the target can be fixed by one column."""
    report = StepReport(target)
    while True:
        pick: tuple[str, str] | None = None
        hide = settings.defer - graph.pa(target)
        if hide:
            pick = _pick(table, graph, target, settings,
                         counterexamples(table, graph, target, settings, hide=hide))
            if pick is not None:
                pick = (pick[0], pick[1] + " (bound first)")
        cx = counterexamples(table, graph, target, settings)
        report.unexplained = cx.unexplained
        if pick is None:
            pick = _pick(table, graph, target, settings, cx)
        if pick is None:
            report.ties = [d for d in cx.deltas if len(d) > 1]
            return report
        graph.add(pick[0], target)
        report.added.append(pick)


def _pick(
    table: PooledTable, graph: LiftedGraph, target: str, settings: DeterministicSettings,
    cx: Counterexamples,
) -> tuple[str, str] | None:
    """The parent to add for these counterexamples: singleton, else derived tie, else
    cover, else CMI fallback; None when nothing fixes a counterexample."""
    if True:
        pick: tuple[str, str] | None = None
        supported = [(n, p) for p, n in cx.singletons.items() if n >= settings.min_support]
        if supported:
            pick = (max(supported)[1], "singleton")
        else:
            ties = [(n, d) for d, n in cx.derived_ties.items() if n >= settings.min_support]
            if ties:
                pick = (max(ties)[1], "derived tie")
        if pick is None and settings.cover and cx.deltas:
            # No singleton and no clean tie: add the Delta member that explains the most
            # (lowest H(T | PA + p, a)), among members in at least min_support pairs;
            # ties go to the member with the higher prior (a PDDL/LLM edge), then the fewest
            # values (a join over a raw atom), then a role atom over an other-object one
            # (two items always co-vary when pooled: at(X) and at(Q) are confounded).
            in_pairs: Counter[str] = Counter()
            for d, n in cx.deltas.items():
                for m in d - graph.pa(target):
                    in_pairs[m] += n
            given = [table.now(n) for n in [ACTION, *sorted(graph.pa(target) - {ACTION})]]
            before = conditional_entropy(y := table.target(target), given)
            scored = []
            for m, n in in_pairs.items():
                if n < settings.min_support:
                    continue
                h = conditional_entropy(y, [*given, table.now(m)])
                if h < before - 1e-12:
                    score = round(h, 12)
                    if settings.cover_score == "definition":
                        score = (0 if in_definition(m, graph) else 1, score)
                    elif settings.cover_score == "mdl":
                        n_rows = len(y)
                        k = _cells([*given, table.now(m)]) - _cells(given)
                        score = round(n_rows * h + 0.5 * k * np.log(n_rows), 9)
                    scored.append((score, *preference(table, graph, m), m))
            if scored:
                pick = (min(scored)[-1], "cover")
        if pick is None and settings.cmi_fallback and cx.deltas:
            members = sorted(set().union(*cx.deltas) - graph.pa(target))
            given = [ACTION, *sorted(graph.pa(target) - {ACTION})]
            best = None
            for p in members:
                t = score_edge(table, graph, p, target, given, settings.ci)
                if t.passes and (best is None or t.statistic - t.threshold > best[0]):
                    best = (t.statistic - t.threshold, p)
            if best is not None:
                pick = (best[1], "cmi fallback")
        return pick


def refine_target(
    table: PooledTable, graph: LiftedGraph, target: str, settings: DeterministicSettings
) -> StepReport:
    """Remove unsupported edges, add from counterexamples, remove again."""
    removed = remove_unsupported(table, graph, target, keep_priors=True)
    report = add_from_counterexamples(table, graph, target, settings)
    report.removed = removed + remove_unsupported(table, graph, target)
    return report


def no_counterexample_left(table: PooledTable, graph: LiftedGraph) -> bool:
    """The stopping test: every target is a function of (kept, action) on D."""
    statics = [c.name for c in table.columns if c.static]
    derived = table.derived()
    kept = sorted(graph.kept(statics, derived))
    return all(is_function(table, t, kept) for t in graph.targets(statics, derived))
