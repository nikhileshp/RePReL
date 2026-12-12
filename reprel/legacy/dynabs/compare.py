"""The comparison behind the model test and the edge check.

Rows are grouped by some variables and the action; the groups with two outcomes of one
target are analysed under the pair-level rule (``_analyse_pairs``) or the earlier rule
(``_analyse``). See :class:`~reprel.legacy.dynabs.ledger.Conflict` for both rules. The public
names are re-exported by :mod:`reprel.legacy.dynabs.evaluate`.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from reprel.abstraction.nodes import REWARD, TERMINATED
from reprel.legacy.data_driven import instrument, mixed
from reprel.legacy.data_driven.coded_check import View, _label

from .ledger import (
    ANY_TARGET,
    EXPLAINED,
    JOINT,
    OPEN_HIDDEN,
    OPEN_TIE,
    RESOLVED,
    SINGLE,
    TIE,
    UNEXPLAINED,
    UNFIXABLE,
    Conflict,
    Evidence,
    PairCounts,
    RowRef,
    Sides,
)
from .rows import GroundView


# ------------------------------------------------------------------ public faces
def pair_support(pairs: Iterable[Sides]) -> int:
    """Independent pairs of trajectories behind the evidence in ``pairs`` (greedy)."""
    return mixed.support(pairs)


def single_difference(
    target: str,
    free: Sequence[str],
    profiled: Sequence[Mapping[tuple[Hashable, ...], Mapping[Hashable, list[RowRef]]]],
) -> list[mixed.Blame]:
    """Missing-edge evidence for one target, pooled over the given groups.

    ``profiled`` has one entry per group with two outcomes: values of the ``free``
    variables -> outcome -> rows. The result has one record per variable that alone
    separates two outcomes, and, for a group without such a variable, one record with the
    smallest set of variables in which two rows with different outcomes differ.
    """
    return mixed._exact(target, free, profiled)  # type: ignore[arg-type]


def label(p_values: Sequence[float | None]) -> str:
    """What repeated draws of a test say. For reports only; used in no decision."""
    return _label(p_values)


# ------------------------------------------------------------------ the shared comparison
@dataclass(frozen=True)
class _Analysis:
    """Conflicts and pooled evidence of one target under one grouping."""

    groups: int
    conflicts: tuple[Conflict, ...]
    evidence: tuple[Evidence, ...]


def _row_target(target: str) -> str:
    """The name the coded rows use for a DBN target."""
    if target == REWARD:
        return instrument.REWARD
    if target == TERMINATED:
        return instrument.DONE
    return instrument.NEXT + target


def _groups(view: View, group_vars: Sequence[str]) -> tuple[np.ndarray, list[tuple[Hashable, ...]]]:
    """Per row the code of (values of ``group_vars``, action), and the value tuples."""
    codes, keys = view.project(list(group_vars))
    return codes[view.now] * len(view.table.actions) + view.action, keys


def _two_outcomes(group: np.ndarray, out: np.ndarray) -> tuple[np.ndarray, int]:
    """The groups with more than one outcome, and the number of groups."""
    pairs = np.unique(np.stack([group, out]), axis=1)
    groups, counts = np.unique(pairs[0], return_counts=True)
    return groups[counts > 1], len(groups)


def outcome_support(sides: Sequence[set[int]]) -> int:
    """Largest support over the pairs of outcomes of one group.

    ``sides`` has the trajectories of the rows of each outcome.
    """
    best = 0
    for i, first in enumerate(sides):
        for second in sides[i + 1 :]:
            best = max(best, pair_support([(first, second)]))
    return best


def _ids(view: View, rows: Sequence[RowRef]) -> tuple[tuple[int, int], ...]:
    """(trajectory, step) of the stored ground step of each row."""
    examples = view.table.examples
    return tuple((examples[r.code].trajectory, examples[r.code].step) for r in rows)


def _hidden_difference(view: View, a: RowRef, b: RowRef) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The out-of-scope atoms of two rows that the other row does not have.

    The other objects have no names here, so their signatures are compared as a multiset:
    what is left on each side after the signatures the two rows share are taken away.
    """
    if not isinstance(view, GroundView) or a.hidden == b.hidden:
        return (), ()
    first, second = Counter(view.hidden_values[a.hidden]), Counter(view.hidden_values[b.hidden])
    only_a, only_b = first - second, second - first

    def atoms(side: Counter[tuple[str, ...]], other: Counter[tuple[str, ...]]) -> tuple[str, ...]:
        """The atoms of one side's unshared objects that no unshared object opposite has."""
        opposite = {atom for signature in other for atom in signature}
        return tuple(sorted({x for sig in side for x in sig if x not in opposite}))

    return atoms(only_a, only_b), atoms(only_b, only_a)


# group -> (values of the free variables ..., and with the pair-level rule the hidden part)
# -> outcome -> rows
_Profiled = dict[int, dict[tuple[Hashable, ...], dict[Hashable, list[RowRef]]]]


@dataclass(frozen=True)
class _Prepared:
    """The rows of the groups with two outcomes of one target, ready to be compared."""

    groups: int
    keys: list[tuple[Hashable, ...]]
    out_values: list[Hashable]
    free: list[str]
    profiled: _Profiled
    # group -> number of logged rows in it
    weight: dict[int, int]


def _prepare(
    view: View,
    group_vars: Sequence[str],
    target: str,
    with_hidden: bool,
    outcome: Outcome | None = None,
) -> _Prepared:
    """Group the rows by (``group_vars``, action) and keep the groups with two outcomes.

    With ``with_hidden`` the out-of-scope part of a row is the last element of its key.
    ``outcome`` replaces the outcome codes of ``target`` (used for the joint outcome).
    """
    group, keys = _groups(view, group_vars)
    out, out_values = outcome if outcome is not None else view.outcome(_row_target(target))
    conflicting, n_groups = _two_outcomes(group, out)
    # Variables outside the grouping; a row's values of them are its profile.
    free = [c for c in view.columns if c not in group_vars]
    profiled: _Profiled = {}
    weight: dict[int, int] = {}
    if len(conflicting) == 0:
        return _Prepared(n_groups, keys, out_values, free, profiled, weight)
    profile_codes, profiles = view.project(free)
    profile = profile_codes[view.now]
    keep = np.isin(group, conflicting)
    kept_rows = np.flatnonzero(keep)
    hidden = view.hidden if isinstance(view, GroundView) and with_hidden else np.zeros_like(group)
    # One entry per distinct (group, profile, hidden part, outcome, trajectory), with its
    # first row.
    found_rows, first, counts = np.unique(
        np.stack([group[keep], profile[keep], hidden[keep], out[keep], view.trajectory[keep]]),
        axis=1,
        return_index=True,
        return_counts=True,
    )
    # Logged rows per group: what the distinct entries of the group stand for.
    for g, n in zip(found_rows[0].tolist(), counts.tolist(), strict=True):
        weight[g] = weight.get(g, 0) + n
    # In the order of the rows: the greedy support depends on the order of the evidence.
    order = np.argsort(first, kind="stable")
    entries = zip(found_rows.T[order].tolist(), first[order].tolist(), strict=True)
    for (g, p, h, o, t), at in entries:
        key = (*profiles[p], h) if with_hidden else profiles[p]
        rows = profiled.setdefault(g, {}).setdefault(key, {})
        rows.setdefault(o, []).append(RowRef(t, view.code(int(kept_rows[at])), h))
    return _Prepared(n_groups, keys, out_values, free, profiled, weight)


def _conflict_head(
    view: View,
    prepared: _Prepared,
    g: int,
    by_profile: Mapping[Any, Mapping[Hashable, list[RowRef]]],
) -> tuple[tuple[Hashable, ...], str, tuple[Hashable, ...], int]:
    """(abstract key, action, outcomes, support) of one group."""
    n_actions = len(view.table.actions)
    # Trajectories per outcome over the whole group, for the group's support.
    sides: dict[Hashable, set[int]] = {}
    for by_outcome in by_profile.values():
        for o, refs in by_outcome.items():
            sides.setdefault(o, set()).update(r.trajectory_id for r in refs)
    # The outcome codes are integers; the values are looked up by code.
    outcomes = tuple(prepared.out_values[code] for code in sorted(int(str(o)) for o in sides))
    return (
        prepared.keys[g // n_actions], view.table.actions[g % n_actions], outcomes,
        outcome_support(list(sides.values())),
    )  # fmt: skip


def _analyse(view: View, operator: str, group_vars: Sequence[str], target: str) -> _Analysis:
    """The earlier rule: compare ``target`` inside the groups, rows seen in scope only."""
    if len(view) == 0:
        return _Analysis(0, (), ())
    prepared = _prepare(view, group_vars, target, with_hidden=False)
    profiled, free = prepared.profiled, prepared.free
    if not profiled:
        return _Analysis(prepared.groups, (), ())
    evidence = tuple(
        Evidence(
            target,
            tuple(b.columns),
            SINGLE if b.kind == instrument.BLAMED else JOINT,
            b.support,
            b.conflicts,
        )  # fmt: skip
        for b in single_difference(target, free, list(profiled.values()))
    )
    conflicts: list[Conflict] = []
    for g, by_profile in profiled.items():
        found = single_difference(target, free, [by_profile])
        singles = [b for b in found if b.kind == instrument.BLAMED]
        shown: list[Any]
        names: tuple[str, ...]
        if singles:
            status, names = EXPLAINED, tuple(b.columns[0] for b in singles)
            shown = [singles[0].row_a, singles[0].row_b]
        elif found:
            status, names = TIE, tuple(found[0].columns)
            shown = [found[0].row_a, found[0].row_b]
        else:
            # Rows that agree in every variable and differ in the outcome.
            status, names = UNEXPLAINED, ()
            mixed_profile = next(o for o in by_profile.values() if len(o) > 1)
            shown = [refs[0] for refs in list(mixed_profile.values())[:2]]
        key, action, outcomes, support = _conflict_head(view, prepared, g, by_profile)
        conflicts.append(
            Conflict(
                operator, key, action, target, _ids(view, shown), outcomes, support, status,
                names, names if status == EXPLAINED else (),
            )
        )  # fmt: skip
    return _Analysis(prepared.groups, tuple(conflicts), evidence)


# Outcome codes per row and the value of each code.
Outcome = tuple[np.ndarray, list[Hashable]]
# One (values in scope, hidden part, outcome) of a group, with its rows' trajectories.
_Item = tuple[tuple[Hashable, ...], Hashable, Hashable, frozenset[int], RowRef]
# The trajectories on the two sides of one piece of evidence.
_Piece = tuple[set[int], set[int]]


def _different(items: Sequence[_Item], key: Any) -> tuple[int, list[list[_Item]]]:
    """Pairs with different outcomes among items that share ``key(item)``.

    Returns their number and the buckets (items sharing a key) that have two outcomes.
    Pairs with the same outcome are never counted.
    """
    buckets: dict[Any, list[_Item]] = {}
    for item in items:
        buckets.setdefault(key(item), []).append(item)
    pairs = 0
    mixed: list[list[_Item]] = []
    for bucket in buckets.values():
        counts = Counter(item[2] for item in bucket)
        if len(counts) > 1:
            pairs += (len(bucket) ** 2 - sum(n * n for n in counts.values())) // 2
            mixed.append(bucket)
    return pairs, mixed


def _pieces(buckets: Sequence[Sequence[_Item]]) -> list[_Piece]:
    """For every bucket and every two of its outcomes: the trajectories on the two sides."""
    found: list[_Piece] = []
    for bucket in buckets:
        sides: dict[Hashable, set[int]] = {}
        for item in bucket:
            sides.setdefault(item[2], set()).update(item[3])
        ordered = list(sides.values())
        found += [(a, b) for i, a in enumerate(ordered) for b in ordered[i + 1 :]]
    return found


def _tie_sets(
    buckets: Sequence[Sequence[_Item]], proven: set[int], limit: int
) -> dict[tuple[int, ...], list[_Piece]]:
    """The smallest sets of two or more variables in which a pair with nothing else differs.

    ``buckets`` hold items with the same out-of-scope part. At most ``limit`` items per
    outcome of a bucket are compared. A set that contains a proven variable is left out.
    """
    found: dict[tuple[int, ...], list[_Piece]] = {}
    for bucket in buckets:
        by_outcome: dict[Hashable, list[_Item]] = {}
        for item in bucket:
            if len(by_outcome.setdefault(item[2], [])) < limit:
                by_outcome[item[2]].append(item)
        sides = list(by_outcome.values())
        pairs = (
            (a, b)
            for i, first in enumerate(sides)
            for second in sides[i + 1 :]
            for a in first
            for b in second
        )
        for a, b in pairs:
            differs = tuple(j for j, (x, y) in enumerate(zip(a[0], b[0], strict=True)) if x != y)
            if len(differs) > 1 and not proven.intersection(differs):
                found.setdefault(differs, []).append((set(a[3]), set(b[3])))
    smallest = [d for d in found if not any(set(e) < set(d) for e in found)]
    return {d: found[d] for d in smallest}


def _analyse_pairs(
    view: View,
    operator: str,
    group_vars: Sequence[str],
    target: str,
    limit: int,
    outcome: Outcome | None = None,
) -> _Analysis:
    """The pair-level rule: every pair with different outcomes, over the full ground state."""
    if not isinstance(view, GroundView):
        raise ValueError("full_state needs rows that recorded the out-of-scope part")
    if len(view) == 0:
        return _Analysis(0, (), ())
    prepared = _prepare(view, group_vars, target, with_hidden=True, outcome=outcome)
    free = prepared.free
    conflicts: list[Conflict] = []
    # Pooled over the groups: evidence pieces per proven variable and per tie set.
    proven_pieces: dict[str, list[_Piece]] = {}
    proven_groups: Counter[str] = Counter()
    tie_pieces: dict[tuple[str, ...], list[_Piece]] = {}
    tie_groups: Counter[tuple[str, ...]] = Counter()
    for g, by_profile in prepared.profiled.items():
        items: list[_Item] = [
            (key[:-1], key[-1], o, frozenset(r.trajectory_id for r in refs), refs[0])
            for key, by_outcome in by_profile.items()
            for o, refs in by_outcome.items()
        ]
        total, _ = _different(items, lambda item: None)
        # Pairs that agree in everything (two outcomes of one full ground state).
        identical, same = _different(items, lambda item: (item[0], item[1]))
        # Pairs that agree in every variable in scope.
        unexplained, blind = _different(items, lambda item: item[0])
        # Pairs that agree outside the scope.
        inside, same_hidden = _different(items, lambda item: item[1])
        proven: dict[int, list[list[_Item]]] = {}
        n_proven = 0
        for j in range(len(free)):
            # Pairs that agree in everything but variable j.
            count, buckets = _different(
                items, lambda item, j=j: (item[0][:j], item[0][j + 1 :], item[1])
            )
            if count > identical:
                proven[j] = buckets
                n_proven += count - identical
        counts = PairCounts(
            n_proven,
            inside - identical - n_proven,
            total - inside - unexplained + identical,
            unexplained,
        )
        ties = _tie_sets(same_hidden, set(proven), limit) if counts.tie else {}
        names = tuple(free[j] for j in proven)
        for j, buckets in proven.items():
            proven_pieces.setdefault(free[j], []).extend(_pieces(buckets))
            proven_groups[free[j]] += 1
        constraints = tuple(tuple(free[j] for j in d) for d in ties)
        for d, pieces in ties.items():
            tie_pieces.setdefault(tuple(free[j] for j in d), []).extend(pieces)
            tie_groups[tuple(free[j] for j in d)] += 1
        # Pairs the proven variables do not separate.
        left, _ = _different(items, lambda item, js=tuple(proven): tuple(item[0][j] for j in js))
        # Of those, the pairs that also agree outside the scope: ties left open.
        left_tie, _ = _different(
            items, lambda item, js=tuple(proven): (tuple(item[0][j] for j in js), item[1])
        )
        if unexplained:
            status = UNFIXABLE
        elif proven and left == 0:
            status = RESOLVED
        else:
            status = OPEN_TIE if left_tie else OPEN_HIDDEN
        # Two rows to show: of an unexplained pair, else of a proven pair, else any two.
        shown_from = (blind or same or [b for found in proven.values() for b in found] or [items])[
            0
        ]
        by_out: dict[Hashable, _Item] = {}
        for item in shown_from:
            by_out.setdefault(item[2], item)
        shown = [item[4] for item in list(by_out.values())[:2]]
        key, action, outcomes, support = _conflict_head(view, prepared, g, by_profile)
        conflicts.append(
            Conflict(
                operator, key, action, target, _ids(view, shown), outcomes,
                # One observed pair is a conflict, also inside one trajectory.
                max(support, 1), status, names, names, counts, constraints,
                _hidden_difference(view, shown[0], shown[1]),
                len({(item[0], item[1]) for item in items}), prepared.weight[g],
            )
        )  # fmt: skip
    evidence = [
        Evidence(target, (name,), SINGLE, max(pair_support(pieces), 1), proven_groups[name])
        for name, pieces in proven_pieces.items()
    ]
    evidence += [
        Evidence(target, names, JOINT, max(pair_support(pieces), 1), tie_groups[names])
        for names, pieces in tie_pieces.items()
        # A tie set with a variable proven in another group is met by it.
        if not set(names) & set(proven_pieces)
    ]
    return _Analysis(prepared.groups, tuple(conflicts), tuple(evidence))


def group_pairs(
    view: View, operator: str, group_vars: Sequence[str], targets: Sequence[str], limit: int
) -> tuple[Conflict, ...]:
    """One record per group with two joint outcomes, each pair of rows counted once.

    The joint outcome of a row is its outcomes of all ``targets`` together, so a pair of
    rows is a pair here when any target differs. The kind of a pair does not depend on the
    target: it is read from the two ground states alone.
    """
    if len(view) == 0 or not targets:
        return ()
    codes, values = zip(*(view.outcome(_row_target(t)) for t in targets), strict=True)
    distinct, inverse = np.unique(np.stack(codes), axis=1, return_inverse=True)
    joint_values: list[Hashable] = [
        tuple(values[i][code] for i, code in enumerate(column)) for column in distinct.T.tolist()
    ]
    outcome = (np.asarray(inverse).ravel(), joint_values)
    return _analyse_pairs(view, operator, group_vars, ANY_TARGET, limit, outcome).conflicts


def _compare(
    view: View, operator: str, group_vars: Sequence[str], target: str, full_state: bool, limit: int
) -> _Analysis:
    """The comparison of one target under the rule asked for."""
    if full_state:
        return _analyse_pairs(view, operator, group_vars, target, limit)
    return _analyse(view, operator, group_vars, target)
