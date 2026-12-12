"""The check of a candidate parent set against a lifted table (deterministic domains).

Input: a table of lifted rows and, per target, the columns the candidate says the target
depends on. Output: conflicts with the blamed columns, coverage per masked column and
target, and a status per masked column that is never "passed" without evidence.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field

from .rows import LiftedRow

REWARD, DONE = "reward", "done"
NEXT = "next:"  # prefix of the target "next value of column c"
# Kinds of conflict.
BLAMED, JOINT, UNEXPLAINED = "blamed", "jointly blamed", "not explained by any column"
# Status of a masked column.
STATUS_BLAMED, STATUS_UNTESTED, STATUS_CLEAN = "blamed", "untested", "no conflict found"
# Rows a value needs in a group to count toward coverage.
MIN_ROWS = 5
# Clean profiles compared pairwise per outcome when looking for a joint blame.
JOINT_SEARCH = 300


@dataclass(frozen=True)
class Table:
    """Lifted rows of one operator with their column names."""

    columns: tuple[str, ...]
    rows: Sequence[LiftedRow]

    def index(self, column: str) -> int:
        """Position of ``column`` in a row's ``now`` and ``next``."""
        return self.columns.index(column)


@dataclass(frozen=True)
class Candidate:
    """A candidate abstraction: for each target, the columns it depends on.

    Targets are ``reward``, ``done`` and ``next:<column>``. The action is a parent of every
    target and is not listed. A ``next:<column>`` target without an entry has no parents
    besides the action.
    """

    parents: Mapping[str, frozenset[str]]

    def kept(self) -> frozenset[str]:
        """K: the columns reachable backwards from ``reward`` and ``done``."""
        kept: set[str] = set()
        frontier = set(self.parents.get(REWARD, frozenset()) | self.parents.get(DONE, frozenset()))
        while frontier:
            column = frontier.pop()
            if column in kept:
                continue
            kept.add(column)
            frontier |= set(self.parents.get(NEXT + column, frozenset())) - kept
        return frozenset(kept)

    def targets(self) -> tuple[str, ...]:
        """The targets that are checked: reward, done and the next value of each kept column."""
        return (REWARD, DONE, *(NEXT + c for c in sorted(self.kept())))

    def without(self, column: str) -> Candidate:
        """The candidate with ``column`` removed from every parent set and as a target."""
        return Candidate(
            {t: frozenset(p - {column}) for t, p in self.parents.items() if t != NEXT + column}
        )

    def with_extra(self, column: str, own_parents: frozenset[str]) -> Candidate:
        """The candidate with ``column`` added as a parent of reward and done.

        ``own_parents`` are the parents given to the new target ``next:<column>``.
        """
        parents = dict(self.parents)
        for target in (REWARD, DONE):
            parents[target] = frozenset(parents.get(target, frozenset()) | {column})
        parents[NEXT + column] = own_parents
        return Candidate(parents)


@dataclass(frozen=True)
class Conflict:
    """A group with more than one outcome for a target.

    ``kind`` is ``blamed`` (the two rows differ in exactly one column outside the target's
    parents), ``jointly blamed`` (in several) or ``not explained by any column`` (the two
    rows are equal in every column). ``masked`` says for each blamed column whether it is
    masked (outside K) or kept but not a parent of this target.
    """

    target: str
    group: tuple[Hashable, ...]
    action: str
    kind: str
    columns: tuple[str, ...]
    masked: tuple[bool, ...]
    row_a: LiftedRow
    row_b: LiftedRow


@dataclass(frozen=True)
class Report:
    """Outcome of :func:`check`."""

    kept: frozenset[str]
    masked: tuple[str, ...]
    targets: tuple[str, ...]
    conflicts: tuple[Conflict, ...]
    # (masked column, target) -> number of groups in which the column takes at least two
    # values with MIN_ROWS rows each.
    coverage: Mapping[tuple[str, str], int]
    # masked column -> "blamed", "untested" or "no conflict found". Never "passed".
    status: Mapping[str, str]
    rows: int
    groups: Mapping[str, int] = field(default_factory=dict)

    def blamed_alone(self) -> frozenset[str]:
        """Columns that some conflict blames by themselves."""
        return frozenset(c.columns[0] for c in self.conflicts if c.kind == BLAMED)

    def count(self, kind: str) -> int:
        """Number of conflicts of ``kind``."""
        return sum(c.kind == kind for c in self.conflicts)


def outcome(row: LiftedRow, target: str, table: Table) -> Hashable:
    """The value of ``target`` in ``row``."""
    if target == REWARD:
        return row.reward
    if target == DONE:
        return row.done
    return row.next[table.index(target[len(NEXT) :])]


def group_rows(
    table: Table, candidate: Candidate, target: str
) -> dict[tuple[Hashable, ...], list[LiftedRow]]:
    """Rows grouped by the values of the target's parents and the action."""
    positions = [table.index(c) for c in sorted(candidate.parents.get(target, frozenset()))]
    groups: dict[tuple[Hashable, ...], list[LiftedRow]] = {}
    for row in table.rows:
        key = (*(row.now[i] for i in positions), row.action)
        groups.setdefault(key, []).append(row)
    return groups


def check(table: Table, candidate: Candidate) -> Report:
    """Check ``candidate`` against ``table`` (see the module docstring)."""
    kept = candidate.kept()
    masked = tuple(c for c in table.columns if c not in kept)
    targets = candidate.targets()
    conflicts: list[Conflict] = []
    coverage: dict[tuple[str, str], int] = {}
    group_counts: dict[str, int] = {}
    for target in targets:
        parents = candidate.parents.get(target, frozenset())
        # Columns a conflict can be blamed on: everything the group does not hold fixed.
        free = [c for c in table.columns if c not in parents]
        free_pos = [table.index(c) for c in free]
        groups = group_rows(table, candidate, target)
        group_counts[target] = len(groups)
        for column in masked:
            coverage[(column, target)] = 0
        for key, rows in groups.items():
            # Coverage: does the masked column take two well-supported values here?
            for column in masked:
                counts: dict[Hashable, int] = {}
                position = table.index(column)
                for row in rows:
                    counts[row.now[position]] = counts.get(row.now[position], 0) + 1
                if sum(n >= MIN_ROWS for n in counts.values()) >= 2:
                    coverage[(column, target)] += 1
            # Conflict: more than one outcome in the group.
            if len({outcome(row, target, table) for row in rows}) < 2:
                continue
            conflicts += _explain(table, target, key, rows, free, free_pos, kept)
    blamed = {c.columns[0] for c in conflicts if c.kind == BLAMED}
    status = {
        column: STATUS_BLAMED
        if column in blamed
        else STATUS_UNTESTED
        if all(coverage[(column, t)] == 0 for t in targets)
        else STATUS_CLEAN
        for column in masked
    }
    return Report(
        kept, masked, targets, tuple(conflicts), coverage, status, len(table.rows), group_counts
    )


def _explain(
    table: Table,
    target: str,
    key: tuple[Hashable, ...],
    rows: Sequence[LiftedRow],
    free: Sequence[str],
    free_pos: Sequence[int],
    kept: frozenset[str],
) -> list[Conflict]:
    """The conflicts of one group, each with the columns it is blamed on."""
    action = rows[0].action
    # Profile (values of the free columns) -> outcome -> one example row.
    profiles: dict[tuple[Hashable, ...], dict[Hashable, LiftedRow]] = {}
    for row in rows:
        profile = tuple(row.now[i] for i in free_pos)
        profiles.setdefault(profile, {}).setdefault(outcome(row, target, table), row)
    found: list[Conflict] = []

    def conflict(kind: str, columns: Sequence[str], a: LiftedRow, b: LiftedRow) -> Conflict:
        """One conflict record."""
        flags = tuple(c not in kept for c in columns)
        return Conflict(target, key, action, kind, tuple(columns), flags, a, b)

    # Rows equal in every column with different outcomes: no column can explain these, and
    # such profiles are left out of the blame below (their outcome is not a function of
    # the columns, so comparing them with a neighbour would blame a column wrongly).
    clean: dict[tuple[Hashable, ...], tuple[Hashable, LiftedRow]] = {}
    for profile, by_outcome in profiles.items():
        if len(by_outcome) > 1:
            first, second = list(by_outcome.values())[:2]
            found.append(conflict(UNEXPLAINED, (), first, second))
        else:
            ((value, row),) = by_outcome.items()
            clean[profile] = (value, row)
    # Blamed alone: two clean profiles that differ in exactly one column and in outcome.
    alone: set[str] = set()
    for k, column in enumerate(free):
        seen: dict[tuple[Hashable, ...], dict[Hashable, tuple[Hashable, LiftedRow]]] = {}
        for profile, (value, row) in clean.items():
            rest = (*profile[:k], *profile[k + 1 :])
            seen.setdefault(rest, {})[profile[k]] = (value, row)
        for by_value in seen.values():
            entries = list(by_value.values())
            other = next((e for e in entries[1:] if e[0] != entries[0][0]), None)
            if other is not None and column not in alone:
                alone.add(column)
                found.append(conflict(BLAMED, (column,), entries[0][1], other[1]))
    if alone or len({value for value, _ in clean.values()}) < 2:
        return found
    # No single column: report the closest pair of clean profiles with different outcomes.
    by_outcome_list: dict[Hashable, list[tuple[tuple[Hashable, ...], LiftedRow]]] = {}
    for profile, (value, row) in clean.items():
        by_outcome_list.setdefault(value, []).append((profile, row))
    outcomes = list(by_outcome_list)
    best: tuple[int, list[str], LiftedRow, LiftedRow] | None = None
    for i, first_outcome in enumerate(outcomes):
        for second_outcome in outcomes[i + 1 :]:
            for profile_a, row_a in by_outcome_list[first_outcome][:JOINT_SEARCH]:
                for profile_b, row_b in by_outcome_list[second_outcome][:JOINT_SEARCH]:
                    differing = [
                        c for c, x, y in zip(free, profile_a, profile_b, strict=True) if x != y
                    ]
                    if best is None or len(differing) < best[0]:
                        best = (len(differing), differing, row_a, row_b)
    if best is not None:
        found.append(conflict(JOINT, best[1], best[2], best[3]))
    return found
