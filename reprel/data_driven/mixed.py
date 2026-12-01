"""The E0b check: one rule per target, nothing set aside, support for every blame.

For each target the check first looks for *mixed* groups: two rows that are equal in every
lifted column and differ in outcome. If there are none, the outcome is a function of the
columns in this log and the exact conflict rule is used, as in ``instrument.check``; every
blame then carries the number of independent trajectory pairs that support it. If there are
mixed groups, no column can explain them exactly, and the target is checked with
independence tests instead; blame is then found by a loop that adds the column with the
strongest dependence and tests the others again.
"""

from __future__ import annotations

import statistics
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .citest import _codes, g_statistic, permutation_test
from .instrument import (
    BLAMED,
    JOINT,
    JOINT_SEARCH,
    MIN_ROWS,
    STATUS_BLAMED,
    STATUS_CLEAN,
    STATUS_UNTESTED,
    Candidate,
    Table,
    group_rows,
    outcome,
)
from .rows import LiftedRow
from .trajectory_test import trajectory_test

# The rule used for a target.
EXACT, TEST = "exact conflict rule", "independence test"
LEVEL = 0.05
# Two sets of trajectories: the rows on the two sides of a blame.
Sides = tuple[set[int], set[int]]


def support(pairs: Iterable[Sides]) -> int:
    """Number of independent trajectory pairs behind a blame (greedy, a lower bound).

    Each element of ``pairs`` gives the trajectories of the rows on the two sides of one
    piece of evidence. A supporting pair takes one trajectory from each side, the two must
    differ, and no trajectory is used twice over all the evidence.
    """
    used: set[int] = set()
    count = 0
    for side_a, side_b in pairs:
        for a in sorted(side_a):
            if a in used:
                continue
            b = next((t for t in sorted(side_b) if t not in used and t != a), None)
            if b is not None:
                used |= {a, b}
                count += 1
    return count


@dataclass(frozen=True)
class Blame:
    """A blame by the exact rule: ``kind`` is ``blamed`` (one column) or ``jointly blamed``.

    ``conflicts`` is the number of groups that show it, ``support`` the number of
    independent trajectory pairs behind it, the two rows are one example.
    """

    target: str
    kind: str
    columns: tuple[str, ...]
    support: int
    conflicts: int
    row_a: LiftedRow
    row_b: LiftedRow


@dataclass(frozen=True)
class ColumnTest:
    """The tests of one column for one target, each over several random draws.

    ``plain`` is the primary test (all rows), ``thin`` the thinned one, ``fallback`` the
    per-trajectory one; the last two are empty in rounds after the first. A p-value of
    ``None`` means not applicable. ``strength`` is the estimated conditional mutual
    information between column and outcome, G / (2 x rows).
    """

    target: str
    column: str
    plain: tuple[float | None, ...]
    thin: tuple[float | None, ...]
    fallback: tuple[float | None, ...]
    strength: float

    def rejects(self, version: str = "plain") -> bool:
        """True if the median p-value of ``version`` over the draws is below the level.

        A draw that is not applicable counts as p = 1.
        """
        draws: tuple[float | None, ...] = getattr(self, version)
        if not draws:
            return False
        return statistics.median(1.0 if p is None else p for p in draws) < LEVEL


@dataclass(frozen=True)
class Round:
    """One round of the blame loop: the columns added so far and the tests made with them."""

    added: tuple[str, ...]
    tests: tuple[ColumnTest, ...]


@dataclass(frozen=True)
class MixedReport:
    """Outcome of :func:`check_mixed`.

    ``rule`` names the rule used per target. ``blames`` are the exact-rule blames,
    ``rounds`` the loop of every target under the test rule, ``unexplained`` the number of
    profiles with mixed outcomes per target.
    """

    kept: frozenset[str]
    masked: tuple[str, ...]
    targets: tuple[str, ...]
    rule: Mapping[str, str]
    blames: tuple[Blame, ...]
    unexplained: Mapping[str, int]
    rounds: Mapping[str, tuple[Round, ...]]
    coverage: Mapping[tuple[str, str], int]
    status: Mapping[str, str]
    rows: int

    def loop_blamed(self, target: str) -> tuple[str, ...]:
        """Columns the loop added for ``target``, in order (empty under the exact rule)."""
        rounds = self.rounds.get(target, ())
        return rounds[-1].added if rounds else ()


def check_mixed(
    table: Table,
    candidate: Candidate,
    rng: np.random.Generator,
    *,
    set_aside: bool = False,
    force_test: bool = False,
    permutations: int = 1000,
    draws: int = 5,
    max_added: int = 3,
) -> MixedReport:
    """Check ``candidate`` against ``table`` with one rule per target.

    Args:
        set_aside: The E0 rule: profiles with mixed outcomes are set aside and the exact
            rule is used on the rest. No test is run.
        force_test: Use the independence test for every target (a stochastic domain).
        draws: Independent random draws per test.
        max_added: Most columns the blame loop adds per target.
    """
    kept = candidate.kept()
    masked = tuple(c for c in table.columns if c not in kept)
    targets = candidate.targets()
    rule: dict[str, str] = {}
    blames: list[Blame] = []
    unexplained: dict[str, int] = {}
    rounds: dict[str, tuple[Round, ...]] = {}
    coverage: dict[tuple[str, str], int] = {}
    for target in targets:
        parents = candidate.parents.get(target, frozenset())
        free = [c for c in table.columns if c not in parents]
        free_pos = [table.index(c) for c in free]
        groups = group_rows(table, candidate, target)
        # Profiles per group: values of the free columns -> outcome -> rows.
        profiled: list[dict[tuple[Hashable, ...], dict[Hashable, list[LiftedRow]]]] = []
        for column in masked:
            coverage[(column, target)] = 0
        for rows in groups.values():
            for column in masked:
                counts: dict[Hashable, int] = {}
                position = table.index(column)
                for row in rows:
                    counts[row.now[position]] = counts.get(row.now[position], 0) + 1
                if sum(n >= MIN_ROWS for n in counts.values()) >= 2:
                    coverage[(column, target)] += 1
            profiles: dict[tuple[Hashable, ...], dict[Hashable, list[LiftedRow]]] = {}
            for row in rows:
                profile = tuple(row.now[i] for i in free_pos)
                by_outcome = profiles.setdefault(profile, {})
                by_outcome.setdefault(outcome(row, target, table), []).append(row)
            profiled.append(profiles)
        unexplained[target] = sum(len(o) > 1 for profiles in profiled for o in profiles.values())
        if force_test or (unexplained[target] and not set_aside):
            rule[target] = TEST
            rounds[target] = _loop(table, target, parents, rng, permutations, draws, max_added)
        else:
            rule[target] = EXACT
            blames += _exact(target, free, profiled)
    blamed = {b.columns[0] for b in blames if b.kind == BLAMED}
    blamed |= {c for rs in rounds.values() for c in rs[-1].added}
    status = {
        column: STATUS_BLAMED
        if column in blamed
        else STATUS_UNTESTED
        if all(coverage[(column, t)] == 0 for t in targets)
        else STATUS_CLEAN
        for column in masked
    }
    return MixedReport(
        kept, masked, targets, rule, tuple(blames), unexplained, rounds, coverage, status,
        len(table.rows),
    )  # fmt: skip


def _trajectories(rows: Sequence[LiftedRow]) -> set[int]:
    """The trajectories a list of rows comes from."""
    return {row.trajectory_id for row in rows}


def _exact(
    target: str,
    free: Sequence[str],
    profiled: Sequence[Mapping[tuple[Hashable, ...], Mapping[Hashable, list[LiftedRow]]]],
) -> list[Blame]:
    """Blames of the exact rule for one target, with their support.

    Profiles with mixed outcomes are left out (there are none unless ``set_aside``).
    """
    # Evidence per blamed column, or per group of columns for a joint blame.
    evidence: dict[tuple[str, tuple[str, ...]], list[Sides]] = {}
    seen_in: dict[tuple[str, tuple[str, ...]], int] = {}
    example: dict[tuple[str, tuple[str, ...]], tuple[LiftedRow, LiftedRow]] = {}
    for profiles in profiled:
        clean = {p: next(iter(o.items())) for p, o in profiles.items() if len(o) == 1}
        if len({value for value, _ in clean.values()}) < 2:
            continue
        alone = False
        for k, column in enumerate(free):
            # Profiles that agree in every free column but this one.
            buckets: dict[tuple[Hashable, ...], list[tuple[Hashable, list[LiftedRow]]]] = {}
            for profile, entry in clean.items():
                buckets.setdefault((*profile[:k], *profile[k + 1 :]), []).append(entry)
            sides: list[Sides] = []
            for entries in buckets.values():
                for i, (value_a, rows_a) in enumerate(entries):
                    for value_b, rows_b in entries[i + 1 :]:
                        if value_a != value_b:
                            sides.append((_trajectories(rows_a), _trajectories(rows_b)))
                            example.setdefault((BLAMED, (column,)), (rows_a[0], rows_b[0]))
            if sides:
                alone = True
                evidence.setdefault((BLAMED, (column,)), []).extend(sides)
                seen_in[(BLAMED, (column,))] = seen_in.get((BLAMED, (column,)), 0) + 1
        if alone:
            continue
        # No single column: the closest pair of profiles with different outcomes.
        by_outcome: dict[Hashable, list[tuple[tuple[Hashable, ...], list[LiftedRow]]]] = {}
        for profile, (value, rows) in clean.items():
            by_outcome.setdefault(value, []).append((profile, rows))
        outcomes = list(by_outcome)
        best: tuple[int, tuple[str, ...], list[LiftedRow], list[LiftedRow]] | None = None
        for i, first in enumerate(outcomes):
            for second in outcomes[i + 1 :]:
                for profile_a, rows_a in by_outcome[first][:JOINT_SEARCH]:
                    for profile_b, rows_b in by_outcome[second][:JOINT_SEARCH]:
                        differing = tuple(
                            c for c, x, y in zip(free, profile_a, profile_b, strict=True) if x != y
                        )
                        if best is None or len(differing) < best[0]:
                            best = (len(differing), differing, rows_a, rows_b)
        if best is not None:
            key = (JOINT, best[1])
            evidence.setdefault(key, []).append((_trajectories(best[2]), _trajectories(best[3])))
            seen_in[key] = seen_in.get(key, 0) + 1
            example.setdefault(key, (best[2][0], best[3][0]))
    return [
        Blame(target, key[0], key[1], support(sides), seen_in[key], *example[key])
        for key, sides in evidence.items()
    ]


def _loop(
    table: Table,
    target: str,
    parents: frozenset[str],
    rng: np.random.Generator,
    permutations: int,
    draws: int,
    max_added: int,
) -> tuple[Round, ...]:
    """The blame loop of one target under the test rule (see the module docstring)."""
    outcomes = [outcome(row, target, table) for row in table.rows]
    trajectories = [row.trajectory_id for row in table.rows]
    added: list[str] = []
    rounds: list[Round] = []
    while True:
        positions = [table.index(c) for c in sorted(parents | set(added))]
        groups = [(*(row.now[i] for i in positions), row.action) for row in table.rows]
        tests: list[ColumnTest] = []
        for column in table.columns:
            if column in parents or column in added:
                continue
            position = table.index(column)
            values = [row.now[position] for row in table.rows]

            def plain_test(
                groups: list[tuple[Hashable, ...]] = groups, values: list[Hashable] = values
            ) -> float | None:
                """One draw of the primary test (all rows)."""
                return permutation_test(
                    groups, trajectories, values, outcomes, rng,
                    permutations=permutations, thin=False,
                )  # fmt: skip

            first = plain_test()
            if first is None:
                # No informative group in the whole table: no version of the test applies.
                empty: tuple[float | None, ...] = (None,) * draws
                later = () if added else empty
                tests.append(ColumnTest(target, column, empty, later, later, 0.0))
                continue
            plain = (first, *(plain_test() for _ in range(draws - 1)))
            thin: tuple[float | None, ...] = ()
            fallback: tuple[float | None, ...] = ()
            if not added:
                # The comparison tests are made in the first round only.
                thin = tuple(
                    permutation_test(
                        groups, trajectories, values, outcomes, rng, permutations=permutations
                    )
                    for _ in range(draws)
                )
                fallback = tuple(
                    trajectory_test(
                        groups, trajectories, values, outcomes, rng, permutations=permutations
                    )
                    for _ in range(draws)
                )
            g = g_statistic(_codes(groups), _codes(values), _codes(outcomes))
            tests.append(ColumnTest(target, column, plain, thin, fallback, g / (2 * len(values))))
        rounds.append(Round(tuple(added), tuple(tests)))
        rejecting = [t for t in tests if t.rejects()]
        if not rejecting or len(added) >= max_added:
            return tuple(rounds)
        # Add the column with the strongest dependence and test the others again.
        added.append(max(rejecting, key=lambda t: (t.strength, t.column)).column)
