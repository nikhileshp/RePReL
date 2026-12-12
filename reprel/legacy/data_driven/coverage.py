"""How often a hidden variable was really compared in a log (E2), and an exploration floor.

Three numbers for a hidden variable X and a grouping of the rows (a cell, or a cell together
with the values of the other hidden variables):

- ``old_coverage``: groups in which X takes at least two values with enough rows each;
- ``comparisons``: per group, pairs of rows from different trajectories that differ in X,
  no trajectory used in two pairs, found greedily in the same order as ``mixed.support``;
- the same on a finer grouping gives the pairs in which X is the only hidden variable that
  differs.

``FloorSchedule`` wraps an exploration schedule and never lets it fall below a floor. Nothing
here changes the learner; the schedule object is passed to the existing ``train``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from reprel.agents.schedules import EpsilonSchedule

# Old coverage counts a value of a variable only with this many rows (as E0).
MIN_ROWS = 5


@dataclass(frozen=True)
class FloorSchedule(EpsilonSchedule):
    """The larger of ``inner``'s value and ``floor``, for every training episode."""

    inner: EpsilonSchedule
    floor: float

    def __post_init__(self) -> None:
        """Reject a floor outside [0, 1]."""
        if not 0.0 <= self.floor <= 1.0:
            raise ValueError(f"floor must be in [0, 1], got {self.floor}")

    def value(self, episode: int) -> float:
        """Exploration probability for the given training episode."""
        return max(self.inner.value(episode), self.floor)


def _pair_up(first: Sequence[int], second: Sequence[int], used: set[int]) -> int:
    """Pairs between two sorted lists of trajectories, as one step of ``mixed.support``.

    Every unused trajectory of ``first``, in order, takes the first unused trajectory of
    ``second`` that is not itself. ``used`` is updated.
    """
    count, j, size = 0, 0, len(second)
    for a in first:
        if a in used:
            continue
        while j < size and second[j] in used:
            j += 1
        if j == size:
            break
        k = j
        if second[k] == a:
            k += 1
            while k < size and second[k] in used:
                k += 1
            if k == size:
                continue
        used.add(a)
        used.add(second[k])
        count += 1
    return count


def greedy_pairs(sides: Sequence[Sequence[int]], used: set[int] | None = None) -> int:
    """Independent pairs of trajectories from different sides (greedy, a lower bound).

    ``sides`` holds, per value of the variable, the sorted trajectories that show it. The
    result equals ``mixed.support`` on every pair of sides in order, with one shared set of
    used trajectories. ``used`` (updated) carries trajectories already taken elsewhere.
    """
    used = set() if used is None else used
    count = 0
    for i, first in enumerate(sides):
        for second in sides[i + 1 :]:
            count += _pair_up(first, second, used)
    return count


def comparisons(
    group: np.ndarray,
    value: np.ndarray,
    trajectory: np.ndarray,
    sub: np.ndarray | None = None,
) -> dict[int, int]:
    """Per group with at least one pair: the greedy number of pairs that differ in ``value``.

    The arrays have one entry per row: the code of its group, the code of the variable's
    value and its trajectory. No trajectory is used in two pairs of one group. With ``sub``
    (a code per row) the two rows of a pair must also have the same ``sub``; the sub-groups
    of a group are taken in the order of their codes.
    """
    if len(group) == 0:
        return {}
    if sub is None:
        sub = np.zeros(len(group), dtype=np.int64)
    order = np.lexsort((trajectory, value, sub, group))
    g, s, v, t = group[order], sub[order], value[order], trajectory[order]
    # Distinct (group, sub, value, trajectory), sorted.
    keep = np.ones(len(g), dtype=bool)
    keep[1:] = (g[1:] != g[:-1]) | (s[1:] != s[:-1]) | (v[1:] != v[:-1]) | (t[1:] != t[:-1])
    g, s, v, t = g[keep], s[keep], v[keep], t[keep]
    # Starts of the runs of one (group, sub, value), of one (group, sub) and of one group.
    new_part = (g[1:] != g[:-1]) | (s[1:] != s[:-1])
    side_start = np.flatnonzero(np.r_[True, new_part | (v[1:] != v[:-1])])
    side_group, side_sub = g[side_start], s[side_start]
    part_start = np.flatnonzero(
        np.r_[True, (side_group[1:] != side_group[:-1]) | (side_sub[1:] != side_sub[:-1])]
    )
    sides_in_part = np.diff(np.r_[part_start, len(side_start)])
    part_group = side_group[part_start]
    bounds = np.r_[side_start, len(g)]
    found: dict[int, int] = {}
    current = -1
    used: set[int] = set()
    for first, n_sides, code in zip(
        part_start.tolist(), sides_in_part.tolist(), part_group.tolist(), strict=True
    ):
        if n_sides < 2:
            continue
        if code != current:
            current, used = code, set()
        sides = [t[bounds[i] : bounds[i + 1]].tolist() for i in range(first, first + n_sides)]
        pairs = greedy_pairs(sides, used)
        if pairs:
            found[code] = found.get(code, 0) + pairs
    return found


def old_coverage(group: np.ndarray, value: np.ndarray, min_rows: int = MIN_ROWS) -> int:
    """Groups in which the variable takes at least two values with ``min_rows`` rows each."""
    if len(group) == 0:
        return 0
    pairs, counts = np.unique(np.stack([group, value]), axis=1, return_counts=True)
    enough = pairs[0][counts >= min_rows]
    _, values_per_group = np.unique(enough, return_counts=True)
    return int((values_per_group >= 2).sum())


def groups_with_two_values(group: np.ndarray, value: np.ndarray) -> np.ndarray:
    """Codes of the groups in which the variable takes at least two values."""
    if len(group) == 0:
        return np.zeros(0, dtype=np.int64)
    pairs = np.unique(np.stack([group, value]), axis=1)
    groups, values_per_group = np.unique(pairs[0], return_counts=True)
    result: np.ndarray = groups[values_per_group >= 2]
    return result
