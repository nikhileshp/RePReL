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


def greedy_pairs(sides: Sequence[Sequence[int]]) -> int:
    """Independent pairs of trajectories from different sides (greedy, a lower bound).

    ``sides`` holds, per value of the variable, the sorted trajectories that show it. The
    result equals ``mixed.support`` on every pair of sides in order, with one shared set of
    used trajectories.
    """
    used: set[int] = set()
    count = 0
    for i, first in enumerate(sides):
        for second in sides[i + 1 :]:
            count += _pair_up(first, second, used)
    return count


def comparisons(group: np.ndarray, value: np.ndarray, trajectory: np.ndarray) -> dict[int, int]:
    """Per group with at least one pair: the greedy number of pairs that differ in ``value``.

    The three arrays have one entry per row: the code of its group, the code of the
    variable's value and its trajectory.
    """
    if len(group) == 0:
        return {}
    order = np.lexsort((trajectory, value, group))
    g, v, t = group[order], value[order], trajectory[order]
    # Distinct (group, value, trajectory), sorted.
    keep = np.ones(len(g), dtype=bool)
    keep[1:] = (g[1:] != g[:-1]) | (v[1:] != v[:-1]) | (t[1:] != t[:-1])
    g, v, t = g[keep], v[keep], t[keep]
    # Starts of the runs of one (group, value) and of one group.
    side_start = np.flatnonzero(np.r_[True, (g[1:] != g[:-1]) | (v[1:] != v[:-1])])
    side_group = g[side_start]
    group_start = np.flatnonzero(np.r_[True, side_group[1:] != side_group[:-1]])
    sides_in_group = np.diff(np.r_[group_start, len(side_start)])
    bounds = np.r_[side_start, len(g)]
    found: dict[int, int] = {}
    for first, n_sides in zip(group_start.tolist(), sides_in_group.tolist(), strict=True):
        if n_sides < 2:
            continue
        sides = [t[bounds[s] : bounds[s + 1]].tolist() for s in range(first, first + n_sides)]
        pairs = greedy_pairs(sides)
        if pairs:
            found[int(side_group[first])] = pairs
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
