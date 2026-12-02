"""The E2 measures: comparisons per hidden variable, old coverage, the exploration floor."""

from __future__ import annotations

import numpy as np
import pytest

from reprel.agents.schedules import LinearSchedule
from reprel.data_driven.coverage import (
    FloorSchedule,
    comparisons,
    greedy_pairs,
    groups_with_two_values,
    old_coverage,
)
from reprel.data_driven.mixed import support


def test_floor_schedule_is_the_larger_of_schedule_and_floor() -> None:
    inner = LinearSchedule(0.75, 0.01, 2000)
    floored = FloorSchedule(inner, 0.2)
    assert floored.value(0) == 0.75
    assert floored.value(1000) == pytest.approx(inner.value(1000))
    assert floored.value(1999) == 0.2
    assert floored.value(50_000) == 0.2
    # A floor at the schedule's own end changes nothing.
    same = FloorSchedule(inner, 0.01)
    assert all(same.value(e) == inner.value(e) for e in (0, 7, 1999, 2000, 99_999))
    with pytest.raises(ValueError):
        FloorSchedule(inner, 1.5)


def test_greedy_pairs_equals_support_on_random_sides() -> None:
    rng = np.random.default_rng(0)
    for _ in range(500):
        n_sides = int(rng.integers(2, 5))
        sides = [
            sorted(set(rng.integers(0, 12, size=int(rng.integers(0, 9))).tolist()))
            for _ in range(n_sides)
        ]
        expected = support((set(a), set(b)) for i, a in enumerate(sides) for b in sides[i + 1 :])
        assert greedy_pairs(sides) == expected


def test_greedy_pairs_needs_different_trajectories() -> None:
    assert greedy_pairs([[1], [1]]) == 0
    assert greedy_pairs([[1, 2], [1, 2]]) == 1
    assert greedy_pairs([[1, 2], [3, 4]]) == 2
    assert greedy_pairs([[1, 2, 3], [4]]) == 1


def test_comparisons_counts_per_group() -> None:
    # Group 0: value 0 in trajectories 1 and 2, value 1 in trajectories 3 and 4: two pairs.
    # Group 1: one value only. Group 2: both values, but in the same trajectory.
    group = np.array([0, 0, 0, 0, 0, 1, 1, 2, 2])
    value = np.array([0, 0, 1, 1, 1, 0, 0, 0, 1])
    trajectory = np.array([1, 2, 3, 4, 4, 5, 6, 7, 7])
    assert comparisons(group, value, trajectory) == {0: 2}
    assert comparisons(group[:0], value[:0], trajectory[:0]) == {}


def test_comparisons_with_sub_groups_share_trajectories_inside_a_group() -> None:
    # One group, two sub-groups. Sub 0: trajectory 1 against 2. Sub 1: trajectory 1 against 3.
    # Trajectory 1 is used in sub 0, so sub 1 gives no pair.
    group = np.zeros(4, dtype=np.int64)
    sub = np.array([0, 0, 1, 1])
    value = np.array([0, 1, 0, 1])
    trajectory = np.array([1, 2, 1, 3])
    assert comparisons(group, value, trajectory, sub) == {0: 1}
    # In two different groups the same trajectory may be used once each.
    assert comparisons(sub, value, trajectory) == {0: 1, 1: 1}
    # Rows that differ in the sub-group are never paired.
    assert comparisons(group[:2], value[:2], trajectory[:2], np.array([0, 1])) == {}
    # Without sub-groups: value 0 is in trajectory 1 only, so one pair.
    assert comparisons(group, value, trajectory) == {0: 1}


def test_old_coverage_and_groups_with_two_values() -> None:
    group = np.array([0] * 10 + [1] * 6 + [2] * 5)
    value = np.array([0] * 5 + [1] * 5 + [0] * 5 + [1] + [0] * 5)
    assert old_coverage(group, value) == 1
    assert old_coverage(group, value, min_rows=1) == 2
    assert groups_with_two_values(group, value).tolist() == [0, 1]
