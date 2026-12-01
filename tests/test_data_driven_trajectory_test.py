"""Tests of the fallback test that uses one record per trajectory per group."""

from __future__ import annotations

import numpy as np

from reprel.data_driven.trajectory_test import trajectory_test


def test_rejects_when_the_column_decides_the_outcome() -> None:
    """Forty trajectories, the column fixed per trajectory and equal to the outcome."""
    rng = np.random.default_rng(0)
    trajectories = [k // 5 for k in range(200)]
    column = [t % 2 for t in trajectories]
    p = trajectory_test(["g"] * 200, trajectories, column, column, rng, permutations=200)
    assert p is not None and p < 0.05


def test_one_trajectory_gives_one_record_and_no_test() -> None:
    """A single trajectory with a constant column has one record: not applicable."""
    rng = np.random.default_rng(0)
    outcome = [k % 2 for k in range(100)]
    assert trajectory_test(["g"] * 100, [0] * 100, [1] * 100, outcome, rng) is None


def test_many_rows_of_one_trajectory_count_once() -> None:
    """Two trajectories that differ in column and outcome, 500 rows each: two records, so
    the smallest possible p-value is 1, however many rows there are."""
    rng = np.random.default_rng(0)
    trajectories = [0] * 500 + [1] * 500
    p = trajectory_test(["g"] * 1000, trajectories, trajectories, trajectories, rng)
    assert p == 1.0


def test_unrelated_column_is_rarely_rejected() -> None:
    """Outcome drawn without looking at the column: few rejections in 40 logs."""
    rejected = 0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        trajectories = [k // 4 for k in range(240)]
        column = [int(rng.integers(2)) for _ in trajectories]
        outcome = [int(rng.integers(2)) for _ in trajectories]
        p = trajectory_test(["g"] * 240, trajectories, column, outcome, rng, permutations=200)
        rejected += p is not None and p < 0.05
    assert rejected <= 6
