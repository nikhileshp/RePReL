"""Tests of the summary statistics and of the per-table independence tests of E0."""

from __future__ import annotations

import numpy as np

from reprel.data_driven.instrument import DONE, REWARD, Candidate, Table
from reprel.data_driven.rows import GroundStep, LiftedRow
from reprel.data_driven.stats import binomial_interval, bootstrap_interval
from reprel.data_driven.stochastic import independence_tests


def test_binomial_interval_matches_known_values() -> None:
    """Clopper-Pearson for 5 of 100: the textbook interval is about (0.0164, 0.1128)."""
    low, high = binomial_interval(5, 100)
    assert abs(low - 0.0164) < 5e-4
    assert abs(high - 0.1128) < 5e-4


def test_binomial_interval_at_the_ends() -> None:
    """Zero successes give a lower end of 0, all successes an upper end of 1."""
    assert binomial_interval(0, 20)[0] == 0.0
    assert binomial_interval(20, 20)[1] == 1.0
    # The rule of three: the upper end for 0 of n is close to 3.7 / n at 95% two-sided.
    assert abs(binomial_interval(0, 100)[1] - 0.0362) < 5e-4


def test_bootstrap_interval_of_constant_values_is_a_point() -> None:
    """Equal values leave nothing to resample."""
    rng = np.random.default_rng(0)
    assert bootstrap_interval([2.0] * 10, rng) == (2.0, 2.0)


def test_bootstrap_interval_contains_the_mean() -> None:
    """The interval of the mean brackets the sample mean and lies inside min..max."""
    rng = np.random.default_rng(0)
    values = [0.0, 1.0, 2.0, 3.0, 10.0]
    low, high = bootstrap_interval(values, rng)
    assert 0.0 <= low < 3.2 < high <= 10.0


def _row(traj: int, step: int, kept: int, masked: int, done: str) -> LiftedRow:
    """A lifted row with one kept column, one masked column and a chosen ``done`` value."""
    ground = GroundStep(traj, step, None, "a", None, 0.0, False)  # type: ignore[arg-type]
    return LiftedRow(
        traj, step, "op", ("o",), (kept, masked), "a", (kept, masked), -1.0, done, ground
    )


def _table(dependent: bool, n: int = 400) -> Table:
    """Rows whose ``done`` follows the masked column (``dependent``) or a coin that ignores it."""
    rng = np.random.default_rng(1)
    rows = []
    for k in range(n):
        kept, masked = int(rng.integers(2)), int(rng.integers(2))
        coin = int(rng.integers(2))
        done = "completes" if (masked if dependent else coin) else "continues"
        rows.append(_row(k, k, kept, masked, done))
    return Table(("kept", "masked"), rows)


CANDIDATE = Candidate(
    {REWARD: frozenset({"kept"}), DONE: frozenset({"kept"}), "next:kept": frozenset({"kept"})}
)


def test_independence_tests_reject_a_masked_column_that_matters() -> None:
    """The masked column decides ``done``: its test on ``done`` has a small p-value."""
    results = independence_tests(
        _table(True), CANDIDATE, np.random.default_rng(0), permutations=200
    )
    by_key = {(r.target, r.column): r.p_value for r in results}
    p = by_key[(DONE, "masked")]
    assert p is not None and p < 0.05


def test_independence_tests_give_none_where_nothing_varies() -> None:
    """``reward`` is constant and ``next:kept`` is fixed by the group: not applicable."""
    results = independence_tests(
        _table(False), CANDIDATE, np.random.default_rng(0), permutations=200
    )
    by_key = {(r.target, r.column): r.p_value for r in results}
    assert by_key[(REWARD, "masked")] is None
    assert by_key[("next:kept", "masked")] is None
    # One test per target and masked column, and only for masked columns.
    assert set(by_key) == {(t, "masked") for t in (REWARD, DONE, "next:kept")}


def test_independence_tests_do_not_reject_an_unrelated_column_often() -> None:
    """An unrelated column: over 40 tables the rejection count stays small."""
    rejected = 0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        rows = []
        for k in range(200):
            done = "completes" if rng.integers(2) else "continues"
            rows.append(_row(k, k, int(rng.integers(2)), int(rng.integers(2)), done))
        results = independence_tests(
            Table(("kept", "masked"), rows), CANDIDATE, rng, permutations=200
        )
        p = {(r.target, r.column): r.p_value for r in results}[(DONE, "masked")]
        rejected += p is not None and p < 0.05
    assert rejected <= 6
