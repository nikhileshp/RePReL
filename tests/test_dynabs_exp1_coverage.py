"""The bisection that finds the first step at which an edge had a one-suspect pair."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import dynabs_exp1_coverage as coverage  # noqa: E402


def test_the_first_point_at_which_a_monotone_test_holds() -> None:
    points = [1, 4, 9, 16, 25]
    calls: list[int] = []

    def holds(n: int) -> bool:
        calls.append(n)
        return n >= 9

    assert coverage.first_true(points, holds) == 9
    assert len(calls) <= 4


def test_none_when_the_test_never_holds() -> None:
    assert coverage.first_true([1, 2, 3], lambda n: False) is None
    assert coverage.first_true([], lambda n: True) is None


def test_the_first_point_when_it_holds_everywhere() -> None:
    assert coverage.first_true([5, 6, 7], lambda n: True) == 5
