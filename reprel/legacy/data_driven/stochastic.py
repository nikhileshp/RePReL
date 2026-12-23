"""The check of a candidate on a stochastic domain: one independence test per target and
masked column, in place of the conflict check.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .citest import permutation_test
from .instrument import Candidate, Table, outcome


@dataclass(frozen=True)
class TestResult:
    """One test of "the masked column tells nothing about the target, given its parents".

    ``p_value`` is ``None`` when the test is not applicable: no group in which both the
    column and the outcome take two values.
    """

    target: str
    column: str
    p_value: float | None

    # Not a pytest test class, although the name starts with "Test".
    __test__ = False


def independence_tests(
    table: Table,
    candidate: Candidate,
    rng: np.random.Generator,
    *,
    permutations: int = 1000,
    thin: bool = True,
) -> list[TestResult]:
    """Test every masked column against every checked target of ``candidate``.

    A group is the values of the target's parents and the action, as in the conflict check.
    """
    kept = candidate.kept()
    masked = [c for c in table.columns if c not in kept]
    trajectories = [row.trajectory_id for row in table.rows]
    results: list[TestResult] = []
    for target in candidate.targets():
        positions = [table.index(c) for c in sorted(candidate.parents.get(target, frozenset()))]
        groups = [(*(row.now[i] for i in positions), row.action) for row in table.rows]
        outcomes = [outcome(row, target, table) for row in table.rows]
        for column in masked:
            position = table.index(column)
            values = [row.now[position] for row in table.rows]
            p = permutation_test(
                groups, trajectories, values, outcomes, rng, permutations=permutations, thin=thin
            )
            results.append(TestResult(target, column, p))
    return results
