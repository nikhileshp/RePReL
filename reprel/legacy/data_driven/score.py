"""Score of a candidate on a lifted table: held-out prediction errors plus size.

Each target is predicted by the most frequent outcome of its group (parents and action) in
the training part. The split is by trajectory.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable
from dataclasses import dataclass

import numpy as np

from .instrument import Candidate, Table, group_rows, outcome


@dataclass(frozen=True)
class Score:
    """The two parts of the score, and what could not be scored.

    ``errors``: held-out rows whose outcome differs from the prediction, summed over
    targets. ``size``: kept columns beyond the free ones. ``unseen``: held-out rows whose
    group did not occur in the training part; they are counted here and not as errors.
    """

    errors: int
    size: int
    unseen: int
    held_out_rows: int

    @property
    def total(self) -> int:
        """Errors plus size."""
        return self.errors + self.size


def score(
    table: Table,
    candidate: Candidate,
    *,
    free_columns: frozenset[str] = frozenset(),
    held_out: float = 0.2,
    seed: int = 0,
) -> Score:
    """Score ``candidate`` on ``table`` with a trajectory-level split.

    Args:
        free_columns: Kept columns that cost nothing (the operator's own arguments).
        held_out: Share of trajectories held out.
        seed: Seed of the split.
    """
    trajectories = sorted({row.trajectory_id for row in table.rows})
    order = np.random.default_rng(seed).permutation(len(trajectories))
    cut = int(round(len(trajectories) * held_out))
    test_ids = {trajectories[int(i)] for i in order[:cut]}
    train = Table(table.columns, [r for r in table.rows if r.trajectory_id not in test_ids])
    test = Table(table.columns, [r for r in table.rows if r.trajectory_id in test_ids])
    errors = unseen = 0
    for target in candidate.targets():
        prediction: dict[tuple[Hashable, ...], Hashable] = {}
        for key, rows in group_rows(train, candidate, target).items():
            counts = Counter(outcome(row, target, train) for row in rows)
            # Most frequent outcome; ties go to the one seen first.
            prediction[key] = counts.most_common(1)[0][0]
        for key, rows in group_rows(test, candidate, target).items():
            if key not in prediction:
                unseen += len(rows)
                continue
            errors += sum(outcome(row, target, test) != prediction[key] for row in rows)
    size = len(candidate.kept() - free_columns)
    return Score(errors, size, unseen, len(test.rows))
