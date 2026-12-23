"""Fallback independence test: one record per trajectory per group.

Rows of one trajectory may not be independent. This test first reduces each trajectory to
one record per group (the share of its rows with each outcome) and then tests across
trajectories, so that a long trajectory counts once however many rows it has.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence

import numpy as np

from .citest import CHUNK, _codes


def trajectory_test(
    group_keys: Sequence[Hashable],
    trajectories: Sequence[int],
    column: Sequence[Hashable],
    outcome: Sequence[Hashable],
    rng: np.random.Generator,
    *,
    permutations: int = 1000,
) -> float | None:
    """P-value of "the column is independent of the outcome within every group".

    A record is one (group, trajectory, column value): a trajectory in which the column
    takes several values inside a group is split by value. The record holds the share of its
    rows with each outcome. Statistic: over groups and column values, the number of records
    times the squared distance between the value's mean share vector and the group's.
    Permuting the values among the records of a group keeps the record counts per value, so
    the sum of ``|sum of shares|^2 / records`` over cells orders the permutations the same
    way and is what is computed.

    Returns:
        ``None`` when no group has records with two column values and two different share
        vectors: the test then cannot reject.
    """
    g, m, y = _codes(list(group_keys)), _codes(list(column)), _codes(list(outcome))
    t = np.asarray(trajectories, dtype=np.int64)
    n_y = int(y.max()) + 1
    # One record per distinct (group, trajectory, value); ``which`` maps rows to records.
    keys, which = np.unique(np.stack([g, t, m]), axis=1, return_inverse=True)
    which = which.ravel()
    counts = np.zeros((keys.shape[1], n_y))
    np.add.at(counts, (which, y), 1.0)
    shares = counts / counts.sum(1, keepdims=True)
    rg, rm = keys[0], keys[2]
    # Informative groups: two values of the column and two different share vectors.
    informative = [
        k
        for k in np.unique(rg)
        if len(np.unique(rm[rg == k])) > 1 and len(np.unique(shares[rg == k], axis=0)) > 1
    ]
    if not informative:
        return None
    rows = np.isin(rg, informative)
    rg, rm, shares = _codes(rg[rows].tolist()), _codes(rm[rows].tolist()), shares[rows]
    order = np.argsort(rg, kind="stable")
    rg, rm, shares = rg[order], rm[order], shares[order]
    n_m = int(rm.max()) + 1
    size = (int(rg.max()) + 1) * n_m
    # Records per cell (group, value); the same for every permutation.
    per_cell = np.bincount(rg * n_m + rm, minlength=size).astype(float)
    filled = per_cell > 0

    def statistic(values: np.ndarray) -> np.ndarray:
        """Sum over cells and outcomes of (sum of shares)^2 / records, per permutation."""
        cell = rg[None, :] * n_m + values
        offset = np.arange(values.shape[0])[:, None] * size
        index = (cell + offset).ravel()
        total = np.zeros(values.shape[0])
        for d in range(shares.shape[1]):
            weights = np.broadcast_to(shares[:, d], values.shape).ravel()
            flat = np.bincount(index, weights=weights, minlength=values.shape[0] * size)
            sums = flat.reshape(values.shape[0], size)
            total += (sums[:, filled] ** 2 / per_cell[filled]).sum(1)
        return total

    observed = float(statistic(rm[None, :])[0])
    at_least = 0
    done = 0
    while done < permutations:
        batch = min(CHUNK, permutations - done)
        # Sorting by group number plus a random key shuffles the records inside each group.
        shuffled = rm[np.argsort(rg[None, :] + rng.random((batch, len(rg))), axis=1)]
        at_least += int((statistic(shuffled) >= observed - 1e-9).sum())
        done += batch
    return (1 + at_least) / (1 + permutations)
