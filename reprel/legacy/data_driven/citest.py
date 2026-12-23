"""Conditional independence test for stochastic domains.

Question: given a target's parents and the action (a group), does a masked column still
carry information about the target's outcome? Statistic: G summed over groups. P-value: by
permuting the masked column among the rows of each group.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence

import numpy as np

# Permutations evaluated at once, to bound memory.
CHUNK = 100


def _codes(values: Sequence[Hashable]) -> np.ndarray:
    """Integer code per distinct value, in order of first appearance."""
    table: dict[Hashable, int] = {}
    return np.array([table.setdefault(v, len(table)) for v in values], dtype=np.int64)


def g_statistic(groups: np.ndarray, column: np.ndarray, outcome: np.ndarray) -> float:
    """G = 2 * sum over groups and cells of O * ln(O / E), with E from the group's margins."""
    total = 0.0
    for g in np.unique(groups):
        rows = groups == g
        m, y = column[rows], outcome[rows]
        observed = np.zeros((int(m.max()) + 1, int(y.max()) + 1))
        np.add.at(observed, (m, y), 1.0)
        expected = observed.sum(1, keepdims=True) * observed.sum(0, keepdims=True) / observed.sum()
        cells = observed > 0
        total += 2.0 * float((observed[cells] * np.log(observed[cells] / expected[cells])).sum())
    return total


def permutation_test(
    group_keys: Sequence[Hashable],
    trajectories: Sequence[int],
    column: Sequence[Hashable],
    outcome: Sequence[Hashable],
    rng: np.random.Generator,
    *,
    permutations: int = 1000,
    thin: bool = True,
) -> float | None:
    """P-value of "the column is independent of the outcome within every group".

    Args:
        thin: Keep at most one randomly chosen row per trajectory per group before testing,
            so that rows of one episode are not counted as independent.

    Returns:
        ``None`` when no group is informative (a group is informative when the column and
        the outcome both take at least two values in it): the test then cannot reject and
        is reported as not applicable.
    """
    g, m, y = _codes(list(group_keys)), _codes(list(column)), _codes(list(outcome))
    t = np.asarray(trajectories, dtype=np.int64)
    if thin:
        # Shuffle the rows, then keep the first row of every (group, trajectory) pair.
        order = rng.permutation(len(g))
        _, first = np.unique(np.stack([g[order], t[order]]), axis=1, return_index=True)
        keep = order[np.sort(first)]
        g, m, y = g[keep], m[keep], y[keep]
    # Only informative groups can change the statistic under permutation.
    informative = [
        k for k in np.unique(g) if len(np.unique(m[g == k])) > 1 and len(np.unique(y[g == k])) > 1
    ]
    if not informative:
        return None
    rows = np.isin(g, informative)
    g, m, y = _codes(g[rows].tolist()), m[rows], y[rows]
    by_group = np.argsort(g, kind="stable")
    g, m, y = g[by_group], m[by_group], y[by_group]
    n_m, n_y = int(m.max()) + 1, int(y.max()) + 1
    size = (int(g.max()) + 1) * n_m * n_y

    def statistic(columns: np.ndarray) -> np.ndarray:
        """Sum of O ln O over cells, per permutation (row of ``columns``).

        Permuting within groups keeps both margins, so this differs from G only by a
        constant and orders the permutations exactly as G does.
        """
        cell = (g[None, :] * n_m + columns) * n_y + y[None, :]
        offset = np.arange(columns.shape[0])[:, None] * size
        flat = np.bincount((cell + offset).ravel(), minlength=columns.shape[0] * size)
        counts = flat.reshape(columns.shape[0], size).astype(float)
        result: np.ndarray = (counts * np.log(np.maximum(counts, 1.0))).sum(1)
        return result

    observed = float(statistic(m[None, :])[0])
    at_least = 0
    done = 0
    while done < permutations:
        batch = min(CHUNK, permutations - done)
        # Random keys in [0, 1) added to the (sorted) group number: sorting by the sum
        # shuffles the rows inside every group and leaves the groups in place.
        keys = g[None, :] + rng.random((batch, len(g)))
        shuffled = m[np.argsort(keys, axis=1)]
        at_least += int((statistic(shuffled) >= observed - 1e-9).sum())
        done += batch
    return (1 + at_least) / (1 + permutations)
