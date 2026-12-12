"""Plug-in entropies and conditional mutual information from counts, and the edge threshold.

Everything works on integer-coded columns (one ``np.ndarray`` of ``int64`` per variable,
one entry per pooled row). Logarithms are natural, so CMI is in nats and ``2 N CMI`` is the
G statistic.

Spec ("The threshold: BIC, moved by the prior"):

    thr(p -> Y) = df * log N - 2 * log(pi / (1 - pi))

``pi = 1/2`` is plain BIC. A G-test bar (``chi2`` quantile) is offered as the alternative.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import log

import numpy as np

Column = np.ndarray


def joint_codes(columns: Sequence[Column], n: int | None = None) -> np.ndarray:
    """One integer code per row for the tuple of values in ``columns``.

    With no column every row gets code 0 (the empty conditioning set).
    """
    if not columns:
        if n is None:
            raise ValueError("n is needed when there is no column")
        return np.zeros(n, dtype=np.int64)
    stacked = np.stack([np.asarray(c, dtype=np.int64) for c in columns], axis=1)
    _, codes = np.unique(stacked, axis=0, return_inverse=True)
    return codes.reshape(-1).astype(np.int64)


def _entropy_of_counts(counts: np.ndarray) -> float:
    """Entropy (nats) of the distribution given by ``counts``; zero counts are ignored."""
    counts = counts[counts > 0].astype(np.float64)
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts / total
    return float(-(p * np.log(p)).sum())


def entropy(column: Column) -> float:
    """Plug-in H(X)."""
    return _entropy_of_counts(np.bincount(np.asarray(column, dtype=np.int64)))


def conditional_entropy(target: Column, given: Sequence[Column]) -> float:
    """Plug-in H(T | given), averaged over the cells of ``given`` by their frequency."""
    t = np.asarray(target, dtype=np.int64)
    n = len(t)
    if n == 0:
        return 0.0
    z = joint_codes(given, n)
    pair = joint_codes([z, t])
    # H(T | Z) = H(T, Z) - H(Z)
    return _entropy_of_counts(np.bincount(pair)) - _entropy_of_counts(np.bincount(z))


def cmi(target: Column, candidate: Sequence[Column] | Column, given: Sequence[Column]) -> float:
    """Plug-in I(T ; X | given) = H(T | given) - H(T | given, X); never negative.

    ``candidate`` is one column or several (tested jointly, as one variable).
    """
    xs = [candidate] if isinstance(candidate, np.ndarray) else list(candidate)
    value = conditional_entropy(target, given) - conditional_entropy(target, [*given, *xs])
    return max(0.0, value)


def cells(columns: Sequence[Column], n: int) -> int:
    """Number of distinct observed value tuples of ``columns`` (1 when there is none)."""
    if not columns:
        return 1
    return int(joint_codes(columns, n).max()) + 1


def levels(column: Column) -> int:
    """Number of distinct observed values of one column."""
    return int(np.unique(np.asarray(column)).size)


def degrees_of_freedom(
    target: Column, candidate: Sequence[Column] | Column, given: Sequence[Column]
) -> int:
    """df of the G-test of T against X within the cells of ``given``, adjusted for sparsity.

    Sum over the observed conditioning cells of (|T in cell| - 1)(|X in cell| - 1), with
    the numbers of values that occur in that cell. A cell where T or X is constant adds
    nothing (it cannot show dependence), so a column with many values is not charged for
    cells where it never varies. At least 1, so the bar never vanishes.
    """
    xs = [candidate] if isinstance(candidate, np.ndarray) else list(candidate)
    t = np.asarray(target, dtype=np.int64)
    n = len(t)
    if n == 0:
        return 1
    x = joint_codes(xs, n)
    z = joint_codes(given, n)
    # Number of distinct T values and of distinct X values in each cell z.
    size = int(z.max()) + 1
    first_t = np.unique(joint_codes([z, t]), return_index=True)[1]
    first_x = np.unique(joint_codes([z, x]), return_index=True)[1]
    t_per = np.bincount(z[first_t], minlength=size)
    x_per = np.bincount(z[first_x], minlength=size)
    df = int(((t_per - 1).clip(min=0) * (x_per - 1).clip(min=0)).sum())
    return max(1, df)


def log_prior_odds(prior: float) -> float:
    """log(pi / (1 - pi)); ``prior`` is clipped away from 0 and 1."""
    p = min(max(prior, 1e-9), 1 - 1e-9)
    return log(p / (1 - p))


def bic_threshold(df: int, n: int, prior: float = 0.5) -> float:
    """df * log N - 2 * log(pi / (1 - pi)): the bar on 2 N CMI for one edge."""
    return df * log(max(n, 2)) - 2.0 * log_prior_odds(prior)


def gtest_threshold(df: int, alpha: float = 0.01, prior: float = 0.5) -> float:
    """chi2(df) upper-alpha quantile, shifted by the prior as the BIC bar is."""
    from scipy.stats import chi2  # local: scipy is only needed for this variant

    return float(chi2.isf(alpha, df)) - 2.0 * log_prior_odds(prior)


@dataclass(frozen=True)
class EdgeTest:
    """One test of a candidate against a target.

    Attributes:
        statistic: 2 N CMI.
        threshold: The bar it must exceed.
        df: Degrees of freedom used.
        n: Rows.
        cmi: Plug-in CMI (nats).
    """

    statistic: float
    threshold: float
    df: int
    n: int
    cmi: float

    @property
    def passes(self) -> bool:
        """True when the candidate carries information beyond the bar."""
        return self.statistic > self.threshold


def edge_test(
    target: Column,
    candidate: Sequence[Column] | Column,
    given: Sequence[Column],
    prior: float = 0.5,
    *,
    test: str = "bic",
    alpha: float = 0.01,
    extra_penalty: float = 0.0,
) -> EdgeTest:
    """Test I(T ; X | given) > 0 with the prior-shifted bar (``test``: ``bic`` or ``gtest``).

    ``extra_penalty`` is added to the bar (the formula-length penalty of derived nodes).
    """
    n = len(target)
    value = cmi(target, candidate, given)
    df = degrees_of_freedom(target, candidate, given)
    if test == "bic":
        bar = bic_threshold(df, n, prior)
    elif test == "gtest":
        bar = gtest_threshold(df, alpha, prior)
    else:
        raise ValueError(f"test must be bic or gtest, not {test!r}")
    return EdgeTest(2.0 * n * value, bar + extra_penalty, df, n, value)
