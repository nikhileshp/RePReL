"""Summary statistics for the experiment tables: binomial and bootstrap intervals."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def _binomial_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p), summed term by term in log space."""
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    total = 0.0
    for i in range(k + 1):
        log_term = (
            math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
            + i * math.log(p) + (n - i) * math.log(1.0 - p)
        )  # fmt: skip
        total += math.exp(log_term)
    return min(total, 1.0)


def binomial_interval(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Exact (Clopper-Pearson) interval for a rate, from ``k`` successes in ``n`` trials.

    The lower end is the p at which P(X >= k) equals (1 - level) / 2, the upper end the p at
    which P(X <= k) does; both are found by bisection.
    """
    alpha = (1.0 - level) / 2.0

    def solve(too_small: bool) -> float:
        """Bisection for one end; ``too_small`` selects the lower end."""
        low, high = 0.0, 1.0
        for _ in range(60):
            mid = (low + high) / 2.0
            if too_small:
                # P(X >= k) grows with p; the lower end is where it reaches alpha.
                above = 1.0 - _binomial_cdf(k - 1, n, mid) < alpha
            else:
                # P(X <= k) falls with p; the upper end is where it reaches alpha.
                above = _binomial_cdf(k, n, mid) > alpha
            low, high = (mid, high) if above else (low, mid)
        return (low + high) / 2.0

    lower = 0.0 if k == 0 else solve(True)
    upper = 1.0 if k == n else solve(False)
    return lower, upper


def bootstrap_interval(
    values: Sequence[float],
    rng: np.random.Generator,
    *,
    resamples: int = 10_000,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile bootstrap interval of the mean of ``values`` (one value per seed)."""
    data = np.asarray(values, dtype=float)
    # Resample the seeds with replacement and take the mean of every resample.
    picks = rng.integers(len(data), size=(resamples, len(data)))
    means = data[picks].mean(axis=1)
    tail = 100.0 * (1.0 - level) / 2.0
    low, high = np.percentile(means, [tail, 100.0 - tail])
    return float(low), float(high)
