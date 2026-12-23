"""Plug-in CMI and the prior-shifted threshold (spec: "The threshold")."""

from __future__ import annotations

from math import log

import numpy as np
import pytest

from reprel.largo.stats import (
    bic_threshold,
    cmi,
    conditional_entropy,
    degrees_of_freedom,
    edge_test,
    entropy,
)


def test_entropy_of_a_fair_coin_is_log_2() -> None:
    assert entropy(np.array([0, 1] * 50)) == pytest.approx(log(2))


def test_deterministic_target_has_zero_conditional_entropy() -> None:
    x = np.array([0, 1, 2, 0, 1, 2])
    assert conditional_entropy(x % 2, [x]) == pytest.approx(0.0)


def test_xor_needs_both_parents() -> None:
    """The chain-rule case: each atom alone carries nothing, the pair carries 1 bit."""
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 2, 20_000), rng.integers(0, 2, 20_000)
    t = a ^ b
    assert cmi(t, a, []) < 1e-3
    assert cmi(t, b, []) < 1e-3
    assert cmi(t, [a, b], []) == pytest.approx(log(2), abs=1e-3)
    assert cmi(t, b, [a]) == pytest.approx(log(2), abs=1e-3)


def test_irrelevant_column_statistic_is_about_df() -> None:
    """2N CMI of an independent column is ~ chi2(df): mean df, not 0 (why eps > 0)."""
    rng = np.random.default_rng(1)
    stats = []
    for _ in range(200):
        t, x = rng.integers(0, 2, 2_000), rng.integers(0, 3, 2_000)
        stats.append(2 * len(t) * cmi(t, x, []))
    assert degrees_of_freedom(t, x, []) == 2
    assert np.mean(stats) == pytest.approx(2.0, abs=0.4)


def test_figure_2_values() -> None:
    """df = 1, N = 20,000: pi = 1/2 is plain BIC (9.9); PDDL edges need far less."""
    assert bic_threshold(1, 20_000, 0.5) == pytest.approx(9.90, abs=0.01)
    assert bic_threshold(1, 20_000, 0.1) > bic_threshold(1, 20_000, 0.5)
    assert bic_threshold(1, 20_000, 0.9) < bic_threshold(1, 20_000, 0.5)


def test_edge_test_keeps_a_real_parent_and_drops_noise() -> None:
    rng = np.random.default_rng(2)
    p, noise = rng.integers(0, 2, 5_000), rng.integers(0, 2, 5_000)
    flip = rng.random(5_000) < 0.1
    t = np.where(flip, 1 - p, p)
    assert edge_test(t, p, []).passes
    assert not edge_test(t, noise, [p]).passes
