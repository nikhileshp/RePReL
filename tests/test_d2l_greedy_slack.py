"""Greedy D2L features with slack, on small problems."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("ortools")

from reprel.rddl import d2l_greedy_slack as dg  # noqa: E402
from reprel.rddl import d2l_slack as ds  # noqa: E402


def problem(state, to, codes, cost) -> ds.Problem:
    state, to, codes = np.array(state), np.array(to), np.array(codes)
    n = int(state.max()) + 1
    none = np.zeros((0, codes.shape[1]), int)
    return ds.Problem(n, state, to, ds.distances(n, state, to, np.full(n, ds.DEAD)), codes,
                      np.zeros(len(state), int), none, none, np.array(cost))


def corridor(n: int) -> tuple[list, list, list]:
    """States 0..n-1 in a line, the goal beyond 0. Rows: towards the goal, away from it."""
    state, to, down = [], [], []
    for s in range(n):
        state += [s, s]
        to += [s - 1, min(s + 1, n - 1)]
        down += [0, 1]
    return state, to, down


def test_finds_the_distance_and_nothing_else():
    state, to, down = corridor(8)
    noise = np.random.default_rng(0).integers(0, 2, len(state))
    p = problem(state, to, np.stack([noise, down], 1), [1, 7])
    r = dg.finish(p, dg.greedy(p, log=lambda _: None), 2, 5)
    assert r["chosen"] == [1] and r["value"] == 1 and r["good"] == [(0, 0)]


def test_slack_accepts_a_detour():
    # from 2 the short way goes to 0, the detour to 1; feature 0 marks "to a lower number"
    state, to = [0, 1, 2, 2, 2, 3, 3], [-1, 0, 0, 1, 3, 2, 3]
    p = problem(state, to, [[0], [0], [0], [0], [1], [0], [1]], [3])
    r = dg.finish(p, dg.greedy(p, log=lambda _: None), 2, 5)
    assert r["chosen"] == [0] and r["stuck"] == r["late"] == r["never"] == 0
    assert ds.check(p, np.array([1, 1, 1, 1, 0, 1, 0], bool), 1)["late"].any()  # not optimal


def test_never_takes_a_dead_end():
    state, to = [0, 0, 1, 1], [-1, -2, 0, -2]
    p = problem(state, to, [[0], [1], [0], [1]], [2])
    j = dg.Judge(p, 2)
    assert np.isneginf(j.drift(p.codes[:, 0])[1])
    assert not j.value(np.zeros(4, int))[1].any()
    assert dg.finish(p, dg.greedy(p, log=lambda _: None), 2, 5)["good"] == [(0, 0)]


def test_policy_solves_what_it_claims():
    rng = np.random.default_rng(3)
    for _ in range(20):
        n = 8
        state = np.repeat(np.arange(n), 3)
        to = rng.integers(-1, n, 3 * n)
        p = problem(state, to, rng.integers(0, 3, (3 * n, 6)), [1, 2, 3, 4, 5, 6])
        if (p.dist >= ds.DEAD).all():
            continue
        r = dg.finish(p, dg.greedy(p, log=lambda _: None), 2, 5)
        good = np.array([(0, *c) in set(r["good"]) for c in p.codes[:, r["chosen"]].tolist()])
        c = ds.check(p, good, 2)
        assert [int(c[k].sum()) for k in ("stuck", "late", "never")] == [
            r["stuck"], r["late"], r["never"]]
        if r["value"] == 1:
            assert not (c["stuck"] | c["late"] | c["never"]).any()
