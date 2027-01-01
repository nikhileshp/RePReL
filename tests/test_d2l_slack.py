"""D2L's selection with slack against trying every choice on small random problems."""

from __future__ import annotations

from itertools import combinations, product

import numpy as np
import pytest

pytest.importorskip("ortools")

from reprel.rddl import d2l_slack as ds  # noqa: E402


def problem(state, to, codes, cost, goal=None, live=None, name=None) -> ds.Problem:
    state, to, codes = np.array(state), np.array(to), np.array(codes)
    n, f = int(state.max()) + 1, codes.shape[1]
    d = ds.distances(n, state, to, np.full(n, ds.DEAD))
    none = np.zeros((0, f), int)
    return ds.Problem(n, state, to, d, codes, np.zeros(len(state), int) if name is None else name,
                      none if goal is None else np.array(goal),
                      none if live is None else np.array(live), np.array(cost))


def brute(p: ds.Problem, delta: int) -> float:
    """The least cost over every feature set and every set of good classes under it."""
    best = np.inf
    for k in range(len(p.cost) + 1):
        for cols in combinations(range(len(p.cost)), k):
            price = p.cost[list(cols)].sum()
            if price >= best:
                continue
            g = ds._group(p.codes, p.name, list(cols))
            for on in product([0, 1], repeat=int(g.max()) + 1):
                good = np.array(on, bool)[g]
                c = ds.check(p, good, delta)
                dead = (p.to[good] == -2).any()
                if not dead and not (c["stuck"] | c["late"] | c["never"]).any():
                    best = price
                    break
    return best


def test_corridor_with_two_goals():
    # goal A B goal: each state may walk to the other one's side, but not both
    state, to = [0, 0, 1, 1], [-1, 1, 0, -1]
    p = problem(state, to, [[0], [1], [1], [0]], [3])
    c = ds.check(p, np.array([False, True, True, False]), 2)
    assert c["never"].all()  # the two choices together are a loop
    c = ds.check(p, np.array([False, True, False, True]), 2)
    assert not (c["never"] | c["late"] | c["stuck"]).any() and c["worst"][0] == 2
    assert ds.check(p, np.array([False, True, False, True]), 1)["late"][0]


def test_slack_needs_fewer_features_than_optimal_actions():
    # feature 0 (cheap) allows the detour from state 0 through 1; only feature 1 sees the shortcut
    state, to = [0, 0, 1, 1], [-1, 1, -1, 0]
    codes = [[0, 2], [1, 1], [1, 1], [0, 0]]
    p = problem(state, to, codes, [1, 5])
    assert ds.select(p, 2, 20, log=lambda _: None)["cost"] == 1
    assert ds.select(p, 1, 20, log=lambda _: None)["cost"] == 5


@pytest.mark.parametrize("delta", [1, 2])
def test_same_cost_as_trying_everything(delta):
    rng, solved = np.random.default_rng(delta), 0
    for _ in range(60):
        n = 6
        state = np.repeat(np.arange(n), 3)
        to = rng.integers(-1, n, 3 * n)
        to[rng.random(3 * n) < .1] = -2
        codes = rng.integers(0, 2, (3 * n, 4))
        codes[:, 3] = rng.integers(0, 3, 3 * n)
        p = problem(state, to, codes, [2, 3, 4, 6])
        if (p.dist >= ds.DEAD).any():
            continue
        want = brute(p, delta)
        got = ds.select(p, delta, 20, log=lambda _: None, first=2)
        if want == np.inf:
            assert got["soft"]
            continue
        solved += 1
        assert (got["status"], got["cost"], got["soft"]) == ("OPTIMUM", want, False)
        good = np.array([(0, *r) in set(got["good"]) for r in codes[:, got["chosen"]].tolist()])
        c = ds.check(p, good, delta)
        assert not (c["stuck"] | c["late"] | c["never"]).any()
    assert solved > 5


def test_search_finds_the_same_cost():
    rng, solved = np.random.default_rng(5), 0
    for _ in range(12):
        n = 8
        state = np.repeat(np.arange(n), 3)
        to = rng.integers(-1, n, 3 * n)
        codes = rng.integers(0, 3, (3 * n, 12))
        p = problem(state, to, codes, rng.integers(1, 9, 12), np.ones((1, 12), int),
                    np.zeros((1, 12), int))
        if (p.dist >= ds.DEAD).any() or len(ds.unsolvable(p)):
            continue
        a = ds.select(p, 2, 20, log=lambda _: None)
        b = ds.search(p, [], 2, 4, log=lambda _: None)
        solved += 1
        assert a["cost"] == b["cost"] and b["status"] == "OPTIMUM"
        good = np.array([(0, *r) in set(b["good"]) for r in codes[:, b["chosen"]].tolist()])
        c = ds.check(p, good, 2)
        assert not (c["stuck"] | c["late"] | c["never"]).any()
    assert solved > 3


def test_exists_agrees_with_trying_every_policy():
    rng, seen = np.random.default_rng(9), set()
    for _ in range(80):
        n = 6
        state = np.repeat(np.arange(n), 3)
        to = rng.integers(-1, n, 3 * n)
        p = problem(state, to, np.zeros((3 * n, 1), int), [1])
        if (p.dist >= ds.DEAD).any():
            continue
        group = rng.integers(0, 7, 3 * n)
        want = any(not (c["stuck"] | c["late"] | c["never"]).any()
                   for on in product([0, 1], repeat=7)
                   for c in [ds.check(p, np.array(on, bool)[group], 2)])
        got = ds.exists(p, group, 2, 20)
        assert got["found"] == want
        if want:
            c = ds.check(p, np.isin(group, got["good"]), 2)
            assert not (c["stuck"] | c["late"] | c["never"]).any()
        seen.add(want)
    assert seen == {True, False}


def test_chance_of_a_random_choice():
    from reprel.rddl.goal_reaching import chance

    # goal A B goal: from A both ways are taken at random, from B only the way back to A
    p = problem([0, 0, 1, 1], [-1, 1, 0, -1], [[0], [1], [1], [0]], [1])
    assert chance(p, np.array([True, True, True, False])).tolist() == [.5, .5]


def test_a_larger_pool_is_never_worse():
    from reprel.rddl.same_d2l_slack import cheapest

    c = lambda cost, left=0: {"features": ["f"], "cost": cost, "states_left_out": left}  # noqa: E731
    got = cheapest({"k4": c(3, 5), "k6": c(4), "k7": c(53), "k8": {**c(0), "features": []}})
    assert {n: (x["cost"], x["from"]) for n, x in got.items()} == {
        "k4": (3, "k4"), "k6": (4, "k6"), "k7": (4, "k6"), "k8": (4, "k6")}
