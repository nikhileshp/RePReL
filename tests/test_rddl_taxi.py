"""RDDL Taxi matches the Python Taxi step by step, apart from the listed rule changes.

Rule changes (see reprel/rddl/taxi/domain.rddl):
1. pickup(p) boards p; Python pickup boards the waiting passenger with the smallest index.
2. Moves into a wall are inapplicable (Python: no change, reward -0.1).
3. pickup(p) and drop(p) are applicable for every passenger. An illegal one changes nothing
   and gives step + illegal reward (-1.1), as an illegal Python pickup/dropoff does.
4. No terminal rewards in the env: RDDL reward = Python reward - pickup_reward (10) on a legal
   pickup and - drop_reward (20) on a delivery (the HTN wrapper gives operator rewards).
5. Slippery taxi only: a move towards a wall does not exist, so it cannot slip sideways
   (Python: it slips with probability slip_prob to a free perpendicular cell).

Each test checks the RDDL state (as atoms), reward and termination against the Python env.
"""

from __future__ import annotations

from collections import Counter, deque

import numpy as np
import pytest

pytest.importorskip("pyRDDLGym")

from reprel.core.atoms import Atom  # noqa: E402
from reprel.core.state import State  # noqa: E402
from reprel.domains.taxi import TAXI, TaxiDomain, loc_name  # noqa: E402
from reprel.domains.taxi_layouts import DIRECTIONS  # noqa: E402
from reprel.domains.taxi_planning import make_taxi_planner, taxi_operator_target  # noqa: E402
from reprel.rddl.taxi import grounded_action, make_env  # noqa: E402

CONFIGS = [
    {"num_passengers": 1, "layout": "five"},
    {"num_passengers": 2, "layout": "five"},
    {"num_passengers": 3, "layout": "eight"},
    {"num_passengers": 4, "layout": "eight", "distinct_pickups": True},
]


def python_legal(dom: TaxiDomain, state: State) -> set[str]:
    """Â(s) written directly from the Python rules (rule changes 2-3)."""
    legal = {grounded_action(dom, state, d) for d in DIRECTIONS} - {None}
    for p in state.objects_of_type("passenger"):
        legal |= {f"pickup({p})", f"drop({p})"}
    return legal  # type: ignore[return-value]


def check_step(dom, env, state, action, rng, py_action=None):
    """Step both envs on the same move; return the next state."""
    nxt, reward, done, _ = env.step(action)
    if py_action is None:  # a grounded action with no Python counterpart: check by hand
        return nxt, reward, done
    t = dom.step(state, py_action, rng)
    assert nxt == t.next_state, (action, nxt.diff(t.next_state))
    boarded = len(t.next_state.atoms_with("in")) > len(state.atoms_with("in"))
    dropped = len(t.next_state.atoms_with("delivered")) > len(state.atoms_with("delivered"))
    want = t.reward - dom.cfg.pickup_reward * boarded - dom.cfg.drop_reward * dropped  # change 4
    assert np.isclose(reward, want), (action, reward, want)
    assert done == t.done
    return nxt, reward, done


@pytest.mark.parametrize("cfg", CONFIGS)
def test_random_episodes_match(cfg, tmp_path):
    dom = TaxiDomain(**cfg)
    for seed in range(4):
        rng = np.random.default_rng(seed)
        state = dom.reset(rng)
        env = make_env(dom, state, tmp_path / f"i{seed}.rddl", seed=seed)
        assert env.reset() == state
        for _ in range(150):
            assert set(env.legal_actions()) == python_legal(dom, state)
            legal = env.legal_actions()
            action = legal[int(rng.integers(len(legal)))]
            name = action.split("(")[0]
            if name == "move":
                py = next(d for d in DIRECTIONS if grounded_action(dom, state, d) == action)
                state, _, done = check_step(dom, env, state, action, rng, py)
            elif name == "pickup" and grounded_action(dom, state, "pickup") == action:
                state, _, done = check_step(dom, env, state, action, rng, "pickup")
            elif name == "drop" and grounded_action(dom, state, "dropoff") == action:
                state, _, done = check_step(dom, env, state, action, rng, "dropoff")
            elif grounded_action(dom, state, "pickup" if name == "pickup" else "dropoff") is None:
                # illegal in both: Python's own pickup/dropoff is a no-op here too
                py = "pickup" if name == "pickup" else "dropoff"
                state, _, done = check_step(dom, env, state, action, rng, py)
            else:  # rule changes 1 and 3
                p = action[action.index("(") + 1 : -1]
                taxi = TaxiDomain._taxi_location(state)
                legal_pickup = (
                    name == "pickup" and dom._carried(state) is None
                    and state.holds(Atom("at", (p, taxi)))
                    and not state.holds(Atom("delivered", (p,)))
                )  # fmt: skip
                nxt, reward, done = check_step(dom, env, state, action, rng)
                if legal_pickup:  # a waiting passenger other than the smallest index
                    want = state.with_atoms(
                        add=[Atom("in", (p, TAXI))], remove=[Atom("at", (p, taxi))]
                    )
                    assert nxt == want and np.isclose(reward, -0.1)
                else:  # illegal: no change, step + illegal reward
                    assert nxt == state and np.isclose(reward, -0.1 - 1.0)
                state = nxt
            if done:
                assert dom.is_success(state)
                break


def _drive(dom: TaxiDomain, state: State, goal_cell: str) -> list[str]:
    """Shortest list of Python moves from the taxi's cell to ``goal_cell``."""
    start = TaxiDomain._taxi_location(state)
    prev = {start: None}
    todo = deque([start])
    while todo:
        cell = todo.popleft()
        if cell == goal_cell:
            break
        r, c = (int(x) for x in cell.split("_")[1:])
        for d in DIRECTIONS:
            if state.holds(Atom("wall", (cell, d))):
                continue
            nxt = loc_name(dom.grid.neighbour((r, c), d))
            if nxt not in prev:
                prev[nxt] = (cell, d)
                todo.append(nxt)
    path, cell = [], goal_cell
    while prev[cell] is not None:
        cell, d = prev[cell]
        path.append(d)
    return path[::-1]


@pytest.mark.parametrize("cfg", CONFIGS)
def test_planned_episodes_match(cfg, tmp_path):
    dom = TaxiDomain(**cfg)
    planner = make_taxi_planner()
    for seed in range(4):
        rng = np.random.default_rng(100 + seed)
        state = dom.reset(rng)
        env = make_env(dom, state, tmp_path / f"p{seed}.rddl", seed=seed)
        env.reset()
        done = False
        for op in planner.plan(state, dom.goal(state)):
            for d in _drive(dom, state, taxi_operator_target(op, state)):
                state, _, done = check_step(
                    dom, env, state, grounded_action(dom, state, d), rng, d
                )
            py = "pickup" if op.name == "pickup" else "dropoff"
            action = grounded_action(dom, state, py)
            assert action == f"{'pickup' if py == 'pickup' else 'drop'}({op.args[0]})"
            state, _, done = check_step(dom, env, state, action, rng, py)
        assert done and dom.is_success(state)


def test_noop_and_two_actions_are_rejected(tmp_path):
    dom = TaxiDomain(num_passengers=2, layout="five")
    state = dom.reset(np.random.default_rng(0))
    env = make_env(dom, state, tmp_path / "x.rddl")
    env.reset()
    legal = env.legal_actions()
    with pytest.raises(Exception):
        env.env.step({})
    with pytest.raises(Exception):
        env.env.step({k.replace("(", "___").rstrip(")"): True for k in legal[:2]})


def _outcomes(sample, n):
    return Counter(sample() for _ in range(n))


def test_fickle_distribution_matches(tmp_path):
    """Slip and change of mind: same outcome frequencies as Python (rule change 5 aside)."""
    dom = TaxiDomain(num_passengers=1, layout="five", slip_prob=0.2, fickle_prob=0.3)
    rng = np.random.default_rng(0)
    state = dom.reset(rng)
    # put the passenger in the taxi on its pickup cell, which has no wall to the east or west
    p_cell = next(a.args[1] for a in state.atoms_with("at") if a.args[0] == "p1")
    start = state.with_atoms(
        add=[Atom("at", (TAXI, "l_2_1")), Atom("in", ("p1", TAXI))],
        remove=[Atom("at", (TAXI, TaxiDomain._taxi_location(state))), Atom("at", ("p1", p_cell))],
    )
    env = make_env(dom, start, tmp_path / "f.rddl", seed=1)
    n = 3000

    def rddl_sample():
        env.reset()
        nxt, *_ = env.step("move(l_1_1)")  # north
        return frozenset(map(str, nxt.diff(start)[0]))

    def py_sample():
        nxt = dom.step(start, "north", rng).next_state
        return frozenset(map(str, nxt.diff(start)[0]))

    a, b = _outcomes(rddl_sample, n), _outcomes(py_sample, n)
    assert set(a) == set(b)
    for k in a:
        assert abs(a[k] - b[k]) / n < 0.035, (k, a[k], b[k])
