"""RDDL Box World matches the Python env step by step (random play), up to the deliberate
rule changes: no +1 key/unlock/gem rewards in RDDL, off-grid moves inapplicable."""

import numpy as np
import pytest

pytest.importorskip("pyRDDLGym")

from reprel.domains.boxworld import BoxWorldDomain, MOVES
from reprel.rddl.boxworld import grounded_action, make_env, to_rddl_state


@pytest.mark.parametrize("seed,size,g", [(0, 6, 2), (1, 6, 2), (2, 7, 3), (3, 6, 1)])
def test_matches_python(tmp_path, seed, size, g):
    dom = BoxWorldDomain(size=size, goal_length=g, fixed_colours=True)
    rng = np.random.default_rng(seed)
    s = dom.reset(rng)
    env = make_env(to_rddl_state(s, g), size, tmp_path / "i.rddl")
    rs = env.reset()
    steps = 0
    for _ in range(400):
        a = list(MOVES)[rng.integers(4)]
        ga = grounded_action(to_rddl_state(s, g), size, a)
        tr = dom.step(s, a, rng)
        if ga is None:  # off-grid: Python bumps, RDDL inapplicable
            assert to_rddl_state(tr.next_state, g).atoms == to_rddl_state(s, g).atoms
            s = tr.next_state
            continue
        rs2, r, done = env.transition(rs, ga)
        bonus = 0.0
        own0 = {x.args[0] for x in s.atoms_with("own")}
        own1 = {x.args[0] for x in tr.next_state.atoms_with("own")}
        if own1 - own0:
            bonus += 1.0
        if len(list(tr.next_state.atoms_with("open"))) > len(list(s.atoms_with("open"))):
            bonus += 1.0
        assert abs((tr.reward - bonus) - r) < 1e-9, (a, tr.reward, bonus, r)
        dyn = lambda st: {x for x in st.atoms if x.pred in ("at", "locked", "own", "open")}
        assert dyn(rs2) == dyn(to_rddl_state(tr.next_state, g)), a
        assert done == tr.done
        s, rs = tr.next_state, rs2
        steps += 1
        if tr.done:
            break
    assert steps > 50 or tr.done


def _bfs_move(state, size, target):
    from collections import deque

    from reprel.domains.boxworld import AGENT, cell_of
    occ = {cell_of(a.args[1]) for a in state.atoms_with("at") if a.args[0] != AGENT}
    start = cell_of(next(a.args[1] for a in state.atoms_with("at") if a.args[0] == AGENT))
    prev = {start: None}
    q = deque([start])
    while q:
        u = q.popleft()
        if u == target:
            break
        for d, (dr, dc) in MOVES.items():
            v = (u[0] + dr, u[1] + dc)
            if 0 <= v[0] < size and 0 <= v[1] < size and v not in prev and (v == target or v not in occ):
                prev[v] = (u, d)
                q.append(v)
    v, last = target, None
    while prev[v] is not None:
        v, last = prev[v]
    return last


@pytest.mark.parametrize("seed,size,g", [(4, 6, 2), (5, 7, 3)])
def test_planned_play_reaches_gem(tmp_path, seed, size, g):
    from reprel.domains.boxworld import cell_of
    dom = BoxWorldDomain(size=size, goal_length=g, fixed_colours=True)
    rng = np.random.default_rng(seed)
    s = dom.reset(rng)
    env = make_env(to_rddl_state(s, g), size, tmp_path / "i.rddl")
    rs = env.reset()
    where = lambda st, o: cell_of(next(a.args[1] for a in st.atoms_with("at") if a.args[0] == o))
    from reprel.domains.boxworld import COLORS
    order = []
    for col in COLORS[:g]:
        order += [f"key_{col}", f"lock_{col}"]
    order.append("gem")
    for target in order:
        for _ in range(60):
            if not any(a.args[0] == target for a in s.atoms_with("at")):
                break
            a = _bfs_move(s, size, where(s, target))
            ga = grounded_action(to_rddl_state(s, g), size, a)
            tr = dom.step(s, a, rng)
            rs, r, done = env.transition(rs, ga)
            dyn = lambda st: {x for x in st.atoms if x.pred in ("at", "locked", "own", "open")}
            assert dyn(rs) == dyn(to_rddl_state(tr.next_state, g))
            assert done == tr.done
            s = tr.next_state
    assert tr.done and done
