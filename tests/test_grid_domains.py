"""The grid domains' exact models: Q*, the A* step counts used to score rollouts, the proposer."""

import numpy as np
import pytest

from reprel.rddl import grid_domains as gd
from reprel.rddl import grid_methods as gm
from reprel.rddl import grid_propose as gp
from reprel.rddl.taxi_exact import GAMMA, TERMINAL_REWARD

SMALL = {"minigrid": "6x6", "dungeon": "small_010", "office": "6x6_s0", "craftworld": "4x4_0",
         "goldminer": "3x3_s0", "taxifuel": "4x4_4_2_s0"}


def small_env(name: str, op: str) -> gd.Env:
    g = gd.grid(name)
    return gd.Env(g, op, [i for i in g.instances(op, "train") if i.key.startswith(SMALL[name])][:1])


@pytest.mark.parametrize(("name", "op"), gd.OPS)
def test_value_agrees_with_fewest_steps(name: str, op: str) -> None:
    """V* of a state n steps from the end is -0.1 (1 + ... + gamma^(n-1)) + 11 gamma^(n-1), and A*
    (with its lower bound) finds the same n."""
    if name == "minigrid":
        pytest.importorskip("minigrid")
    env = small_env(name, op)
    train = gm.Train(env)
    v = np.full(train.n, -np.inf)
    np.maximum.at(v, train.row_m, train.row_q)
    n = np.arange(1, 200)
    value = gd.STEP_REWARD * (1 - GAMMA**n) / (1 - GAMMA) + TERMINAL_REWARD * GAMMA ** (n - 1)
    for m in np.random.default_rng(0).choice(train.n, min(12, train.n), replace=False):
        steps = gd.fewest_steps(env, int(m))
        if steps is None:
            assert v[m] < 0
        else:
            assert v[m] == pytest.approx(value[steps - 1])


def test_test_instances_are_new_layouts() -> None:
    for name in ("dungeon", "office", "craftworld", "goldminer", "taxifuel"):
        g = gd.grid(name)
        for op in g.operators:
            seen = {s for i in g.instances(op, "train") for s in i.starts}
            for t in g.tests:
                assert not seen & {s for i in g.instances(op, t) for s in i.starts}


def test_candidate_score_matches_ground_abstraction() -> None:
    """Features that identify the state and the move are safe; constant ones merge all."""
    train = gm.Train(small_env("office", "deliver"))
    exact = {"phi": [{"name": "all", "code": "def f(s, P):\n    return (s['agent'], s['office'], "
                                             "tuple(s['with']))"}],
             "psi": [{"name": "way", "code": "def g(s, P, a):\n    return (a['to'][0] - "
                                             "s['agent'][0], a['to'][1] - s['agent'][1])"}]}
    r = gp.score(train, exact)
    assert r["unsafe"] == 0
    r = gp.score(train, {"phi": [{"name": "one", "code": "def f(s, P):\n    return 1"}], "psi": []})
    assert (r["abstract_states"], r["unsafe"]) == (1, 1)
    assert len(r["examples"]) == 1


def test_nodes_cover_the_objects_of_every_board() -> None:
    """The first board here has one tree and no sticks, the others two trees and sticks."""
    g = gd.grid("craftworld")
    env = gd.Env(g, "pick", g.instances("pick", "train")[4:0:-1])
    env.explore()
    ns, _ = gm.lifted_nodes(env, [s for _, s in env.members])
    names = [n.name for n in ns.now]
    assert "at(Tree,Location)" in names and "holding(Sticks)" in names
    assert not [n for n in names if "tree_" in n]


def test_state_without_actions_is_a_failure():
    from types import SimpleNamespace

    from reprel.rddl import grid_domains as gd

    env = SimpleNamespace(rows=lambda m: [] if m == 1 else ["move"])
    assert [gd.Env.outcome(env, j) for j in (0, 1, gd.SUCCESS, gd.FAILURE)] == [
        0, gd.FAILURE, gd.SUCCESS, gd.FAILURE]


def test_goldminer_ends_agree_with_the_operators() -> None:
    """``ended`` is the operators' termination and precondition, plus the loss of the gold and
    gold taken during get(X)."""
    from reprel.core.atoms import Atom
    from reprel.rddl import goldminer_model as gold

    g = gd.grid("goldminer")
    for op in g.operators:
        env = small_env("goldminer", op)
        env.explore()
        seen = set()
        for m in range(len(env.members)):
            for _, _, t in env.rows(m):
                inst, near = env.instances[0].op, t.with_atoms(add=gold.connected(t))
                want = (True if inst.is_terminated(near, signature=g.predicates) else
                        False if gd.lost("goldminer", t) or gold.held(t) == gold.GOLD
                        or not inst.precondition_holds(near, signature=g.predicates) else None)
                assert gold.ended(op, t, inst.binding) == want
                seen.add(want)
                gone = Atom("holding", (gold.GOLD,)) not in t.atoms and gold.place(
                    t, gold.GOLD) is None
                assert gd.lost("goldminer", t) == gone
        assert seen == {True, False, None}


def test_goldminer_plan_gets_the_gold() -> None:
    from reprel.rddl import grid_task as gt

    task = gt.Task("goldminer", "6x6")
    s = task.layouts[0][0]
    assert [str(o) for o in task.plan(s)] == [
        "get(laser_0)", "reach(gold_0)", "get(bomb_0)", "mine(gold_0)"]
    assert task.plan_steps(task.enter(0, s)) > 20


def test_refine_keeps_the_action_predicates_and_names_no_object():
    env = gd.Env(gd.CRAFTWORLD, "go_to", gd.CRAFTWORLD.instances("go_to", "train")[:2])
    t = gm.lifted_table(gm.Train(env))
    _, _, _, phi, psi, pruned, _, start = gm.refine_and_prune(t, lambda s: None)
    assert set(gm.ACTION_PREDICATE) <= set(psi)  # pickup(P) and pickup(Q) stay apart
    assert "holding(P)" not in start and "holding(Hammer)" in start
    names = {o.name for i in env.instances for o in i.starts[0].objects
             if o.type in gd.CRAFTWORLD.things}
    values = {x for c in t.cols if c.kind == "state" for v in t.rows.values[c.name]
              for part in v for x in part}
    assert not names & (values | {p for c in phi for p in c.replace(")", "(").split("(")})
