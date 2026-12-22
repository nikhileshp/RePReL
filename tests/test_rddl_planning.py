"""The Python successor functions of Blocksworld, Hanoi and Logistics equal the RDDL simulator,
and the HTN plus an optimal policy per operator reaches the task goal."""

import random

import pytest

pytest.importorskip("pyRDDLGym")

from reprel.core.atoms import Atom, Literal
from reprel.rddl.planning_domains import DOMS
from reprel.rddl.planning_exact import q_star, reachable

SMALL = [("blocksworld", "blocks_4"), ("hanoi", "disks_4"), ("logistics", "c3_b2")]
LARGE = [("blocksworld", "blocks_6"), ("hanoi", "disks_8"), ("logistics", "c6_b4_d0")]


def _same(dom, states, path):
    by_static = {}
    for s in states:
        static = frozenset(a for a in s.atoms if a.pred in dom.static_predicates)
        by_static.setdefault(static, []).append(s)
    n = 0
    for group in by_static.values():
        env = dom.env(group[0], path)
        assert env.reset() == group[0]
        for s in group:
            want = dict(dom.successors(s))
            assert sorted(env.legal_in(s)) == sorted(want)
            for a, t in want.items():
                got, r, done = env.transition(s, a)
                assert got == t and r == pytest.approx(-0.1) and not done
                n += 1
    return n


@pytest.mark.parametrize("name,inst", SMALL)
def test_successors_match_rddl(tmp_path, name, inst):
    dom = DOMS[name]
    states = reachable(dom, inst)
    if name == "logistics":  # 9 destination assignments with the same dynamics
        states = random.Random(0).sample(states, 200)
    assert _same(dom, states, tmp_path / "i.rddl") > 100


@pytest.mark.parametrize("name,inst", LARGE)
def test_successors_match_rddl_large(tmp_path, name, inst):
    dom = DOMS[name]
    states = random.Random(1).sample(reachable(dom, inst), 40)
    assert _same(dom, states, tmp_path / "i.rddl") > 60


@pytest.mark.parametrize("inst,name,n", [
    ("blocks_4", "blocksworld", 125), ("blocks_5", "blocksworld", 866), ("disks_5", "hanoi", 243),
    ("c3_b2", "logistics", 9 * 90)])
def test_state_counts(inst, name, n):
    assert len(reachable(DOMS[name], inst)) == n


@pytest.mark.parametrize("name,inst", SMALL)
def test_plan_with_optimal_policies_reaches_goal(tmp_path, name, inst):
    dom = DOMS[name]
    rng = random.Random(0)
    planner = dom.planner()
    states = reachable(dom, inst)
    for _ in range(8):
        s = rng.choice(states)
        if name == "blocksworld":
            order = rng.sample(sorted(s.objects_of_type("block")), 4)
            atoms = [Atom("on", (order[i], order[i + 1])) for i in range(3)]
        elif name == "hanoi":
            atoms = [Atom("on-rod", (d, "r3")) for d in s.objects_of_type("disk")]
        else:
            atoms = [Atom("at", a.args) for a in s.atoms_with("dest")]
        if all(s.holds(a) for a in atoms):
            continue
        goal = frozenset(Literal(a) for a in atoms)
        env = dom.env(s, tmp_path / "g.rddl", goal=atoms, ends=True)
        s, done = env.reset(), False
        for _op in range(20):
            if done:
                break
            op = planner.plan(s, goal)[0]
            q = q_star(dom, inst, op)
            while not op.is_terminated(s, signature=dom.predicates):
                a = max(q[s], key=q[s].get)
                s, _r, done, _ = env.step(a)
        assert done and all(s.holds(a) for a in atoms)


def test_rule_list_solves_clear_on_more_blocks():
    import numpy as np

    from reprel.rddl import planning_features as pf

    train = pf.load("blocksworld", "clear", ["blocks_4"])
    phi, psi = pf.feature_list(train)
    f, g, (uncovered, _, unsafe) = pf.search(train, phi, psi, log=lambda s: None)
    assert uncovered == unsafe == 0
    test = pf.load("blocksworld", "clear", ["blocks_5"], lambda op: op.args == ("b1",))
    sets = pf.Concepts(test).all()
    x = pf.codes([phi[n] for n in f], [pf.state_feature(test, n, sets) for n in f],
                 train.n, test.n)
    b = pf.codes([train.row_name, *(psi[n] for n in g)],
                 [test.row_name, *(pf.action_feature(test, n, sets) for n in g)],
                 len(train.row_m), len(test.row_m))
    r = pf.zero_shot(train, test, x[0], b[0], x[1], b[1])
    assert np.all(r["success"] == 1) and np.all(r["optimal"] == 1)
