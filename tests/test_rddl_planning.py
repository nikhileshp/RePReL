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


_F = """def f(s, P):
    up = {v: k for k, v in s["below"].items()}
    n, x = 0, P["X"]
    while x in up:
        n, x = n + 1, up[x]
    return (min(n, 2), s["holding"] is not None, P["Y"] in s["clear"])"""
_H = """def f(s, P):
    small = [d for d in s["rod"] if s["size"][d] < s["size"][P["D"]]]
    return (sum(s["rod"][d] == P["R"] for d in small), len(small) % 2)"""
_L = """def f(s, P):
    return (s["truck"] == s["dest"][P["B"]], s["loaded"] == P["B"])"""
_SWAPS = {
    "deliver": [("truck", "marker"), ("loaded", "linked"), ("dest", "target"), ('"B"', '"T"')],
    "put_on": [("below", "link"), ("holding", "port"), ("clear", "open")],
    "move_disk": [("rod", "site"), ("size", "rank"), ('P["D"]', 'P["T"]'), ('P["R"]', 'P["Q"]')],
}


@pytest.mark.parametrize(("dom", "op", "code", "inst"), [
    ("blocksworld", "put_on", _F, "blocks_4"), ("hanoi", "move_disk", _H, "disks_4"),
    ("logistics", "deliver", _L, "c3_b2")])
def test_disguised_run_is_the_same_problem(dom, op, code, inst, tmp_path):
    import json
    import re

    from reprel.rddl import planning_features as pf
    from reprel.rddl import planning_propose as pp

    data = pf.load(dom, op, [inst])
    hidden = code
    for a, b in _SWAPS[op]:
        hidden = hidden.replace(a, b)
    cand = {"phi": [{"name": "x", "code": code}], "psi": []}
    cand_h = {"phi": [{"name": "x", "code": hidden}], "psi": []}
    named, masked = pp.score(data, cand), pp.score(data, cand_h, True)
    assert "error" not in named and named["unsafe"]
    assert {k: v for k, v in named.items() if k != "examples"} == \
        {k: v for k, v in masked.items() if k != "examples"}
    assert pp.rename(dom, [e["states"] for e in named["examples"]]) == \
        [e["states"] for e in masked["examples"]]

    (tmp_path / "disguised").touch()
    (tmp_path / "r1").mkdir()
    (tmp_path / "r1" / f"answer_{op}.json").write_text(json.dumps({"candidates": [cand_h]}))
    (tmp_path / "r1" / f"scores_{op}.json").write_text(json.dumps([masked]))
    text = pp.prompt_text(dom, op, tmp_path, 4).replace("stops holding before", "")
    assert "Failures of the best" in text
    assert not re.search(r"block|table|hold|held|clear|stack|pick|put_?(on|down)|\bbelow|\barm\b"
                         r"|truck|\bbox|cit(y|ies)|driv|dock|\bload|unload|deliver|logistic"
                         r"|hanoi|tower|disk|\brod|smaller|\btop\b|\bmove\(|\b[bcd]\d", text, re.I)


def test_rollouts_fewest_steps_and_random_baseline():
    """Exact Q* reaches every goal in the fewest steps; equal values (random moves) do not, and
    ``optimal`` <= ``twice`` <= ``success``."""
    import numpy as np

    from reprel.rddl import planning_features as pf

    data = pf.load("blocksworld", "put_on", ["blocks_4"])
    best = pf.rollouts(data, data.row_q)
    assert all(best[k].mean() == 1 for k in ("success", "twice", "optimal"))
    rand = pf.rollouts(data, np.zeros(len(data.row_m)))
    assert rand["optimal"].mean() < rand["twice"].mean() < rand["success"].mean()


def test_grl_network_fits_a_simple_target():
    import numpy as np

    from reprel.rddl.planning_grl import MLP

    rng = np.random.default_rng(0)
    x = rng.integers(0, 2, (512, 4)).astype(np.float32)
    y = x[:, 0] - x[:, 1] * x[:, 2]
    net = MLP(4, rng)
    before = np.mean((net.predict(x) - y) ** 2)
    for _ in range(3):
        net.fit(x, y, rng)
    assert np.mean((net.predict(x) - y) ** 2) < 0.05 < before


def test_d2l_finds_a_safe_abstraction_of_clear():
    pytest.importorskip("dlplan")
    from reprel.rddl import planning_d2l as d2

    train, _ = d2.load("blocksworld", "clear")
    values = d2.Values(train, d2.generate(train, 5))
    cols = d2.greedy(train, values, log=lambda *_: None)
    assert d2._score(train, values, cols)[2] == 0


@pytest.mark.parametrize("name,op_name,inst", [
    ("blocksworld", "put_on", "blocks_4"), ("hanoi", "move_disk", "disks_3"),
    ("logistics", "load", "c3_b2"), ("logistics", "deliver", "c3_b2")])
def test_few_shot_episodes_start_where_a_plan_reaches_the_operator(name, op_name, inst):
    from reprel.rddl import planning_starts as ps
    from reprel.rddl.planning_features import load

    data = load(name, op_name, [inst])
    starts = ps.starts(data, problems=50)
    assert 0 < len(set(starts.tolist())) < data.n
    states = reachable(DOMS[name], inst)
    for m in starts:
        op, _, i = data.members[m]
        assert op.precondition_holds(states[i], signature=DOMS[name].predicates)
    if name == "logistics":  # the truck is empty when load starts and holds B when deliver starts
        held = {bool(states[data.members[m][2]].atoms_with("in")) for m in starts}
        assert held == {op_name == "deliver"}
