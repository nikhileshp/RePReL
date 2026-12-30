"""Taxi with fuel: the fast simulator equals RDDL, every method gets the same fuel facts, and a rule
that only knows distances is not enough."""

import random

import pytest

from reprel.rddl import grid_domains as gd
from reprel.rddl import grid_methods as gm
from reprel.rddl import grid_sim as gs
from reprel.rddl import same_facts as sf
from reprel.rddl import same_prompt as sp
from reprel.rddl import taxi_new_maps as tn
from reprel.rddl import taxifuel_model as tf

TO, HOME = "s['passengers'][P['P']]['at']", "s['station']"


@pytest.mark.parametrize("seed", range(3))
def test_a_random_walk_is_the_same_in_the_rddl_simulator(seed, tmp_path):
    pytest.importorskip("pyRDDLGym")
    rng = random.Random(seed)
    base = tf.layout(5, seed)
    s = start = tf.place(base, rng.choice(sorted(tf.home(base))), tf.TANK)
    sim, env = gs.SIMS["taxifuel"](s), gs.rddl_env("taxifuel", s, tmp_path / "i.rddl")
    assert env.reset() == s
    for _ in range(50):
        want = {str(a): t for a, t in sim.successors(s)}
        assert sorted(env.legal_in(s)) == sorted(want)
        for a, t in want.items():
            got, reward, end = env.transition(s, a)
            assert (got, end) == (t, tf.lost(t) or not tf.plan(t))
            assert reward == pytest.approx(gd.STEP_REWARD)
        rare = [t for a, t in want.items() if not a.startswith("move")]
        s = rng.choice(rare if rare and rng.random() < 0.7 else list(want.values()))
        if tf.lost(s) or not tf.plan(s):
            s = start


def test_one_tank_in_training_and_others_after_it():
    def tanks(name):
        return {tf.level(i.starts[0], "tank") for i in gd.TAXIFUEL.instances("pickup", name)}
    assert tanks("train") == {tf.TANK}
    for name in gd.TF_SETS:
        for i in gd.TAXIFUEL.instances("drop", name):
            far = tf.home(i.starts[0])
            goals = [gd.cell(a.args[1]) for p in ("at", "dest") for a in i.starts[0].atoms_with(p)
                     if a.args[0] != gd.AGENT]
            assert 2 * max(far[g] for g in goals) <= tf.level(i.starts[0], "tank")
    assert tf.TANK not in tanks("8x8") and len(tanks("8x8")) > 1


def rule(cond):
    """Go to the passenger if ``cond``, else to the station."""
    at = [f"dist(s, s['agent'], {x}).zero" for x in (TO, HOME)]
    way = [f"change(lambda t: dist(t, t['agent'], {x}), s, a)" for x in (TO, HOME)]
    return {"phi": [{"name": x, "code": f"def f(s, P):\n    return {x}"} for x in (cond, *at)],
            "psi": [{"name": x, "code": f"def g(s, P, a):\n    return {x}"} for x in (
                f"{way[0]} if {cond} else {way[1]}", "a.get('object') in (None, P['P'])")]}


@pytest.fixture
def shared():
    old = sp.gp.view, sp.gp.acts, sp.gp.compile_fn
    sp.use("through")
    yield
    sp.gp.view, sp.gp.acts, sp.gp.compile_fn = old


@pytest.fixture(scope="module")
def train():
    return gm.Train(gd.Env(gd.TAXIFUEL, "pickup", gd.TAXIFUEL.instances("pickup", "train")))


def test_only_the_drive_through_both_places_is_safe(shared, train):
    def unsafe(cond):
        return train.score(sp.gp.candidate_code(rule(cond)))[2]
    assert unsafe(f"enough(s, s['agent'], {TO}, {HOME})") == 0
    for cond in ("True", "s['fuel'] >= 5", "2 * s['fuel'] >= s['tank']",
                 f"enough(s, s['agent'], {TO})"):
        assert unsafe(cond) > 0


def test_enough_is_the_same_for_the_llm_and_d2l(shared, train):
    pytest.importorskip("dlplan")
    from reprel.rddl import same_run as sr

    dl = sr.DL(train, "through")
    at = "c_some(r_inverse(r_primitive(at,0,1)),c_primitive(p-P,0))"
    legs = [f"n_concept_distance({a},r_primitive(step,0,1),{b})" for a, b in (
        ("c_primitive(agent-at,0)", at), (at, "c_primitive(station,0)"))]
    f = dl.parser.parse_boolean(f"b_enough({';'.join(legs)})")
    assert f.compute_complexity() == 8 and str(sf.Enough.parse(dl, str(f))) == str(f)
    fuel = dl.parser.parse_numerical("n_fuel")
    seen = set()
    for m in range(0, train.n, 7):
        i, s = train.env.members[m]
        v, p = sp.view(train.env.dom, s), train.env.binding(m)["P"]
        x = dl.state(train.env, i, s)
        want = sp.enough(v, v["agent"], v["passengers"][p]["at"], v["station"])
        assert bool(f.evaluate(x, dl.cache)) == want and fuel.evaluate(x) == v["fuel"]
        seen.add(want)
    assert seen == {True, False}


def test_enough_takes_only_the_given_state(shared, train):
    v = sp.view(train.env.dom, train.env.members[0][1])
    for args in ((dict(v), v["agent"], v["station"]), (v, v["agent"])):
        with pytest.raises(TypeError):
            sp.enough(*args)


def test_the_larger_maps_of_plain_taxi():
    from reprel.domains.taxi_layouts import LAYOUTS
    for names, size, places in ((tn.PLACES, 10, 8), (tn.PEOPLE, 20, 4)):
        for n in names:
            assert (LAYOUTS[n].height, len(LAYOUTS[n].depots)) == (size, places)
    assert len(set(tn.LARGE)) == 60
