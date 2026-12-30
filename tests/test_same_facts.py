"""The shared facts of the LLM, D2L and GRL: walls are never crossed, and the two distances differ
only in obstacles."""

import pytest

from reprel.rddl import grid_domains as gd
from reprel.rddl import same_facts as sf

DOMAINS = [("minigrid", "reach"), ("dungeon", "attack_enemy"), ("office", "pickup"),
           ("craftworld", "pick"), ("goldminer", "get")]


def steps(dom, s, version):
    shut = sf.blocked(dom.name, s) - {gd.where(s)[gd.AGENT]}
    return {(c, n) for _, c, n in sf.neighbors(dom, s) if version == "through" or c not in shut}


@pytest.mark.parametrize(("name", "op"), DOMAINS)
def test_moves_follow_the_facts(name, op):
    if name == "minigrid":
        pytest.importorskip("minigrid")
    dom = gd.grid(name)
    differs = False
    for inst in dom.instances(op, "train")[:4]:
        for s in inst.starts[:40]:
            me = gd.where(s)[gd.AGENT]
            near = {n for _, c, n in sf.neighbors(dom, s) if c == me}
            shut = sf.blocked(name, s)
            to = {gd.cell(a.args[0]) for a, t in inst.sim.successors(s)
                  if a.name == "move" and gd.where(t).get(gd.AGENT) != me}
            assert to <= near - shut
            if name not in ("minigrid", "dungeon"):  # there the agent has to face the cell first
                assert to == near - shut
            assert steps(dom, s, "around") <= steps(dom, s, "through")
            differs |= steps(dom, s, "around") != steps(dom, s, "through")
    assert differs == (name != "office")


@pytest.mark.parametrize(("name", "op"), DOMAINS)
def test_every_object_can_be_reached(name, op):
    if name == "minigrid":
        pytest.importorskip("minigrid")
    dom = gd.grid(name)
    for layout in ("train", *dom.tests):
        for inst in dom.instances(op, layout):
            s = inst.starts[0]
            near = {}
            for _, c, n in sf.neighbors(dom, s):
                near.setdefault(c, []).append(n)
            seen = todo = [gd.where(s)[gd.AGENT]]
            for c in todo:
                todo += [n for n in near.get(c, []) if n not in seen]
            assert set(gd.where(s).values()) <= set(seen)


@pytest.mark.parametrize("version", sf.VERSIONS)
def test_one_distance_is_the_same_for_the_llm_and_d2l_in_box_world(version):
    from reprel.rddl import bw_eval
    if not (bw_eval.OUT / "models/train/model.pkl").exists():
        pytest.skip("needs bw_exact --set train")
    pytest.importorskip("dlplan")
    from reprel.rddl import same_exact as se
    from reprel.rddl import same_run as sr

    se.use(version)
    train = se.training("boxworld", "unlock")
    rule = {"phi": [{"name": "at", "code": "def f(s, P):\n    return dist(s, s['agent'], "
                     "s['locks'][P]['at']).zero"}],
            "psi": [{"name": "d", "code": "def g(s, P, a):\n    return change(lambda t: dist("
                     "t, t['agent'], t['locks'][P]['at']), s, a)"}]}
    feature = ("n_concept_distance(c_primitive(agent-at,0),r_primitive(step,0,1),"
               "c_some(r_inverse(r_primitive(at,0,1)),c_primitive(p-L,0)))")
    assert train.score(se.llm_code("boxworld", rule)) == train.score(
        sr.d2l_code(train, version, [feature]))
