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
