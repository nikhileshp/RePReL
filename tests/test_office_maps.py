"""Office maps: the rules of the original map, and moves against plants."""

import pytest

from reprel.domains import office as of
from reprel.rddl import grid_domains as gd
from reprel.rddl import grid_sim as gs
from reprel.rddl import office_maps as om


@pytest.mark.parametrize("rooms", [(2, 2), (4, 3), (7, 6)])
def test_every_free_cell_can_be_reached(rooms):
    for seed in range(20):
        s = om.layout(rooms, gd.OF_ITEMS[6], seed)
        sim = gs.SIMS["office"](gs.convert("office", s))
        assert len(sim.plants) == rooms[0] * rooms[1] // 2
        assert not sim.plants & {gd.cell(a.args[1]) for a in s.atoms_with("at")}
        seen = todo = [next(iter(sorted(sim.cells - sim.plants)))]
        for c in todo:
            todo += [n for _, n in sim.next[c] if n not in sim.plants and n not in seen]
        assert set(seen) == sim.cells - sim.plants


def test_the_original_map_follows_the_rules():
    doors = sum(1 for (x, y), (u, v) in of.blocked_pairs() if (x, y) < (u, v)
                if (y if x != u else x) % 3 == 1)
    assert 17 - doors == 12  # a wall without a door also has its middle blocked
    assert len(of.PLANTS) == 6 and all(x % 3 == y % 3 == 1 for x, y in of.PLANTS)


def test_a_move_against_a_plant_is_prevented_and_penalized():
    inst = gd.grid("office").instances("pickup", "train")[0]
    env, n = gd.Env(gd.grid("office"), "pickup", [inst]), 0
    env.explore()
    q = iter(gd.solve(env))
    for m in range(len(env.members)):
        qs = [next(q) for _ in env.rows(m)]
        for r, (a, j, t) in enumerate(env.rows(m)):
            if gd.cell(a.args[0]) in inst.sim.plants:
                n += 1
                assert (j, t, env.reward(m, r)) == (m, env.members[m][1], pytest.approx(-1.1))
                assert qs[r] < max(qs) - 1
            else:
                assert env.reward(m, r) == pytest.approx(-0.1) and t != env.members[m][1]
    assert n
