"""MiniGrid, Dungeon World, Office and CraftWorld in RDDL: the successor functions equal the RDDL
simulator (applicable actions and next states), and the original Python environments (every action
that changes something there is applicable here, with the same effect)."""

import random

import pytest

from reprel.rddl import grid_sim as gs

LAYOUTS = {
    "craftworld": [{"size": 4, "min_extra": 0, "max_extra": 1}, {"size": 6}],
    "minigrid": [{"size": 6, "num_distractors": 1}, {"size": 8, "num_distractors": 3}],
    "office": [{"random_items": True, "random_office": True, "plants_block": True}],
    "dungeon": [{"layout": "small", "dragons": 1, "skeletons": 1},
                {"layout": "large", "dragons": 1, "skeletons": 1, "wraiths": 1}],
}
CASES = [(n, k) for n, cs in LAYOUTS.items() for k in range(len(cs))]


def walk(name: str, k: int, seed: int, steps: int):
    """States of a random walk that prefers actions other than moves, in both forms."""
    if name == "minigrid":
        pytest.importorskip("minigrid")
    dom, s = gs.random_layout(name, seed, **LAYOUTS[name][k])
    if name == "dungeon" and seed % 2:  # an enemy is dead already: its key lies in its cell
        e = dom.enemies[0]
        s = s.with_atoms(add=[gs.Atom("dead", (e,)), gs.Atom("at", (f"key_{e}", dom.where(s, e)))],
                         remove=[a for p in ("at", "hp") for a in s.atoms_with(p)
                                 if a.args[0] == e])
    sim, rng, out = gs.SIMS[name](gs.convert(name, s)), random.Random(seed), []
    for _ in range(steps):
        out.append(s)
        acts = [a for a, _ in sim.successors(gs.convert(name, s))]
        rare = [a for a in acts if a.name not in ("move", "turn", "defend")]
        a = rng.choice(rare if rare and rng.random() < 0.6 else acts)
        s = dom.step(s, gs.python_step(name, a), None).next_state
        if name == "dungeon" and dom.hp_of(s, "agent") == 0:
            break
    return dom, sim, out


@pytest.mark.parametrize("name,k", CASES)
def test_same_as_the_python_environment(name, k):
    changed = set()
    for seed in range(6):
        dom, sim, states = walk(name, k, seed, 250)
        for s in states:
            mine = {gs.python_step(name, a): (a, t) for a, t in sim.successors(
                gs.convert(name, s))}
            for a in dom.actions:
                t = dom.step(s, a, None).next_state
                if a in mine:
                    assert gs.convert(name, t) == mine[a][1], (a, mine[a][0])
                    changed.add(mine[a][0].name)
                elif name == "dungeon" and a in gs.VEC[name]:
                    # turning to a wall or pillar is the one effect left out
                    assert gs.Atom("wall", (dom.where(s, "agent"), a)) in s.atoms
                elif name != "dungeon":
                    assert t == s
    want = {"craftworld": {"move", "pickup", "drop"}, "office": {"move"},
            "minigrid": {"turn", "move", "pickup", "drop", "toggle"},
            "dungeon": {"move", "attack", "pickup", "unlock", "defend"}}[name]
    assert changed == want


@pytest.mark.parametrize("name,k", CASES)
def test_same_as_the_rddl_simulator(tmp_path, name, k):
    pytest.importorskip("pyRDDLGym")
    n = 0
    for seed in range(2):
        _, sim, states = walk(name, k, seed, 300)
        states = [gs.convert(name, s) for s in states]
        env = gs.rddl_env(name, states[0], tmp_path / "i.rddl")
        assert env.reset() == states[0]
        rng = random.Random(seed)
        for s in rng.sample(states, min(12, len(states))):
            want = {str(a): t for a, t in sim.successors(s)}
            assert sorted(env.legal_in(s)) == sorted(want)
            for a, t in want.items():
                got, r, done = env.transition(s, a)
                assert got == t, a
                assert r == pytest.approx(sim.reward(next(x for x, _ in sim.successors(s)
                                                          if str(x) == a)))
                assert done == (name == "dungeon" and gs.Atom("hp", ("agent", "hp0")) in t.atoms)
                n += 1
    assert n > 40


def test_goldminer_same_as_the_rddl_simulator(tmp_path):
    pytest.importorskip("pyRDDLGym")
    from reprel.rddl import goldminer_model as gold

    done = {}
    for rows, cols, seed in ((3, 3, 0), (3, 4, 1), (4, 4, 2)):
        base, robot = gold.layout(rows, cols, seed)
        s = start = base.with_atoms(add=[gs.Atom("at", ("agent", gold.loc(robot)))])
        sim, rng = gs.SIMS["goldminer"](start), random.Random(seed)
        env = gs.rddl_env("goldminer", start, tmp_path / "i.rddl", ends=True)
        assert env.reset() == start
        for _ in range(60):
            after = dict((str(a), (a, t)) for a, t in sim.successors(s))
            assert sorted(env.legal_in(s)) == sorted(after)
            for name, (a, t) in after.items():
                got, r, end = env.transition(s, name)
                assert got == t, a
                assert r == pytest.approx(-0.1)
                assert end == (gold.held(t) == gold.GOLD)
                done[a.name, a.args[0] if a.name == "pickup" else None] = 1
            # prefer actions other than moves; start again when the gold is gone
            rare = [t for a, t in after.values() if a.name not in ("move", "putdown")]
            some = [t for _, t in after.values()]
            s = rng.choice(rare if rare and rng.random() < 0.7 else some)
            if gold.place(s, gold.GOLD) is None:
                s = start
    assert set(done) >= {("move", None), ("fire", None), ("detonate", None), ("putdown", None),
                         ("pickup", gold.LASER), ("pickup", gold.BOMB)}
