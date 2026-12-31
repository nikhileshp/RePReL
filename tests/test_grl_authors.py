"""GRL with the authors' code: our faster encoding and our loop against theirs. Needs GHN."""

import os
import random
import re
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
if not os.environ.get("GHN"):
    pytest.skip("set GHN to a clone of the authors' code", allow_module_level=True)

import torch  # noqa: E402

from reprel.rddl import grid_domains as gd  # noqa: E402
from reprel.rddl import grl_authors as g  # noqa: E402

NAME = "goldminer"


@pytest.fixture(scope="module")
def setup(tmp_path_factory):  # noqa: ANN001, ANN201
    return g.Setup(NAME, "task", "through", tmp_path_factory.mktemp("grl"), 20_000)


@pytest.fixture(scope="module")
def features(setup):  # noqa: ANN001, ANN201
    f = g.feature_file(NAME, "task", "through")
    assert f.exists()
    return f


@pytest.mark.parametrize("set_name", ["train", "6x6", "8x8"])
def test_encoding(setup, features, set_name):  # noqa: ANN001, ANN201
    ours = g.network(setup, features, 0)
    theirs = g.network(setup, features, 0, g.A.dl.DescriptionLogicMLP)
    env = g.Whole(NAME, set_name, gd.gm_resets("train") if set_name == "train" else None)
    p, m, rng = g.Problem(setup, env, 0), env.enter(0, env.layouts[0][0])[1], random.Random(1)
    for k in range(200):
        if k % 20 == 0:
            for a in p.rows(m):
                x, y = (r.get_abstraction().encode_nn_input(
                    r.q_nn.nn_input_call_set, action=a,
                    abstract_state=r.get_abstraction().create_abstract_state(p, p.state(m)))
                    for r in (ours, theirs))
                for part in ours.q_nn.nn_inputs:
                    assert x.decode(part).tolist() == y.decode(part).tolist()
        j = rng.choice(env.rows(m))[1]
        m = j if j >= 0 else env.enter(0, rng.choice(env.layouts[0]))[1]


def test_loop(setup, features, monkeypatch):  # noqa: ANN001, ANN201
    """Equal seeds give the table and the network of ``qlearn_with_episode_limit``."""
    config = {**g.CONFIG, "num_episodes": 50, "timesteps_per_episode": 60}
    env = g.Whole(NAME, "train", gd.gm_resets("train"))
    walk = g.Walk(setup, env, 0, [env.enter(0, s)[1] for s in env.layouts[0]])
    step, acts = walk.apply_action, walk.get_applicable_actions

    def apply_action(a, s):  # noqa: ANN001, ANN202
        if s.end is not None:  # lost: the agent can only wait
            return s, -1.0, False
        _, j, t = env.rows(s.m)[walk.rows(s.m).index(a)]
        if j == g.gd.FAILURE:
            return walk.lost(env.members[s.m][0], t), -1.0, False
        t, _, done = step(a, s)
        return t, -1.0, done

    monkeypatch.setattr(walk, "apply_action", apply_action)
    monkeypatch.setattr(walk, "get_applicable_actions",
                        lambda s: [walk.nop()] if s.end is not None else acts(s))
    ran = g.network(setup, features, 3)
    td = g.A.TD(None, config)
    td.q_table = {}
    monkeypatch.setattr(sys.modules[type(td).__module__].problem_instance, "create_problem",
                        lambda *_: walk)
    log = SimpleNamespace(add_data=lambda *_: None)
    random.seed(5)
    torch.manual_seed(9)
    td.qlearn_with_episode_limit(setup.domain, setup.domain, ran, ran, None, log, log)

    env2 = g.Whole(NAME, "train", gd.gm_resets("train"))
    for s in env2.layouts[0]:
        env2.enter(0, s)
    mine = g.Learner(setup, g.network(setup, features, 3), env2, config)
    choice = random.choice  # their loop does not draw a layout
    monkeypatch.setattr(g.random, "choice", lambda x: 0 if x == [0] else choice(x))
    random.seed(5)
    choice(env2.layouts[0])  # their loop asks once more for the initial state
    torch.manual_seed(9)
    g.episodes(env2, {"task": mine}, [0], 60, count=50)
    tables = [{(s.m, s.end, str(a)): v for (s, a), v in t.items()}
              for t in (td.q_table, mine.td.q_table)]
    assert len(tables[0]) > 500
    assert any(end is not None for _, end, _ in tables[0])
    assert tables[0] == tables[1]
    for x, y in zip(ran.q_nn._model.parameters(), mine.ran.q_nn._model.parameters(), strict=True):
        assert torch.equal(x, y)


def test_training_maps():
    """CraftWorld's two operators use one key for different maps; none may be lost."""
    assert len(g.training_task("craftworld", "whole").layouts) == 39
    assert len(g.training_task("minigrid", "whole").layouts) == 33


def test_shrunk_states_are_the_same() -> None:
    """``shrink`` frees memory and changes neither the states nor what they lead to."""
    a, b = (g.gt.Task("goldminer", "8x8 new") for _ in range(2))
    for t in (a, b):
        node = t.enter(0, t.layouts[0][0])
        env, n = t.envs[node[0]], 0
        while n < min(200, len(env.members)):
            env.rows(n)
            n += 1
        if t is a:
            g.shrink(t)
    x, y = a.envs[node[0]], b.envs[node[0]]
    assert any(type(s) is g.Small for _, s in x.members)
    assert x.members == y.members
    assert [hash(s) for _, s in x.members] == [hash(s) for _, s in y.members]
    assert all(x._add(i, s) == m for m, (i, s) in enumerate(y.members))
    assert [x.rows(m) for m in range(len(y.members))] == [y.rows(m) for m in range(len(y.members))]


@pytest.mark.parametrize("mode", ["whole", "operators"])
def test_saved_learning_continues(mode: str, tmp_path) -> None:  # noqa: ANN001
    """After ``load_state`` the tables, memories, networks and greedy actions are the saved ones."""
    name, set_name = "goldminer", "8x8 new"

    def new() -> tuple:
        test = g.source(name).test(mode, set_name)
        test.enter(0, test.layouts[0][0])  # as the starts of the scoring
        setups = {o: g.Setup(name, o, "through", tmp_path / o) for o in g.ops(name, mode)}
        return test, {o: g.Learner(s, g.network(s, g.feature_file(name, o, "through"), 0),
                                   test.envs[o], g.CONFIG) for o, s in setups.items()}

    def table(x) -> dict:  # noqa: ANN001
        return {(s.end or x.problem.env.members[s.m], str(a)): q
                for (s, a), q in x.td.q_table.items()}

    a, x = new()
    random.seed(0)
    g.episodes(a, x, list(range(len(a.layouts))), g.source(name).limit, steps=600)
    g.save_state(tmp_path / "s.pkl", 600, a, x)
    after = random.random()
    b, y = new()
    assert g.load_state(tmp_path / "s.pkl", b, y) == 600
    assert random.random() == after
    for o in x:
        assert table(x[o]) == table(y[o])
        assert [(s.i, str(c), *z) for s, c, _, *z in x[o].td._replay_memory] == [
            (s.i, str(c), *z) for s, c, _, *z in y[o].td._replay_memory]
        for (s, _), (t, _) in zip(x[o].td.q_table, y[o].td.q_table, strict=True):
            if s.end is not None:
                assert s.end == t.end
                continue
            old, now = (e.problem.rows(m.m) for e, m in ((x[o], s), (y[o], t)))
            assert {str(old[r]) for r in x[o].best(a.envs[o], s.m)} == {
                str(now[r]) for r in y[o].best(b.envs[o], t.m)}
    g.episodes(b, y, list(range(len(b.layouts))), g.source(name).limit, steps=100)


def test_office_plant_costs_eleven_steps() -> None:
    t = g.training_task("office", "whole")
    assert len(t.layouts) == 12
    got = set()
    for k in range(len(t.layouts)):
        for s in t.layouts[k][:5]:
            m = t.enter(k, s)[1]
            for r, (_, j, _) in enumerate(t.rows(m)):
                got.add((j == m, g.reward(j, t.reward(m, r))))
    assert got == {(False, -1.0), (True, -11.0)}


def test_groups_of_the_final_test_maps() -> None:
    """Four groups of 8 cover the 32 fresh maps once; other sets are learned as a whole."""
    parts = [g.group("10x10 fresh", 32, seed) for seed in range(4)]
    assert sorted(sum(parts, [])) == list(range(32))
    assert all(len(p) == 8 for p in parts)
    names = list(dict.fromkeys(  # the maps in the order of ``grid_task.Task``, by their seeds
        re.match(r".*_s\d+", x.key)[0] for x in g.gd.du_instances("attack_enemy", "large room fresh")))
    seeds = [int(x.rsplit("_s", 1)[1]) for x in names]
    assert len(seeds) == 96
    for part in range(4):
        assert g.group("large room fresh", 96, part) == [
            k for k, s in enumerate(seeds) if (s - min(seeds)) // 8 == part]
    assert g.group("10x10 new", 8, 3) == list(range(8))
    with pytest.raises(ValueError, match="no group"):
        g.group("10x10 fresh", 32, 4)


def test_starts_stay_after_shrinking(monkeypatch) -> None:  # noqa: ANN001
    """The members that the scored starts name are the same states after long learning."""
    monkeypatch.setattr(g, "KEEP", 50)
    test = g.source("goldminer").test("operators", "8x8 new")
    starts = [(k, s, test.enter(k, s)) for k, s, _ in g.gt.saved_starts("goldminer", "8x8 new")]
    chance = dict.fromkeys(test.envs, g.Chance)
    before = g.both_limits(test, chance, [(n, 20) for *_, n in starts], 0)
    node = starts[0][2]
    rng = random.Random(0)
    for t in range(3000):
        node = test.step(node, rng.randrange(len(test.envs[node[0]].rows(node[1]))))[1]
        if node in (g.gt.DONE, g.gt.FAILED):
            node = rng.choice(starts)[2]
        if t % 500 == 0:
            g.shrink(test)
    for k, s, (op, m) in starts:
        assert test.envs[op].members[m][1] == s
        assert test.enter(k, s) == (op, m)
    assert g.both_limits(test, chance, [(n, 20) for *_, n in starts], 0) == before
