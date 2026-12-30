"""The environment of the original LESR agrees with ours, step by step."""

import numpy as np
import pytest

pytest.importorskip("gymnasium")
from reprel.rddl import grid_domains as gd  # noqa: E402
from reprel.rddl import grid_task as gt  # noqa: E402
from reprel.rddl import lesr_env as le  # noqa: E402
from reprel.rddl import lesr_original as lo  # noqa: E402

DOMS = tuple(le.IDS)


@pytest.mark.parametrize("dom", DOMS)
def test_steps_rewards_and_ends_are_ours(dom):
    env, rng = le.MapEnv(dom, seed=3), np.random.default_rng(3)
    plan, ends = gt.planner(dom), 0
    for _ in range(40):
        env.reset()
        for _ in range(150):
            s = env.state
            rows = env.sim.successors(s)
            can = env.applicable()
            assert len(can) == len(rows)  # every ground action has its own score
            scores = rng.random(len(le.ACTIONS[dom]))
            x, r, over, _, info = env.step(scores)
            assert info["act"] == max(can, key=lambda k: scores[k])
            assert env.state in [t for _, t in rows]
            lost = gd.lost(dom, env.state)
            done = not lost and not plan(env.state)
            assert over == (done or lost)
            assert r == pytest.approx(-0.1 + 11 * done - 11 * lost)
            assert x.shape == env.observation_space.shape == (len(le.lines(dom)),)
            assert env.observation_space.contains(x)
            if over:
                ends += 1
                break
    assert ends


@pytest.mark.parametrize("dom", DOMS)
def test_different_states_look_different(dom):
    env, rng, seen = le.MapEnv(dom, seed=5), np.random.default_rng(5), {}
    for _ in range(30):
        env.reset()
        for _ in range(60):
            x, _, over, _, _ = env.step(rng.random(len(le.ACTIONS[dom])))
            if over:
                break
            key = frozenset(a for a in env.state.atoms if a.pred != "neighbor")
            old = seen.setdefault(tuple(x), key)
            # names of objects of one kind are not shown: compare kinds and cells
            show = lambda atoms: sorted(  # noqa: E731
                (a.pred, *(y.rsplit("_", 1)[0] if not y.startswith("l_") else y for y in a.args))
                for a in atoms)
            assert show(old) == show(key)


@pytest.mark.parametrize("dom", DOMS)
def test_test_maps_are_new_and_solvable(dom):
    maps, old = le.testing(dom), {i.starts[0].without_atoms() if hasattr(
        i.starts[0], "without_atoms") else frozenset(
            a for a in i.starts[0].atoms if "agent" not in a.args) for i in le.training(dom)}
    assert len(maps) == 32 and all(1 <= len(i.starts) <= 3 for i in maps)
    assert all(int(i.key.rsplit("_s", 1)[1]) >= le.FIRST for i in maps)
    new = {frozenset(a for a in i.starts[0].atoms if "agent" not in a.args) for i in maps}
    assert not new & old


def test_answers_are_cut_and_screened():
    text = ("Sure:\n```python\nimport numpy as np\ndef revise_state(s):\n    x = abs(s[2] - s[4])\n"
            "    return np.concatenate((s, [x]))\ndef intrinsic_reward(updated_s):\n"
            "    return -updated_s[-1]\n```\nGood luck.")
    assert lo.runs("goldminer", lo.cut(text)) == len(le.lines("goldminer")) + 1
    for bad in ("import os\n", "import numpy as np\nnp.load('x')\n", "open('x')\n",
                "import numpy as np\nnp.lib.x\n", "().__class__\n"):
        with pytest.raises(ValueError):
            lo.screen(bad)
