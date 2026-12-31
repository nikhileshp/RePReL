"""The environment of the original LESR agrees with ours, step by step."""

import json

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


@pytest.mark.parametrize("best, more", [(0.05, False), (0.06, True)])
def test_more_runs_only_if_run_0_learned(tmp_path, monkeypatch, best, more):
    monkeypatch.setattr(lo, "HOME", tmp_path)
    for it in range(lo.ROUNDS):
        d = tmp_path / "goldminer" / "run0" / f"round{it}"
        d.mkdir(parents=True)
        d.joinpath("scores.json").write_text(json.dumps(
            [{"finished": best if (it, j) == (1, 2) else 0.0} for j in range(lo.SAMPLES)]))
    assert lo.learned("goldminer") == more
    if not more:  # stops before any call
        monkeypatch.setattr(lo, "ask", lambda *_: pytest.fail("a call"))
        monkeypatch.setattr(lo, "theirs", lambda *_: pytest.fail("a call"))
        lo.search("goldminer", 1)


def test_every_start_has_an_action():
    assert [sum(len(i.starts) for i in le.training(d)) for d in DOMS] == [34, 678]
    assert all(i.starts and all(any(i.sim.successors(s)) for s in i.starts)
               for d in DOMS for i in (*le.training(d), *le.testing(d)))


@pytest.mark.parametrize("dom", DOMS)
def test_share_of_finished_training_episodes(dom):
    rng = np.random.default_rng(0)
    got = lo.on_training(dom, lambda _: rng.random(len(le.ACTIONS[dom])))
    assert 0 < got["finished"] < 1 and -41 < got["reward"] < 11


def test_noise_is_that_of_the_training():
    act = lo.noisy(lambda _: np.array([0.0, 1.0]), 0)
    x = np.array([act(None) for _ in range(4000)])
    assert x.max() <= 1 and abs(x[:, 0].std() - lo.NOISE) < .01 and abs(x[:, 0].mean()) < .01


BODY = ("import heapq\nfrom collections import deque\nimport numpy as np\n_BIG = 9.0\n\n\n"
        "def _near(s):\n    return min(abs(s[2] - s[4]), _BIG)\n\n\n"
        "def revise_state(s):\n    todo = deque([(0, 1)])\n    heapq.heapify(list(todo))\n"
        "    return np.concatenate((s, [_near(s)]))\n\n\n"
        "def intrinsic_reward(updated_s):\n    return -updated_s[-1]\n")


def test_the_code_block_is_taken_without_the_prose():
    text = (f"Idea first:\n```python\nx = 1\n```\n```python\n{BODY}```\n"
            "It will return 45\u201346 \u2212 good.")
    assert lo.cut(text) == BODY
    assert lo.runs("goldminer", lo.cut(text)) == len(le.lines("goldminer")) + 1


@pytest.mark.parametrize("bad", [
    "import os\n", "from os import path\n", "import numpy\n", "from numpy import load\n",
    "import collections\ncollections._sys\n", "from collections import _sys\n",
    "from math import *\n", "x = __name__\n", "x = __builtins__\n", "open('x')\n",
    "import functools\n", "from functools import wraps\n", "from typing import sys\n",
    "from typing import get_type_hints\n", "import warnings\n", "import bisect\n",
    "from functools import cache\nf = cache(abs)\nf.__wrapped__\n",
    "().__class__\n", "import numpy as np\nnp.load('x')\n", "getattr(1, 'x')\n"])
def test_what_stays_blocked(bad):
    with pytest.raises(ValueError):
        lo.screen(bad)


def test_harmless_names_may_be_imported():
    lo.screen("from functools import lru_cache, cache, reduce, partial\nfrom typing import List\n"
              "from bisect import bisect, bisect_left, bisect_right, insort\n"
              "@lru_cache(maxsize=8)\ndef f(x):\n    return x\n")
