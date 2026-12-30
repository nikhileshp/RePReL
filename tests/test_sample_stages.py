"""Training in three stages, with saved answers instead of the LLM."""

import json
import random
from pathlib import Path

import pytest

from reprel.rddl import grid_sampled as gs
from reprel.rddl import grid_task as gt
from reprel.rddl import same_prompt as sp
from reprel.rddl import sample_efficiency as se
from reprel.rddl import sample_llm as sl
from reprel.rddl import sample_stages as ss

SAVED = Path("results/studies/same_facts/proposals_v2")
KEPT = ("train_of", "growing", "ABSTRACTIONS", "ONE_SIZE")


@pytest.fixture
def asked(monkeypatch, tmp_path):
    """The prompts of a run; short collections in the place of the 100k budget."""
    out = []

    def answer(text, rd, tag):
        out.append(text)
        dom, op = tag.split("_", 1)
        return json.loads((SAVED / dom / op / "through/run0" / rd.name / f"answer_{tag}.json"
                           ).read_text())

    for k in KEPT:
        monkeypatch.setattr(sp, k, getattr(sp, k))
    monkeypatch.setattr(se, "OUT", tmp_path)
    monkeypatch.setattr(ss, "SHARE", 0.1)
    monkeypatch.setattr(sp.pa, "ask", answer)
    return out


@pytest.mark.parametrize("name", se.NAMES)
def test_a_run_asks_once_per_stage_on_the_maps_so_far(name, asked, monkeypatch):
    monkeypatch.setattr(ss, "met_new", lambda *a: True)  # so that every stage asks
    ops = gt.OPS[name]
    res = ss.run(name, 100_000, 0)
    assert res["steps"] == 30_000
    assert res["calls"] == len(asked) == 3 * len(ops)
    d, size = ss.home(name, 100_000, 0), {"goldminer": "4x4", "craftworld": "6x6"}[name]
    for op in ops:
        texts = {k: (d / f"stage{k}" / op / f"r{k}" / f"prompt_{name}_{op}.txt").read_text()
                 for k in (1, 2, 3)}
        for k, text in texts.items():
            line = next(x for x in text.split("\n") if x.startswith("Training data:"))
            assert (size in line) == (k == 3)
            assert ("Earlier candidates" in text) == (k > 1)
            assert (sl.OTHER_TASK in text) == (name == "craftworld")
        assert "smaller training maps" not in texts[1]
        rounds = {f.parent.name for f in (d / "stage3" / op).glob("r*/scores_*")}
        assert rounds == {"r1", "r2", "r3"}
    assert res["stages"][1]["operators"][ops[0]]["first_values"]["abstract"] > 0
    # the same run again: no new call, the same result, the same choice
    n, before = len(asked), {k: v for k, v in res.items() if k != "seconds"}
    again = ss.run(name, 100_000, 0)
    assert len(asked) == n and before == {k: v for k, v in again.items() if k != "seconds"}
    out = ss.pick(name, 100_000, 0)
    assert out["steps"] <= 10_000 and set(out["operators"]) == set(ops)


def test_a_changed_prompt_stops_the_run(asked):
    ss.run("goldminer", 100_000, 0)
    f = next(ss.home("goldminer", 100_000, 0).glob("stage1/get/r1/prompt_*"))
    f.write_text("another prompt")
    with pytest.raises(ValueError, match="the prompt changed"):
        ss.run("goldminer", 100_000, 0)


def test_the_first_values(asked):
    """Abstract Q-values where the abstract state is known and safe, optimistic elsewhere."""
    sl.use(100_000, 0, False)
    c = ss.Staged("goldminer")
    c.act(20_000, random.Random(0), ss.stages(c.task)[0])
    env, seen = c.task.envs["get"], c.seen["get"]
    t = gs.train(env, seen, se.kept(env, seen)[0], c.starts["get"])
    one = {"phi": [{"name": "x", "code": "def f(s, P):\n    return 0"}], "psi": []}
    s = ss.Start(t, one)  # one abstract state for everything: unsafe
    assert set(s(t.env, 0)) == {gs.Q0} and s.used["unsafe"] == 1
    s.safe = {next(iter(s.known))}
    v = s(t.env, 0)
    assert v == [s.v.q0[p] for p in s.v.pairs(t.env, 0)] and max(v) < gs.Q0
    s.known = set()
    assert set(s(t.env, 0)) == {gs.Q0} and s.used["new"] == 1


def test_a_safe_candidate_without_new_states_ends_the_calls(asked, monkeypatch):
    real = sp.score
    monkeypatch.setattr(ss, "met_new", lambda *a: False)
    monkeypatch.setattr(sp, "score", lambda *a: r if "error" in (r := real(*a)) else r | {
        "unsafe": 0, "examples": []})
    res = ss.run("goldminer", 100_000, 0)
    assert res["calls"] == len(asked) == len(gt.OPS["goldminer"])


def test_the_stages_split_the_training_maps():
    for name in se.NAMES:
        task = gt.Task(name, "train", se.training_maps(name))
        parts = ss.stages(task)
        assert sorted(sum(parts, [])) == list(range(len(task.layouts)))
        first, last = (max(ss.cells(task, k) for k in parts[i]) for i in (0, -1))
        assert first < last
        everything = list(range(len(task.layouts)))
        assert ss.data_text(name, task, everything) == sp.gp.TEXT[name][2]
        print(ss.data_text(name, task, parts[0]), ss.data_text(name, task, parts[0] + parts[1]))
