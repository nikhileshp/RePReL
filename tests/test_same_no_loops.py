"""The feedback "no loops", with saved answers instead of the LLM."""

import json

import numpy as np
import pytest

from reprel.rddl import d2l_slack as ds
from reprel.rddl import prompt_ablation as pa
from reprel.rddl import same_d2l_slack as sd
from reprel.rddl import same_no_feedback as nf
from reprel.rddl import same_no_loops as nl


def line(to: list[list[int]]) -> ds.Problem:
    """States 0, 1, ... whose actions lead to the given states; -1 is the goal."""
    none = np.zeros((0, 0), np.int8)
    state = np.array([m for m, x in enumerate(to) for _ in x])
    return ds.Problem(len(to), state, np.array([t for x in to for t in x]), np.ones(len(to), int),
                      none, none, none, none, np.zeros(0, int))


def test_cycle_is_the_shortest_loop_of_the_policy():
    p = line([[1, 2], [2], [0, -1]])  # 0 -> 2 -> 0 is shorter than 0 -> 1 -> 2 -> 0
    assert nl.cycle(p, np.ones(5, bool), 0) == [1, 3]
    assert nl.cycle(p, np.array([1, 0, 1, 1, 0], bool), 0) == [0, 2, 3]
    assert nl.cycle(p, np.array([1, 0, 1, 0, 1], bool), 0) == []


def test_the_examples_are_loops_and_a_safe_candidate_has_none():
    sd.setup("goldminer")
    nl.data("goldminer", "get")
    seen = 0
    for h in nf.history("feedback", "goldminer", "get", 0):
        t = nl.judge("goldminer", "get", h["cand"])
        assert (t["bad"] == 0) == (t["lost"] == 0) == (not t["examples"])
        seen += len(t["examples"])
        for e in t["examples"]:
            assert len(e["states"]) == min(max(e["loop"], 1), nl.SHOWN)
            for s in e["states"]:
                assert s["action taken"] in s["optimal"] + s["not optimal"]
    assert seen


def test_the_new_prompt_replaces_goal_scores_and_examples(monkeypatch, tmp_path):
    monkeypatch.setattr(nl, "OUT", tmp_path)
    saved = nf.home("feedback", "craftworld") / "craftworld/go_to/through/run0"
    texts = []

    def ask(text, rd, name):
        texts.append(text)
        (rd / f"reply_{name}_a1.json").write_text("{}")
        return json.loads((saved / rd.name / f"answer_{name}.json").read_text())
    monkeypatch.setattr(pa, "ask", ask)
    out = nl.chain(("craftworld", "go_to", 0))
    assert out.endswith("ok"), out
    assert len(texts) == 2 and nl.calls() == 2
    for t in texts:
        assert "unsafe" not in t and "must be optimal" not in t and nl.GOAL in t
        assert "Loops and failures of candidate" in t
    assert texts[1].count("- r") == 8
    assert (tmp_path / "craftworld/go_to/through/run0/r3/no_loops_craftworld_go_to.json").exists()
    assert not (saved / "r1/no_loops_craftworld_go_to.json").exists()


def test_rank_puts_passing_candidates_first_and_errors_last():
    t = lambda bad, lost, n: {"test": {"bad": bad, "lost": lost, "abstract_states": n}}  # noqa: E731
    hs = [{"test": None}, t(1, .2, 3), t(0, 0, 9), t(5, .1, 90), t(0, 0, 4)]
    assert sorted(hs, key=nl.rank) == [hs[4], hs[2], hs[3], hs[1], hs[0]]


def test_a_loop_that_a_draw_can_leave_is_no_loop():
    p = line([[1, -1], [0], [3], [2], [2, 0]])  # 0 <-> 1 with a way out; 2 <-> 3 without; 4 may enter
    rows = nl.np.arange(len(p.to))
    ends = nl.reaches(p, rows, p.to[rows] == -1)
    assert ends.tolist() == [True, True, False, False, True]
    assert nl.reaches(p, rows, p.to[rows] == -2, ~ends).tolist() == [False, False, True, True, True]
