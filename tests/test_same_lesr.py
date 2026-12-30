"""LESR's feedback in our loop, with saved answers instead of the LLM."""

import json

import pytest

from reprel.rddl import prompt_ablation as pa
from reprel.rddl import same_d2l_slack as sd
from reprel.rddl import same_lesr as le
from reprel.rddl import same_no_feedback as nf
from reprel.rddl import same_no_loops as nl


def test_lipschitz_constant():
    near = lambda x: pytest.approx(x)  # noqa: E731
    assert le.lipschitz([0, 1, 3], [0., 2., 3.]) == near(2 / 1.01)  # and 1 / 2.01
    assert le.lipschitz([3, 0, 1], [3., 0., 2.]) == near(2 / 1.01)  # sorted by the feature
    assert le.lipschitz(["a", "b"], [1., 5.]) == near(4 / 1.01)
    assert le.lipschitz(["a", "a"], [1., 5.]) == near(400) == le.lipschitz([2, 2], [1., 5.])
    assert le.lipschitz([True, False, True], [1., 4., 1.5]) == near(50)  # the two equal values
    assert le.lipschitz([1], [3.]) == 0
    assert le.returns([0., 0., 1.]) == pytest.approx([.99 ** 2, .99, 1])


@pytest.mark.parametrize("dom,op", [("craftworld", "go_to"), ("taxi", "drop")])
def test_the_prompt_has_rewards_and_no_word_on_safety(monkeypatch, tmp_path, dom, op):
    monkeypatch.setattr(le, "OUT", tmp_path)
    saved, texts = nf.home("feedback", dom) / dom / op / "through/run0", []

    def ask(text, rd, name):
        texts.append(text)
        (rd / f"reply_{name}_a1.json").write_text("{}")
        return json.loads((saved / rd.name / f"answer_{name}.json").read_text())
    monkeypatch.setattr(pa, "ask", ask)
    out = le.chain((dom, op, 0))
    assert out.endswith("ok"), out
    assert len(texts) == 2 == le.calls()
    for t in texts:
        assert "unsafe" not in t and "must be optimal" not in t and le.GOAL in t
        assert "Lipschitz constants" in t and "reward per episode" in t
        assert '"optimal"' not in t
    assert "r2c" in texts[1] and "r2c" not in texts[0]


def test_reward_is_that_of_the_measures():
    """``same_measures`` runs the same policy; its training starts and seeds are the same."""
    sd.setup("craftworld")
    nl.data("craftworld", "go_to")
    saved = json.loads((nf.HOME / "measures/feedback/craftworld.json").read_text())
    h = next(h for h in nf.history("feedback", "craftworld", "go_to", 0) if nf.works(h))
    r = le.judge("craftworld", "go_to", h["cand"])
    k = f"0|go_to|r{h['round']}c{h['index']}"
    assert r["reward"] == pytest.approx(saved[k]["train"]["reward"], abs=1e-3)
    assert r["abstract_states"] == h["result"]["abstract_states"]
