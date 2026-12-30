"""The baseline in which the LLM writes the policy, with written policies instead of the LLM."""

import json

import numpy as np
import pytest

from reprel.rddl import grid_task as gt
from reprel.rddl import prompt_ablation as pa
from reprel.rddl import same_d2l_slack as sd
from reprel.rddl import same_exact as se
from reprel.rddl import same_no_feedback as nf
from reprel.rddl import same_no_loops as nl
from reprel.rddl import same_policy as po

GOOD = """def policy(s, P, actions):
    t = s['object'][P['P']]['at']
    return [a for a in actions if a['name'] == 'move'
            and change(lambda u: dist(u, u['agent'], t), s, a) == 'down']"""
ANY = "def policy(s, P, actions):\n    return actions"
NONE = "def policy(s, P, actions):\n    return []"
OTHER = "def policy(s, P, actions):\n    return [{'name': 'fly'}]"


@pytest.mark.parametrize("dom", list(nf.OPS))
def test_the_prompts_have_no_word_on_abstractions(dom):
    sd.setup(dom)
    for op in nf.OPS[dom]:
        text = po.first_prompt(dom, op)
        assert "policy(s, P, actions)" in text and "must NOT name" in text and po.GOAL in text


def test_results_on_the_training_maps():
    sd.setup("craftworld")
    nl.data("craftworld", "go_to")
    r = {k: po.judge("craftworld", "go_to", {"code": c})
         for k, c in (("good", GOOD), ("any", ANY), ("none", NONE), ("other", OTHER))}
    assert "not in 'actions'" in r["other"]["error"]
    assert r["none"]["lost"] == 1 and r["none"]["reached"] == 0
    assert {e["kind"] for e in r["none"]["examples"]} == {"no action"}
    assert r["any"]["reward"] < r["good"]["reward"]
    text = json.dumps([x.get("examples") for x in r.values()], default=str)
    assert "optimal" not in text and "action taken" in text
    assert "error" in po.judge("craftworld", "go_to", {"code": "import os"})


def test_what_the_code_sees_is_what_the_features_see():
    """Every action that a saved action feature marks, picked by the same code as a policy."""
    for dom, op in (("goldminer", "get"), ("taxi", "drop")):
        sd.setup(dom)
        train, _ = nl.data(dom, op)
        h = next(h for h in nf.history("feedback", dom, op, 0) if nf.works(h)
                 and h["cand"].get("psi"))
        code = se.llm_code(dom, h["cand"]) if dom in se.OPS else po.sp.gp.candidate_code(h["cand"])
        for m in range(0, train.n, max(1, train.n // 40)):
            s, p, acts = po.given(dom, train.env, m)
            x = [repr((a["name"], *(po.sp.compile_fn(y["code"])(s, p, a)
                                    for y in h["cand"]["psi"]))) for a in acts]
            assert x == list(code(train.env, m)[1])


def test_three_rounds(monkeypatch, tmp_path):
    monkeypatch.setattr(po, "OUT", tmp_path)
    texts = []

    def run(cmd, input, **_):  # noqa: A002, ANN001, ANN202
        texts.append(input)
        ans = {"candidates": [{"idea": i, "code": c} for i, c in (
            ("closer", GOOD), ("any", ANY), ("none", NONE), ("loop", "while True: pass"))]}

        class P:
            stdout, stderr = json.dumps({"result": "```json\n" + json.dumps(ans) + "\n```"}), ""
        return P
    monkeypatch.setattr(pa.subprocess, "run", run)
    out = po.chain(("craftworld", "go_to", 0))
    assert out.endswith("ok"), out
    assert len(texts) == 3 == po.calls()
    assert "Earlier policies" not in texts[0] and "ERROR ValueError" in texts[1]
    assert GOOD in texts[1] and "optimal" not in texts[1]


def test_a_policy_on_the_whole_task(monkeypatch, tmp_path):
    """The agents that ``grid_task`` runs: random moves solve some, none solve nothing."""
    monkeypatch.setattr(po, "HOME", tmp_path)
    t = "10x10 new"
    sd.setup("craftworld")
    po.CASES["starts"] = {t: gt.saved_starts("craftworld", t)[:4]}
    ops = nf.OPS["craftworld"]
    got = [po._grid(("craftworld", "x", dict.fromkeys(ops, c), t, 0))[3] for c in (NONE, ANY)]
    assert np.mean(got[0]) == 0 and np.shape(got[0]) == np.shape(got[1])
