"""The LLM's step at one budget, with saved answers instead of the LLM."""

import json
import random
from pathlib import Path

import pytest

from reprel.rddl import grid_sampled as gs
from reprel.rddl import same_prompt as sp
from reprel.rddl import sample_efficiency as se
from reprel.rddl import sample_llm as sl
from reprel.rddl import sample_validate as va

SAVED = Path("results/studies/same_facts/proposals_v2")
STEPS = 20_000


@pytest.fixture(params=se.TRANSFER)
def name(request, monkeypatch, tmp_path):
    """A domain with the data of a short collection in the place of the 100k budget."""
    for k in ("train_of", "growing", "ABSTRACTIONS"):
        monkeypatch.setattr(sp, k, getattr(sp, k))
    monkeypatch.setattr(se, "OUT", tmp_path)
    task, seen, starts = se.collect(request.param, STEPS, 0)
    for op, env in task.envs.items():
        t = gs.train(env, seen[op], se.kept(env, seen[op])[0], starts[op])
        t.visited = gs.more_predicates(env, seen[op], t)
        (se.folder(request.param, 100_000, 0) / f"{op}.pkl").write_bytes(se.pickle.dumps(t))
        sl.refine(request.param, op, 100_000, 0)
    return request.param


def saved_answer(text, rd, tag):
    dom, op = tag.split("_", 1)
    f = SAVED / dom / op / "through/run0" / rd.name / f"answer_{tag}.json"
    return json.loads(f.read_text())


def test_prompt_scores_and_validation_use_the_budgets_data(name, monkeypatch):
    monkeypatch.setattr(sp.pa, "ask", saved_answer)
    ops = va.gt.OPS[name]
    for op in ops:
        kept = se.saved(name, op, 100_000, 0).n
        refined = json.loads(sl.refined_file(name, op, 100_000, 0).read_text())[f"{name}/{op}"]
        assert sl.chain((name, op, 100_000, 0, False)).endswith("ok")
        run = sl.out_dir(100_000, False) / name / op / "through/run0"
        texts = [(run / f"r{r}/prompt_{name}_{op}.txt").read_text() for r in (1, 2, 3)]
        for text in texts:
            assert f"It has {refined['states']} abstract states" in text
            assert (sl.OTHER_TASK in text) == (name != "goldminer")
        assert "Earlier candidates" not in texts[0] and "Earlier candidates" in texts[1]
        for h in sp.scored(sl.out_dir(100_000, False), name, op, "through", 0):
            assert "error" in h["result"] or h["result"]["abstract_states"] <= kept
        sl.use(100_000, 0, True)
        assert sl.OTHER_TASK not in sl.prompt(name, op, 100_000, 0, Path("/nonexistent"))
    res = va.main(name, 100_000, 0)
    assert res["steps"] <= 10_000
    first = res["operators"][ops[0]]["candidates"].values()
    assert all(c["trials"] for c in first)
    for r in res["operators"].values():
        assert r["picked"] in r["candidates"]
        for c in r["candidates"].values():
            assert c["trials"] == sum(c[k] for k in ("done", "unseen", "failed", "loop", "limit"))


def test_a_loop_without_a_choice_stops_and_costs_its_steps():
    class Table:
        def best(self, env, m):
            return [0]

    class Task:
        envs = {"o": None}

        def step(self, node, r):
            m = (node[1] + 1) % 3
            return m, ("o", m)

    c = va.Tried.__new__(va.Tried)
    c.table = Table()
    assert va.act(Task(), ("o", 0), c, 100, 100, random.Random(0)) == (va.gt.FAILED, 3, "loop")
    assert va.act(Task(), ("o", 0), c, 2, 100, random.Random(0))[1:] == (2, "budget")
