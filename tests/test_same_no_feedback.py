"""The run without feedback, with saved answers instead of the LLM."""

import json

import pytest

from reprel.rddl import prompt_ablation as pa
from reprel.rddl import same_no_feedback as nf


@pytest.fixture
def out(monkeypatch, tmp_path):
    monkeypatch.setattr(nf, "HOME", tmp_path)
    monkeypatch.setattr(nf, "OUT", tmp_path / "proposals")
    return tmp_path / "proposals"


def answer(run, r, name):
    return json.loads((run / f"r{r}" / f"answer_{name}.json").read_text())


def test_every_round_asks_the_first_prompt_and_scores_as_the_saved_run(out, monkeypatch):
    saved = nf.home("feedback", "goldminer") / "goldminer/reach/through/run0"
    texts = []

    def ask(text, rd, name):
        texts.append(text)
        (rd / f"reply_{name}_a1.json").write_text("{}")
        return answer(saved, rd.name[1:], name)
    monkeypatch.setattr(pa, "ask", ask)
    line = nf.chain(("goldminer", "reach", 0))
    assert line.endswith("ok"), line
    first = (saved / "r1/prompt_goldminer_reach.txt").read_text()
    assert texts == [first, first]
    assert "Earlier candidates" not in first
    assert nf.calls() == 2
    new = nf.history("none", "goldminer", "reach", 0)
    assert [h["result"] for h in new] == [
        h["result"] for h in nf.history("feedback", "goldminer", "reach", 0)]


def test_no_call_after_the_last_one_that_is_allowed(out, monkeypatch):
    monkeypatch.setattr(nf, "MOST", 0)
    monkeypatch.setattr(pa, "ask", lambda *_: pytest.fail("asked"))
    assert "0 calls are used" in nf.chain(("goldminer", "reach", 0))


def test_fresh_maps_are_not_the_earlier_ones():
    from reprel.rddl import bw_exact as bx
    from reprel.rddl import grid_domains as gd
    seeds = {s: {k for k, *_ in gd.gm_layouts(f"8x8 {s}")} for s in ("new", "fresh")}
    assert len(seeds["fresh"]) == 8 and not seeds["new"] & seeds["fresh"]
    for d in nf.sv.TESTS:
        for t in nf.TESTS[d]:
            assert t.endswith("fresh")
    old = {n for k, v in bx.SETS.items() if "fresh" not in k for n in v}
    assert not old & {n for k, v in bx.SETS.items() if "fresh" in k for n in v}


def test_interval_pairs_the_runs():
    mean, lo, hi = nf.interval([[.1, .1], [.3, .3]])
    assert mean == pytest.approx(.2) and lo == pytest.approx(.2) and hi == pytest.approx(.2)


def test_more_rounds_go_on_from_the_saved_run(out, monkeypatch, tmp_path):
    monkeypatch.setattr(nf, "MORE", tmp_path / "more")
    saved = nf.home("feedback", "goldminer") / "goldminer/reach/through/run0"
    texts = []

    def ask(text, rd, name):
        texts.append(text)
        (rd / f"reply_{name}_a1.json").write_text("{}")
        return answer(saved, int(rd.name[1:]) - 3, name)
    monkeypatch.setattr(pa, "ask", ask)
    line = nf.more_chain(("goldminer", "reach", 0))
    assert line.endswith("ok"), line
    assert len(texts) == 3 and all("Earlier candidates" in t for t in texts)
    hs = nf.history("more", "goldminer", "reach", 0)
    assert len(hs) == 24
    assert [h["result"] for h in hs[12:]] == [h["result"] for h in hs[:12]]
    assert not (saved / "r4").exists()
