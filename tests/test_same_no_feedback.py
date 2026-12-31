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
    assert len(seeds["fresh"]) == 32 and not seeds["new"] & seeds["fresh"]
    for d in nf.sv.TESTS:
        for t in nf.TESTS[d]:
            assert t.endswith("fresh")
    from reprel.rddl import taxi_new_maps as tn
    assert nf.TESTS["taxi"] == list(tn.LARGE)
    assert len(nf.TESTS["boxworld"]) == 24 and set(nf.TESTS["boxworld"]) <= bx.SETS.keys()
    assert not {*tn.layouts().values()} & {*tn.layouts(tn.FRESH, 30, tuple(
        tn.layouts().values())).values()}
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


def test_whole_gives_every_map_and_both_resamples_maps(monkeypatch):
    monkeypatch.setitem(nf.TESTS, "office", ["a", "b"])
    monkeypatch.setitem(nf.TESTS, "boxworld", ["three fresh 0", "three fresh 1", "ten fresh 0"])
    res = {f"x{n}|{t}|{s}": [n / 10, 1.] for n in range(5) for t in "ab" for s in nf.gr.SEEDS}
    ids = {f"p_{n}": f"x{n}" for n in range(4)}  # run 4 has no working candidate
    got = nf.whole(res, ids, [f"p_{n}" for n in range(5)], "office")
    assert [g.shape for g in got] == [(5, 2)] * 2 and got[0][4].tolist() == [0, 0]
    assert got[0][3] == pytest.approx([.3, 1])
    one = {f"x{n}|{t}|{s}": .5 for n in range(5) for t in nf.TESTS["boxworld"]
           for s in nf.gr.SEEDS}
    assert [g.shape for g in nf.whole(one, ids, [f"p_{n}" for n in range(5)], "boxworld")] == [
        (5, 2), (5, 1)]
    mean, lo, hi = nf.both([[got[0]]])
    assert mean == pytest.approx(got[0].mean()) and lo < mean < hi
    flat = nf.np.array([[0., 1.]] * 5)  # all runs alike: only the maps differ
    _, lo, hi = nf.both([[flat]])
    assert (lo, hi) == (0, 1)


@pytest.mark.parametrize("dom", [d for d in nf.OPS if (nf.FIXED / f"{d}.json").exists()])
def test_our_picks_are_the_fixed_ones(dom):
    fixed = json.loads((nf.FIXED / f"{dom}.json").read_text())
    for n, p in nf.picks("feedback", dom).items():
        assert {op: nf.sv.cid(h) for op, h in p.items()} == fixed[f"held_{n}"]


def test_the_two_measures(monkeypatch):
    """"twice" is ``grid_task.score``; the main measure allows at least as many steps."""
    nf.sr.use(nf.VERSION)
    task = nf.gt.Task("craftworld", "10x10 new")
    starts = nf.gt.saved_starts("craftworld", "10x10 new")[:12]
    some = [(task.enter(k, s), n) for k, s, n in starts]
    agents = dict.fromkeys(nf.OPS["craftworld"], nf.gt.Anything())
    done, twice = nf.task_score(task, agents, some, 0)
    assert twice == nf.gt.score(task, agents, some, (0,))["done"] and done >= twice
    maps = nf.per_map(task, agents, starts, 0)
    assert len(maps) == 2 and len(maps[0]) == len({k for k, *_ in starts})


def test_every_size_of_taxi_and_box_world_counts_on_its_own():
    for dom, sizes, maps in (("taxi", 5, 12), ("boxworld", 3, 8)):
        res = {f"a|{t}|{s}": 1.0 for t in nf.TESTS[dom] for s in nf.gr.SEEDS}
        got = nf.whole(res, {"x_0": "a"}, ["x_0"], dom)
        assert [x.shape for x in got] == [(1, maps)] * sizes
