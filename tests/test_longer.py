"""The learner that forgets states (results/studies/learning_rate/longer.py): the scoring begins in
the saved starts at every checkpoint, also in a resumed job, and the learner is the same as one that
forgets nothing. Needs the learned data of CraftWorld; skipped without it."""

import random
import sys
from pathlib import Path

import pytest

HOME = Path(__file__).parents[1] / "results/studies/learning_rate"
DATA = HOME.parents[1] / "craftworld/learned_q/data/craftworld_pick_s0.pkl"
DOM, MAPS = "craftworld", "10x10 new"
STEPS = (0, 2_000, 4_000, 8_000)
pytestmark = pytest.mark.skipif(not DATA.exists(), reason="no learned data")


@pytest.fixture(scope="module")
def nm():
    sys.path.insert(0, str(HOME))
    import new_maps
    new_maps.load(DOM, final=True, rules=("held",))
    return new_maps


def play(nm, monkeypatch, kind: str, forget: bool, steps: tuple, f: Path | None = None,
         rate: str = "0.01") -> tuple:
    import longer

    from reprel.rddl import grid_task as gt
    monkeypatch.setattr(longer, "EXACT_UNTIL", 2_000 if forget else 10**9)
    monkeypatch.setattr(longer, "FORGET", 1_000)
    if kind == "ground":
        agents = {op: nm.base.Rate(longer.Ground(), "1", "scratch") for op in gt.OPS[DOM]}
    else:
        agents = {}
        for op, v in next(iter(nm.PICKS.values())).items():
            v.ids, v._pairs = dict(list(v.ids.items())[:v.seen]), {}
            agents[op] = nm.base.Rate(v, rate, "low")
    task, saved = nm.base._task(DOM, MAPS), gt.saved_starts(DOM, MAPS)
    starts = [(task.enter(k, s), n) for k, s, n in saved]
    world = longer.Grid(task)

    def success() -> float:
        for ((op, m), _), (_, s, _) in zip(starts, saved, strict=True):
            assert task.envs[op].members[m][1] == s
        return nm.score(task, agents, starts, (0,))[gt.DONE]
    curve = longer.learn(world, agents, success, 0, steps, f)
    return curve, {op: sorted(round(x, 9) for x in a.q.values()) for op, a in agents.items()}


@pytest.mark.parametrize("kind", ["llm", "ground"])
def test_forgetting_changes_nothing(nm, monkeypatch, kind: str) -> None:
    assert play(nm, monkeypatch, kind, True, STEPS) == play(nm, monkeypatch, kind, False, STEPS)


@pytest.mark.parametrize("kind", ["llm", "ground"])
def test_resumed_job(nm, monkeypatch, tmp_path: Path, kind: str) -> None:
    f = tmp_path / "state.pkl"
    play(nm, monkeypatch, kind, True, STEPS[:3], f)
    assert f.exists()
    assert play(nm, monkeypatch, kind, True, STEPS, f) == play(nm, monkeypatch, kind, True, STEPS)


def test_rate_zero_keeps_the_zero_shot_score(nm, monkeypatch, tmp_path: Path) -> None:
    from reprel.rddl import grid_task as gt
    f = tmp_path / "state.pkl"
    play(nm, monkeypatch, "llm", True, STEPS[:3], f, "0")
    curve, _ = play(nm, monkeypatch, "llm", True, STEPS, f, "0")
    task = nm.base._task(DOM, MAPS)
    tables = {op: gt.Table(v, "zero") for op, v in next(iter(nm.PICKS.values())).items()}
    starts = [(task.enter(k, s), n) for k, s, n in gt.saved_starts(DOM, MAPS)]
    assert curve == [nm.score(task, tables, starts, (0,))[gt.DONE]] * len(STEPS)


def test_starts_come_first(nm) -> None:
    import longer
    with pytest.raises(ValueError, match="starts"):
        longer.Grid(nm.base._task(DOM, MAPS))


def test_random_state_is_kept(nm, monkeypatch) -> None:
    random.seed(1)
    before = random.getstate()
    play(nm, monkeypatch, "llm", True, STEPS[:2])
    assert random.getstate() == before
