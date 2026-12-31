"""Taxi's fast successor function equals the RDDL simulator, also on maps larger than 6 x 6."""

import random

import pytest

pytest.importorskip("pyRDDLGym")

from reprel.domains.taxi import TaxiDomain  # noqa: E402
from reprel.rddl import taxi_exact as tx  # noqa: E402
from reprel.rddl import taxi_new_maps as tn  # noqa: E402
from reprel.rddl.taxi import make_env  # noqa: E402


def test_a_plan_needs_at_most_half_of_the_step_limit():
    from reprel.rddl.taxi_fewshot import task_horizon

    model = tx.build("eight_h0", 2, log_every=0, fast=True)
    before: dict[int, set[int]] = {}
    for i, moves in enumerate(model.moves):
        for _, j, _, _ in moves:
            before.setdefault(j, set()).add(i)
    left = dict.fromkeys((i for i, m in enumerate(model.moves) if not m), 0)
    todo = list(left)
    for x in todo:
        new = [y for y in before.get(x, ()) if y not in left]
        left.update(dict.fromkeys(new, left[x] + 1))
        todo += new
    assert len(left) == len(model.states) and 2 * max(left.values()) <= task_horizon(model) == 300


def test_the_whole_model_of_a_small_map_is_the_same(monkeypatch, tmp_path):
    monkeypatch.setattr(tx, "INSTANCE_DIR", tmp_path)
    slow, fast = (tx.build("four_open", 1, log_every=0, fast=f) for f in (False, True))
    assert slow.states == fast.states
    for a, b in zip(slow.moves, fast.moves, strict=True):
        assert [(x, j, d) for x, j, _, d in a] == [(x, j, d) for x, j, _, d in b]
        assert [r for _, _, r, _ in a] == pytest.approx([r for _, _, r, _ in b])


@pytest.mark.parametrize("name", ["eight_h0", "twelve_h0"])
def test_a_random_walk_on_a_large_map(name, tmp_path):
    dom = TaxiDomain(num_passengers=2, layout=name)
    assert name in tn.HARD
    rng = random.Random(0)
    s = rng.choice(tx.start_states(dom))
    env = make_env(dom, s, tmp_path / "i.rddl")
    for _ in range(60):
        want = tx.successors(dom, s)
        assert env.legal_in(s) == [a for a, *_ in want]
        for a, t, r, done in want:
            got, reward, end = env.transition(s, a)
            assert (got, end) == (t, done)
            assert reward == pytest.approx(r)
        rare = [t for _, t, _, _ in want if len(t.atoms_with("at")) != len(s.atoms_with("at"))]
        s = rng.choice(rare or [t for _, t, _, _ in want])
        if dom.is_success(s):
            break


def test_the_cells_of_the_large_maps_are_known():
    from reprel.rddl import taxi_generalize as tg
    from reprel.rddl.taxi_propose import view

    for name in tn.LARGE:
        dom = TaxiDomain(num_passengers=tg.TEST_SETS[name][1], layout=name)
        s = tx.start_states(dom, tg.TASKS.get(name))[0]
        v = view(s)  # reads the instances
        n = {"eight": 8, "ten": 10, "twelve": 12, "ten8": 10, "twenty": 20}[name.rsplit("_", 1)[0]]
        assert v["size"] == (n, n)
        assert len(v["free"]) == len(s.objects_of_type("location"))
