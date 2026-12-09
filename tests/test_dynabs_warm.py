"""Warm starts across rounds (``Settings.warm_start``, ``reprel.dynabs.warm``)."""

from __future__ import annotations

from collections.abc import Hashable
from typing import Any

import numpy as np
import pytest

from reprel.dynabs.loop import run
from reprel.dynabs.replay import start_dbn
from reprel.dynabs.settings import Settings
from reprel.dynabs.warm import Tracker, WarmQ, WarmStarter
from tests.dynabs_helpers import LOCKED, ON, switches_nodes, switches_problem

SMALL = {"min_support": 2, "steps_per_round": 3000, "round_limit": 3, "patience": 2}


def run_with(warm: str | None) -> Any:
    settings = Settings(**SMALL) if warm is None else Settings(**SMALL, warm_start=warm)
    return run(switches_problem(), {"turn_on": [start_dbn(switches_nodes(), [ON])]}, settings,
               seed=5)  # fmt: skip


def test_default_run_is_unchanged_and_records_no_warm_start() -> None:
    plain, explicit = run_with(None), run_with("none")
    # repr: evaluations without a success hold NaN, which never equals itself.
    assert repr([r.history for r in plain.rounds]) == repr([r.history for r in explicit.rounds])
    assert plain.states == explicit.states and plain.final.to_dict() == explicit.final.to_dict()
    assert all(r.warm is None for r in plain.rounds)


def test_settings_reject_an_unknown_warm_start() -> None:
    with pytest.raises(ValueError, match="warm_start"):
        Settings(warm_start="hot")
    with pytest.raises(ValueError, match="warm_sweeps"):
        Settings(warm_sweeps=0)


def test_warm_q_starts_unseen_keys_from_the_prior_only() -> None:
    priors: dict[Hashable, np.ndarray] = {"a": np.array([1.0, 2.0])}
    agent = WarmQ(2, 0.5, 0.9, priors.get)
    assert agent.act("a", np.random.default_rng(0), 0.0) == 1  # greedy on the prior row
    assert agent.from_prior == 1
    agent.update("b", 0, 1.0, "a", terminal=False)  # "b" has no prior: zeros
    assert agent.q["b"][0] == pytest.approx(0.5 * (1.0 + 0.9 * 2.0))
    priors["a"] = np.array([9.0, 9.0])  # a seen key is never started again
    agent.update("a", 0, 0.0, "a", terminal=True)
    assert agent.q["a"][0] == pytest.approx(0.5) and agent.from_prior == 1


def test_tracker_projects_new_keys_to_old_keys() -> None:
    class Keys:
        def __init__(self, n: int) -> None:
            self.n = n

        def abstract(self, state: Any, op: Any) -> Hashable:
            return tuple(state[: self.n])

    op = type("Op", (), {"name": "turn_on", "args": ("s1",)})()
    tracker = Tracker(Keys(2), Keys(1))  # type: ignore[arg-type]
    assert tracker.abstract((1, 2, 3), op) == (1, 2)
    tracker.abstract((1, 5, 3), op)
    assert tracker.projection == {("turn_on", (1, 2)): (1,), ("turn_on", (1, 5)): (1,)}
    assert [s for s, _ in tracker.calls] == [(1, 2, 3), (1, 5, 3)]


def test_projection_carries_rows_and_counts_fallbacks() -> None:
    result = run_with("projection")
    first, *later = result.rounds
    assert first.warm == {"warm_start": "projection", "rows_from_prior": 0}
    assert later, "the run needs a second round"
    for r in later:
        assert r.warm is not None and set(r.warm["projected_operators"]) | set(
            r.warm["fallback_operators"]) == {"turn_on"}  # fmt: skip
        if r.warm["projected_operators"]:
            assert r.warm["rows_from_prior"] > 0


def test_offline_pretrains_on_every_recorded_step_of_earlier_rounds() -> None:
    result = run_with("offline")
    first, *later = result.rounds
    assert first.warm is not None and first.warm["offline_steps"] == 0
    assert first.warm["recorded_steps_total"] == first.steps
    total = first.steps
    for r in later:
        assert r.warm is not None and r.warm["offline_steps"] == total
        assert r.warm["offline_sweeps"] == 10
        total += r.steps
        assert r.warm["recorded_steps_total"] == total


def test_warm_starter_projection_falls_back_when_the_kept_set_shrinks() -> None:
    starter = WarmStarter("projection")
    starter.old_abstraction = object()
    starter.old_kept = {"turn_on": frozenset({ON, LOCKED})}
    starter.old_q = {"turn_on": {}}
    _, _, info = starter.prepare(object(), {"turn_on": frozenset({ON})}, 0.1, 0.9)  # type: ignore[arg-type]
    assert info["fallback_operators"] == ["turn_on"] and info["projected_operators"] == []


def test_run_hands_its_warm_starter_to_the_final_training() -> None:
    from reprel.dynabs.loop import collect_with_sizes

    assert run_with(None).warm is None
    result = run_with("offline")
    assert result.warm is not None
    recorded = len(result.warm.steps)
    assert recorded == sum(r.steps for r in result.rounds)  # every online round step
    settings = Settings(**SMALL, warm_start="offline")
    collect_with_sizes(switches_problem(), result.final, settings, [5, 99], result.warm)
    assert result.warm.last is not None
    assert result.warm.last["offline_steps"] == recorded  # pretrained on every round's steps
