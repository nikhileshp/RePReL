"""Per-step replay and the global epsilon schedule (``Settings.step_replay``,
``Settings.epsilon_schedule``, ``reprel.dynabs.warm``)."""

from __future__ import annotations

from typing import Any

import pytest

from reprel.dynabs.loop import run
from reprel.dynabs.model import to_dict
from reprel.dynabs.replay import start_dbn
from reprel.dynabs.settings import Settings
from tests.dynabs_helpers import ON, switches_nodes, switches_problem

SMALL = {"min_support": 2, "steps_per_round": 3000, "round_limit": 3, "patience": 2,
         "warm_start": "offline"}  # fmt: skip


def run_with(**changes: Any) -> Any:
    return run(switches_problem(), {"turn_on": [start_dbn(switches_nodes(), [ON])]},
               Settings(**SMALL, **changes), seed=5)  # fmt: skip


def test_defaults_are_the_old_behaviour() -> None:
    plain, explicit = run_with(), run_with(step_replay=0, epsilon_schedule="restart")
    assert repr([r.history for r in plain.rounds]) == repr([r.history for r in explicit.rounds])
    assert plain.final.to_dict() == explicit.final.to_dict()
    # Default records carry no new keys.
    assert all("updates_total" not in r.warm for r in plain.rounds)


def test_settings_reject_bad_values() -> None:
    with pytest.raises(ValueError, match="step_replay"):
        Settings(step_replay=-1)
    with pytest.raises(ValueError, match="epsilon_schedule"):
        Settings(epsilon_schedule="sometimes")
    with pytest.raises(ValueError, match="offline"):
        Settings(step_replay=4)
    with pytest.raises(ValueError, match="round_schedule"):
        Settings(warm_start="offline", epsilon_schedule="global", round_schedule="steps")


def test_step_replay_counts_k_updates_per_online_update() -> None:
    result = run_with(step_replay=4)
    for rnd in result.rounds:
        total = rnd.warm["updates_total"]
        assert total["step_replay"] == 4 * total["online"]
        trace = rnd.warm["update_trace"]
        assert all(o % 1000 == 0 and s == 4 * o for o, s, _ in trace)
    last = result.rounds[-1].warm
    assert last["updates_total"]["rebuild"] == sum(
        r.warm.get("offline_steps", 0) * r.warm.get("offline_sweeps", 0) for r in result.rounds)


def test_step_replay_is_deterministic_and_changes_learning() -> None:
    a, b, plain = run_with(step_replay=4), run_with(step_replay=4), run_with()
    assert repr([r.history for r in a.rounds]) == repr([r.history for r in b.rounds])
    assert repr([r.history for r in a.rounds]) != repr([r.history for r in plain.rounds])


def test_global_schedule_continues_the_episode_count() -> None:
    restart, carried = run_with(), run_with(epsilon_schedule="global")
    first = carried.rounds[0].history[-1].episodes
    assert repr(carried.rounds[0].history) == repr(restart.rounds[0].history)  # round 0 same
    if len(carried.rounds) > 1:
        # The second learner starts where the first stopped, not at episode 0.
        assert carried.rounds[1].history[0].episodes > first
        assert restart.rounds[1].history[0].episodes < first


def test_refine_off_keeps_the_starting_dbn_and_stops_without_change() -> None:
    start = start_dbn(switches_nodes(), [ON])
    frozen = run_with(refine=False, step_replay=4, epsilon_schedule="global")
    assert frozen.final.to_dict()["turn_on"] == to_dict(start)
    assert frozen.stop == "no_change" and len(frozen.rounds) == SMALL["patience"]
    assert all(r.candidates == {} for r in frozen.rounds)


def test_generation_rule_keeps_mod3_default_and_maps_index() -> None:
    import sys
    from pathlib import Path as _P

    sys.path.insert(0, str(_P(__file__).resolve().parents[1] / "scripts"))
    from dynabs_exp1 import generation_of

    assert [generation_of(s) for s in range(3000, 3010)] == [s % 3 for s in range(3000, 3010)]
    assert [generation_of(s, "index") for s in range(3000, 3010)] == list(range(10))
    import pytest

    with pytest.raises(ValueError):
        generation_of(3010, "index")
    with pytest.raises(ValueError):
        generation_of(3000, "other")
