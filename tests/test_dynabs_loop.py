"""Tests of the dynabs loop: feeding one log, and rounds of training on a toy domain."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest

from reprel.dynabs import loop
from reprel.dynabs.evaluate import MISSING
from reprel.dynabs.loop import CYCLE, NO_CHANGE, NOT_DETERMINISTIC, ROUND_LIMIT, feed, run
from reprel.dynabs.model import same, to_dict
from reprel.dynabs.replay import additions, start_dbn
from reprel.dynabs.settings import FROZEN, Settings
from reprel.dynabs.unroll import unroll
from reprel.dynabs.update import ADD, B_EDGE_CHECK, B_PROVEN, B_REMOVAL, REMOVE, EdgeChange
from tests.dynabs_helpers import (
    DUSTY,
    LOCKED,
    ON,
    TRUE_SWITCHES,
    dbn_of,
    hand_rows,
    switches_nodes,
    switches_problem,
    switches_rows,
)
from tests.test_dynabs_evaluate import V, row


def test_feed_on_the_whole_log_repeats_until_nothing_changes() -> None:
    table, view, nodes = switches_rows()
    rows = np.ones(len(table), dtype=bool)
    result = feed(table, table.arrays(), rows, start_dbn(nodes, [ON]), Settings(min_support=2))
    changes = result.state.changes
    # The model test finds locked(S) for three targets; the edge check then finds that
    # locked(S), now kept, has no parents.
    assert [(c.parent, c.basis) for c in changes] == [(LOCKED, B_PROVEN)] * 3 + [
        (LOCKED, B_EDGE_CHECK)
    ]
    assert unroll(result.dbn) == {ON, LOCKED} and result.ledger.conflicts == ()
    assert result.checks == 3 and result.open_ties == ()
    # The edge report of the DBN as it came in still names the missing edge; the final
    # report, taken after the repair, no longer does.
    assert result.first_edge_report is not None and result.edge_report is not None
    first = {(e.variable, e.target) for e in result.first_edge_report.of_kind(MISSING)}
    assert (LOCKED, ON) in first and result.edge_report.of_kind(MISSING) == ()
    assert additions(result.state) == [(LOCKED, int(table.arrays()["step"].max()) + 1)]
    # A second feed of the same log changes nothing.
    again = feed(
        table, table.arrays(), rows, result.dbn, Settings(min_support=2), state=result.state
    )
    assert again.new_changes(result.state) == 0


def test_feed_by_interval_acts_at_the_first_check_with_support() -> None:
    table, view, nodes = switches_rows()
    rows = np.ones(len(table), dtype=bool)
    result = feed(table, table.arrays(), rows, start_dbn(nodes, [ON]), FROZEN)
    assert additions(result.state) == [(LOCKED, 1000)]
    assert unroll(result.dbn) == {ON, LOCKED}
    # Starting from the answer, nothing is added and no check is needed.
    done = feed(table, table.arrays(), rows, start_dbn(nodes, [ON, LOCKED]), FROZEN)
    assert done.state.changes == () and done.checks == 0
    with pytest.raises(ValueError, match="edge check"):
        feed(table, table.arrays(), rows, result.dbn, Settings(check_interval=1000))


def test_feed_by_interval_waits_for_the_second_pair() -> None:
    # The first pair of trajectories is complete at step 1, the second at step 5.
    specs = [row(1, (0, 0, 0), 0.0), row(2, (0, 1, 0), 1.0), row(3, (0, 0, 1), 0.0),
             row(3, (0, 0, 1), 0.0), row(3, (0, 0, 0), 0.0), row(4, (0, 1, 0), 1.0)]  # fmt: skip
    view, nodes = hand_rows(V, specs)
    rows = np.ones(6, dtype=bool)
    two = Settings(min_support=2, edge_check=False, check_interval=2)
    result = feed(view.table, view.table.arrays(), rows, start_dbn(nodes, ["x"]), two)
    assert additions(result.state) == [("y", 6)]
    one = Settings(min_support=1, edge_check=False, check_interval=2)
    result = feed(view.table, view.table.arrays(), rows, start_dbn(nodes, ["x"]), one)
    assert additions(result.state) == [("y", 2)]


def test_feed_uses_only_the_selected_rows() -> None:
    table, view, nodes = switches_rows()
    none = np.zeros(len(table), dtype=bool)
    result = feed(table, table.arrays(), none, start_dbn(nodes, [ON]), Settings(min_support=2))
    assert result.state.changes == () and result.ledger.rows == 0


def test_rounds_on_switches() -> None:
    nodes = switches_nodes()
    weak, wide = start_dbn(nodes, [ON]), start_dbn(nodes, [ON, LOCKED, DUSTY])
    true = dbn_of(nodes, TRUE_SWITCHES)
    settings = Settings(min_support=2, steps_per_round=3000, round_limit=4)
    result = run(switches_problem(), {"turn_on": [weak, wide, true]}, settings, seed=5)
    # Round 0 repairs the weak DBN; round 1, trained on the repaired one, changes nothing.
    assert result.stop == NO_CHANGE and len(result.rounds) == 2
    first, second = result.rounds
    assert first.trained_on["turn_on"]["parents"] != second.trained_on["turn_on"]["parents"]
    assert first.determinism["two_outcomes"] == 0 and first.rows["turn_on"] == first.steps
    assert [c.changes for c in first.candidates["turn_on"]] == [4, 1, 0]
    assert [c.changes for c in second.candidates["turn_on"]] == [0, 0, 0]
    assert all(c.ranked.unresolved == 0 for c in second.candidates["turn_on"])
    # Fewest kept variables, then fewest edges: the repaired weak DBN is ranked first.
    assert [c.rank for c in second.candidates["turn_on"]] == [0, 2, 1]
    assert unroll(result.final["turn_on"]) == {ON, LOCKED}
    # Every change carries its round; the counts list every basis.
    state = result.states["turn_on"][0]
    assert {c.round for c in state.changes} == {0}
    assert state.counts()[B_PROVEN] == 3 and state.counts()[B_EDGE_CHECK] == 1
    # The same seed gives the same run.
    again = run(switches_problem(), {"turn_on": [weak, wide, true]}, settings, seed=5)
    assert [r.steps for r in again.rounds] == [r.steps for r in result.rounds]
    assert again.states == result.states


def test_the_round_callback_sees_every_log_and_table_sizes_are_reported() -> None:
    nodes = switches_nodes()
    settings = Settings(min_support=2, steps_per_round=3000, round_limit=4)
    seen: list[tuple[int, int]] = []
    result = run(
        switches_problem(),
        {"turn_on": [start_dbn(nodes, [ON])]},
        settings,
        seed=5,
        on_round=lambda r, hook: seen.append((r, hook.steps)),
    )
    # One call per round, with the hook of that round's log.
    assert seen == [(r.round, r.steps) for r in result.rounds]
    # A training run on the final abstraction: one table entry per abstract state seen.
    hook, history, sizes = loop.collect_with_sizes(
        switches_problem(), result.final, settings, [5, 1000]
    )
    assert set(sizes) == {"turn_on"} and 1 <= sizes["turn_on"] <= 4
    assert hook.steps >= settings.steps_per_round and history


def test_round_limit_and_missing_candidates() -> None:
    nodes = switches_nodes()
    settings = Settings(min_support=2, steps_per_round=3000, round_limit=1)
    result = run(switches_problem(), {"turn_on": [start_dbn(nodes, [ON])]}, settings, seed=5)
    assert result.stop == ROUND_LIMIT and len(result.rounds) == 1
    with pytest.raises(ValueError, match="no starting DBN"):
        run(switches_problem(), {}, settings, seed=5)


def test_a_log_with_two_outcomes_stops_the_run() -> None:
    nodes = switches_nodes()
    settings = Settings(min_support=2, steps_per_round=2000, round_limit=3)
    result = run(switches_problem(noisy=True), {"turn_on": [start_dbn(nodes, [ON])]}, settings, 5)
    assert result.stop == NOT_DETERMINISTIC and len(result.rounds) == 1
    assert result.rounds[0].determinism["two_outcomes"] > 0
    # Nothing was evaluated or changed on that log.
    assert result.rounds[0].candidates == {} and result.states["turn_on"][0].changes == ()


def test_a_return_to_an_earlier_dbn_stops_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    nodes = switches_nodes()
    true = dbn_of(nodes, TRUE_SWITCHES)
    wide = true.with_edges([(DUSTY, "reward")])
    real = loop.feed

    def flip(*args: Any, state: Any = None, **kwargs: Any) -> Any:
        """The real feed, then one edge added or taken away again, turn by turn."""
        result = real(*args, state=state, **kwargs)
        back = not same(args[3], true)
        change = EdgeChange(REMOVE if back else ADD, DUSTY, "reward", B_REMOVAL)
        changes = (*result.state.changes, change)
        return dataclasses.replace(
            result, dbn=true if back else wide, state=dataclasses.replace(state, changes=changes)
        )

    monkeypatch.setattr(loop, "feed", flip)
    settings = Settings(min_support=2, steps_per_round=1000, round_limit=6)
    result = run(switches_problem(), {"turn_on": [true]}, settings, seed=5)
    # Round 0 adds the edge, round 1 takes it away: the DBN of the start is back.
    assert result.stop == CYCLE and len(result.rounds) == 2
    assert result.detail == "turn_on, candidate 0, round 1"
    assert same(result.final["turn_on"], true)


def test_rounds_rank_candidates_by_their_scores() -> None:
    from reprel.dynabs.score import Score, order
    from reprel.dynabs.settings import GROUPS

    nodes = switches_nodes()
    weak, wide = start_dbn(nodes, [ON]), start_dbn(nodes, [ON, LOCKED, DUSTY])
    true = dbn_of(nodes, TRUE_SWITCHES)
    settings = Settings(min_support=2, steps_per_round=3000, round_limit=4)
    result = run(switches_problem(), {"turn_on": [weak, wide, true]}, settings, seed=5)
    for record in result.rounds:
        found = record.candidates["turn_on"]
        scores = [c.ranked.score for c in found]
        assert all(isinstance(s, Score) for s in scores)
        # One shared log: the same G for every candidate.
        assert len({s.pairs for s in scores}) == 1 and scores[0].pairs > 0
        # The places are those of the score order, and the best candidate is the first.
        assert [c.rank for c in found] == [
            [r.index for r in order(scores)].index(i) for i in range(len(found))
        ]
        assert record.best["turn_on"] == order(scores)[0].index
    # The earlier ranking records no score.
    earlier = run(
        switches_problem(), {"turn_on": [weak, wide, true]},
        dataclasses.replace(settings, scoring=GROUPS), seed=5,
    )  # fmt: skip
    assert all(c.ranked.score is None for c in earlier.rounds[0].candidates["turn_on"])


def test_patience_stops_after_that_many_rounds_without_change() -> None:
    nodes = switches_nodes()
    settings = Settings(min_support=2, steps_per_round=3000, round_limit=10, patience=3)
    result = run(switches_problem(), {"turn_on": [start_dbn(nodes, [ON])]}, settings, seed=5)
    # Round 0 repairs the DBN; rounds 1, 2 and 3 change nothing: three in a row.
    assert result.stop == NO_CHANGE and len(result.rounds) == 4
    assert [sum(c.changes for c in r.candidates["turn_on"]) for r in result.rounds][1:] == [0] * 3
    assert result.detail == "rounds 1 to 3 changed no edge"
    with pytest.raises(ValueError, match="patience"):
        Settings(patience=0)


def test_round_zero_can_train_the_candidate_with_the_largest_kept_set() -> None:
    nodes = switches_nodes()
    empty, weak = start_dbn(nodes, []), start_dbn(nodes, [ON])
    wide = start_dbn(nodes, [ON, LOCKED, DUSTY])
    base = Settings(min_support=2, steps_per_round=1000, round_limit=1)
    first = run(switches_problem(), {"turn_on": [empty, weak, wide]}, base, seed=5)
    largest = run(switches_problem(), {"turn_on": [empty, weak, wide]},
                  dataclasses.replace(base, round0="largest_kept"), seed=5)  # fmt: skip
    assert first.rounds[0].trained_on["turn_on"] == to_dict(empty)
    assert largest.rounds[0].trained_on["turn_on"] == to_dict(wide)
    # Equal sizes: the first in order. None kept: the first.
    tied = run(switches_problem(), {"turn_on": [empty, weak, start_dbn(nodes, [LOCKED])]},
               dataclasses.replace(base, round0="largest_kept"), seed=5)  # fmt: skip
    assert tied.rounds[0].trained_on["turn_on"] == to_dict(weak)
    none = run(switches_problem(), {"turn_on": [empty, empty]},
               dataclasses.replace(base, round0="largest_kept"), seed=5)  # fmt: skip
    assert none.rounds[0].trained_on["turn_on"] == to_dict(empty)
    with pytest.raises(ValueError, match="round0"):
        Settings(round0="random")


def test_fitted_round_schedule_counts_episodes_then_trains_with_the_fitted_schedule() -> None:
    from reprel.agents.schedules import LinearSchedule
    from reprel.dynabs.model import ModelSet

    nodes = switches_nodes()
    problem = dataclasses.replace(switches_problem(), schedule=LinearSchedule(0.75, 0.01, 2000))
    model = ModelSet({"turn_on": start_dbn(nodes, [ON])})
    settings = Settings(min_support=2, steps_per_round=3000)
    # The default leaves the problem as it is.
    same_problem, plain = loop.round_problem(problem, model, settings, [5, 0])
    assert same_problem is problem and plain == {"schedule": "domain"}
    fitted = dataclasses.replace(settings, round_schedule="fitted")
    learning, info = loop.round_problem(problem, model, fitted, [5, 0])
    # The counting run is the domain-schedule round on the same seeds.
    _, history = loop.collect(problem, model, settings, [5, 0])
    assert info["domain_schedule_episodes"] == history[-1].episodes
    assert learning.schedule == LinearSchedule(0.75, 0.01, round(0.8 * history[-1].episodes))
    assert info["schedule_episodes"] == learning.schedule.episodes
    # A run records the schedule of every round.
    result = run(problem, {"turn_on": [start_dbn(nodes, [ON])]},
                 dataclasses.replace(fitted, round_limit=2), seed=5)  # fmt: skip
    assert all(r.schedule is not None and r.schedule["schedule"] == "fitted"
               for r in result.rounds)  # fmt: skip
    with pytest.raises(ValueError, match="round_schedule"):
        Settings(round_schedule="other")


def test_step_round_schedule_falls_with_steps_and_holds() -> None:
    from reprel.agents.schedules import LinearSchedule
    from reprel.dynabs.fitted import StepSchedule, StepScheduledRunner, step_schedule
    from reprel.dynabs.model import ModelSet

    steps = step_schedule(LinearSchedule(0.75, 0.01, 2000), 100_000)
    assert steps == StepSchedule(0.75, 0.01, 80_000)
    assert steps.value_at(0) == 0.75 and steps.value_at(40_000) == pytest.approx(0.38)
    assert steps.value_at(80_000) == 0.01 and steps.value_at(99_999) == 0.01

    class Fake:
        def __init__(self) -> None:
            self.seen: list[tuple[float, bool]] = []

        def run_episode(self, rng: Any, epsilon: float, learn: bool, logger: Any = None) -> Any:
            self.seen.append((epsilon, learn))
            return type("R", (), {"env_steps": 1000})()

    fake = Fake()
    wrapped = StepScheduledRunner(fake, StepSchedule(0.75, 0.01, 2000))
    wrapped.run_episode(None, 0.5, learn=True)
    wrapped.run_episode(None, 0.0, learn=False)  # evaluation keeps the trainer's rate
    wrapped.run_episode(None, 0.5, learn=True)
    wrapped.run_episode(None, 0.5, learn=True)
    assert [e for e, _ in fake.seen] == [0.75, 0.0, pytest.approx(0.38), 0.01]
    assert wrapped.schedule.value(123) == 0.01
    # In a run: every round records the step schedule and trains its full steps.
    nodes = switches_nodes()
    problem = dataclasses.replace(switches_problem(), schedule=LinearSchedule(0.75, 0.01, 2000))
    settings = Settings(min_support=2, steps_per_round=3000, round_limit=2,
                        round_schedule="steps")  # fmt: skip
    result = run(problem, {"turn_on": [start_dbn(nodes, [ON])]}, settings, seed=5)
    assert all(r.schedule == {"schedule": "steps", "start": 0.75, "end": 0.01,
                              "until_step": 2400} for r in result.rounds)  # fmt: skip
    assert all(r.steps >= 3000 for r in result.rounds)
    # The default is untouched: the same run as before this option existed.
    plain = run(problem, {"turn_on": [start_dbn(nodes, [ON])]},
                dataclasses.replace(settings, round_schedule="domain"), seed=5)  # fmt: skip
    again = run(problem, {"turn_on": [start_dbn(nodes, [ON])]},
                Settings(min_support=2, steps_per_round=3000, round_limit=2), seed=5)  # fmt: skip
    assert [r.steps for r in plain.rounds] == [r.steps for r in again.rounds]
    assert plain.states == again.states
    _ = ModelSet
