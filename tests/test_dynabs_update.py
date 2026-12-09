"""Tests of dynabs update: what one decision does with a ledger and an edge report."""

from __future__ import annotations

from collections.abc import Sequence

from reprel.abstraction.dbn import DBN
from reprel.data_driven.rows import COMPLETES, CONTINUES
from reprel.dynabs.evaluate import Conflict, edge_check, model_test
from reprel.dynabs.replay import start_dbn
from reprel.dynabs.settings import LLM, Settings
from reprel.dynabs.unroll import unroll
from reprel.dynabs.update import (
    ADD,
    B_EDGE_CHECK,
    B_PROVEN,
    B_REMOVAL,
    B_TIE_DATA,
    B_TIE_LLM,
    BASES,
    CONFIRMED,
    REMOVE,
    REPLACE,
    REPLACED,
    UNCONFIRMED,
    Decision,
    OpenTie,
    UpdateState,
    confirm_picks,
    decide,
    open_ties,
)
from tests.dynabs_helpers import (
    DUSTY,
    LOCKED,
    ON,
    TRUE_SWITCHES,
    Spec,
    dbn_of,
    hand_rows,
    switches_rows,
)
from tests.test_dynabs_evaluate import SINGLE_ROWS, TIE_ROWS, UNEXPLAINED_ROWS, V, row

TWO = Settings(min_support=2, edge_check=False)
# After the tie: rows in which y changes alone (z stays 0) and the reward follows y.
Y_ALONE = [*TIE_ROWS, row(5, (0, 1, 0), 1.0), row(6, (0, 1, 0), 1.0)]


class Fixed:
    """A tie breaker that always names the same variable and counts its calls."""

    def __init__(self, name: str | None) -> None:
        self.name, self.calls = name, 0

    def pick(
        self, dbn: DBN, target: str, candidates: Sequence[str], conflict: Conflict | None
    ) -> str | None:
        self.calls += 1
        return self.name


def once(
    specs: Sequence[Spec],
    settings: Settings,
    kept: Sequence[str] = ("x",),
    state: UpdateState | None = None,
    breaker: Fixed | None = None,
    dbn: DBN | None = None,
) -> Decision:
    """One decision on hand-made rows, starting from the DBN that keeps ``kept``."""
    view, nodes = hand_rows(V, specs)
    dbn = dbn or start_dbn(nodes, list(kept))
    report = edge_check(view, dbn) if settings.edge_check else None
    return decide(
        model_test(view, dbn), report, dbn, settings, state=state, view=view, tie_breaker=breaker
    )


def test_explained_conflict_adds_the_edge() -> None:
    done = once(SINGLE_ROWS, TWO)
    (change,) = done.changes
    assert (change.action, change.parent, change.target) == (ADD, "y", "reward")
    assert change.basis == B_PROVEN and change.support == 2
    assert "y" in done.dbn.parents["reward"] and unroll(done.dbn) == {"x", "y"}
    assert done.state.counts() == {**dict.fromkeys(BASES, 0), B_PROVEN: 1, "hidden": 0}


def test_nothing_is_done_below_the_support() -> None:
    assert once(SINGLE_ROWS, Settings(min_support=3, edge_check=False)).changes == ()
    assert once(SINGLE_ROWS[:2], TWO).changes == ()


def test_unexplained_conflict_is_never_forced() -> None:
    view, nodes = hand_rows(V, UNEXPLAINED_ROWS)
    dbn = start_dbn(nodes, ["x"])
    ledger = model_test(view, dbn)
    done = decide(ledger, edge_check(view, dbn), dbn, Settings(min_support=2), view=view)
    assert done.changes == () and ledger.unresolved(2) == 1


def test_a_tie_waits_and_is_reported_as_a_constraint() -> None:
    done = once(TIE_ROWS, TWO)
    assert done.changes == ()
    assert done.state.ties == (OpenTie("reward", ("y", "z")),)
    view, nodes = hand_rows(V, TIE_ROWS)
    assert open_ties(model_test(view, start_dbn(nodes, ["x"])), TWO) == done.state.ties


def test_data_resolving_an_earlier_tie_has_basis_tie_data() -> None:
    waited = once(TIE_ROWS, TWO)
    done = once(Y_ALONE, TWO, state=waited.state)
    assert [(c.action, c.parent, c.basis) for c in done.changes] == [(ADD, "y", B_TIE_DATA)]


def test_llm_pick_is_added_and_starts_unconfirmed() -> None:
    llm = Settings(min_support=2, edge_check=False, tie_break=LLM)
    breaker = Fixed("z")
    done = once(TIE_ROWS, llm, breaker=breaker)
    assert [(c.action, c.parent, c.target, c.basis) for c in done.changes] == [
        (ADD, "z", "reward", B_TIE_LLM)
    ]
    assert breaker.calls == 1 and [p.status for p in done.state.picks] == [UNCONFIRMED]
    assert done.state.unconfirmed() == done.state.picks
    # An answer that is not one of the tied variables, or no answer, adds nothing.
    assert once(TIE_ROWS, llm, breaker=Fixed("x")).changes == ()
    assert once(TIE_ROWS, llm, breaker=Fixed(None)).changes == ()
    # With "wait" the breaker is not asked at all.
    idle = Fixed("z")
    assert once(TIE_ROWS, TWO, breaker=idle).changes == () and idle.calls == 0


def test_a_later_conflict_that_contradicts_the_pick_replaces_the_edge() -> None:
    llm = Settings(min_support=2, edge_check=False, tie_break=LLM)
    picked = once(TIE_ROWS, llm, breaker=Fixed("z"))
    done = once(Y_ALONE, llm, state=picked.state, breaker=Fixed("z"), dbn=_on(Y_ALONE, picked.dbn))
    (change,) = done.changes
    assert (change.action, change.parent, change.target) == (REPLACE, "y", "reward")
    assert change.basis == B_TIE_DATA and change.replaced == "z"
    assert "z" not in done.dbn.parents["reward"] and "y" in done.dbn.parents["reward"]
    assert [p.status for p in done.state.picks] == [REPLACED] and done.state.unconfirmed() == ()


def _on(specs: Sequence[Spec], dbn: DBN) -> DBN:
    """The same edges over the stand-in node set of another hand-made log."""
    _, nodes = hand_rows(V, specs)
    return dbn_of(nodes, {child: sorted(parents) for child, parents in dbn.parents.items()})


def test_confirm_picks() -> None:
    llm = Settings(min_support=2, edge_check=False, tie_break=LLM)
    picked = once(TIE_ROWS, llm, breaker=Fixed("y"))
    # The rows of the tie alone do not test the pick.
    view, _ = hand_rows(V, TIE_ROWS)
    assert confirm_picks(view, picked.dbn, picked.state, llm).unconfirmed() != ()
    # z changes alone and the reward stays: now y alone separates the outcomes.
    more = [*TIE_ROWS, row(5, (0, 0, 1), 0.0), row(6, (0, 0, 1), 0.0)]
    view, _ = hand_rows(V, more)
    state = confirm_picks(view, _on(more, picked.dbn), picked.state, llm)
    assert [p.status for p in state.picks] == [CONFIRMED]


def _chain() -> list[Spec]:
    """Rows with reward = y, next y = z, x constant; every state in two trajectories."""
    specs: list[Spec] = []
    for _ in range(2):
        for y in (0, 1):
            for z in (0, 1):
                specs.append((len(specs) + 1, (0, y, z), "a", (0, z, z), float(y), "none"))
    return specs


CHAIN = {"reward": ["x", "y", "z", "action"], "terminated": ["x", "action"],
         "x": ["x"], "y": ["y"], "z": ["z"]}  # fmt: skip


def test_edge_check_adds_a_missing_edge_the_model_test_cannot_see() -> None:
    view, nodes = hand_rows(V, _chain())
    dbn = dbn_of(nodes, CHAIN)
    ledger = model_test(view, dbn)
    # Every variable is kept, so the model test passes; y's parents are still wrong.
    assert ledger.conflicts == ()
    done = decide(ledger, edge_check(view, dbn), dbn, Settings(min_support=2), view=view)
    assert [(c.action, c.parent, c.target, c.basis) for c in done.changes] == [
        (ADD, "z", "y", B_EDGE_CHECK)
    ]
    # Without the edge check nothing is found.
    assert decide(ledger, None, dbn, TWO, view=view).changes == ()


def test_removal_is_recorded_with_its_coverage() -> None:
    view, nodes = hand_rows(V, _chain())
    dbn = dbn_of(nodes, CHAIN)
    settings = Settings(min_support=2, remove_edges=True, removal_min_varied=1)
    done = decide(model_test(view, dbn), edge_check(view, dbn), dbn, settings, view=view)
    removed = [c for c in done.changes if c.action == REMOVE]
    # The reward does not need z, and y's next value does not need y. The edge z -> y added
    # in the same decision stays. x never varies, so its edges were not compared and stay.
    assert [(c.parent, c.target, c.basis) for c in removed] == [
        ("z", "reward", B_REMOVAL), ("y", "y", B_REMOVAL)
    ]  # fmt: skip
    assert all(c.coverage == 4 and c.varied == 2 for c in removed)
    assert "z" in done.dbn.parents["y"] and unroll(done.dbn) == {"x", "y", "z"}
    assert model_test(view, done.dbn).conflicts == ()
    assert done.state.counts()[B_REMOVAL] == 2 and done.state.counts()[B_EDGE_CHECK] == 1


def test_removal_is_refused_when_the_model_test_would_fail() -> None:
    view, nodes = hand_rows(V, _chain())
    dbn = dbn_of(nodes, CHAIN)
    # Support five is more than these rows give, so the missing edge z -> y is not added.
    # Dropping z -> reward would then take z out of the abstract state and merge rows
    # whose next y differs: the removal is refused.
    settings = Settings(min_support=5, remove_edges=True, removal_min_varied=1)
    done = decide(model_test(view, dbn), edge_check(view, dbn), dbn, settings, view=view)
    assert ("z", "reward") not in {(c.parent, c.target) for c in done.changes}
    assert "z" in unroll(done.dbn) and model_test(view, done.dbn).conflicts == ()


def test_removal_off_and_edges_never_compared() -> None:
    _, view, nodes = switches_rows()
    wide = dbn_of(nodes, {**TRUE_SWITCHES, "reward": [ON, LOCKED, DUSTY, "action"]})
    ledger, report = model_test(view, wide), edge_check(view, wide)
    assert decide(ledger, report, wide, Settings(min_support=1), view=view).changes == ()
    careful = Settings(min_support=1, remove_edges=True, removal_min_varied=1)
    done = decide(ledger, report, wide, careful, view=view)
    assert [(c.parent, c.target) for c in done.changes] == [(DUSTY, "reward")]
    # With no such requirement the edges from on(S) go too: a switch that is on ends the
    # subtask, so in scope on(S) is always false and the rows cannot show that it matters.
    loose = decide(ledger, report, wide, Settings(min_support=1, remove_edges=True), view=view)
    assert (ON, "reward") in {(c.parent, c.target) for c in loose.changes}
    assert all(c.varied == 0 for c in loose.changes if c.parent == ON)


def test_an_edge_the_loop_added_is_not_removed_later() -> None:
    added = once(SINGLE_ROWS, TWO)
    # A later log in which y never varies: the edge y -> reward looks unsupported there.
    quiet = [row(1, (0, 0, 0), 0.0), row(2, (0, 0, 0), 0.0)]
    view, _ = hand_rows(V, quiet)
    dbn = _on(quiet, added.dbn)
    settings = Settings(min_support=2, remove_edges=True)
    done = decide(
        model_test(view, dbn), edge_check(view, dbn), dbn, settings, state=added.state, view=view
    )
    assert ("y", "reward") not in {(c.parent, c.target) for c in done.changes}
    assert "y" in done.dbn.parents["reward"]


def test_persist_adds_every_suspect_of_a_tie_seen_in_an_earlier_round() -> None:
    from reprel.dynabs.settings import PERSIST
    from reprel.dynabs.update import B_TIE_PERSIST

    rule = Settings(min_support=2, edge_check=False, tie_break=PERSIST)
    view, nodes = hand_rows(V, TIE_ROWS)
    dbn = start_dbn(nodes, ["x"])
    first = decide(model_test(view, dbn), None, dbn, rule, view=view, round_index=0)
    assert first.changes == () and first.state.tie_rounds == ((OpenTie("reward", ("y", "z")), 0),)
    # The same round again: still waiting.
    again = decide(model_test(view, dbn), None, dbn, rule, state=first.state, view=view,
                   round_index=0)  # fmt: skip
    assert again.changes == ()
    later = decide(model_test(view, dbn), None, dbn, rule, state=first.state, view=view,
                   round_index=1)  # fmt: skip
    assert [(c.action, c.parent, c.target, c.basis) for c in later.changes] == [
        (ADD, "y", "reward", B_TIE_PERSIST),
        (ADD, "z", "reward", B_TIE_PERSIST),
    ]


def _step(trajectory: int, now: tuple[int, int, int], reward: float) -> Spec:
    """A row that does not end its subtask; rows given in a row form one subtask run."""
    return (trajectory, now, "a", now, reward, CONTINUES)


def test_coarsest_adds_the_suspect_with_fewest_values_in_the_log() -> None:
    from reprel.dynabs.settings import COARSEST
    from reprel.dynabs.update import B_TIE_COARSEST

    rule = Settings(min_support=2, edge_check=False, tie_break=COARSEST)
    # y and z change together within every run. Equal numbers of values (2 and 2): the first.
    varied = [_step(t, s, r) for t in (1, 2, 3, 4) for s, r in (((0, 0, 0), 0.0), ((0, 1, 1), 1.0))]
    done = once(varied, rule)
    assert [(c.parent, c.target, c.basis) for c in done.changes] == [
        ("y", "reward", B_TIE_COARSEST)
    ]
    # y takes a third value elsewhere in the log: z is the coarser one.
    done = once([*varied, _step(5, (1, 2, 0), 0.0)], rule)
    assert [(c.parent, c.target) for c in done.changes] == [("z", "reward")]


def test_coarsest_never_picks_a_variable_constant_within_every_subtask_run() -> None:
    from reprel.dynabs.settings import COARSEST

    rule = Settings(min_support=2, edge_check=False, tie_break=COARSEST)
    # y also takes the value 2 within run 1 (reward 0 fits both suspects), so y has three
    # values and z two; z never changes within a run. Old rule: z. Now: y.
    rows = [_step(1, (0, 0, 0), 0.0), _step(1, (0, 2, 0), 0.0), _step(2, (0, 1, 1), 1.0),
            _step(3, (0, 0, 0), 0.0), _step(4, (0, 1, 1), 1.0)]  # fmt: skip
    done = once(rows, rule)
    assert [(c.parent, c.target) for c in done.changes] == [("y", "reward")]
    # One row per run: neither suspect changes within a run, so the tie waits.
    assert once(TIE_ROWS, rule).changes == ()


def test_a_new_subtask_run_starts_after_an_ending_and_after_a_step_gap() -> None:
    from reprel.dynabs.update import _subtask_runs

    # Episode 1: two steps, the second ends the subtask; then a new run in the same episode.
    specs = [(1, (0, 0, 0), "a", (0, 0, 0), 0.0, CONTINUES),
             (1, (0, 0, 0), "a", (0, 0, 0), 0.0, COMPLETES),
             (1, (0, 1, 0), "a", (0, 1, 0), 0.0, CONTINUES),
             (2, (0, 1, 0), "a", (0, 1, 0), 0.0, CONTINUES)]  # fmt: skip
    view, _ = hand_rows(V, specs)
    assert _subtask_runs(view).tolist() == [0, 0, 1, 2]
