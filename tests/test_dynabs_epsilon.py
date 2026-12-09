"""ε-refinement at ε = 0 makes the decisions of exact refinement (plan 2026-12-08)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from reprel.dynabs.epsilon import cmi, removal_tests, single_cmi
from reprel.dynabs.evaluate import edge_check, model_test
from reprel.dynabs.replay import start_dbn
from reprel.dynabs.settings import EPSILON, Settings
from reprel.dynabs.update import decide
from tests.dynabs_helpers import DUSTY, LOCKED, ON, TRUE_SWITCHES, dbn_of, hand_rows, switches_rows
from tests.test_dynabs_evaluate import SINGLE_ROWS, TIE_ROWS, UNEXPLAINED_ROWS, V
from tests.test_dynabs_update import CHAIN, _chain


def test_cmi_is_exactly_zero_without_a_proven_pair_and_log_two_for_a_copy() -> None:
    rng = np.random.default_rng(0)
    z = rng.integers(0, 3, 600)
    x = rng.integers(0, 2, 600)
    assert cmi(x, z, z) == 0.0
    assert cmi(x, (x + z) % 3, z) == pytest.approx(np.log(2), abs=0.01)


def test_single_cmi_is_positive_for_the_proven_variable_only() -> None:
    view, _ = hand_rows(V, SINGLE_ROWS)
    assert single_cmi(view, "y", "reward") > 0
    assert single_cmi(view, "x", "reward") == 0.0 and single_cmi(view, "z", "reward") == 0.0
    # A tie: y and z always change together, so neither carries anything given the other.
    view, _ = hand_rows(V, TIE_ROWS)
    assert single_cmi(view, "y", "reward") == 0.0 and single_cmi(view, "z", "reward") == 0.0


def _both(view, dbn, settings: Settings):  # type: ignore[no-untyped-def]
    """The decision under the exact rules and under ε = 0."""
    ledger = model_test(view, dbn, full_state=True)
    report = edge_check(view, dbn, full_state=True) if settings.edge_check else None
    exact = decide(ledger, report, dbn, settings, view=view)
    epsilon = decide(
        ledger, report, dbn, dataclasses.replace(settings, refinement=EPSILON), view=view
    )
    return exact, epsilon


@pytest.mark.parametrize("specs", [SINGLE_ROWS, TIE_ROWS, UNEXPLAINED_ROWS], ids=str)
@pytest.mark.parametrize("edge_check_on", [True, False])
def test_additions_and_ties_match_the_exact_rules(specs, edge_check_on: bool) -> None:  # type: ignore[no-untyped-def]
    view, nodes = hand_rows(V, specs)
    dbn = start_dbn(nodes, ["x"])
    exact, epsilon = _both(view, dbn, Settings(min_support=1, edge_check=edge_check_on))
    assert epsilon.dbn.edges() == exact.dbn.edges()
    assert epsilon.state.ties == exact.state.ties


@pytest.mark.parametrize("varied", [0, 1])
def test_removal_on_the_chain_matches_the_exact_rules(varied: int) -> None:
    view, nodes = hand_rows(V, _chain())
    dbn = dbn_of(nodes, CHAIN)
    settings = Settings(min_support=1, remove_edges=True, removal_min_varied=varied)
    exact, epsilon = _both(view, dbn, settings)
    assert epsilon.dbn.edges() == exact.dbn.edges()
    removed = lambda d: [(c.parent, c.target) for c in d.changes if c.action == "remove"]  # noqa: E731
    assert removed(epsilon) == removed(exact)


@pytest.mark.parametrize("varied", [0, 1])
def test_removal_of_edges_never_compared_matches_the_exact_rules(varied: int) -> None:
    _, view, nodes = switches_rows()
    wide = dbn_of(nodes, {**TRUE_SWITCHES, "reward": [ON, LOCKED, DUSTY, "action"]})
    settings = Settings(min_support=1, remove_edges=True, removal_min_varied=varied)
    exact, epsilon = _both(view, wide, settings)
    assert epsilon.dbn.edges() == exact.dbn.edges()


def test_removal_quantities_of_a_target_its_parents_explain() -> None:
    view, nodes = hand_rows(V, _chain())
    tests = {(r.variable, r.target): r for r in removal_tests(view, dbn_of(nodes, CHAIN))}
    # z adds nothing about the reward given its other parents: the removal may go ahead.
    assert tests[("z", "reward")].passes(0.0)


def test_epsilon_refinement_settings_are_checked() -> None:
    with pytest.raises(ValueError):
        Settings(refinement="other")
    with pytest.raises(ValueError):
        Settings(min_support=1, refinement=EPSILON, epsilon=-0.1)
    with pytest.raises(ValueError):
        Settings(min_support=2, refinement=EPSILON)
    with pytest.raises(ValueError):
        Settings(min_support=1, refinement=EPSILON, full_state=False)
