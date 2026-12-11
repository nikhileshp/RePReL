"""Stage 2 of ε-refinement: ``refinement="stochastic"`` on logs with several outcomes.

Miller-Madow corrected CMI and entropies, the residual that leaves out what no variable
explains, the penalised-likelihood ranking, and the loop going on through a stochastic log.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from reprel.dynabs.epsilon import cmi, cmi_corrected, removal_tests, single_cmi
from reprel.dynabs.evaluate import edge_check, model_test
from reprel.dynabs.likelihood import likelihood_score, order_by_likelihood
from reprel.dynabs.loop import NOT_DETERMINISTIC, run
from reprel.dynabs.replay import start_dbn
from reprel.dynabs.settings import EPSILON, LIKELIHOOD, STOCHASTIC, Settings
from reprel.dynabs.update import decide
from tests.dynabs_helpers import ON, Spec, dbn_of, hand_rows, switches_nodes, switches_problem
from tests.test_dynabs_evaluate import SINGLE_ROWS, TIE_ROWS, UNEXPLAINED_ROWS, V

STOCH = Settings(min_support=1, refinement=STOCHASTIC, scoring=LIKELIHOOD)


# ------------------------------------------------------------------ corrected CMI
def test_correction_is_zero_when_the_target_is_a_function_of_the_condition() -> None:
    rng = np.random.default_rng(0)
    z = rng.integers(0, 3, 600)
    x = rng.integers(0, 2, 600)
    assert cmi_corrected(x, z, z) == 0.0
    assert cmi_corrected(x, (2 * z) % 3, z) == 0.0


def test_correction_never_lowers_a_deterministic_dependence() -> None:
    rng = np.random.default_rng(0)
    z = rng.integers(0, 3, 600)
    x = rng.integers(0, 2, 600)
    target = (x + z) % 3  # a function of (x, z)
    assert cmi_corrected(x, target, z) >= cmi(x, target, z) > 0


def test_correction_removes_most_of_the_bias_of_independent_noise() -> None:
    plug, corrected = [], []
    for seed in range(200):
        rng = np.random.default_rng(seed)
        z, x, t = rng.integers(0, 3, 600), rng.integers(0, 2, 600), rng.integers(0, 2, 600)
        plug.append(cmi(x, t, z))
        corrected.append(cmi_corrected(x, t, z))
    # Plug-in bias: about (|X|-1)(|T|-1) / 2N per cell of z, i.e. 3 / 1200 here.
    assert np.mean(plug) == pytest.approx(3 / 1200, rel=0.25)
    assert abs(np.mean(corrected)) < 0.2 * np.mean(plug)


def test_a_noisy_dependence_stays_clearly_positive() -> None:
    rng = np.random.default_rng(1)
    n = 2000
    z, x = rng.integers(0, 3, n), rng.integers(0, 2, n)
    t = np.where(rng.random(n) < 0.8, x, 1 - x)  # T follows X 80% of the time
    assert cmi_corrected(x, t, z) > 0.1


# ------------------------------------------------------------------ hand-made noisy rows
def _noisy_reward_rows(n: int = 2000, seed: int = 0, follow: float = 0.8) -> list[Spec]:
    """Rows of action ``a``: reward = y with probability ``follow``, else 1 - y; x and z
    are irrelevant noise. The state does not change."""
    rng = np.random.default_rng(seed)
    specs: list[Spec] = []
    for t in range(n):
        now = (int(rng.integers(2)), int(rng.integers(2)), int(rng.integers(2)))
        y = now[1]
        reward = float(y if rng.random() < follow else 1 - y)
        specs.append((t, now, "a", now, reward, "none"))
    return specs


def test_corrected_single_cmi_separates_the_cause_from_noise() -> None:
    view, _ = hand_rows(V, _noisy_reward_rows())
    assert single_cmi(view, "y", "reward", corrected=True) > 0.1
    for noise in ("x", "z"):
        # Plug-in: positive by chance. Corrected: within a small tolerance of zero.
        assert single_cmi(view, noise, "reward") > 0
        assert single_cmi(view, noise, "reward", corrected=True) < 0.005


def test_stochastic_residual_lets_an_irrelevant_parent_go() -> None:
    view, nodes = hand_rows(V, _noisy_reward_rows())
    dbn = dbn_of(nodes, {"reward": ["x", "y", "action"], "terminated": ["action"]})
    plain = {(r.variable, r.target): r for r in removal_tests(view, dbn)}
    corrected = {(r.variable, r.target): r for r in removal_tests(view, dbn, corrected=True)}
    # Plug-in: the reward stays random given its parents, so nothing can ever be removed.
    assert plain[("x", "reward")].residual > 0.4 and not plain[("x", "reward")].passes(0.005)
    # Corrected: the other variables add nothing beyond the parents; x adds nothing beyond y.
    assert corrected[("x", "reward")].passes(0.005)
    # y is the cause: x alone does not explain the reward.
    assert not corrected[("y", "reward")].passes(0.005)


def test_stochastic_decide_adds_the_cause_and_removes_the_noise() -> None:
    view, nodes = hand_rows(V, _noisy_reward_rows())
    dbn = dbn_of(nodes, {"reward": ["x", "action"], "terminated": ["action"]})
    settings = dataclasses.replace(STOCH, epsilon=0.005, remove_edges=True)
    state = None
    # As ``feed`` does: decide again on the same rows until nothing changes. The first
    # decision adds y; removal is judged on the DBN a decision starts from, so x goes next.
    for _ in range(5):
        ledger = model_test(view, dbn, full_state=True)
        report = edge_check(view, dbn, full_state=True)
        done = decide(ledger, report, dbn, settings, state=state, view=view)
        assert not done.state.ties  # no tie rules under the stochastic refinement
        if not done.changes:
            break
        dbn, state = done.dbn, done.state
    parents = {p for p, child in dbn.edges() if child == "reward"}
    assert "y" in parents and "x" not in parents and "z" not in parents


@pytest.mark.parametrize("specs", [SINGLE_ROWS, TIE_ROWS, UNEXPLAINED_ROWS], ids=str)
def test_additions_on_a_deterministic_log_match_the_epsilon_rules(specs) -> None:  # type: ignore[no-untyped-def]
    view, nodes = hand_rows(V, specs)
    dbn = start_dbn(nodes, ["x"])
    ledger = model_test(view, dbn, full_state=True)
    report = edge_check(view, dbn, full_state=True)
    epsilon = decide(ledger, report, dbn, Settings(min_support=1, refinement=EPSILON), view=view)
    stochastic = decide(ledger, report, dbn, STOCH, view=view)
    assert stochastic.dbn.edges() == epsilon.dbn.edges()


# ------------------------------------------------------------------ likelihood ranking
def test_likelihood_prefers_the_true_parents_over_smaller_and_larger_sets() -> None:
    view, nodes = hand_rows(V, _noisy_reward_rows())
    end = {"terminated": ["action"]}
    candidates = [
        dbn_of(nodes, {"reward": ["action"], **end}),  # misses y
        dbn_of(nodes, {"reward": ["x", "y", "z", "action"], **end}),  # y plus noise
        dbn_of(nodes, {"reward": ["y", "action"], **end}),  # the truth
        dbn_of(nodes, {"reward": ["x", "action"], **end}),  # the wrong variable
    ]
    placed = order_by_likelihood([likelihood_score(view, d) for d in candidates])
    assert [r.index for r in placed][0] == 2
    assert placed[-1].index in (0, 3)


def test_likelihood_scores_every_candidate_on_the_same_targets() -> None:
    view, nodes = hand_rows(V, _noisy_reward_rows(200))
    small = likelihood_score(view, dbn_of(nodes, {"reward": ["action"]}))
    large = likelihood_score(view, dbn_of(nodes, {"reward": ["x", "y", "action"], "y": ["y"]}))
    assert [f.target for f in small.fits] == [f.target for f in large.fits]
    assert small.rows == large.rows == 200


# ------------------------------------------------------------------ settings and loop
def test_stochastic_settings_are_checked() -> None:
    with pytest.raises(ValueError, match="likelihood"):
        Settings(min_support=1, refinement=STOCHASTIC)  # default scoring is shares
    with pytest.raises(ValueError):
        Settings(min_support=2, refinement=STOCHASTIC, scoring=LIKELIHOOD)
    with pytest.raises(ValueError):
        Settings(min_support=1, refinement=STOCHASTIC, scoring=LIKELIHOOD, full_state=False)
    Settings(min_support=1, scoring=LIKELIHOOD)  # the ranking alone is allowed


def test_a_stochastic_log_no_longer_stops_the_run_and_noise_adds_no_edge() -> None:
    nodes = switches_nodes()
    start = start_dbn(nodes, [ON])
    settings = dataclasses.replace(
        STOCH, epsilon=0.005, remove_edges=True, steps_per_round=3000, round_limit=5
    )
    noisy = run(switches_problem(noisy=True), {"turn_on": [start]}, settings, 5)
    assert noisy.stop != NOT_DETERMINISTIC
    assert noisy.rounds[0].determinism["two_outcomes"] > 0
    assert noisy.rounds[0].candidates  # the log was evaluated
    # On the noisy domain the loop ends where it ends on the deterministic one.
    clean = run(switches_problem(), {"turn_on": [start]}, settings, 5)
    assert noisy.final["turn_on"].edges() == clean.final["turn_on"].edges()
