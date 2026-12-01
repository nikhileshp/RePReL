import numpy as np
import pytest

from reprel.abstraction import make_abstraction
from reprel.core.state import State
from reprel.execution.subtask import SubtaskOutcome, SubtaskSemantics
from reprel.verification.adapter import make_adapter
from reprel.verification.perturb import changed_nodes
from reprel.verification.verifier import compare_outcomes
from tests.synthetic_domains import (
    GET,
    TURN_ON,
    CountingGrabber,
    CountingSwitches,
    Grabber,
    Noisy,
    Switches,
    SwitchesJoint,
)
from tests.verification_helpers import (
    GRABBER_ROLE,
    SWITCHES_MINIMAL,
    make_verifier,
    verify_kept,
)


# ------------------------------------------------------------------ A5b: pairing and comparison
def test_correct_kept_set_has_no_violation() -> None:
    report = verify_kept(make_verifier(), "turn_on", SWITCHES_MINIMAL)
    assert report.violations == 0 and report.pairs_tested > 0
    assert report.kept == ("locked(S)", "on(S)")


def test_missing_planted_variable_gives_violations() -> None:
    report = verify_kept(make_verifier(), "turn_on", frozenset({"on(S)"}))
    assert report.violations > 0 and not report.passed


def test_illegal_and_out_of_scope_proposals_are_counted_and_never_reported() -> None:
    dom = Grabber(n_items=3)
    v = make_verifier(dom, semantics=SubtaskSemantics(fail_on_precondition_break=True))
    report = verify_kept(v, "get", GRABBER_ROLE)
    assert report.invalid_proposals > 0 and report.violations > 0
    adapter = make_adapter(dom)
    for cx in report.counterexamples:
        op = GET.instantiate(cx.args)
        for s in (cx.state_a, cx.state_b):
            assert adapter.is_valid(s) and op.precondition_holds(s, signature=dom.predicates)


def test_pairs_with_different_keys_are_rejected_and_full_state_is_vacuous() -> None:
    v = make_verifier()
    report = v.verify(TURN_ON, make_abstraction("none"))
    assert report.pairs_tested == 0 and report.pairs_rejected > 0
    assert report.vacuous and not report.passed


def test_states_outside_the_operators_precondition_are_counted_as_out_of_scope() -> None:
    # with on(S) hidden, switching S on by perturbation leaves the scope of turn_on(S)
    report = verify_kept(make_verifier(), "turn_on", frozenset({"locked(S)"}))
    assert report.out_of_scope > 0
    for cx in report.counterexamples:
        assert TURN_ON.instantiate(cx.args).precondition_holds(cx.state_b)


def _outcome(reward: float = 0.0, terminated: bool = False, failed: bool = False) -> SubtaskOutcome:
    empty = State(frozenset(), frozenset())
    return SubtaskOutcome(empty, reward, reward, terminated, failed, False)


def test_outcomes_are_compared_on_reward_ending_and_next_key() -> None:
    a = _outcome()
    assert compare_outcomes(a, a, "k", "k") == ()
    assert compare_outcomes(a, _outcome(reward=1.0), "k", "k") == ("reward",)
    assert compare_outcomes(a, _outcome(terminated=True), "k", "k") == ("terminal",)
    assert compare_outcomes(a, _outcome(failed=True), "k", "k") == ("terminal",)
    assert compare_outcomes(a, a, "k", "other") == ("next_key",)


def test_next_key_is_not_compared_once_the_subtask_has_ended() -> None:
    done = _outcome(terminated=True)
    assert compare_outcomes(done, done, "k", "other") == ()


def test_stochastic_domain_is_refused() -> None:
    v = make_verifier(Noisy())
    with pytest.raises(ValueError, match="deterministic"):
        verify_kept(v, "turn_on", SWITCHES_MINIMAL)


@pytest.mark.parametrize("which", ["switches", "grabber"])
def test_simulator_steps_are_counted_exactly(which: str) -> None:
    if which == "switches":
        dom: CountingSwitches | CountingGrabber = CountingSwitches()
        v, operator, kept = make_verifier(dom, pairs=150), "turn_on", frozenset({"on(S)"})
    else:
        dom = CountingGrabber(n_items=3)
        v, operator, kept = make_verifier(dom, pairs=150), "get", GRABBER_ROLE
    before = dom.calls  # steps made while building the node sets are not the verifier's
    report = verify_kept(v, operator, kept)
    assert report.counters.simulator_steps == dom.calls - before
    assert report.counters.verifier_calls == 1
    if which == "switches":  # pairs that differ in two nodes are reduced by extra steps
        assert report.counters.attribution_steps > 0


def test_same_seed_and_kept_set_give_the_same_report() -> None:
    a = verify_kept(make_verifier(seed=4), "turn_on", frozenset({"on(S)"}))
    b = verify_kept(make_verifier(seed=4), "turn_on", frozenset({"on(S)"}))
    assert (a.violations, a.pairs_tested, a.counterexamples) == (
        b.violations, b.pairs_tested, b.counterexamples,
    )  # fmt: skip


# ------------------------------------------------------------------ A5c: attribution
def test_violations_are_attributed_to_the_planted_node() -> None:
    report = verify_kept(make_verifier(), "turn_on", frozenset({"on(S)"}))
    assert report.counterexamples
    assert {cx.responsible for cx in report.counterexamples} == {("locked(S)",)}
    assert set(report.blame) == {("locked(S)",)}


def test_stored_pair_differs_only_in_the_responsible_nodes() -> None:
    v = make_verifier()
    report = verify_kept(v, "turn_on", frozenset({"on(S)"}))
    hidden = [n for n in v.node_sets["turn_on"].state_nodes() if n.name != "on(S)"]
    for cx in report.counterexamples:
        op = TURN_ON.instantiate(cx.args)
        assert changed_nodes(cx.state_a, cx.state_b, op, hidden) == set(cx.responsible)
        assert cx.minimal


def test_joint_cause_names_both_nodes() -> None:
    report = verify_kept(make_verifier(SwitchesJoint()), "turn_on", frozenset({"on(S)"}))
    blamed = set(report.blame)
    assert ("jammed(S)", "locked(S)") in blamed
    assert blamed <= {("jammed(S)", "locked(S)"), ("jammed(S)",), ("locked(S)",)}


# ------------------------------------------------------------------ A5d: coverage and pass rule
def test_correct_set_passes_with_every_hidden_node_accounted_for() -> None:
    v = make_verifier(pairs=2000, explore_episodes=100)
    report = verify_kept(v, "turn_on", SWITCHES_MINIMAL)
    assert report.passed and report.sound
    assert set(report.coverage.values()) == {"covered"}
    assert report.bound["dusty(S)"] <= 0.01 and report.contrasted["dusty(S)"] >= 299


def test_too_few_clean_pairs_is_under_sampled_and_does_not_pass() -> None:
    report = verify_kept(make_verifier(pairs=20), "turn_on", SWITCHES_MINIMAL)
    assert report.violations == 0 and not report.passed
    assert "under_sampled" in report.coverage.values()


def test_node_that_cannot_vary_in_scope_is_fixed() -> None:
    report = verify_kept(make_verifier(Grabber(n_items=3), pairs=300), "get", GRABBER_ROLE)
    assert report.coverage["stored(X)"] == "fixed"  # a stored item cannot be fetched
    assert report.coverage["at(m1,Pos)"] == "fixed"  # the marker never moves


def test_other_node_with_a_single_object_has_no_groundings() -> None:
    report = verify_kept(make_verifier(Switches(n=1)), "turn_on", SWITCHES_MINIMAL)
    assert report.coverage["on(Q)"] == "no_groundings"


def test_node_that_only_ever_changes_the_key_is_never_contrasted() -> None:
    v = make_verifier()
    from tests.verification_helpers import abstraction_for

    report = v.verify(TURN_ON, abstraction_for(v, "turn_on", SWITCHES_MINIMAL), kept=frozenset())
    assert report.coverage["locked(S)"] == "never_contrasted"
    assert report.coverage["dusty(S)"] in ("covered", "under_sampled")


def test_keeping_everything_is_vacuous_and_does_not_pass() -> None:
    v = make_verifier()
    everything = frozenset(n.name for n in v.node_sets["turn_on"].state_nodes())
    report = verify_kept(v, "turn_on", everything)
    assert report.vacuous and not report.passed and report.hidden == ()


def test_operator_with_no_base_states_does_not_pass() -> None:
    report = verify_kept(make_verifier(explore_episodes=0), "turn_on", SWITCHES_MINIMAL)
    assert report.base_states == 0 and not report.passed


def test_bound_formula_and_thresholds() -> None:
    from reprel.verification.report import coverage_status, upper_bound

    assert upper_bound(0) == 1.0
    assert upper_bound(300) == pytest.approx(1 - 0.05 ** (1 / 300))
    assert coverage_status(True, 50, 10, 10, upper_bound(10), 0.01) == "under_sampled"
    assert coverage_status(True, 400, 300, 300, upper_bound(300), 0.01) == "covered"


def test_abstract_state_count_is_reported() -> None:
    v = make_verifier()
    small = verify_kept(v, "turn_on", frozenset({"on(S)"}))
    large = verify_kept(v, "turn_on", SWITCHES_MINIMAL)
    assert 0 < small.abstract_states < large.abstract_states
    assert np.isfinite(small.abstract_states)


def test_focus_spends_the_whole_budget_on_pairs_that_differ_in_the_named_node() -> None:
    v = make_verifier(pairs=300)
    spread = verify_kept(v, "turn_on", SWITCHES_MINIMAL)
    from tests.verification_helpers import abstraction_for

    focused = v.verify(
        TURN_ON, abstraction_for(v, "turn_on", SWITCHES_MINIMAL), focus=frozenset({"locked(Q)"})
    )
    assert spread.contrasted["locked(Q)"] < 300 == focused.contrasted["locked(Q)"]
    assert focused.pairs_tested == 300 and focused.coverage["locked(Q)"] == "covered"
