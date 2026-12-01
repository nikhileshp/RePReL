"""Tests of the sampling verifier on the made-up domains, where the answers are known.

The verifier takes a kept set (a state key) for one operator and looks for a counterexample:
two states with the same key in which the same action gives a different reward, a different
ending of the subtask, or a different next key. For ``turn_on(S)`` in Switches the right
answer is planted: ``locked(S)`` matters and ``dusty(S)`` does not.
"""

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
    """A key that holds everything that matters gives no counterexample."""
    report = verify_kept(make_verifier(), "turn_on", SWITCHES_MINIMAL)
    # pairs were really tested, so "no violation" is not an empty statement
    assert report.violations == 0 and report.pairs_tested > 0
    # the report names the kept nodes, sorted
    assert report.kept == ("locked(S)", "on(S)")


def test_missing_planted_variable_gives_violations() -> None:
    """Hiding ``locked(S)`` is detected: a locked and a free switch share a key."""
    report = verify_kept(make_verifier(), "turn_on", frozenset({"on(S)"}))
    assert report.violations > 0 and not report.passed


def test_illegal_and_out_of_scope_proposals_are_counted_and_never_reported() -> None:
    """A counterexample is always a pair of legal states in which the operator can run.

    Otherwise the verifier could "find" violations in situations that never occur.
    """
    dom = Grabber(n_items=3)
    v = make_verifier(dom, semantics=SubtaskSemantics(fail_on_precondition_break=True))
    report = verify_kept(v, "get", GRABBER_ROLE)
    # illegal proposals did occur and were counted, and counterexamples were found too
    assert report.invalid_proposals > 0 and report.violations > 0
    adapter = make_adapter(dom)
    # both states of every stored counterexample are legal and satisfy the precondition
    for cx in report.counterexamples:
        op = GET.instantiate(cx.args)
        for s in (cx.state_a, cx.state_b):
            assert adapter.is_valid(s) and op.precondition_holds(s, signature=dom.predicates)


def test_pairs_with_different_keys_are_rejected_and_full_state_is_vacuous() -> None:
    """With the full state as key no two different states share a key, and that is not a pass."""
    v = make_verifier()
    # the "none" abstraction uses the whole ground state as the key
    report = v.verify(TURN_ON, make_abstraction("none"))
    # every proposed second state has another key and is rejected: nothing can be tested
    assert report.pairs_tested == 0 and report.pairs_rejected > 0
    # the report says so (vacuous) instead of claiming the abstraction passed
    assert report.vacuous and not report.passed


def test_states_outside_the_operators_precondition_are_counted_as_out_of_scope() -> None:
    """Perturbed states in which the operator could not run are set aside and counted."""
    # with on(S) hidden, switching S on by perturbation leaves the scope of turn_on(S)
    report = verify_kept(make_verifier(), "turn_on", frozenset({"locked(S)"}))
    assert report.out_of_scope > 0
    # and no such state made it into a counterexample
    for cx in report.counterexamples:
        assert TURN_ON.instantiate(cx.args).precondition_holds(cx.state_b)


def _outcome(reward: float = 0.0, terminated: bool = False, failed: bool = False) -> SubtaskOutcome:
    """A subtask outcome with the given reward and ending; the next state is a dummy."""
    empty = State(frozenset(), frozenset())
    return SubtaskOutcome(empty, reward, reward, terminated, failed, False)


def test_outcomes_are_compared_on_reward_ending_and_next_key() -> None:
    """``compare_outcomes`` names each of the three ways two outcomes can differ."""
    a = _outcome()
    # identical outcomes and next keys: no difference
    assert compare_outcomes(a, a, "k", "k") == ()
    assert compare_outcomes(a, _outcome(reward=1.0), "k", "k") == ("reward",)
    # completing and failing both count as a different ending
    assert compare_outcomes(a, _outcome(terminated=True), "k", "k") == ("terminal",)
    assert compare_outcomes(a, _outcome(failed=True), "k", "k") == ("terminal",)
    assert compare_outcomes(a, a, "k", "other") == ("next_key",)


def test_next_key_is_not_compared_once_the_subtask_has_ended() -> None:
    """After the subtask has ended the learner uses no next state, so its key is irrelevant."""
    done = _outcome(terminated=True)
    assert compare_outcomes(done, done, "k", "other") == ()


def test_stochastic_domain_is_refused() -> None:
    """Single steps can only be compared in a deterministic domain; Noisy raises an error."""
    v = make_verifier(Noisy())
    with pytest.raises(ValueError, match="deterministic"):
        verify_kept(v, "turn_on", SWITCHES_MINIMAL)


# One domain where attribution has work to do, and one with an ungrounded action.
@pytest.mark.parametrize("which", ["switches", "grabber"])
def test_simulator_steps_are_counted_exactly(which: str) -> None:
    """The verifier's cost counters equal the number of steps the simulator really made."""
    # the Counting* domains count the calls to step() themselves
    if which == "switches":
        dom: CountingSwitches | CountingGrabber = CountingSwitches()
        v, operator, kept = make_verifier(dom, pairs=150), "turn_on", frozenset({"on(S)"})
    else:
        dom = CountingGrabber(n_items=3)
        v, operator, kept = make_verifier(dom, pairs=150), "get", GRABBER_ROLE
    before = dom.calls  # steps made while building the node sets are not the verifier's
    report = verify_kept(v, operator, kept)
    # exploration, testing and attribution steps together account for every call
    assert report.counters.simulator_steps == dom.calls - before
    assert report.counters.verifier_calls == 1
    if which == "switches":  # pairs that differ in two nodes are reduced by extra steps
        assert report.counters.attribution_steps > 0


def test_same_seed_and_kept_set_give_the_same_report() -> None:
    """A verifier run is reproducible from its seed."""
    a = verify_kept(make_verifier(seed=4), "turn_on", frozenset({"on(S)"}))
    b = verify_kept(make_verifier(seed=4), "turn_on", frozenset({"on(S)"}))
    assert (a.violations, a.pairs_tested, a.counterexamples) == (
        b.violations, b.pairs_tested, b.counterexamples,
    )  # fmt: skip


# ------------------------------------------------------------------ A5c: attribution
def test_violations_are_attributed_to_the_planted_node() -> None:
    """Every counterexample blames ``locked(S)`` and nothing else.

    A sampled pair usually differs in several hidden nodes at once (for example also in
    ``dusty(S)``); attribution has to single out the one that causes the difference.
    """
    report = verify_kept(make_verifier(), "turn_on", frozenset({"on(S)"}))
    assert report.counterexamples
    assert {cx.responsible for cx in report.counterexamples} == {("locked(S)",)}
    # blame counts all violations, including those not stored as examples
    assert set(report.blame) == {("locked(S)",)}


def test_stored_pair_differs_only_in_the_responsible_nodes() -> None:
    """A stored counterexample is the reduced pair: the two states differ in the cause only."""
    v = make_verifier()
    report = verify_kept(v, "turn_on", frozenset({"on(S)"}))
    # all nodes that were hidden in this run
    hidden = [n for n in v.node_sets["turn_on"].state_nodes() if n.name != "on(S)"]
    for cx in report.counterexamples:
        op = TURN_ON.instantiate(cx.args)
        # the hidden nodes whose atoms differ between the two states are exactly the blamed
        # ones, so a reader of the counterexample sees the cause in isolation
        assert changed_nodes(cx.state_a, cx.state_b, op, hidden) == set(cx.responsible)
        assert cx.minimal


def test_joint_cause_names_both_nodes() -> None:
    """When two nodes matter only together, they are blamed together."""
    # in SwitchesJoint a switch is blocked only if it is both locked and jammed
    report = verify_kept(make_verifier(SwitchesJoint()), "turn_on", frozenset({"on(S)"}))
    blamed = set(report.blame)
    assert ("jammed(S)", "locked(S)") in blamed
    # single blame occurs too (when the other node already holds in both states), but
    # nothing outside these two nodes is ever blamed
    assert blamed <= {("jammed(S)", "locked(S)"), ("jammed(S)",), ("locked(S)",)}


# ------------------------------------------------------------------ A5d: coverage and pass rule
def test_correct_set_passes_with_every_hidden_node_accounted_for() -> None:
    """A pass requires enough evidence for every hidden node, not just "nothing found"."""
    # a larger budget, so that every hidden node is contrasted often enough
    v = make_verifier(pairs=2000, explore_episodes=100)
    report = verify_kept(v, "turn_on", SWITCHES_MINIMAL)
    # passed: no ordinary violation; sound: no exception either
    assert report.passed and report.sound
    assert set(report.coverage.values()) == {"covered"}
    # for dusty(S): at least 299 clean pairs, which puts the 95% upper bound on its
    # violation rate at or below 1%
    assert report.bound["dusty(S)"] <= 0.01 and report.contrasted["dusty(S)"] >= 299


def test_too_few_clean_pairs_is_under_sampled_and_does_not_pass() -> None:
    """Finding nothing on only 20 pairs is reported as too little evidence."""
    report = verify_kept(make_verifier(pairs=20), "turn_on", SWITCHES_MINIMAL)
    assert report.violations == 0 and not report.passed
    assert "under_sampled" in report.coverage.values()


def test_node_that_cannot_vary_in_scope_is_fixed() -> None:
    """A hidden node that is constant wherever the operator runs is "fixed".

    It cannot be contrasted, and it does not need to be: it cannot make two in-scope states
    differ.
    """
    report = verify_kept(make_verifier(Grabber(n_items=3), pairs=300), "get", GRABBER_ROLE)
    assert report.coverage["stored(X)"] == "fixed"  # a stored item cannot be fetched
    assert report.coverage["at(m1,Pos)"] == "fixed"  # the marker never moves


def test_other_node_with_a_single_object_has_no_groundings() -> None:
    """With one switch there is no "other" switch, so the Q nodes stand for nothing."""
    report = verify_kept(make_verifier(Switches(n=1)), "turn_on", SWITCHES_MINIMAL)
    assert report.coverage["on(Q)"] == "no_groundings"


def test_node_that_only_ever_changes_the_key_is_never_contrasted() -> None:
    """If changing a node always changes the key, no same-key pair can test that node."""
    v = make_verifier()
    from tests.verification_helpers import abstraction_for

    # the abstraction keeps on(S) and locked(S), but the verifier is told that nothing is
    # kept (kept=frozenset()), so it perturbs those two nodes as well
    report = v.verify(TURN_ON, abstraction_for(v, "turn_on", SWITCHES_MINIMAL), kept=frozenset())
    # every pair that differs in locked(S) has two different keys and is rejected
    assert report.coverage["locked(S)"] == "never_contrasted"
    # dusty(S) is not in the key, so pairs that differ in it are tested as usual
    assert report.coverage["dusty(S)"] in ("covered", "under_sampled")


def test_keeping_everything_is_vacuous_and_does_not_pass() -> None:
    """With every node kept there is nothing to perturb; that is reported, not passed."""
    v = make_verifier()
    everything = frozenset(n.name for n in v.node_sets["turn_on"].state_nodes())
    report = verify_kept(v, "turn_on", everything)
    assert report.vacuous and not report.passed and report.hidden == ()


def test_operator_with_no_base_states_does_not_pass() -> None:
    """Without any recorded state for the operator nothing was tested, so it cannot pass."""
    # no exploration episodes: no base states
    report = verify_kept(make_verifier(explore_episodes=0), "turn_on", SWITCHES_MINIMAL)
    assert report.base_states == 0 and not report.passed


def test_bound_formula_and_thresholds() -> None:
    """The upper bound on the violation rate and the coverage labels follow their formulas."""
    from reprel.verification.report import coverage_status, upper_bound

    # with no clean pair nothing is known
    assert upper_bound(0) == 1.0
    # n clean pairs: the largest rate that still gives n clean pairs with probability 5%
    assert upper_bound(300) == pytest.approx(1 - 0.05 ** (1 / 300))
    # arguments: has groundings, attempts, in scope, contrasted, bound, allowed rate.
    # 10 clean pairs are too few for a 1% bound, 300 are enough.
    assert coverage_status(True, 50, 10, 10, upper_bound(10), 0.01) == "under_sampled"
    assert coverage_status(True, 400, 300, 300, upper_bound(300), 0.01) == "covered"


def test_abstract_state_count_is_reported() -> None:
    """The report gives the number of distinct keys among the base states."""
    v = make_verifier()
    small = verify_kept(v, "turn_on", frozenset({"on(S)"}))
    large = verify_kept(v, "turn_on", SWITCHES_MINIMAL)
    # keeping one more node that varies gives more distinct keys
    assert 0 < small.abstract_states < large.abstract_states
    assert np.isfinite(small.abstract_states)


def test_focus_spends_the_whole_budget_on_pairs_that_differ_in_the_named_node() -> None:
    """``focus`` restricts testing to pairs that can answer whether one node matters.

    The pruning phase of ``refine`` uses it: after hiding one node, all pairs should bear on
    that node, otherwise the evidence for it would be too thin.
    """
    v = make_verifier(pairs=300)
    # without focus the 300 pairs are spread over all hidden nodes
    spread = verify_kept(v, "turn_on", SWITCHES_MINIMAL)
    from tests.verification_helpers import abstraction_for

    focused = v.verify(
        TURN_ON, abstraction_for(v, "turn_on", SWITCHES_MINIMAL), focus=frozenset({"locked(Q)"})
    )
    # with focus every one of the 300 tested pairs differs in locked(Q)
    assert spread.contrasted["locked(Q)"] < 300 == focused.contrasted["locked(Q)"]
    # which is enough evidence to call the node covered
    assert focused.pairs_tested == 300 and focused.coverage["locked(Q)"] == "covered"
