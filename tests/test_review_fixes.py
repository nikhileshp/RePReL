"""Regression tests for problems found while reading the code after it was written.

Each test names the problem it pins down. They use the small synthetic domains of
``tests/synthetic_domains.py``.
"""

from __future__ import annotations

import numpy as np

from reprel.core.state import State
from reprel.execution.subtask import SubtaskSemantics
from reprel.planning.operators import Goal, OperatorInstance
from reprel.verification.counters import Counters
from reprel.verification.exceptions import ExceptionPolicy
from reprel.verification.refine import refine
from reprel.verification.sources import explored_states
from tests.synthetic_domains import GET, Grabber, GrabberPlanner, Switches
from tests.verification_helpers import GRABBER_ROLE, abstraction_for, make_verifier, verify_kept

# Subtask semantics used on Grabber here: a wrong grab ends the subtask as failed.
FAIL = SubtaskSemantics(fail_on_precondition_break=True)


def test_ignored_exceptions_do_not_count_against_the_evidence_for_a_node() -> None:
    """Evidence for hiding a node is about ordinary violations, not about exceptions.

    With only the role nodes kept on Grabber, every violation caused by another item's
    position is an exception. Those pairs used to be subtracted from the clean pairs, which
    left the node "under_sampled" and unprunable under the ``never`` policy.
    """
    v = make_verifier(Grabber(n_items=3), pairs=320, semantics=FAIL)
    report = v.verify(
        GET, abstraction_for(v, "get", GRABBER_ROLE), focus=frozenset({"at(Q,Pos)"})
    )
    # there are violations, and all of them are wrong-object steps
    assert report.violations > 0 and report.violations == report.exception_violations
    # so the node is sufficiently sampled as far as ordinary violations go
    assert report.coverage["at(Q,Pos)"] == "covered"


def test_from_everything_the_never_policy_prunes_other_object_nodes() -> None:
    """Starting with all nodes and leaving exceptions alone ends at the role nodes."""
    v = make_verifier(Grabber(n_items=3), pairs=320, semantics=FAIL)
    everything = frozenset(n.name for n in v.node_sets["get"].state_nodes())
    result = refine(v, GET, everything, policy=ExceptionPolicy("never"))
    assert result.final == GRABBER_ROLE
    # what was left alone is reported, and it is all exceptions
    assert result.residual and all(cx.in_exception_set for cx in result.residual)


def test_a_pair_is_counted_once_however_often_it_is_drawn() -> None:
    """Repeated draws of one pair must not inflate the number of pairs tested.

    With a single switch and only ``locked(S)`` kept, a base state has exactly one legal,
    in-scope second state (the one with ``dusty(S)`` flipped). The budget of 600 pairs cannot
    be met, and the count must stop at one pair per base state.
    """
    v = make_verifier(Switches(n=1), pairs=600)
    report = verify_kept(v, "turn_on", frozenset({"locked(S)"}))
    assert 0 < report.pairs_tested <= report.base_states
    assert report.contrasted["dusty(S)"] == report.pairs_tested


def test_exploration_ends_when_the_planned_operator_cannot_run() -> None:
    """A planner that keeps proposing an operator whose precondition is false must not hang.

    The stub always plans ``get(i2)``. Once random play has grabbed ``i1``, the precondition
    of ``get(i2)`` (nothing held) is false and no step can be taken for it; the episode has to
    end there instead of asking the planner again for ever.
    """

    class _Stubborn(GrabberPlanner):
        def plan(self, state: State, goal: Goal) -> list[OperatorInstance]:
            return [self.get.instantiate(("i2",))]

    dom = Grabber(n_items=2, max_steps=30)
    found = explored_states(dom, _Stubborn(), np.random.default_rng(0), 20, Counters())
    assert found  # it returned, with the in-scope states met before each dead end
    assert all(op.precondition_holds(s, signature=dom.predicates) for s, op in found)


def test_boolean_overrides_are_read_as_booleans() -> None:
    """``--set key=false`` must give False, not the non-empty (hence true) string "false"."""
    from reprel.config import parse_overrides

    parsed = parse_overrides(["domain.distinct_pickups=false", "a.b=true", "c=null", "d=False"])
    assert parsed == {"domain": {"distinct_pickups": False}, "a": {"b": True}, "c": None,
                      "d": False}  # fmt: skip
    # other values are unchanged: numbers, lists and plain words
    assert parse_overrides(["x=3", "y=[0,1]", "z=eight"]) == {"x": 3, "y": [0, 1], "z": "eight"}


def test_dominance_report_also_counts_violating_cells_outside_the_scope() -> None:
    """Without failure termination a subtask runs on after a wrong grab, outside its scope.

    Cells counted over in-scope states alone miss what happens there, so the report gives
    both counts. With failure termination the subtask never leaves its scope and the two
    counts are equal.
    """
    from reprel.abstraction.node_abstraction import NodeAbstraction
    from reprel.abstraction.nodes import build_node_sets
    from reprel.verification.adapter import make_adapter
    from reprel.verification.ground import ExactSolutions, dominance_report

    dom = Grabber(n_items=2, distinct=True)
    planner = GrabberPlanner()
    abstraction = NodeAbstraction(
        {"get": GRABBER_ROLE}, build_node_sets(dom, planner.operator_specs)
    )
    op = planner.get.instantiate(("i2",))
    reports = {}
    for failing in (False, True):
        semantics = SubtaskSemantics(reward="intrinsic", fail_on_precondition_break=failing)
        solutions = ExactSolutions(
            dom, make_adapter(dom), planner.operator_specs, semantics, 0.9, Counters()
        )
        reports[failing] = dominance_report(solutions.solution(op), abstraction, 0.9)
    # carrying on with the wrong item held: more goes wrong than the in-scope count shows
    assert reports[False].violating_cells_reachable > reports[False].violating_cells
    # with failure termination nothing is reachable outside the scope
    assert reports[True].violating_cells_reachable == reports[True].violating_cells > 0


def test_exception_pairs_can_be_split_by_a_domain_supplied_kind() -> None:
    """The exact report splits wrong-object pairs by a label the domain chooses.

    On Grabber with shared positions the label says whether the hand is on the wanted item's
    position ("tie": the lower-numbered item wins) or elsewhere ("away").
    """
    from reprel.abstraction.node_abstraction import NodeAbstraction
    from reprel.abstraction.nodes import build_node_sets
    from reprel.verification.adapter import make_adapter
    from reprel.verification.ground import ExactSolutions, dominance_report
    from tests.synthetic_domains import hand_position

    def kind(op: OperatorInstance, state: State) -> str:
        own = [a.args[1] for a in state.atoms_with("at") if a.args[0] == op.args[0]]
        return "tie" if own and own[0] == hand_position(state) else "away"

    dom = Grabber(n_items=2)  # items may share a position
    planner = GrabberPlanner()
    abstraction = NodeAbstraction(
        {"get": GRABBER_ROLE}, build_node_sets(dom, planner.operator_specs)
    )
    solutions = ExactSolutions(
        dom, make_adapter(dom), planner.operator_specs, FAIL, 0.9, Counters()
    )
    report = dominance_report(
        solutions.solution(planner.get.instantiate(("i2",))), abstraction, 0.9, kind=kind
    )
    assert set(report.by_kind) == {"away", "tie"}
    pairs = sum(count for count, _, _ in report.by_kind.values())
    optimal = sum(best for _, best, _ in report.by_kind.values())
    assert pairs == report.exception_pairs
    # with i1 on the wanted item's position, grabbing fails and nothing better exists there:
    # those states are unachievable, so they are not counted as optimal choices
    assert optimal == report.exception_pairs_optimal == 0
    # for get(i1) the lower-numbered item is the wanted one, so there is no tie at all
    first = dominance_report(
        solutions.solution(planner.get.instantiate(("i1",))), abstraction, 0.9, kind=kind
    )
    assert set(first.by_kind) == {"away"}


def test_taxi_adapter_labels_wrong_pickups_as_away_or_tie() -> None:
    """Taxi's label: "tie" when the taxi stands on the wanted passenger's cell."""
    from reprel.core.atoms import Atom
    from reprel.domains.taxi import TaxiDomain
    from reprel.domains.taxi_adapter import TaxiAdapter
    from reprel.domains.taxi_planning import PICKUP

    dom = TaxiDomain(num_passengers=2, layout="five")
    adapter = TaxiAdapter(dom)
    base = dom.reset(np.random.default_rng(0))
    walls = {a for a in base.atoms if a.pred == "wall"}

    def state(taxi: str) -> State:
        atoms = {f"at(taxi,{taxi})", "at(p1,l_4_0)", "dest(p1,l_0_4)", "at(p2,l_4_0)",
                 "dest(p2,l_0_0)"}  # fmt: skip
        return State(frozenset(walls | {Atom.parse(t) for t in atoms}), base.objects)

    op = PICKUP.instantiate(("p2",))
    assert adapter.exception_kind(op, state("l_4_0")) == "tie"
    assert adapter.exception_kind(op, state("l_2_2")) == "away"


class _MiddleFirst(GrabberPlanner):
    """Fetches item 2 first, then 1, then 3. While item 2 is fetched, a lower-numbered and
    a higher-numbered item are both still lying around, so the two can be swapped. (The
    standard planner goes in ascending order, under which a lower-numbered item is never
    left to win a tie.)"""

    ORDER = ("i2", "i1", "i3")

    def plan(self, state: State, goal: Goal) -> list[OperatorInstance]:
        plan = super().plan(state, goal)
        # A held item is still stored first: its ``put`` is the plan's first operator and
        # has no ``get`` before it. The remaining items are taken in the order above.
        first = plan[:1] if plan and plan[0].name == "put" else []
        rest = plan[len(first) :]
        items = [name for name in self.ORDER if any(op.args[0] == name for op in rest)]
        ordered = list(first)
        for item in items:
            ordered += [op for op in rest if op.args[0] == item]
        return ordered


def _erased_run(distinct: bool, middle_first: bool = False) -> object:
    """Refine get(X) on Grabber, fixing exceptions, with other items' names erased."""
    from reprel.abstraction.nodes import build_node_sets
    from reprel.verification.adapter import make_adapter
    from reprel.verification.verifier import Verifier

    dom = Grabber(n_items=3, distinct=distinct)
    planner = _MiddleFirst() if middle_first else GrabberPlanner()
    v = Verifier(
        dom, planner, make_adapter(dom), build_node_sets(dom, planner.operator_specs), FAIL,
        pairs=320, explore_episodes=60,
    )  # fmt: skip
    return refine(v, GET, frozenset(), policy=ExceptionPolicy("always"), other_names="erased")


def test_erased_names_are_tested_by_swapping_other_objects() -> None:
    """With names erased, two states that swap other items share a key and must be compared.

    When items may share a position and a lower-numbered item can still be lying there,
    which item ``grab`` takes depends on its number, which an erased key does not hold. The
    verifier has to produce such pairs (by also perturbing the kept other-object nodes) and
    report what no added node can fix.
    """
    result = _erased_run(distinct=False, middle_first=True)
    assert "at(Q,Pos)" in result.final  # type: ignore[attr-defined]
    left = result.residual  # type: ignore[attr-defined]
    assert left and any("at(Q,Pos)" in cx.responsible for cx in left)
    skipped = [s for s in result.steps if s.action == "skip"]  # type: ignore[attr-defined]
    assert any(s.reason == "already kept" for s in skipped)


def test_under_the_ascending_planner_the_tie_never_arises() -> None:
    """Fetching in ascending order, every lower-numbered item is stored before X is fetched,
    so even with shared positions the erased key leaves nothing unfixed."""
    result = _erased_run(distinct=False)
    assert "at(Q,Pos)" in result.final  # type: ignore[attr-defined]
    assert result.residual == () and result.report.violations == 0  # type: ignore[attr-defined]


def test_erased_names_suffice_when_objects_cannot_share_a_position() -> None:
    """Without ties, the erased key with the other items' positions has no violation left."""
    result = _erased_run(distinct=True)
    assert "at(Q,Pos)" in result.final  # type: ignore[attr-defined]
    assert result.residual == () and result.report.violations == 0  # type: ignore[attr-defined]


def test_round_prompt_shows_the_kept_set_that_was_actually_tested() -> None:
    """With a depth limit the closure is smaller; the prompt must describe that smaller set.

    The DBN below keeps ``on(S)`` directly and ``locked(S)`` only one step further back. At
    depth 0 the verifier tests the key {on(S)}, so the prompt has to say exactly that, and
    the result has to report the same set as finally kept.
    """
    from reprel.abstraction.dbn import make_dbn
    from reprel.verification.llm_refine import llm_refine
    from reprel.verification.reviser import RecordedReviser
    from tests.synthetic_domains import TURN_ON

    v = make_verifier(pairs=320)
    dbn = make_dbn(v.node_sets["turn_on"], {"reward": ["on(S)"], "on(S)": ["locked(S)"]})
    reviser = RecordedReviser(["EDGES\nNow on(S) -> Next reward\nRATIONALES\n"])
    result = llm_refine(v, TURN_ON, dbn, reviser, base_prompt="first prompt", max_depth=0)
    assert "kept nodes: on(S)\n" in reviser.prompts[0]
    assert result.final_kept == frozenset({"on(S)"})
    assert result.to_dict()["final_kept"] == ["on(S)"]


def _toy_llm_config(tmp_path: object, extra: str = "") -> object:
    """A Switches config whose LLM endpoint is a closed local port, plus prompt text files."""
    from pathlib import Path

    root = Path(str(tmp_path))
    prompts = root / "prompts"
    prompts.mkdir()
    (prompts / "switches_rules.txt").write_text("A flip toggles a switch unless blocked.\n")
    (prompts / "switches_turn_on.txt").write_text("Ends when switch S is on.\n")
    cfg = root / "cfg.yaml"
    cfg.write_text(
        "name: toy\ncondition: reprel_dbn\ndomain: {name: switches}\n"
        f"output_dir: {root / 'results'}\n"
        "verification: {pairs: 200, explore_episodes: 30}\n"
        f"llm: {{base_url: 'http://127.0.0.1:9/v1', model: toy, retries: 0, timeout_s: 5, "
        f"prompt_dir: {prompts}}}\n" + extra
    )
    return cfg


def test_llm_refine_reports_an_unreachable_endpoint_and_exits_two(
    tmp_path: object, capsys: object
) -> None:
    """A failed LLM call is a reported error with exit code 2, not a traceback."""
    from pathlib import Path

    import tests.synthetic_domains  # noqa: F401  (registers the toy domain)
    from reprel.scripts import llm_refine as script

    cfg = _toy_llm_config(tmp_path)
    rounds = Path(str(tmp_path)) / "rounds"
    code = script.main(["--config", str(cfg), "--operator", "turn_on", "--rounds", str(rounds)])
    assert code == 2
    assert "LLM call failed" in capsys.readouterr().err  # type: ignore[attr-defined]


def test_without_out_the_log_is_written_where_the_results_go(tmp_path: object) -> None:
    """The run log belongs in the results folder derived from the config, not elsewhere."""
    import json
    from pathlib import Path

    import tests.synthetic_domains  # noqa: F401  (registers the toy domain)
    from reprel.scripts import verify as verify_script
    from tests.synthetic_domains import SWITCHES_DBN

    root = Path(str(tmp_path))
    folder = root / "dbn"
    folder.mkdir()
    (folder / "turn_on.json").write_text(
        json.dumps({"operator": "turn_on(S)", "parents": SWITCHES_DBN})
    )
    cfg = _toy_llm_config(tmp_path, f"abstraction: {{name: nodes, path: {folder}}}\n")
    verify_script.main(["--config", str(cfg)])
    results = root / "results" / "verify" / "toy"
    assert (results / "report.json").exists()
    assert list((results / "logs").glob("verify-*.log"))


# ------------------------------------------------------------------ findings of the final review
def test_every_cause_of_a_violation_has_a_stored_example_even_past_the_cap() -> None:
    """The loops act on stored counterexamples, so no cause may be left without one."""
    v = make_verifier(Grabber(n_items=3), pairs=320, max_counterexamples=1)
    report = verify_kept(v, "get", frozenset({"at(hand,Pos)"}))
    assert len(report.blame) > 1  # several distinct causes were found
    assert {cx.responsible for cx in report.counterexamples} == set(report.blame)


def test_fixed_needs_real_attempts_or_a_range_that_allows_no_change() -> None:
    """A node is called constant in scope only on evidence, not after a single try."""
    from reprel.verification.report import coverage_status

    # one failed attempt to vary the node says almost nothing
    assert coverage_status(True, True, 1, 0, 0, 1.0, 0.01) == "never_contrasted"
    # many attempts that all left the scope or were illegal: constant where the operator runs
    assert coverage_status(True, True, 40, 0, 0, 1.0, 0.01) == "fixed"
    # the domain's own ranges allow no other value: constant by domain knowledge
    assert coverage_status(True, False, 0, 0, 0, 1.0, 0.01) == "fixed"


def test_a_proposal_counts_for_a_node_only_if_it_changed_that_node() -> None:
    """Copying identical atoms from a donor is not an attempt to vary a node."""
    from reprel.verification.adapter import make_adapter
    from reprel.verification.perturb import DefaultPerturber

    dom = Grabber(n_items=3)
    v = make_verifier(dom, pairs=50)
    bases = v.bases("get")
    nodes = v.node_sets["get"].state_nodes()
    kept = [n for n in nodes if n.name in GRABBER_ROLE]
    hidden = [n for n in nodes if n.name not in GRABBER_ROLE]
    perturber = DefaultPerturber(make_adapter(dom), bases, kinds=("donor",))
    rng = np.random.default_rng(0)
    for state, op in bases[:40]:
        list(perturber.perturb(state, op, hidden, kept, rng, 4))
    # the marker never moves, so no donor ever offers a different value for it
    assert perturber.proposals[("donor", "at(m1,Pos)")] == 0
    assert perturber.proposals[("donor", "at(Q,Pos)")] > 0


def test_a_violating_pair_is_not_clean_evidence_for_any_node_it_changes() -> None:
    """A pair that showed an ordinary violation proves nothing clean about its other nodes."""
    report = verify_kept(make_verifier(pairs=320), "turn_on", frozenset({"on(S)"}))
    assert report.violations > 0
    # some pairs changed both the lock (the cause) and the dust flag; they are not clean
    assert report.clean_pairs["dusty(S)"] < report.contrasted["dusty(S)"]
    assert report.clean_pairs["locked(S)"] < report.contrasted["locked(S)"]


def test_refine_says_whether_its_result_meets_the_pass_rule() -> None:
    """The loop's own verdict: nothing left to act on, on enough evidence for every node."""
    from tests.synthetic_domains import TURN_ON

    enough = refine(make_verifier(pairs=320), TURN_ON, frozenset())
    assert enough.passed and enough.unresolved == ()
    assert set(enough.evidence.values()) <= {"covered", "fixed", "no_groundings"}
    thin = refine(make_verifier(pairs=20), TURN_ON, frozenset({"locked(S)"}))
    assert not thin.passed and "under_sampled" in thin.evidence.values()
    data = thin.to_dict()
    assert data["passed"] is False and data["unresolved"] == []


def test_llm_refine_passes_only_when_the_verifiers_rule_is_met() -> None:
    """No violation found on thin evidence is reported as such, not as a pass."""
    from reprel.abstraction.dbn import make_dbn
    from reprel.verification.llm_refine import llm_refine
    from reprel.verification.reviser import RecordedReviser
    from tests.synthetic_domains import SWITCHES_DBN, TURN_ON

    def run(pairs: int) -> object:
        v = make_verifier(pairs=pairs)
        dbn = make_dbn(v.node_sets["turn_on"], SWITCHES_DBN)
        return llm_refine(v, TURN_ON, dbn, RecordedReviser([]), base_prompt="first prompt")

    assert run(5).status == "no_violation_found"  # type: ignore[attr-defined]
    full = run(320)
    assert full.status == "passed"  # type: ignore[attr-defined]
    assert set(full.evidence.values()) <= {"covered", "fixed", "no_groundings"}  # type: ignore[attr-defined]


def test_exact_report_also_counts_wrong_object_steps_that_are_best_anywhere() -> None:
    """In a tie state the wrong grab can be the best action there, although the subtask
    cannot be completed from it; the report must not read as "never a best action"."""
    from reprel.abstraction.node_abstraction import NodeAbstraction
    from reprel.abstraction.nodes import build_node_sets
    from reprel.verification.adapter import make_adapter
    from reprel.verification.ground import ExactSolutions, dominance_report
    from tests.synthetic_domains import hand_position

    def kind(op: OperatorInstance, state: State) -> str:
        own = [a.args[1] for a in state.atoms_with("at") if a.args[0] == op.args[0]]
        return "tie" if own and own[0] == hand_position(state) else "away"

    dom = Grabber(n_items=2)
    planner = GrabberPlanner()
    abstraction = NodeAbstraction(
        {"get": GRABBER_ROLE}, build_node_sets(dom, planner.operator_specs)
    )
    solutions = ExactSolutions(
        dom, make_adapter(dom), planner.operator_specs, FAIL, 0.9, Counters()
    )
    report = dominance_report(
        solutions.solution(planner.get.instantiate(("i2",))), abstraction, 0.9, kind=kind
    )
    pairs, on_achievable, anywhere = report.by_kind["tie"]
    # no tie pair is optimal in a state from which the item can still be fetched ...
    assert pairs > 0 and on_achievable == 0
    # ... but in the tie states themselves the failing grab is the best there is
    assert anywhere > 0 and report.exception_pairs_best_anywhere >= anywhere


def test_add_phase_also_fixes_what_only_the_focused_check_finds() -> None:
    """A rare violation can be absent from the broad sample and present in a focused one.

    The verifier below hides every counterexample of its unfocused calls and reports the
    planted node as too thinly sampled, which is what a rare violation looks like. The loop
    must then run the focused check itself, find the violation, and add the node, instead of
    ending with it listed as unresolved.
    """
    from dataclasses import replace

    from reprel.verification.verifier import Verifier
    from tests.synthetic_domains import TURN_ON

    class _BroadSampleMisses(Verifier):
        def verify(self, spec, abstraction, kept=None, focus=None):  # type: ignore[no-untyped-def]
            report = super().verify(spec, abstraction, kept, focus)
            if focus is not None or "locked(S)" not in report.coverage:
                return report
            coverage = {**report.coverage, "locked(S)": "under_sampled"}
            return replace(
                report, counterexamples=(), violations=0, blame={}, coverage=coverage
            )

    base = make_verifier(pairs=320)
    v = _BroadSampleMisses(
        base.domain, base.planner, base.adapter, base.node_sets, pairs=320, explore_episodes=60
    )
    result = refine(v, TURN_ON, frozenset())
    assert result.final == frozenset({"locked(S)"})
    assert result.unresolved == () and result.passed
