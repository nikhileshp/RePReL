from collections.abc import Mapping

from reprel.abstraction.dbn import DBN, make_dbn
from reprel.execution.subtask import SubtaskSemantics
from reprel.verification.bank import CounterexampleBank
from reprel.verification.exceptions import ExceptionPolicy
from reprel.verification.feedback import PromptText, render_prompt
from reprel.verification.llm_refine import LLMRefineResult, llm_refine
from reprel.verification.reviser import RecordedReviser
from reprel.verification.verifier import Verifier
from tests.synthetic_domains import GET, GRABBER_DBN, TURN_ON, Grabber
from tests.verification_helpers import abstraction_for, make_verifier, verify_kept

TEXT = PromptText(rules="Switches can be flipped unless something blocks them.", operator="...")
MISSING = {"reward": ["on(S)", "action"], "terminated": ["on(S)", "action"]}
FIX = ("locked(S)", "terminated")


def reply(parents: Mapping[str, list[str]], *extra: tuple[str, str]) -> str:
    edges = [(p, child) for child, ps in parents.items() for p in ps] + list(extra)
    return "EDGES\n" + "\n".join(f"Now {p} -> Next {c}" for p, c in edges) + "\nRATIONALES\n"


def setup() -> tuple[Verifier, DBN, str]:
    v = make_verifier(pairs=320)
    nodes = v.node_sets["turn_on"]
    return v, make_dbn(nodes, MISSING), render_prompt(nodes, TEXT)


def run(responses: list[str], **kw: object) -> tuple[LLMRefineResult, RecordedReviser]:
    v, dbn, base = setup()
    reviser = RecordedReviser(responses)
    result = llm_refine(v, TURN_ON, dbn, reviser, base_prompt=base, **kw)  # type: ignore[arg-type]
    return result, reviser


# ------------------------------------------------------------------ A9a: bank
def test_bank_retest_costs_two_steps_and_reports_what_still_fails() -> None:
    v = make_verifier(pairs=320)
    report = verify_kept(v, "turn_on", frozenset({"on(S)"}))
    bank = CounterexampleBank()
    bank.add(report.counterexamples[:1])
    bank.add(report.counterexamples[:1])  # the same pair again is not stored twice
    assert len(bank) == 1
    before = v.counters.test_steps
    still = bank.retest(v, abstraction_for(v, "turn_on", frozenset({"on(S)"})))
    assert len(still) == 1 and v.counters.test_steps - before == 2
    fixed = bank.retest(v, abstraction_for(v, "turn_on", frozenset({"on(S)", "locked(S)"})))
    assert fixed == () and bank.reopened(v, abstraction_for(v, "turn_on", frozenset({"on(S)"})))


def test_selection_prefers_distinct_causes() -> None:
    v = make_verifier(Grabber(n_items=3), pairs=320)
    report = verify_kept(v, "get", frozenset({"at(hand,Pos)"}))
    shown = CounterexampleBank.select(report.counterexamples, 2)
    assert len(shown) == 2 and len({cx.responsible for cx in shown}) == 2


# ------------------------------------------------------------------ A9c: the loop
def test_response_that_adds_the_right_edge_passes_in_one_round() -> None:
    result, reviser = run([reply(MISSING, FIX)])
    assert result.status == "passed" and result.llm_calls == 1 and len(result.rounds) == 2
    assert result.final.kept() == {"on(S)", "locked(S)"}
    first = result.rounds[0]
    assert first.kept == {"on(S)"} and first.shown and first.edges_added == 1
    assert "COUNTEREXAMPLE 1" in reviser.prompts[0] and "## Current edges" in reviser.prompts[0]
    assert result.rounds[1].prompt == "" and result.rounds[1].report.violations == 0


def test_response_that_changes_nothing_ends_the_run() -> None:
    result, _ = run([reply(MISSING)])
    assert result.status == "no_change" and result.residual and result.llm_calls == 1


def test_responses_that_never_fix_it_end_at_the_round_limit() -> None:
    wrong = [("dusty(S)", "reward"), ("on(Q)", "reward"), ("dusty(Q)", "reward")]
    responses = [reply(MISSING, *wrong[: k + 1]) for k in range(3)]
    result, _ = run(responses, max_rounds=2)
    assert result.status == "round_limit" and len(result.rounds) == 3 and result.llm_calls == 2
    assert result.residual and "locked(S)" not in result.final.kept()
    assert {"dusty(S)", "on(Q)"} <= result.final.kept()  # wrong guesses stay: edges are add-only


def test_malformed_response_is_sent_back_once_with_the_error() -> None:
    result, reviser = run(["I would add an edge from the lock.", "EDGES\nNow lock -> Next reward"])
    assert result.status == "parse_failure" and result.llm_calls == 2
    assert "could not be used" in reviser.prompts[1] and "EDGES" in reviser.prompts[1]
    retry_ok, reviser2 = run(["no sections here", reply(MISSING, FIX)])
    assert retry_ok.status == "passed" and retry_ok.llm_calls == 2


def test_edge_left_out_by_the_response_is_kept_and_counted() -> None:
    result, _ = run([reply({}, FIX)])  # lists only the new edge
    assert result.status == "passed"
    assert result.rounds[0].edges_omitted == 4 and result.rounds[0].edges_added == 1
    assert set(make_dbn(result.final.nodes, MISSING).edges()) < set(result.final.edges())
    assert all(r.reopened == () for r in result.rounds)


def test_calls_and_sizes_are_those_of_the_reviser() -> None:
    result, reviser = run([reply(MISSING, ("dusty(S)", "reward")), reply(MISSING, FIX)])
    assert result.llm_calls == len(reviser.prompts) == 2
    assert result.prompt_chars == sum(len(p) for p in reviser.prompts)
    assert result.response_chars > 0 and result.counters.verifier_calls == 3


def test_without_a_starting_dbn_the_first_prompt_is_sent() -> None:
    v, _, base = setup()
    reviser = RecordedReviser([reply(MISSING, FIX)])
    result = llm_refine(v, TURN_ON, None, reviser, base_prompt=base)
    assert reviser.prompts == [base] and result.status == "passed" and len(result.rounds) == 1


def test_hint_setting_reaches_the_prompt() -> None:
    _, reviser = run([reply(MISSING, FIX)], hint="node")
    assert "responsible node: locked(S)" in reviser.prompts[0]
    _, plain = run([reply(MISSING, FIX)], hint="none")
    assert "responsible node" not in plain.prompts[0] and "differs:" not in plain.prompts[0]


# ------------------------------------------------------------------ A7b: policy in the loop
def test_under_never_exceptions_are_not_shown_and_are_reported() -> None:
    v = make_verifier(
        Grabber(n_items=3), pairs=320, semantics=SubtaskSemantics(fail_on_precondition_break=True)
    )
    nodes = v.node_sets["get"]
    reviser = RecordedReviser([])
    result = llm_refine(
        v, GET, make_dbn(nodes, GRABBER_DBN["get"]), reviser,
        base_prompt=render_prompt(nodes, TEXT), policy=ExceptionPolicy("never"),
    )  # fmt: skip
    assert result.status == "passed" and result.llm_calls == 0
    assert result.residual and all(cx.in_exception_set for cx in result.residual)


def test_under_always_exceptions_are_shown() -> None:
    v = make_verifier(Grabber(n_items=3), pairs=320)
    nodes = v.node_sets["get"]
    fixed = reply(GRABBER_DBN["get"], ("at(Q,Pos)", "reward"))
    reviser = RecordedReviser([fixed])
    result = llm_refine(
        v, GET, make_dbn(nodes, GRABBER_DBN["get"]), reviser,
        base_prompt=render_prompt(nodes, TEXT), policy=ExceptionPolicy("always"),
    )  # fmt: skip
    assert "at(i1," in reviser.prompts[0] or "at(i3," in reviser.prompts[0]
    assert result.status == "passed" and "at(Q,Pos)" in result.final.kept()
