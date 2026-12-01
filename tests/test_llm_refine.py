"""Tests of the LLM-driven refinement loop and of the counterexample bank it uses.

No LLM is called. A ``RecordedReviser`` plays back prepared responses, so each test decides
what "the LLM" answers and then checks how the loop reacts. Most tests use Switches with a
starting DBN that lacks the one edge that matters (from ``locked(S)``).
"""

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

# Placeholder prompt text; its wording is irrelevant because the responses are prepared.
TEXT = PromptText(rules="Switches can be flipped unless something blocks them.", operator="...")
# A DBN for turn_on(S) with a gap: nothing leads from locked(S), so the kept set is {on(S)}.
MISSING = {"reward": ["on(S)", "action"], "terminated": ["on(S)", "action"]}
# The (Now, Next) edge that closes the gap: it brings locked(S) into the kept set.
FIX = ("locked(S)", "terminated")


def reply(parents: Mapping[str, list[str]], *extra: tuple[str, str]) -> str:
    """A well-formed response listing the edges of ``parents`` plus the ``extra`` edges."""
    edges = [(p, child) for child, ps in parents.items() for p in ps] + list(extra)
    # the two sections the parser expects; the rationales are left empty
    return "EDGES\n" + "\n".join(f"Now {p} -> Next {c}" for p, c in edges) + "\nRATIONALES\n"


def setup() -> tuple[Verifier, DBN, str]:
    """A Switches verifier, the starting DBN with the gap, and the first prompt."""
    v = make_verifier(pairs=320)
    nodes = v.node_sets["turn_on"]
    return v, make_dbn(nodes, MISSING), render_prompt(nodes, TEXT)


def run(responses: list[str], **kw: object) -> tuple[LLMRefineResult, RecordedReviser]:
    """Run the loop on turn_on from the starting DBN, with ``responses`` as the LLM's answers.

    The reviser is returned too, so a test can read the prompts that were sent.
    """
    v, dbn, base = setup()
    reviser = RecordedReviser(responses)
    result = llm_refine(v, TURN_ON, dbn, reviser, base_prompt=base, **kw)  # type: ignore[arg-type]
    return result, reviser


# ------------------------------------------------------------------ A9a: bank
def test_bank_retest_costs_two_steps_and_reports_what_still_fails() -> None:
    """The bank stores each counterexample once and re-tests it cheaply against a new key."""
    v = make_verifier(pairs=320)
    # hiding locked(S) gives counterexamples; put the first one in the bank, twice
    report = verify_kept(v, "turn_on", frozenset({"on(S)"}))
    bank = CounterexampleBank()
    bank.add(report.counterexamples[:1])
    bank.add(report.counterexamples[:1])  # the same pair again is not stored twice
    assert len(bank) == 1
    before = v.counters.test_steps
    # under the same abstraction the pair still fails; the re-test costs exactly two
    # simulator steps (one per state of the pair), far less than a full verifier call
    still = bank.retest(v, abstraction_for(v, "turn_on", frozenset({"on(S)"})))
    assert len(still) == 1 and v.counters.test_steps - before == 2
    # once locked(S) is kept the two states get different keys and the pair is resolved;
    # going back to the old abstraction makes it fail again, which reopened() reports
    fixed = bank.retest(v, abstraction_for(v, "turn_on", frozenset({"on(S)", "locked(S)"})))
    assert fixed == () and bank.reopened(v, abstraction_for(v, "turn_on", frozenset({"on(S)"})))


def test_selection_prefers_distinct_causes() -> None:
    """With room for two examples, the LLM is shown two different causes, not one twice."""
    # in Grabber, keeping only the hand's position leaves two causes: the position of the
    # operator's own item and the position of the other items
    v = make_verifier(Grabber(n_items=3), pairs=320)
    report = verify_kept(v, "get", frozenset({"at(hand,Pos)"}))
    shown = CounterexampleBank.select(report.counterexamples, 2)
    assert len(shown) == 2 and len({cx.responsible for cx in shown}) == 2


# ------------------------------------------------------------------ A9c: the loop
def test_response_that_adds_the_right_edge_passes_in_one_round() -> None:
    """One good answer is enough: the next verification finds nothing and the loop stops."""
    result, reviser = run([reply(MISSING, FIX)])
    # round 0 found violations and made the one call; round 1 verified the repaired DBN
    assert result.status == "passed" and result.llm_calls == 1 and len(result.rounds) == 2
    assert result.final.kept() == {"on(S)", "locked(S)"}
    # round 0 records the DBN as it was tested, what was shown, and what the answer added
    first = result.rounds[0]
    assert first.kept == {"on(S)"} and first.shown and first.edges_added == 1
    # the prompt that was sent contained a counterexample and the current edges
    assert "COUNTEREXAMPLE 1" in reviser.prompts[0] and "## Current edges" in reviser.prompts[0]
    # the last round made no call (empty prompt) because the verifier found no violation
    assert result.rounds[1].prompt == "" and result.rounds[1].report.violations == 0


def test_response_that_changes_nothing_ends_the_run() -> None:
    """An answer that adds no edge stops the loop: asking again would give the same prompt."""
    # the response repeats the current edges and nothing else
    result, _ = run([reply(MISSING)])
    # the counterexamples are still there and are returned as residual
    assert result.status == "no_change" and result.residual and result.llm_calls == 1


def test_responses_that_never_fix_it_end_at_the_round_limit() -> None:
    """Answers that add edges, but never the right one, are cut off after ``max_rounds``."""
    # each response adds one more irrelevant edge, so every round does change the DBN
    wrong = [("dusty(S)", "reward"), ("on(Q)", "reward"), ("dusty(Q)", "reward")]
    responses = [reply(MISSING, *wrong[: k + 1]) for k in range(3)]
    result, _ = run(responses, max_rounds=2)
    # two rounds with a call, then a third that only verifies; the third response is not used
    assert result.status == "round_limit" and len(result.rounds) == 3 and result.llm_calls == 2
    # the real cause was never added, so violations remain
    assert result.residual and "locked(S)" not in result.final.kept()
    assert {"dusty(S)", "on(Q)"} <= result.final.kept()  # wrong guesses stay: edges are add-only


def test_malformed_response_is_sent_back_once_with_the_error() -> None:
    """An unreadable answer gets one retry that quotes the error; a second failure ends it."""
    # first answer: prose without sections; second: the right format with an unknown node
    result, reviser = run(["I would add an edge from the lock.", "EDGES\nNow lock -> Next reward"])
    assert result.status == "parse_failure" and result.llm_calls == 2
    # the retry prompt explains the problem and repeats the required format
    assert "could not be used" in reviser.prompts[1] and "EDGES" in reviser.prompts[1]
    # when the retry is answered properly, the run carries on as if nothing had happened
    retry_ok, reviser2 = run(["no sections here", reply(MISSING, FIX)])
    assert retry_ok.status == "passed" and retry_ok.llm_calls == 2


def test_edge_left_out_by_the_response_is_kept_and_counted() -> None:
    """Edges can only be added: what a response omits stays in the DBN and is counted."""
    result, _ = run([reply({}, FIX)])  # lists only the new edge
    assert result.status == "passed"
    # the four starting edges were all left out by the response; one edge was new
    assert result.rounds[0].edges_omitted == 4 and result.rounds[0].edges_added == 1
    # the final DBN still contains every starting edge, plus the new one
    assert set(make_dbn(result.final.nodes, MISSING).edges()) < set(result.final.edges())
    # because nothing is ever removed, no counterexample resolved earlier can fail again
    assert all(r.reopened == () for r in result.rounds)


def test_calls_and_sizes_are_those_of_the_reviser() -> None:
    """The cost figures in the result match what was actually sent and received."""
    # the first response adds an irrelevant edge, the second the right one: two calls
    result, reviser = run([reply(MISSING, ("dusty(S)", "reward")), reply(MISSING, FIX)])
    assert result.llm_calls == len(reviser.prompts) == 2
    assert result.prompt_chars == sum(len(p) for p in reviser.prompts)
    # one verifier call per round: the starting DBN and the DBN after each response
    assert result.response_chars > 0 and result.counters.verifier_calls == 3


def test_without_a_starting_dbn_the_first_prompt_is_sent() -> None:
    """With ``initial=None`` the LLM writes the first DBN from the first prompt alone."""
    v, _, base = setup()
    reviser = RecordedReviser([reply(MISSING, FIX)])
    result = llm_refine(v, TURN_ON, None, reviser, base_prompt=base)
    # exactly the first prompt was sent, with no counterexamples; the answer was already
    # correct, so a single verification round passes
    assert reviser.prompts == [base] and result.status == "passed" and len(result.rounds) == 1


def test_hint_setting_reaches_the_prompt() -> None:
    """The ``hint`` argument controls how much a counterexample block gives away."""
    # "node": the prompt names the node the verifier blamed
    _, reviser = run([reply(MISSING, FIX)], hint="node")
    assert "responsible node: locked(S)" in reviser.prompts[0]
    # "none": neither the blamed node nor the differing atoms are pointed out
    _, plain = run([reply(MISSING, FIX)], hint="none")
    assert "responsible node" not in plain.prompts[0] and "differs:" not in plain.prompts[0]


# ------------------------------------------------------------------ A7b: policy in the loop
def test_under_never_exceptions_are_not_shown_and_are_reported() -> None:
    """Under policy ``never`` a DBN whose only violations are exceptions passes untouched."""
    # Grabber with failure on; the hand-written DBN keeps the hand's and the own item's
    # position, so the only counterexamples left are grabs that take another item
    v = make_verifier(
        Grabber(n_items=3), pairs=320, semantics=SubtaskSemantics(fail_on_precondition_break=True)
    )
    nodes = v.node_sets["get"]
    # no recorded response: any call to the LLM would raise and fail the test
    reviser = RecordedReviser([])
    result = llm_refine(
        v, GET, make_dbn(nodes, GRABBER_DBN["get"]), reviser,
        base_prompt=render_prompt(nodes, TEXT), policy=ExceptionPolicy("never"),
    )  # fmt: skip
    assert result.status == "passed" and result.llm_calls == 0
    # the exceptions are not hidden from the user: they are returned as residual
    assert result.residual and all(cx.in_exception_set for cx in result.residual)


def test_under_always_exceptions_are_shown() -> None:
    """Under policy ``always`` the same exceptions go into the prompt and get fixed."""
    v = make_verifier(Grabber(n_items=3), pairs=320)
    nodes = v.node_sets["get"]
    # the prepared answer adds an edge from the position of the other items
    fixed = reply(GRABBER_DBN["get"], ("at(Q,Pos)", "reward"))
    reviser = RecordedReviser([fixed])
    result = llm_refine(
        v, GET, make_dbn(nodes, GRABBER_DBN["get"]), reviser,
        base_prompt=render_prompt(nodes, TEXT), policy=ExceptionPolicy("always"),
    )  # fmt: skip
    # the prompt shows where another item lies, the fact an exception turns on
    assert "at(i1," in reviser.prompts[0] or "at(i3," in reviser.prompts[0]
    # with at(Q,Pos) in the key the verifier is satisfied
    assert result.status == "passed" and "at(Q,Pos)" in result.final.kept()
