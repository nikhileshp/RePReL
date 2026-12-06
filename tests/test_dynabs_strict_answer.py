"""Strict reading of an LLM's starting DBN (``reprel.dynabs.answer``) and its retries.

An answer is read only from its final part (reasoning removed), and only if every line of
its EDGES section is a ``Now x -> Next y`` edge over known nodes and there is at least one
edge. Anything else is unreadable and triggers a retry. No test calls an endpoint.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from reprel.abstraction.nodes import NodeSet
from reprel.dynabs.answer import UnreadableAnswer, final_answer, read_answer
from reprel.dynabs.generate import LLMGenerator
from reprel.dynabs.model import restrict, state_parents
from reprel.dynabs.taxi import taxi_problem
from reprel.verification.reviser import RecordedReviser, TranscriptReviser

GOOD = "EDGES\nNow in(P,taxi) -> Next reward\nNow action -> Next reward\n\nRATIONALES\nBecause.\n"
# The format Qwen3 used in the probe: edges without "Now" and "Next".
BARE = GOOD.replace("Now action -> Next reward", "action -> reward")


def pickup_nodes() -> NodeSet:
    return restrict(taxi_problem().node_sets()["pickup"])


# ------------------------------------------------------------------ read_answer
def test_a_good_answer_is_read() -> None:
    dbn = read_answer(GOOD, pickup_nodes())
    assert state_parents(dbn, "reward") == {"in(P,taxi)"}


def test_no_edges_section_is_unreadable() -> None:
    with pytest.raises(UnreadableAnswer, match="no EDGES section"):
        read_answer("I think pickup depends on the taxi.\n", pickup_nodes())


def test_one_bad_line_among_good_ones_is_unreadable_and_quoted() -> None:
    with pytest.raises(UnreadableAnswer) as caught:
        read_answer(BARE, pickup_nodes())
    assert caught.value.lines == ("action -> reward",)
    assert "'action -> reward'" in str(caught.value)


def test_an_unknown_node_name_is_unreadable() -> None:
    text = GOOD.replace("Next reward\nNow action", "Next no_such_node\nNow action")
    with pytest.raises(UnreadableAnswer, match="no_such_node.*no_such_node"):
        read_answer(text, pickup_nodes())


def test_an_alias_names_a_node() -> None:
    text = GOOD.replace("Now in(P,taxi)", "Now passenger_in_taxi")
    dbn = read_answer(text, pickup_nodes(), aliases={"passenger_in_taxi": "in(P,taxi)"})
    assert state_parents(dbn, "reward") == {"in(P,taxi)"}


def test_zero_edges_is_unreadable() -> None:
    with pytest.raises(UnreadableAnswer, match="no edge"):
        read_answer("EDGES\n\nRATIONALES\nNothing changes.\n", pickup_nodes())


def test_edge_lines_inside_the_reasoning_only_are_unreadable() -> None:
    text = "<think>\nEDGES\nNow action -> Next reward\n</think>\nI cannot decide.\n"
    with pytest.raises(UnreadableAnswer, match="no EDGES section"):
        read_answer(text, pickup_nodes())


def test_the_reasoning_is_removed_before_reading() -> None:
    # Bad lines in the reasoning do not count; the final answer is good.
    assert final_answer("<think>\nEDGES\nfoo -> bar\n</think>\n" + GOOD) == GOOD
    # Some servers drop the opening tag: everything up to the closing tag is reasoning.
    assert final_answer("Let me think.\nEDGES\nx -> y\n</think>\n" + GOOD) == GOOD
    read_answer("<think>\nEDGES\nfoo -> bar\n</think>\n" + GOOD, pickup_nodes())


# ------------------------------------------------------------------ LLMGenerator
def generator(reviser: RecordedReviser, max_calls: int) -> LLMGenerator:
    problem = taxi_problem()
    return LLMGenerator(reviser, problem.node_sets(), problem.prompts(), max_calls=max_calls)


def test_a_good_answer_after_one_retry() -> None:
    reviser = RecordedReviser([BARE, GOOD])
    gen = generator(reviser, max_calls=1)
    found = gen.propose("pickup", 3)
    assert len(found) == 1 and gen.failures == [] and gen.retries == {"pickup": 1}
    assert [(op, call, attempt) for op, call, attempt, _ in gen.unreadable] == [("pickup", 0, 0)]
    # The retry is the same prompt plus a note that quotes the bad line and gives the format.
    first, retry = reviser.prompts
    assert retry.startswith(first) and "'action -> reward'" in retry
    assert "'Now <node> -> Next <node>'" in retry
    assert [a["readable"] for a in gen.attempts] == [False, True]


def test_at_most_two_retries_then_the_call_fails_and_does_not_count() -> None:
    reviser = RecordedReviser([BARE, BARE, BARE, GOOD])
    gen = generator(reviser, max_calls=2)
    found = gen.propose("pickup", 3)
    # Call 0: three unreadable answers (two retries), a failure. Call 1: read at once.
    assert len(reviser.prompts) == 4 and len(found) == 1
    assert [(op, call) for op, call, _ in gen.failures] == [("pickup", 0)]
    assert gen.retries == {"pickup": 2} and gen.calls == {"pickup": 2}
    assert len(gen.unreadable) == 3 and gen.duplicates == []
    assert [(a["call"], a["attempt"]) for a in gen.attempts] == [(0, 0), (0, 1), (0, 2), (1, 0)]


# ------------------------------------------------------------------ review fixes
def test_reasoning_tags_are_found_in_the_original_text() -> None:
    # Lower-casing "İ" gives two characters; positions must come from the text itself.
    assert final_answer("İİİİ</think>" + GOOD) == GOOD


def test_the_error_quotes_at_most_five_lines_each_cut_short() -> None:
    # A misspelt RATIONALES heading makes every rationale line a bad edge line.
    rationales = "".join(f"Edge {i} because {'x' * 300}\n" for i in range(8))
    text = GOOD.replace("RATIONALES\nBecause.\n", "Rationale for each edge\n" + rationales)
    with pytest.raises(UnreadableAnswer) as caught:
        read_answer(text, pickup_nodes())
    message = str(caught.value)
    assert "(and 4 more)" in message and "Edge 3 because" in message
    assert "Edge 4 because" not in message and len(message) < 1500
    assert len(caught.value.lines) == 9


def test_an_invalid_edge_is_reported_neutrally() -> None:
    text = GOOD.replace("Next reward\nNow action", "Next no_such_node\nNow action")
    with pytest.raises(UnreadableAnswer, match="^these edges are not valid: "):
        read_answer(text, pickup_nodes())


def test_attempts_name_their_transcript_call(tmp_path: Path) -> None:
    reviser = TranscriptReviser(tmp_path, RecordedReviser([BARE, GOOD]))
    problem = taxi_problem()
    gen = LLMGenerator(reviser, problem.node_sets(), problem.prompts(), max_calls=1)
    gen.propose("pickup", 1)
    assert [a["transcript_call"] for a in gen.attempts] == [0, 1]


def test_a_retry_whose_call_raises_is_not_counted() -> None:
    gen = generator(RecordedReviser([BARE]), max_calls=1)
    with pytest.raises(RuntimeError, match="no recorded response"):
        gen.propose("pickup", 1)
    assert gen.retries == {"pickup": 0}
