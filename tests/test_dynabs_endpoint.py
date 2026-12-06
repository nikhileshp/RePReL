"""Measured LLM calls for the starting DBNs (``reprel.dynabs.endpoint``).

The answer is the reply's ``content`` only. Reasoning, whether in a separate field or as
``<think>`` text inside the content, is kept aside and its tokens are recorded apart from
the answer's. A stub server stands in for the endpoint; no real model is called.
"""

from __future__ import annotations

import dataclasses
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from reprel.dynabs.endpoint import (
    MeasuredEndpoint,
    MeasuredTranscript,
    call_record,
    call_seed,
    strip_reasoning,
)
from reprel.dynabs.generate import LLMGenerator
from reprel.dynabs.taxi import taxi_problem
from reprel.verification.reviser import (
    EndpointConfig,
    EndpointReviser,
    RecordedReviser,
    TranscriptReviser,
)

GOOD = "EDGES\nNow in(P,taxi) -> Next reward\n\nRATIONALES\nBecause.\n"
DRAFT = "EDGES\nin(P,taxi) -> reward\n"  # a draft in the wrong format, inside the reasoning


class _Stub(BaseHTTPRequestHandler):
    """Chat-completions stub: answers with ``server.replies`` in order (statuses or JSON)."""

    def do_POST(self) -> None:  # noqa: N802 - name fixed by BaseHTTPRequestHandler
        server: Any = self.server
        body = self.rfile.read(int(self.headers["Content-Length"]))
        server.requests.append(
            {"path": self.path, "body": json.loads(body), "headers": dict(self.headers)}
        )
        reply = server.replies.pop(0)
        if isinstance(reply, bytes):
            # A reply that is not JSON.
            self.send_response(200)
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)
            return
        if isinstance(reply, int):
            self.send_response(reply)
            self.end_headers()
            return
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args: Any) -> None:
        pass


@pytest.fixture
def stub() -> Iterator[Any]:
    server: Any = HTTPServer(("127.0.0.1", 0), _Stub)
    server.replies, server.requests = [], []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def cfg(server: Any, **kw: Any) -> EndpointConfig:
    base = f"http://127.0.0.1:{server.server_address[1]}/v1"
    return EndpointConfig(base_url=base, model="toy", temperature=0.7, pause_s=0.0, **kw)


def reply(content: str | None, reasoning: str | None = None, **usage: Any) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning is not None:
        message["reasoning"] = reasoning
    return {"choices": [{"message": message, "finish_reason": "stop"}], "usage": usage}


# ------------------------------------------------------------------ strip_reasoning
def test_strip_reasoning_handles_blocks_lone_tags_and_case() -> None:
    assert strip_reasoning("<think>a<think>b</think>c</think>ANS") == "ANS"
    assert strip_reasoning("<THINK>x</Think>\nANS") == "ANS"
    assert strip_reasoning("drafting\n</think>\nANS") == "ANS"
    assert strip_reasoning("ANS<think>cut off while thinking") == "ANS"
    # Tags are found in the text itself: lower-casing "İ" would shift the positions.
    assert strip_reasoning("İİİİ</think>EDGES") == "EDGES"


# ------------------------------------------------------------------ call_record
def test_inline_thinking_counts_as_reasoning() -> None:
    content = "<think>" + "x" * 893 + "</think>" + "EDGES\nNow a -> Next b\n" + "y" * 78
    record = call_record({"usage": {"completion_tokens": 1000}}, {}, content, "", 1.0, 1)
    assert record["answer_chars"] == 100 and record["reasoning_chars"] == 908
    assert record["reasoning_tokens"] == 901 and record["answer_tokens"] == 99
    assert record["token_split"] == "estimated_by_chars"


def test_a_server_token_split_is_used_when_given() -> None:
    usage = {"completion_tokens": 100, "completion_tokens_details": {"reasoning_tokens": 70}}
    record = call_record({"usage": usage}, {}, "ANSWER", "thinking", 1.0, 1)
    assert record["token_split"] == "server"
    assert (record["reasoning_tokens"], record["answer_tokens"]) == (70, 30)


# ------------------------------------------------------------------ MeasuredEndpoint
def test_a_separate_reasoning_field_is_not_part_of_the_answer(stub: Any) -> None:
    thinking = DRAFT + "x" * 79
    stub.replies = [reply(GOOD, thinking, prompt_tokens=50, completion_tokens=100)]
    endpoint = MeasuredEndpoint(cfg(stub))
    assert endpoint.revise("p") == GOOD
    last = endpoint.last_call
    assert endpoint.last_reasoning == thinking
    assert last["reasoning_chars"] == len(thinking) and last["answer_chars"] == len(GOOD)
    assert last["reasoning_tokens"] + last["answer_tokens"] == 100
    assert last["reasoning_tokens"] > last["answer_tokens"] > 0
    assert last["prompt_tokens"] == 50 and last["finish_reason"] == "stop"


def test_a_null_content_is_an_empty_answer(stub: Any) -> None:
    # A reasoning model that ran out of tokens while thinking sends no content.
    stub.replies = [reply(None, "still thinking", completion_tokens=10)]
    endpoint = MeasuredEndpoint(cfg(stub))
    assert endpoint.revise("p") == ""
    assert endpoint.last_call["reasoning_tokens"] == 10


def test_the_call_time_includes_failed_attempts_and_waits(stub: Any) -> None:
    stub.replies = [500, reply(GOOD, completion_tokens=5)]
    endpoint = MeasuredEndpoint(dataclasses.replace(cfg(stub, retries=1), pause_s=0.2))
    endpoint.revise("p")
    last = endpoint.last_call
    assert last["http_attempts"] == 2 and last["elapsed_s"] >= 0.2
    assert last["elapsed_last_attempt_s"] < last["elapsed_s"]


def test_an_error_status_that_does_not_go_away_is_not_retried(stub: Any) -> None:
    stub.replies = [400]
    with pytest.raises(RuntimeError, match="HTTP 400"):
        MeasuredEndpoint(cfg(stub, retries=2)).revise("p")
    assert stub.replies == []


# ------------------------------------------------------------------ MeasuredTranscript
def test_the_transcript_keeps_the_call_record_and_replays_it(stub: Any, tmp_path: Path) -> None:
    stub.replies = [reply(GOOD, DRAFT, completion_tokens=100)]
    first = MeasuredTranscript(TranscriptReviser(tmp_path, MeasuredEndpoint(cfg(stub))))
    first.revise("p")
    assert first.last_call["completion_tokens"] == 100 and not first.last_call["replayed"]
    assert (tmp_path / "call_000" / "reasoning.txt").read_text() == DRAFT
    assert first.calls == 1
    again = MeasuredTranscript(TranscriptReviser(tmp_path, RecordedReviser([])))
    assert again.revise("p") == GOOD and again.replayed == 1
    assert again.last_call["completion_tokens"] == 100 and again.last_call["replayed"]


# ------------------------------------------------------------------ both cases, end to end
@pytest.mark.parametrize(
    "answer",
    [reply(GOOD, DRAFT + "x" * 300, completion_tokens=120),  # separate reasoning field
     reply(f"<think>{DRAFT}{'x' * 300}</think>\n{GOOD}", completion_tokens=120)],  # inline
    ids=["separate-field", "think-tags"],
)  # fmt: skip
def test_the_answer_is_read_from_the_content_and_reasoning_is_recorded_apart(
    stub: Any, tmp_path: Path, answer: dict[str, Any]
) -> None:
    stub.replies = [answer]
    reviser = MeasuredTranscript(TranscriptReviser(tmp_path, MeasuredEndpoint(cfg(stub))))
    problem = taxi_problem()
    gen = LLMGenerator(reviser, problem.node_sets(), problem.prompts(), max_calls=1)
    (dbn,) = gen.propose("pickup", 1)
    # The draft in the reasoning (wrong format) did not make the answer unreadable.
    assert gen.unreadable == [] and gen.retries == {"pickup": 0}
    (attempt,) = gen.attempts
    assert attempt["readable"] and attempt["transcript_call"] == 0
    assert attempt["reasoning_tokens"] > attempt["answer_tokens"] > 0
    assert attempt["reasoning_tokens"] + attempt["answer_tokens"] == 120


# ------------------------------------------------------------------ contract with reviser.py
OK = reply(GOOD, completion_tokens=5)


@pytest.mark.parametrize(
    "replies",
    [[OK],  # answered at once
     [500, 503, OK],  # retryable statuses, then an answer
     [500, 500, 500],  # retryable statuses until the retries run out
     [400],  # a status that is not retried
     [b"not json"],  # a malformed reply, not retried
     [{"choices": []}]],  # a reply without a choice, not retried
    ids=["ok", "retried", "exhausted", "not-retried", "malformed", "no-choice"],
)  # fmt: skip
def test_measured_endpoint_sends_what_endpoint_reviser_sends(
    stub: Any, monkeypatch: pytest.MonkeyPatch, replies: list[Any]
) -> None:
    """The same call through both must give the same requests, retries and outcome.

    ``MeasuredEndpoint`` copies the request loop of ``EndpointReviser.revise``; this test
    catches a later change to one that is not made to the other.
    """
    monkeypatch.setenv("TOY_KEY", "sk-test")
    settings = cfg(stub, retries=2, max_tokens=321, api_key_env="TOY_KEY")
    seen = []
    for reviser in (EndpointReviser(settings), MeasuredEndpoint(settings)):
        stub.replies, stub.requests = list(replies), []
        try:
            outcome = ("answer", reviser.revise("the prompt"))
        except RuntimeError as exc:
            outcome = ("error", str(exc))
        seen.append((outcome, stub.requests))
    (old_outcome, old_requests), (new_outcome, new_requests) = seen
    assert new_requests == old_requests and len(old_requests) >= 1
    assert new_outcome == old_outcome
    assert old_requests[0]["headers"]["Authorization"] == "Bearer sk-test"


# ------------------------------------------------------------------ seeds
def test_call_seed_is_fixed_by_model_domain_generation_operator_and_call() -> None:
    seed = call_seed("gpt-oss:120b", "taxi", 0, "pickup", 0)
    assert seed == call_seed("gpt-oss:120b", "taxi", 0, "pickup", 0)
    assert 0 <= seed < 2**31
    others = {call_seed("gpt-oss:120b", "taxi", 0, "pickup", 1),
              call_seed("gpt-oss:120b", "taxi", 0, "drop", 0),
              call_seed("gpt-oss:120b", "taxi", 1, "pickup", 0),
              call_seed("gpt-oss:120b", "grabber", 0, "pickup", 0),
              call_seed("llama3.3:70b", "taxi", 0, "pickup", 0)}  # fmt: skip
    assert seed not in others and len(others) == 5


def test_a_set_seed_is_sent_and_recorded(stub: Any) -> None:
    stub.replies = [OK]
    endpoint = MeasuredEndpoint(cfg(stub))
    endpoint.seed = 1234
    endpoint.revise("p")
    assert stub.requests[0]["body"]["seed"] == 1234 and endpoint.last_call["seed"] == 1234


def test_without_a_seed_none_is_sent(stub: Any) -> None:
    stub.replies = [OK]
    endpoint = MeasuredEndpoint(cfg(stub))
    endpoint.revise("p")
    assert "seed" not in stub.requests[0]["body"] and endpoint.last_call["seed"] is None


def test_the_transcript_seeds_each_call_and_replays_the_seed(tmp_path: Path) -> None:
    def seed_of(call: int) -> int:
        return 100 + call

    first = MeasuredTranscript(TranscriptReviser(tmp_path, RecordedReviser(["a", "b"])), seed_of)
    first.revise("p0")
    first.revise("p1")
    assert first.last_call["seed"] == 101
    stored = json.loads((tmp_path / "call_000" / "call.json").read_text())
    assert stored["seed"] == 100
    again = MeasuredTranscript(TranscriptReviser(tmp_path, RecordedReviser([])), seed_of)
    again.revise("p0")
    assert again.last_call["seed"] == 100 and again.last_call["replayed"]
