"""Tests of the Claude endpoint: the request it sends and the record it keeps. No call is made."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from reprel.dynabs.claude import ANTHROPIC_URL, ClaudeEndpoint, is_claude
from reprel.verification.reviser import EndpointConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import dynabs_exp1_generate as gen  # noqa: E402

HAIKU = EndpointConfig(base_url=ANTHROPIC_URL, model="claude-haiku-5-5", max_tokens=16000)
ANSWER = "EDGES\nNow on(S) -> Next on(S)\nNow action -> Next on(S)\n\nRATIONALES\nnone\n"


def reply(
    text: str = ANSWER, summary: str = "the reward follows on", stop: str = "end_turn"
) -> Any:
    """A Messages API reply: a thinking block (its summary) and a text block."""
    return SimpleNamespace(
        content=[SimpleNamespace(type="thinking", thinking=summary),
                 SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(input_tokens=900, output_tokens=1200),
        stop_reason=stop, _request_id="req_1",
    )  # fmt: skip


class FakeClient:
    """Stands in for ``anthropic.Anthropic``: keeps the requests, returns scripted replies."""

    def __init__(self, replies: list[Any]) -> None:
        self.requests: list[dict[str, Any]] = []
        self.replies = list(replies)
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **request: Any) -> Any:
        self.requests.append(request)
        found = self.replies.pop(0)
        if isinstance(found, Exception):
            raise found
        return found


def test_the_request_sends_no_temperature_and_no_seed() -> None:
    client = FakeClient([reply()])
    endpoint = ClaudeEndpoint(HAIKU, client=client)
    endpoint.seed = 1234
    assert endpoint.revise("the prompt") == ANSWER
    (request,) = client.requests
    # Haiku 5.5 rejects a non-default temperature, and the API takes no seed.
    assert request == {
        "model": "claude-haiku-5-5", "max_tokens": 16000,
        "messages": [{"role": "user", "content": "the prompt"}],
        "thinking": {"type": "adaptive", "display": "summarized"},
        "output_config": {"effort": "medium"},
    }  # fmt: skip


def test_the_record_of_a_call() -> None:
    endpoint = ClaudeEndpoint(HAIKU, client=FakeClient([reply()]))
    endpoint.seed = 1234
    endpoint.revise("p")
    call = endpoint.last_call
    assert (call["prompt_tokens"], call["completion_tokens"]) == (900, 1200)
    # The API gives no split of thinking and answer tokens; the summary is not the thinking.
    assert call["reasoning_tokens"] is None and call["answer_tokens"] is None
    assert call["token_split"] == "not given"
    assert call["finish_reason"] == "end_turn" and call["request_id"] == "req_1"
    # The seed was not sent; the record says so.
    assert call["seed"] is None and call["seed_sent"] is False
    assert endpoint.last_reasoning == "the reward follows on"
    assert call["answer_chars"] == len(ANSWER) and call["elapsed_s"] >= 0
    assert endpoint.describe()["effort"] == "medium"
    assert endpoint.describe()["temperature"] == "API default, not sent"


def test_a_refusal_is_an_empty_answer() -> None:
    endpoint = ClaudeEndpoint(HAIKU, client=FakeClient([reply(text="", stop="refusal")]))
    assert endpoint.revise("p") == ""
    assert endpoint.last_call["finish_reason"] == "refusal"


def test_an_api_error_is_a_failed_call() -> None:
    # The SDK's error classes are given here, so that the test needs no SDK.
    endpoint = ClaudeEndpoint(HAIKU, client=FakeClient([ValueError("boom")]), errors=(ValueError,))
    with pytest.raises(RuntimeError, match="LLM call failed"):
        endpoint.revise("p")


def test_claude_models_are_recognised() -> None:
    assert is_claude("claude-haiku-5-5") and not is_claude("llama3.3:70b")


def test_a_generation_with_claude(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The script picks the Claude endpoint by the model name; no URL or context is needed.
    dusty = ANSWER.replace("\n\nRAT", "\nNow dusty(S) -> Next dusty(S)\n\nRAT")
    client = FakeClient([reply(), reply(ANSWER.replace("action ->", "locked(S) ->")), reply(dusty)])
    monkeypatch.setattr(gen, "ClaudeEndpoint", lambda cfg: ClaudeEndpoint(cfg, client=client))
    argv = ["--domain", "switches", "--generation", "0", "--model", "claude-haiku-5-5",
            "--max-tokens", "16000", "--timeout", "600", "--out", str(tmp_path)]  # fmt: skip
    assert gen.main(argv) == 0
    record = json.loads((tmp_path / "starts/switches/g0/generation.json").read_text())
    assert record["endpoint"]["base_url"] == ANTHROPIC_URL
    assert record["server"] == {
        "provider": "anthropic", "thinking": "adaptive", "effort": "medium",
        "temperature": "API default, not sent", "seed": "not sent",
    }  # fmt: skip
    assert record["operators"]["turn_on"]["distinct"] == 3
    assert all("temperature" not in r for r in client.requests)


def test_the_tie_break_of_1c_uses_the_claude_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import dynabs_exp1 as exp1
    from dynabs_problems import make_problem

    test_a_generation_with_claude(tmp_path, monkeypatch)
    made: list[EndpointConfig] = []
    monkeypatch.setattr(
        exp1, "ClaudeEndpoint",
        lambda cfg: made.append(cfg) or ClaudeEndpoint(cfg, client=FakeClient([])),
    )  # fmt: skip
    settings = exp1.settings_of("switches", "1c")
    breaker = exp1.tie_breaker_of(make_problem("switches"), tmp_path, "1c_switches_3000",
                                  settings, 0)  # fmt: skip
    assert isinstance(breaker.reviser.inner, ClaudeEndpoint)  # type: ignore[attr-defined]
    assert made[0].model == "claude-haiku-5-5"
