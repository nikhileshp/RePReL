import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from reprel.verification.reviser import (
    EndpointConfig,
    EndpointReviser,
    RecordedReviser,
    ResponsePending,
    TranscriptReviser,
)


class _Stub(BaseHTTPRequestHandler):
    """Minimal chat-completions endpoint. ``server.script`` lists what to answer per call."""

    def do_POST(self) -> None:  # noqa: N802 - name fixed by BaseHTTPRequestHandler
        server: Any = self.server
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        auth = self.headers.get("Authorization")
        server.requests.append({"path": self.path, "body": body, "auth": auth})
        status = server.script.pop(0) if server.script else 200
        if status != 200:
            self.send_response(status)
            self.end_headers()
            return
        reply = {"choices": [{"message": {"role": "assistant", "content": "EDGES\nRATIONALES\n"}}]}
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
    server.requests, server.script = [], []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def cfg(server: Any, **kw: Any) -> EndpointConfig:
    base = f"http://127.0.0.1:{server.server_address[1]}/v1"
    return EndpointConfig(base_url=base, model="toy-model", pause_s=0.0, **kw)


# ------------------------------------------------------------------ endpoint
def test_endpoint_posts_the_prompt_and_returns_the_reply_text(stub: Any) -> None:
    reply = EndpointReviser(cfg(stub, temperature=0.0, max_tokens=123)).revise("the prompt")
    assert reply == "EDGES\nRATIONALES\n"
    request = stub.requests[0]
    assert request["path"] == "/v1/chat/completions" and request["auth"] is None
    assert request["body"]["model"] == "toy-model" and request["body"]["temperature"] == 0.0
    assert request["body"]["max_tokens"] == 123
    assert request["body"]["messages"] == [{"role": "user", "content": "the prompt"}]


def test_server_error_is_retried(stub: Any) -> None:
    stub.script = [500, 429]
    assert EndpointReviser(cfg(stub, retries=2)).revise("p") == "EDGES\nRATIONALES\n"
    assert len(stub.requests) == 3


def test_error_after_the_last_retry_is_raised(stub: Any) -> None:
    stub.script = [500, 500]
    with pytest.raises(RuntimeError, match="500"):
        EndpointReviser(cfg(stub, retries=1)).revise("p")
    assert len(stub.requests) == 2


def test_key_comes_from_the_named_environment_variable(
    stub: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("TOY_LLM_KEY", "sk-secret-value")
    reviser = TranscriptReviser(tmp_path, EndpointReviser(cfg(stub, api_key_env="TOY_LLM_KEY")))
    reviser.revise("p")
    assert stub.requests[0]["auth"] == "Bearer sk-secret-value"
    stored = "".join(f.read_text() for f in tmp_path.rglob("*") if f.is_file())
    assert "sk-secret-value" not in stored and "toy-model" in stored


def test_missing_key_variable_is_an_error(stub: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TOY_LLM_KEY", raising=False)
    with pytest.raises(RuntimeError, match="TOY_LLM_KEY"):
        EndpointReviser(cfg(stub, api_key_env="TOY_LLM_KEY")).revise("p")


# ------------------------------------------------------------------ recorded and transcript
def test_recorded_reviser_replays_in_order_and_raises_when_exhausted() -> None:
    reviser = RecordedReviser(["one", "two"])
    assert [reviser.revise("a"), reviser.revise("b")] == ["one", "two"]
    assert reviser.prompts == ["a", "b"]
    with pytest.raises(RuntimeError, match="no recorded response"):
        reviser.revise("c")


def test_transcript_stores_each_call_and_replays_it_without_calling_again(tmp_path: Path) -> None:
    inner = RecordedReviser(["first", "second"])
    reviser = TranscriptReviser(tmp_path, inner)
    assert [reviser.revise("p1"), reviser.revise("p2")] == ["first", "second"]
    assert (tmp_path / "call_000" / "prompt.txt").read_text() == "p1"
    assert (tmp_path / "call_001" / "response.txt").read_text() == "second"
    again = TranscriptReviser(tmp_path, RecordedReviser([]))
    assert [again.revise("p1"), again.revise("p2")] == ["first", "second"]
    assert again.calls == 2 and again.replayed == 2


def test_transcript_with_a_changed_prompt_is_not_replayed(tmp_path: Path) -> None:
    TranscriptReviser(tmp_path, RecordedReviser(["first"])).revise("p1")
    with pytest.raises(RuntimeError, match="prompt has changed"):
        TranscriptReviser(tmp_path, RecordedReviser(["x"])).revise("another prompt")


def test_manual_mode_writes_the_prompt_and_waits_for_a_response_file(tmp_path: Path) -> None:
    manual = TranscriptReviser(tmp_path, None)
    with pytest.raises(ResponsePending) as pending:
        manual.revise("p1")
    assert (tmp_path / "call_000" / "prompt.txt").read_text() == "p1"
    assert str(tmp_path / "call_000" / "response.txt") in str(pending.value)
    (tmp_path / "call_000" / "response.txt").write_text("typed by hand")
    assert TranscriptReviser(tmp_path, None).revise("p1") == "typed by hand"
