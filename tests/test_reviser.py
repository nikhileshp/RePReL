"""Tests of the revisers: the objects that send a prompt to the LLM and return its answer.

No real LLM is contacted. ``EndpointReviser`` is pointed at a small HTTP server started
inside the test, which speaks the same chat-completions format; the other revisers work on
lists and files.
"""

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
        """Record the request, then answer with the next scripted status or a fixed reply."""
        server: Any = self.server
        # keep what was sent (path, JSON body, Authorization header) for the test to inspect
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        auth = self.headers.get("Authorization")
        server.requests.append({"path": self.path, "body": body, "auth": auth})
        # the next scripted HTTP status; once the script is used up, answer 200
        status = server.script.pop(0) if server.script else 200
        if status != 200:
            # an error status with an empty body
            self.send_response(status)
            self.end_headers()
            return
        # a successful answer in the chat-completions format; the content is an empty,
        # well-formed edge list
        reply = {"choices": [{"message": {"role": "assistant", "content": "EDGES\nRATIONALES\n"}}]}
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args: Any) -> None:
        """Keep the server quiet: the base class would print every request to stderr."""
        pass


@pytest.fixture
def stub() -> Iterator[Any]:
    """A running stub server on a free local port; shut down when the test ends."""
    # port 0 lets the operating system choose a free port
    server: Any = HTTPServer(("127.0.0.1", 0), _Stub)
    # requests: what the server received; script: HTTP statuses to answer with, in order
    server.requests, server.script = [], []
    # serve in a background thread so the test itself can make the calls
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def cfg(server: Any, **kw: Any) -> EndpointConfig:
    """Endpoint settings that point at the stub; no pause between retries, to stay fast."""
    base = f"http://127.0.0.1:{server.server_address[1]}/v1"
    return EndpointConfig(base_url=base, model="toy-model", pause_s=0.0, **kw)


# ------------------------------------------------------------------ endpoint
def test_endpoint_posts_the_prompt_and_returns_the_reply_text(stub: Any) -> None:
    """One call sends the prompt in the expected format and returns the message content."""
    reply = EndpointReviser(cfg(stub, temperature=0.0, max_tokens=123)).revise("the prompt")
    # the text inside choices[0].message.content of the server's answer
    assert reply == "EDGES\nRATIONALES\n"
    request = stub.requests[0]
    # the path is base_url + /chat/completions; no key was configured, so no auth header
    assert request["path"] == "/v1/chat/completions" and request["auth"] is None
    # model and sampling settings are taken from the config
    assert request["body"]["model"] == "toy-model" and request["body"]["temperature"] == 0.0
    assert request["body"]["max_tokens"] == 123
    # the prompt is the single user message, with no system message added
    assert request["body"]["messages"] == [{"role": "user", "content": "the prompt"}]


def test_server_error_is_retried(stub: Any) -> None:
    """Temporary failures (server error, rate limit) are retried until an answer arrives."""
    # the server fails twice, with 500 and 429, then answers
    stub.script = [500, 429]
    assert EndpointReviser(cfg(stub, retries=2)).revise("p") == "EDGES\nRATIONALES\n"
    # one first attempt and two retries
    assert len(stub.requests) == 3


def test_error_after_the_last_retry_is_raised(stub: Any) -> None:
    """When the retries are used up the call fails with an error that names the status."""
    stub.script = [500, 500]
    with pytest.raises(RuntimeError, match="500"):
        EndpointReviser(cfg(stub, retries=1)).revise("p")
    # exactly retries + 1 attempts were made, no more
    assert len(stub.requests) == 2


def test_key_comes_from_the_named_environment_variable(
    stub: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The API key is read from the environment, sent as a header and never written to disk."""
    monkeypatch.setenv("TOY_LLM_KEY", "sk-secret-value")
    # wrap the endpoint in a transcript, as the scripts do, so that files are written
    reviser = TranscriptReviser(tmp_path, EndpointReviser(cfg(stub, api_key_env="TOY_LLM_KEY")))
    reviser.revise("p")
    # the server received the key as a bearer token
    assert stub.requests[0]["auth"] == "Bearer sk-secret-value"
    # read back every file the transcript wrote: the endpoint settings are there (the model
    # name proves it), the key is not
    stored = "".join(f.read_text() for f in tmp_path.rglob("*") if f.is_file())
    assert "sk-secret-value" not in stored and "toy-model" in stored


def test_missing_key_variable_is_an_error(stub: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """A configured key variable that is not set is reported by name, before any request."""
    monkeypatch.delenv("TOY_LLM_KEY", raising=False)
    with pytest.raises(RuntimeError, match="TOY_LLM_KEY"):
        EndpointReviser(cfg(stub, api_key_env="TOY_LLM_KEY")).revise("p")


# ------------------------------------------------------------------ recorded and transcript
def test_recorded_reviser_replays_in_order_and_raises_when_exhausted() -> None:
    """``RecordedReviser``, the stand-in used by tests, returns its responses one by one."""
    reviser = RecordedReviser(["one", "two"])
    assert [reviser.revise("a"), reviser.revise("b")] == ["one", "two"]
    # it remembers the prompts, so a test can check what was sent
    assert reviser.prompts == ["a", "b"]
    # a call beyond the prepared responses is an error, not an empty answer
    with pytest.raises(RuntimeError, match="no recorded response"):
        reviser.revise("c")


def test_transcript_stores_each_call_and_replays_it_without_calling_again(tmp_path: Path) -> None:
    """A rerun over the same folder answers from disk, so finished calls are not paid twice."""
    inner = RecordedReviser(["first", "second"])
    reviser = TranscriptReviser(tmp_path, inner)
    # first run: two real calls, each stored in its own numbered folder
    assert [reviser.revise("p1"), reviser.revise("p2")] == ["first", "second"]
    assert (tmp_path / "call_000" / "prompt.txt").read_text() == "p1"
    assert (tmp_path / "call_001" / "response.txt").read_text() == "second"
    # second run over the same folder; its inner reviser has no responses and would raise
    # if it were called
    again = TranscriptReviser(tmp_path, RecordedReviser([]))
    assert [again.revise("p1"), again.revise("p2")] == ["first", "second"]
    # both calls were answered from the stored files
    assert again.calls == 2 and again.replayed == 2


def test_transcript_with_a_changed_prompt_is_not_replayed(tmp_path: Path) -> None:
    """A stored answer is replayed only for the prompt it was given to."""
    TranscriptReviser(tmp_path, RecordedReviser(["first"])).revise("p1")
    # the same call number with another prompt: replaying would pair the wrong answer with it
    with pytest.raises(RuntimeError, match="prompt has changed"):
        TranscriptReviser(tmp_path, RecordedReviser(["x"])).revise("another prompt")


def test_manual_mode_writes_the_prompt_and_waits_for_a_response_file(tmp_path: Path) -> None:
    """Without an inner reviser a person supplies the answers through files."""
    manual = TranscriptReviser(tmp_path, None)
    # first attempt: the prompt is written and ResponsePending is raised
    with pytest.raises(ResponsePending) as pending:
        manual.revise("p1")
    assert (tmp_path / "call_000" / "prompt.txt").read_text() == "p1"
    # the error message says where the answer has to go
    assert str(tmp_path / "call_000" / "response.txt") in str(pending.value)
    # once the response file exists, the same call returns its content
    (tmp_path / "call_000" / "response.txt").write_text("typed by hand")
    assert TranscriptReviser(tmp_path, None).revise("p1") == "typed by hand"
