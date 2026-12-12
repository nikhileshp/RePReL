"""The LLM as a function call: prompt text in, response text out.

``EndpointReviser`` talks to any server that accepts the OpenAI-compatible chat format, which
covers hosted endpoints and local servers alike. ``TranscriptReviser`` stores every call on
disk and replays it on a rerun, so an interrupted run resumes without paying for finished
calls; without an inner reviser it is a manual mode that waits for a response file.
``RecordedReviser`` replays a list of responses, for tests.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

from reprel.logging.runlog import traced

# HTTP status codes after which the same request may succeed if sent again: request
# timeout (408), conflict (409), rate limit (429) and server-side failures (5xx). Any other
# error status (bad request, wrong key, unknown model) would fail again and is not retried.
RETRYABLE = (408, 409, 429, 500, 502, 503, 504)


class Reviser(Protocol):
    """Anything with a ``revise(prompt) -> response`` method; what the refinement loop needs."""

    def revise(self, prompt: str) -> str:
        """Send ``prompt`` and return the raw response text."""


class ResponsePending(RuntimeError):
    """Manual mode: the prompt was written and the response file is not there yet."""


@dataclass(frozen=True)
class EndpointConfig:
    """Where and how to call the LLM.

    Attributes:
        base_url: Root of an OpenAI-compatible API, e.g. ``https://api.openai.com/v1`` or
            ``http://localhost:11434/v1`` for a local server.
        model: Model name as the server knows it.
        api_key_env: Name of the environment variable holding the key; ``None`` for a
            server that needs none. The key itself is never stored.
        temperature, max_tokens: Sampling settings sent with every call.
        timeout_s: Time allowed for one call.
        retries: Further attempts after a timeout or a retryable HTTP status.
        pause_s: Wait before a retry, doubled each time.
    """

    base_url: str
    model: str
    api_key_env: str | None = None
    temperature: float = 0.0
    max_tokens: int = 2000
    timeout_s: float = 120.0
    retries: int = 2
    pause_s: float = 2.0


class EndpointReviser:
    """Calls ``<base_url>/chat/completions`` with the prompt as the single user message."""

    def __init__(self, cfg: EndpointConfig) -> None:
        """Keep the endpoint settings; no connection is made until ``revise`` is called."""
        self.cfg = cfg

    def describe(self) -> dict[str, Any]:
        """Settings to store beside a transcript (no secret is among them)."""
        # The config holds the name of the key's environment variable, never the key.
        return asdict(self.cfg)

    @traced
    def revise(self, prompt: str) -> str:
        """Send ``prompt`` to the endpoint and return the text of the first choice.

        Raises:
            RuntimeError: if the key variable is not set, or every attempt failed.
        """
        cfg = self.cfg
        # The request is JSON. The key is read from the environment at call time and sent
        # as a bearer token; it is never written to a config, a transcript or a log.
        headers = {"Content-Type": "application/json"}
        if cfg.api_key_env is not None:
            key = os.environ.get(cfg.api_key_env)
            # A missing key would only give an authorisation error from the server; say
            # which variable to set instead.
            if not key:
                raise RuntimeError(f"environment variable {cfg.api_key_env} is not set")
            headers["Authorization"] = f"Bearer {key}"
        # The chat-completions request: the whole prompt as one user message, no system
        # message and no history, so each call is independent of the ones before it.
        body = json.dumps(
            {
                "model": cfg.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": cfg.temperature,
                "max_tokens": cfg.max_tokens,
            }
        ).encode()
        # Accept a base URL with or without a trailing slash.
        url = cfg.base_url.rstrip("/") + "/chat/completions"
        # Wait before the next retry (doubled after each one), and the description of the
        # last failure, which goes into the final error message.
        pause = cfg.pause_s
        problem = "no attempt made"
        # One first attempt plus ``retries`` further ones.
        for attempt in range(cfg.retries + 1):
            # A fresh request object per attempt.
            request = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                # Send, wait at most ``timeout_s``, and decode the JSON reply. The noqa
                # silences lint rule S310 (opening a URL that comes from configuration).
                with urllib.request.urlopen(request, timeout=cfg.timeout_s) as response:  # noqa
                    payload = json.loads(response.read().decode())
                # The response text sits at choices[0].message.content in this API format.
                return str(payload["choices"][0]["message"]["content"])
            except urllib.error.HTTPError as exc:
                # The server answered with an error status. Stop at once unless the status
                # is one that can go away on its own. (``HTTPError`` is a subclass of
                # ``URLError``, so this clause has to come before the next one.)
                problem = f"HTTP {exc.code} from {url}"
                if exc.code not in RETRYABLE:
                    break
            except (urllib.error.URLError, TimeoutError) as exc:
                # No answer at all (connection refused, DNS failure, timeout): worth
                # another attempt.
                problem = f"{type(exc).__name__} calling {url}: {exc}"
            except (KeyError, IndexError, json.JSONDecodeError) as exc:
                # An answer arrived but is not in the expected format. Asking again would
                # give the same shape of answer, so do not retry.
                problem = f"unexpected reply from {url}: {type(exc).__name__} {exc}"
                break
            # Reached only after a retryable failure: wait, then double the wait so that a
            # rate-limited or overloaded server gets more room each time. No wait after
            # the last attempt.
            if attempt < cfg.retries:
                time.sleep(pause)
                pause *= 2
        # Every attempt failed, or a failure was not worth retrying.
        raise RuntimeError(f"LLM call failed: {problem}")


class RecordedReviser:
    """Replays ``responses`` in order; remembers the prompts it was given."""

    def __init__(self, responses: Sequence[str]) -> None:
        """Copy the scripted responses and start with no prompt received."""
        # A private copy, so that later changes to the caller's list have no effect.
        self._responses = list(responses)
        # Every prompt received, in order; tests inspect this to check what was sent.
        self.prompts: list[str] = []

    def revise(self, prompt: str) -> str:
        """Return the next scripted response; fail if the script has run out."""
        self.prompts.append(prompt)
        # More calls than scripted responses means the code under test made a call the test
        # did not expect; fail loudly rather than invent an answer.
        if len(self.prompts) > len(self._responses):
            raise RuntimeError(f"no recorded response for call {len(self.prompts)}")
        # The n-th call gets the n-th response (the prompt was already appended, hence -1).
        return self._responses[len(self.prompts) - 1]


class TranscriptReviser:
    """Stores every call under ``directory/call_<n>/`` and replays stored calls.

    Args:
        directory: Folder of the transcript.
        inner: The reviser that makes new calls. ``None`` is manual mode: the prompt is
            written and :class:`ResponsePending` is raised until someone puts the response in
            ``call_<n>/response.txt``.

    Attributes:
        calls: Calls made through this object.
        replayed: How many of them were answered from disk.
    """

    def __init__(self, directory: str | Path, inner: Reviser | None) -> None:
        """Create the transcript folder and note which endpoint it belongs to."""
        self.directory = Path(directory)
        self.inner = inner
        # Calls are numbered from 0 in the order they are made; the number names the
        # sub-folder, so a rerun that makes the same calls finds them again.
        self.calls = 0
        self.replayed = 0
        self.directory.mkdir(parents=True, exist_ok=True)
        # If the inner reviser can describe itself (``EndpointReviser`` can), store its
        # settings beside the calls, so the transcript says which model produced it.
        # ``getattr`` is used because ``describe`` is not part of the ``Reviser`` protocol.
        describe = getattr(inner, "describe", None)
        if callable(describe):
            (self.directory / "endpoint.json").write_text(json.dumps(describe(), indent=2))

    @traced
    def revise(self, prompt: str) -> str:
        """Answer ``prompt`` from disk if this call is stored, otherwise make and store it.

        Raises:
            RuntimeError: if the stored prompt of this call differs from ``prompt``.
            ResponsePending: in manual mode, when the response file does not exist yet.
        """
        # The folder of this call, by its position in the run, then advance the count.
        folder = self.directory / f"call_{self.calls:03d}"
        self.calls += 1
        prompt_file, response_file = folder / "prompt.txt", folder / "response.txt"
        if response_file.exists():
            # A stored response is valid only for the prompt it answered. If the prompt of
            # call n is now different (the code, the templates or an earlier answer
            # changed), replaying would silently pair a response with the wrong prompt.
            if prompt_file.exists() and prompt_file.read_text(encoding="utf-8") != prompt:
                raise RuntimeError(
                    f"{prompt_file}: the prompt has changed since this call was stored; "
                    "use a new transcript folder"
                )
            # Replay: no LLM call is made.
            self.replayed += 1
            return response_file.read_text(encoding="utf-8")
        # A new call. Write the prompt first, so that it is on disk even if the call fails
        # and so that a person can read it in manual mode.
        folder.mkdir(parents=True, exist_ok=True)
        prompt_file.write_text(prompt, encoding="utf-8")
        # Manual mode: stop here and tell the user where to put the answer. Running the
        # same command again replays the earlier calls and then finds this response.
        if self.inner is None:
            raise ResponsePending(
                f"prompt written to {prompt_file}; put the model's answer in {response_file} "
                "and run the same command again"
            )
        # Make the real call and store the response before returning it, so the call is
        # never paid for twice.
        response = self.inner.revise(prompt)
        response_file.write_text(response, encoding="utf-8")
        return response
