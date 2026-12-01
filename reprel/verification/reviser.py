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

RETRYABLE = (408, 409, 429, 500, 502, 503, 504)


class Reviser(Protocol):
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
        self.cfg = cfg

    def describe(self) -> dict[str, Any]:
        """Settings to store beside a transcript (no secret is among them)."""
        return asdict(self.cfg)

    @traced
    def revise(self, prompt: str) -> str:
        cfg = self.cfg
        headers = {"Content-Type": "application/json"}
        if cfg.api_key_env is not None:
            key = os.environ.get(cfg.api_key_env)
            if not key:
                raise RuntimeError(f"environment variable {cfg.api_key_env} is not set")
            headers["Authorization"] = f"Bearer {key}"
        body = json.dumps(
            {
                "model": cfg.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": cfg.temperature,
                "max_tokens": cfg.max_tokens,
            }
        ).encode()
        url = cfg.base_url.rstrip("/") + "/chat/completions"
        pause = cfg.pause_s
        problem = "no attempt made"
        for attempt in range(cfg.retries + 1):
            request = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=cfg.timeout_s) as response:  # noqa: S310
                    payload = json.loads(response.read().decode())
                return str(payload["choices"][0]["message"]["content"])
            except urllib.error.HTTPError as exc:
                problem = f"HTTP {exc.code} from {url}"
                if exc.code not in RETRYABLE:
                    break
            except (urllib.error.URLError, TimeoutError) as exc:
                problem = f"{type(exc).__name__} calling {url}: {exc}"
            except (KeyError, IndexError, json.JSONDecodeError) as exc:
                problem = f"unexpected reply from {url}: {type(exc).__name__} {exc}"
                break
            if attempt < cfg.retries:
                time.sleep(pause)
                pause *= 2
        raise RuntimeError(f"LLM call failed: {problem}")


class RecordedReviser:
    """Replays ``responses`` in order; remembers the prompts it was given."""

    def __init__(self, responses: Sequence[str]) -> None:
        self._responses = list(responses)
        self.prompts: list[str] = []

    def revise(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if len(self.prompts) > len(self._responses):
            raise RuntimeError(f"no recorded response for call {len(self.prompts)}")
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
        self.directory = Path(directory)
        self.inner = inner
        self.calls = 0
        self.replayed = 0
        self.directory.mkdir(parents=True, exist_ok=True)
        describe = getattr(inner, "describe", None)
        if callable(describe):
            (self.directory / "endpoint.json").write_text(json.dumps(describe(), indent=2))

    @traced
    def revise(self, prompt: str) -> str:
        folder = self.directory / f"call_{self.calls:03d}"
        self.calls += 1
        prompt_file, response_file = folder / "prompt.txt", folder / "response.txt"
        if response_file.exists():
            if prompt_file.exists() and prompt_file.read_text(encoding="utf-8") != prompt:
                raise RuntimeError(
                    f"{prompt_file}: the prompt has changed since this call was stored; "
                    "use a new transcript folder"
                )
            self.replayed += 1
            return response_file.read_text(encoding="utf-8")
        folder.mkdir(parents=True, exist_ok=True)
        prompt_file.write_text(prompt, encoding="utf-8")
        if self.inner is None:
            raise ResponsePending(
                f"prompt written to {prompt_file}; put the model's answer in {response_file} "
                "and run the same command again"
            )
        response = self.inner.revise(prompt)
        response_file.write_text(response, encoding="utf-8")
        return response
