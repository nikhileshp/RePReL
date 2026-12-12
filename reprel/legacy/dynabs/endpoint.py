"""Measured LLM calls for the starting DBNs: the answer apart from the reasoning, with time
and tokens per call.

``EndpointReviser`` (``reprel.legacy.verification.reviser``, also used by ``llm_refine``) returns
only the reply's content and drops the rest of the reply, so neither the reasoning field nor
the token counts can be read from outside it. ``MeasuredEndpoint`` therefore makes the
request itself: same settings, same request body, same retries and errors as
``EndpointReviser.revise``, and keeps what that method drops. ``MeasuredTranscript`` wraps a
``TranscriptReviser`` and stores that record beside each call (``call.json``, and the
reasoning in ``reasoning.txt``), so a replayed call keeps its time and tokens.

The answer returned is always the reply's ``content`` field. Reasoning comes either in a
separate field (``reasoning`` or ``reasoning_content``), which is never returned, or as
``<think>`` text inside the content, which ``answer.read_answer`` removes before reading.
Both kinds count as reasoning tokens in the record.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

from reprel.legacy.verification.reviser import RETRYABLE, EndpointReviser, TranscriptReviser

# A model's reasoning written into the answer text: complete blocks, and lone tags.
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN = re.compile(r"<think>", re.IGNORECASE)
_THINK_CLOSE = re.compile(r"</think>", re.IGNORECASE)


# How each call's seed is made; stored with every generation.
SEED_SCHEME = "seed = sha256('model|domain|g<generation>|operator|call') mod 2**31"


def call_seed(model: str, domain: str, generation: int, operator: str, call: int) -> int:
    """The sampling seed of one call (``call``: its number in the operator's transcript).

    The operator is part of it because each operator's transcript numbers its calls from 0.
    """
    key = f"{model}|{domain}|g{generation}|{operator}|{call}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % 2**31


def strip_reasoning(text: str) -> str:
    """``text`` without reasoning written into it as ``<think>`` blocks.

    Complete blocks are removed. A closing tag left over (a server that drops the opening
    tag) ends the reasoning: everything before it goes. An opening tag that is never closed
    (an answer cut off while thinking) starts reasoning that runs to the end. Tags are
    found in the text itself, so cuts land where the tags are.
    """
    text = _THINK_BLOCK.sub("", text)
    closes = list(_THINK_CLOSE.finditer(text))
    if closes:
        text = text[closes[-1].end() :]
    opening = _THINK_OPEN.search(text)
    if opening is not None:
        text = text[: opening.start()]
    return text.lstrip()


def call_record(
    payload: dict[str, Any],
    choice: dict[str, Any],
    content: str,
    reasoning: str,
    elapsed_s: float,
    http_attempts: int,
) -> dict[str, Any]:
    """Time and tokens of one answered call.

    The server's ``completion_tokens`` cover reasoning and answer together. When the server
    splits them (``completion_tokens_details.reasoning_tokens``) that split is used;
    otherwise (Ollama, for one) they are split in proportion to the characters of reasoning
    and answer, and ``token_split`` says that the split is an estimate. Reasoning is the
    server's separate field plus any ``<think>`` text left in ``content``.
    """
    answer = strip_reasoning(content)
    reasoning_chars = len(reasoning) + len(content) - len(answer)
    usage = payload.get("usage") or {}
    completion = usage.get("completion_tokens")
    details = usage.get("completion_tokens_details") or {}
    reasoning_tokens = details.get("reasoning_tokens")
    split = "server"
    if reasoning_tokens is None and completion is not None:
        chars = reasoning_chars + len(answer)
        reasoning_tokens = round(completion * reasoning_chars / chars) if chars else 0
        split = "estimated_by_chars"
    answer_tokens = None
    if completion is not None and reasoning_tokens is not None:
        answer_tokens = completion - reasoning_tokens
    return {
        "elapsed_s": round(elapsed_s, 3),
        "http_attempts": http_attempts,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": completion,
        "reasoning_tokens": reasoning_tokens,
        "answer_tokens": answer_tokens,
        "token_split": split if completion is not None else None,
        "reasoning_chars": reasoning_chars,
        "answer_chars": len(answer),
        "finish_reason": choice.get("finish_reason"),
    }


class MeasuredEndpoint(EndpointReviser):
    """``EndpointReviser`` that also keeps the reasoning and a record of each call.

    Attributes:
        last_call: ``call_record`` of the last answered call, plus the time of its last
            HTTP attempt (``elapsed_last_attempt_s``); ``elapsed_s`` covers the whole call,
            failed attempts and waits included.
        last_reasoning: The separate reasoning field of the last reply ("" if none).
        seed: Sampling seed sent with the next calls (the request's ``seed``; Ollama's seed
            option); ``None`` sends none, and the request is then exactly
            ``EndpointReviser``'s.
    """

    def __init__(self, cfg: Any) -> None:
        super().__init__(cfg)
        self.last_call: dict[str, Any] = {}
        self.last_reasoning = ""
        self.seed: int | None = None

    def revise(self, prompt: str) -> str:
        """Send ``prompt``; return the reply's content ("" when the content is null).

        Raises:
            RuntimeError: if the key variable is not set, or every attempt failed.
        """
        cfg = self.cfg
        headers = {"Content-Type": "application/json"}
        if cfg.api_key_env is not None:
            key = os.environ.get(cfg.api_key_env)
            if not key:
                raise RuntimeError(f"environment variable {cfg.api_key_env} is not set")
            headers["Authorization"] = f"Bearer {key}"
        request_body: dict[str, Any] = {
            "model": cfg.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": cfg.temperature,
            "max_tokens": cfg.max_tokens,
        }
        if self.seed is not None:
            request_body["seed"] = self.seed
        body = json.dumps(request_body).encode()
        url = cfg.base_url.rstrip("/") + "/chat/completions"
        pause = cfg.pause_s
        problem = "no attempt made"
        call_started = time.monotonic()
        for attempt in range(cfg.retries + 1):
            request = urllib.request.Request(url, data=body, headers=headers, method="POST")
            started = time.monotonic()
            try:
                with urllib.request.urlopen(request, timeout=cfg.timeout_s) as response:  # noqa
                    payload = json.loads(response.read().decode())
                choice = payload["choices"][0]
                message = choice["message"]
                content = str(message["content"] or "")
                self.last_reasoning = str(
                    message.get("reasoning") or message.get("reasoning_content") or ""
                )
                now = time.monotonic()
                self.last_call = call_record(
                    payload, choice, content, self.last_reasoning,
                    now - call_started, attempt + 1,
                )  # fmt: skip
                self.last_call["elapsed_last_attempt_s"] = round(now - started, 3)
                self.last_call["seed"] = self.seed
                return content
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


class MeasuredTranscript:
    """A ``TranscriptReviser`` whose calls also store and replay their ``call_record``.

    A new call's record (from the inner reviser's ``last_call``) goes to
    ``call_<n>/call.json`` and its separate reasoning to ``call_<n>/reasoning.txt``. A
    replayed call reads ``call.json`` back. ``last_call`` carries ``replayed``.

    With ``seed_of``, call ``n`` is sent with seed ``seed_of(n)`` (set on the inner reviser
    when it takes one, such as ``MeasuredEndpoint``) and the seed is recorded.
    """

    def __init__(
        self, transcript: TranscriptReviser, seed_of: Callable[[int], int] | None = None
    ) -> None:
        self.transcript = transcript
        self.seed_of = seed_of
        self.last_call: dict[str, Any] = {}

    @property
    def calls(self) -> int:
        """Calls made through the transcript (the next call's number)."""
        return self.transcript.calls

    @property
    def replayed(self) -> int:
        """How many of them were answered from disk."""
        return self.transcript.replayed

    def revise(self, prompt: str) -> str:
        """Answer through the transcript, then store or read back the call's record."""
        number = self.transcript.calls
        folder = self.transcript.directory / f"call_{number:03d}"
        seed = self.seed_of(number) if self.seed_of is not None else None
        inner = self.transcript.inner
        if inner is not None and hasattr(inner, "seed"):
            inner.seed = seed
        before = self.transcript.replayed
        response = self.transcript.revise(prompt)
        record_file = folder / "call.json"
        if self.transcript.replayed > before:
            stored = json.loads(record_file.read_text()) if record_file.exists() else {}
            self.last_call = {**stored, "replayed": True}
            return response
        record = {**(getattr(inner, "last_call", None) or {}), "seed": seed}
        if record:
            record_file.write_text(json.dumps(record, indent=1))
        reasoning = getattr(inner, "last_reasoning", "")
        if reasoning:
            (folder / "reasoning.txt").write_text(reasoning, encoding="utf-8")
        self.last_call = {**record, "replayed": False}
        return response
