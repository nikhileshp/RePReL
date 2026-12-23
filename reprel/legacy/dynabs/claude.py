"""Claude models as the LLM of Experiment 1, through the official Anthropic SDK.

``ClaudeEndpoint`` has the face of :class:`~reprel.legacy.dynabs.endpoint.MeasuredEndpoint`
(``revise``, ``describe``, ``last_call``, ``last_reasoning``, ``seed``), so the transcript
and the generator use it unchanged. What differs from a local model:

- No temperature is sent: Claude Haiku 5.5 rejects a non-default value. Repeated calls
  still differ, because the API samples at its default.
- No seed is sent: the API takes none, so a call cannot be repeated exactly. The record
  says so (``seed_sent``); the stored transcripts still replay a run.
- Thinking is adaptive, at a fixed effort, and returned as a summary. The summary is kept
  as the reasoning; it is not the thinking itself, and the API gives no split of thinking
  and answer tokens, so ``token_split`` is ``"not given"``.
- A refusal (``stop_reason`` ``refusal``) is an empty answer: the strict reader finds it
  unreadable and the call is retried like any other unreadable answer.

Credentials are the SDK's own: ``ANTHROPIC_API_KEY``, or a profile from ``ant auth login``.
No key is read or stored here.
"""

from __future__ import annotations

import time
from dataclasses import asdict
from typing import Any

from reprel.legacy.verification.reviser import EndpointConfig

ANTHROPIC_URL = "https://api.anthropic.com"
# What the record says about settings that are not sent.
NOT_SENT = "API default, not sent"
EFFORT = "medium"


def is_claude(model: str) -> bool:
    """True for a Claude model id (``claude-...``)."""
    return model.startswith("claude-")


class ClaudeEndpoint:
    """Calls one Claude model and keeps a record of each call (see the module text).

    ``client`` and ``errors`` stand in for the SDK's client and error classes in tests;
    without a client the SDK is imported (``uv sync --extra claude``).
    """

    def __init__(
        self,
        cfg: EndpointConfig,
        effort: str = EFFORT,
        client: Any = None,
        errors: tuple[type[Exception], ...] | None = None,
    ) -> None:
        self.cfg = cfg
        self.effort = effort
        if client is None:
            import anthropic

            client = anthropic.Anthropic(timeout=cfg.timeout_s, max_retries=cfg.retries)
            errors = errors or (anthropic.APIError,)
        self.client = client
        # With a stand-in client and no error classes given, no error is caught.
        self.errors: tuple[type[Exception], ...] = errors or ()
        self.last_call: dict[str, Any] = {}
        self.last_reasoning = ""
        # Kept for the transcript's interface; never sent.
        self.seed: int | None = None

    def describe(self) -> dict[str, Any]:
        """The settings, as recorded with the results."""
        return {**asdict(self.cfg), "temperature": NOT_SENT, "effort": self.effort,
                "thinking": "adaptive"}  # fmt: skip

    def revise(self, prompt: str) -> str:
        """Send ``prompt``; return the text of the answer ("" for a refusal).

        Raises:
            RuntimeError: if the call failed after the SDK's own retries.
        """
        request = {
            "model": self.cfg.model,
            "max_tokens": self.cfg.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
            "thinking": {"type": "adaptive", "display": "summarized"},
            "output_config": {"effort": self.effort},
        }
        started = time.monotonic()
        try:
            response = self.client.messages.create(**request)
        except self.errors as exc:
            raise RuntimeError(f"LLM call failed: {type(exc).__name__} {exc}") from exc
        elapsed = time.monotonic() - started
        text = "".join(b.text for b in response.content if b.type == "text")
        self.last_reasoning = "".join(b.thinking for b in response.content if b.type == "thinking")
        answer = "" if response.stop_reason == "refusal" else text
        self.last_call = {
            "elapsed_s": round(elapsed, 3),
            "http_attempts": None,  # the SDK retries on its own and does not say how often
            "prompt_tokens": response.usage.input_tokens,
            "completion_tokens": response.usage.output_tokens,
            "reasoning_tokens": None,
            "answer_tokens": None,
            "token_split": "not given",
            "reasoning_chars": len(self.last_reasoning),
            "answer_chars": len(answer),
            "finish_reason": response.stop_reason,
            "request_id": getattr(response, "_request_id", None),
            "elapsed_last_attempt_s": round(elapsed, 3),
            "seed": None,
            "seed_sent": False,
        }
        return answer
