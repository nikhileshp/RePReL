"""Generator: where the starting DBNs of an operator come from.

``FileGenerator`` reads one DBN file per operator. ``LLMGenerator`` asks an LLM: it sends
the existing prompt text for the operator, drawn over the variables in scope, and reads the
answer strictly (``answer.read_answer``): an answer that is not in the required format is
retried with a note, at most twice, and then the call fails. Each of the ``k`` candidates is
one independent call.

The caller supplies the reviser. For a real run it must be a ``TranscriptReviser``, which
stores every call and replays it on a rerun; the tests use ``RecordedReviser``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from reprel.abstraction.dbn import DBN, load_dbn
from reprel.abstraction.nodes import NodeSet
from reprel.logging.runlog import note

from .answer import UnreadableAnswer, read_answer
from .model import restrict, same
from .prompt import PromptText, render_prompt
from .reviser import Reviser

# Appended to the prompt when an answer could not be read (as in the old ``llm_refine``).
RETRY_NOTE = (
    "\n\nYour previous answer could not be used: {error}\n"
    "Answer again in the required format: an EDGES section with one "
    "'Now <node> -> Next <node>' line per edge, using only the node names listed above, "
    "then a RATIONALES section.\n"
)


class Generator(Protocol):
    """Proposes starting DBNs for one operator."""

    def propose(self, operator: str, k: int) -> list[DBN]:
        """At most ``k`` DBNs for ``operator``."""
        ...


@dataclass
class FileGenerator:
    """Reads ``<directory>/<operator>.json``. There is one file, so it gives one DBN.

    Attributes:
        directory: Folder of the DBN files of one domain.
        node_sets: Operator name -> its full node set (``build_node_sets``).
        aliases: Other spellings of node names -> canonical names.
    """

    directory: Path
    node_sets: Mapping[str, NodeSet]
    aliases: Mapping[str, str] | None = None

    def propose(self, operator: str, k: int = 1) -> list[DBN]:
        """The DBN of the operator's file, drawn over the variables in scope."""
        nodes = restrict(self.node_sets[operator])
        return [load_dbn(Path(self.directory) / f"{operator}.json", nodes, aliases=self.aliases)]


@dataclass
class LLMGenerator:
    """Asks an LLM for the edges of an operator's DBN until it has ``k`` different ones.

    The calls are independent samples of the same prompt (the endpoint's temperature is
    above zero), so two answers can give the same DBN. Sampling stops at ``k`` distinct
    DBNs or after ``max_calls`` calls, whichever comes first.

    Attributes:
        reviser: Makes the calls.
        node_sets: Operator name -> its full node set.
        prompts: Operator name -> the hand-written prompt text of the operator.
        aliases: Other spellings of node names -> canonical names.
        max_calls: Most calls per operator (retries of unreadable answers are not counted).
        max_retries: Most retries of one call after an unreadable answer.
        failures: Calls whose every attempt was unreadable, as (operator, call, last error).
            They give no DBN and do not count towards the ``k`` distinct DBNs.
        unreadable: Every unreadable answer, as (operator, call, attempt, error).
        retries: Operator name -> retries sent for it.
        attempts: One entry per answer received: operator, call, attempt, whether it was
            readable, the error, and what the reviser reports about the call (``last_call``:
            time and tokens), when it reports anything.
        duplicates: Calls whose DBN an earlier call had already given, as
            (operator, call number, position of the earlier DBN).
        calls: Operator name -> number of calls made for it.
    """

    reviser: Reviser
    node_sets: Mapping[str, NodeSet]
    prompts: Mapping[str, PromptText]
    aliases: Mapping[str, str] | None = None
    max_calls: int = 6
    max_retries: int = 2
    failures: list[tuple[str, int, str]] = field(default_factory=list)
    unreadable: list[tuple[str, int, int, str]] = field(default_factory=list)
    retries: dict[str, int] = field(default_factory=dict)
    attempts: list[dict[str, Any]] = field(default_factory=list)
    duplicates: list[tuple[str, int, int]] = field(default_factory=list)
    calls: dict[str, int] = field(default_factory=dict)

    def prompt(self, operator: str) -> str:
        """The prompt sent for ``operator``: the existing template over the variables in scope."""
        return render_prompt(restrict(self.node_sets[operator]), self.prompts[operator])

    def propose(self, operator: str, k: int) -> list[DBN]:
        """Up to ``k`` different DBNs, in the order they were first given."""
        found: list[DBN] = []
        call = 0
        while len(found) < k and call < self.max_calls:
            dbn = self._one(operator, call)
            call += 1
            if dbn is None:
                continue
            earlier = next((i for i, other in enumerate(found) if same(dbn, other)), None)
            if earlier is None:
                found.append(dbn)
            else:
                self.duplicates.append((operator, call - 1, earlier))
        self.calls[operator] = call
        note(f"generate: {operator}: {len(found)} distinct DBN(s) from {call} call(s)")
        return found

    def _one(self, operator: str, call: int) -> DBN | None:
        """The DBN of one call; an unreadable answer is retried at most ``max_retries`` times.

        Each retry is the operator's prompt plus a note that quotes what was wrong and
        restates the format. A call whose every answer is unreadable is a failure.
        """
        nodes = restrict(self.node_sets[operator])
        prompt = self.prompt(operator)
        self.retries.setdefault(operator, 0)
        sent = prompt
        error = ""
        for attempt in range(self.max_retries + 1):
            response = self.reviser.revise(sent)
            # A retry counts once it has been answered.
            if attempt:
                self.retries[operator] += 1
            stats = getattr(self.reviser, "last_call", None) or {}
            entry: dict[str, Any] = {"operator": operator, "call": call, "attempt": attempt}
            # The transcript's call number (``call_<n>``), when the reviser keeps one.
            stored = getattr(self.reviser, "calls", None)
            if isinstance(stored, int):
                entry["transcript_call"] = stored - 1
            try:
                dbn = read_answer(response, nodes, aliases=self.aliases)
            except UnreadableAnswer as exc:
                error = str(exc)
                self.unreadable.append((operator, call, attempt, error))
                self.attempts.append({**entry, "readable": False, "error": error, **stats})
                sent = prompt + RETRY_NOTE.format(error=error)
                continue
            self.attempts.append({**entry, "readable": True, "error": None, **stats})
            return dbn
        self.failures.append((operator, call, error))
        note(f"generate: call {call} for {operator} could not be read: {error}")
        return None
