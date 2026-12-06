"""Generate: where the starting DBNs of an operator come from.

``FileGenerator`` reads one DBN file per operator. ``LLMGenerator`` asks an LLM: it sends
the existing prompt text for the operator, drawn over the variables in scope, and reads the
answer with the existing parser. Each of the ``k`` candidates is one independent call.

The caller supplies the reviser. For a real run it must be a ``TranscriptReviser``, which
stores every call and replays it on a rerun; the tests use ``RecordedReviser``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from reprel.abstraction.dbn import DBN, DBNError, load_dbn, parse_edges
from reprel.abstraction.nodes import NodeSet
from reprel.logging.runlog import note
from reprel.verification.feedback import PromptText, render_prompt
from reprel.verification.llm_refine import RETRY_NOTE
from reprel.verification.reviser import Reviser

from .model import restrict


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
    """Asks an LLM for the edges of an operator's DBN, ``k`` times.

    Attributes:
        reviser: Makes the calls.
        node_sets: Operator name -> its full node set.
        prompts: Operator name -> the hand-written prompt text of the operator.
        aliases: Other spellings of node names -> canonical names.
        failures: Answers that could not be read, as (operator, call number, error).
    """

    reviser: Reviser
    node_sets: Mapping[str, NodeSet]
    prompts: Mapping[str, PromptText]
    aliases: Mapping[str, str] | None = None
    failures: list[tuple[str, int, str]] = field(default_factory=list)

    def prompt(self, operator: str) -> str:
        """The prompt sent for ``operator``: the existing template over the variables in scope."""
        return render_prompt(restrict(self.node_sets[operator]), self.prompts[operator])

    def propose(self, operator: str, k: int) -> list[DBN]:
        """One DBN per call whose answer could be read (one retry per call)."""
        nodes = restrict(self.node_sets[operator])
        prompt = self.prompt(operator)
        found: list[DBN] = []
        for call in range(k):
            try:
                found.append(parse_edges(self.reviser.revise(prompt), nodes, aliases=self.aliases))
                continue
            except DBNError as first:
                # The same prompt followed by what was wrong, once.
                retry = prompt + RETRY_NOTE.format(error=first)
            try:
                found.append(parse_edges(self.reviser.revise(retry), nodes, aliases=self.aliases))
            except DBNError as second:
                self.failures.append((operator, call, str(second)))
                note(f"generate: call {call} for {operator} could not be read: {second}")
        return found
