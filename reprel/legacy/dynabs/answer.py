"""Strict reading of an LLM's answer for a starting DBN.

``parse_edges`` skips every line of the EDGES section that is not a ``Now x -> Next y``
edge, so an answer in another format reads as a DBN with fewer edges, or none, without an
error. For the starting DBNs that would turn a format failure into a DBN, so this module
checks the answer first and refuses it unless:

- the reasoning has been removed (``<think>`` blocks; a server's separate reasoning field
  never reaches this text, see ``EndpointReviser``) and the rest has an EDGES section;
- every non-empty line of that section, up to the RATIONALES heading, is an edge line;
- every edge names known nodes (after aliases);
- there is at least one edge.

Other formats (for example ``x -> y`` without Now and Next) are not accepted: format
compliance is part of what the experiment measures.
"""

from __future__ import annotations

from collections.abc import Mapping

# The parser's own line pattern, heading test and invisible-character table, so that a
# line this module accepts is exactly a line ``parse_edges`` reads.
from reprel.abstraction.dbn import _EDGE, _INVISIBLE, DBN, DBNError, _heading, parse_edges
from reprel.abstraction.nodes import NodeSet
from reprel.legacy.dynabs.endpoint import strip_reasoning

# Name of this way of reading, stored with every generation.
READER = "strict-v1"
# How much of the offending lines an error quotes (it goes back to the model in the retry).
QUOTE_LINES, QUOTE_CHARS = 5, 200


class UnreadableAnswer(DBNError):
    """The answer cannot be used as a DBN; ``lines`` are the offending lines, if any."""

    def __init__(self, message: str, lines: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.lines = lines


def final_answer(text: str) -> str:
    """``text`` without the model's ``<think>`` reasoning (see ``strip_reasoning``)."""
    return strip_reasoning(text)


def _quoted(lines: list[str]) -> str:
    """The first lines, each cut short, and how many more there are."""
    shown = [
        repr(line if len(line) <= QUOTE_CHARS else line[:QUOTE_CHARS] + "...")
        for line in lines[:QUOTE_LINES]
    ]
    more = len(lines) - QUOTE_LINES
    return ", ".join(shown) + (f" (and {more} more)" if more > 0 else "")


def read_answer(text: str, nodes: NodeSet, *, aliases: Mapping[str, str] | None = None) -> DBN:
    """The DBN of ``text``'s final answer, read strictly.

    Raises:
        UnreadableAnswer: if any rule of the module docstring is broken.
    """
    lines = final_answer(text).translate(_INVISIBLE).splitlines()
    start = next((i for i, line in enumerate(lines) if _heading(line) == "EDGES"), None)
    if start is None:
        raise UnreadableAnswer("the answer has no EDGES section (reasoning is not read)")
    section: list[str] = []
    for line in lines[start + 1 :]:
        if _heading(line) == "RATIONALES":
            break
        if line.strip():
            section.append(line.strip())
    malformed = [line for line in section if _EDGE.match(line) is None]
    if malformed:
        raise UnreadableAnswer(
            "these lines of the EDGES section are not of the form "
            f"'Now <node> -> Next <node>': {_quoted(malformed)}",
            tuple(malformed),
        )
    # Each edge on its own, so that a line with an unknown name can be quoted.
    unknown: list[tuple[str, str]] = []
    for line in section:
        try:
            parse_edges(f"EDGES\n{line}\n", nodes, aliases=aliases)
        except DBNError as exc:
            unknown.append((line, str(exc)))
    if unknown:
        detail = "; ".join(
            f"{_quoted([line])} ({reason})" for line, reason in unknown[:QUOTE_LINES]
        )
        if len(unknown) > QUOTE_LINES:
            detail += f" (and {len(unknown) - QUOTE_LINES} more)"
        raise UnreadableAnswer(
            f"these edges are not valid: {detail}",
            tuple(line for line, _ in unknown),
        )
    if not section:
        raise UnreadableAnswer("the EDGES section has no edge")
    return parse_edges("EDGES\n" + "\n".join(section) + "\n", nodes, aliases=aliases)
