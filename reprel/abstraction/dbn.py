"""Two-slice DBN over an operator's nodes: which Now nodes influence which Next nodes.

A DBN is checked for form only (every name is a node, every edge runs Now -> Next, the
operator matches). Whether its edges are right is the verifier's question, not the loader's.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from reprel.logging.runlog import traced

from .nodes import REWARD, TERMINATED, NodeSet, normalise


class DBNError(ValueError):
    """A DBN that cannot be interpreted against the node set."""


@dataclass(frozen=True)
class DBN:
    """Attributes:
    nodes: The node set the DBN is drawn over.
    parents: Next node name -> names of the Now nodes that influence it.
    """

    nodes: NodeSet
    parents: Mapping[str, frozenset[str]]

    def edges(self) -> tuple[tuple[str, str], ...]:
        """All edges as (Now name, Next name), sorted."""
        # Flatten the child -> parents map into pairs; sorting gives a stable order for
        # reports and for comparing two DBNs.
        return tuple(sorted((p, child) for child, ps in self.parents.items() for p in ps))

    def with_edges(self, edges: Iterable[tuple[str, str]]) -> DBN:
        """A DBN with ``edges`` (Now name, Next name) added; existing edges are kept."""
        # Copy the current parents into mutable lists; this object itself stays unchanged.
        merged: dict[str, list[str]] = {child: sorted(ps) for child, ps in self.parents.items()}
        # Append each new parent to its child (duplicates are harmless: make_dbn uses sets).
        for parent, child in edges:
            merged.setdefault(child, []).append(parent)
        # Rebuild through make_dbn so that the new edges are validated like any others.
        return make_dbn(self.nodes, merged)

    def kept(self, max_depth: int | None = None) -> frozenset[str]:
        """Names of the state nodes the DBN makes relevant.

        Starts from the parents of ``reward`` and ``terminated`` and repeatedly adds the
        parents of the Next counterpart of every node already kept, until nothing changes
        or ``max_depth`` further rounds were made (0 keeps the direct parents only). This is
        the unrolling of the two-slice DBN. ``action`` and static nodes are followed but not
        returned.
        """
        # Round 0: whatever directly influences the reward or the termination of the subtask.
        relevant = set(self.parents[REWARD] | self.parents[TERMINATED])
        depth = 0
        # Grow the set one time step back per round; None means until a fixpoint.
        while max_depth is None or depth < max_depth:
            grown = set(relevant)
            # A relevant Now node has a Next copy with the same name; whatever influences
            # that copy matters one step earlier. Nodes without a Next copy (``action``,
            # static nodes) have no parents and contribute nothing.
            for name in relevant:
                grown |= self.parents.get(name, frozenset())
            # Fixpoint: the last round added nothing, so further rounds would not either.
            if grown == relevant:
                break
            relevant = grown
            depth += 1
        # Only non-static state nodes can be part of a state key: drop ``action`` and
        # static nodes from the answer.
        state_names = {n.name for n in self.nodes.state_nodes()}
        return frozenset(relevant & state_names)


def make_dbn(
    nodes: NodeSet,
    parents: Mapping[str, Iterable[str]],
    *,
    aliases: Mapping[str, str] | None = None,
) -> DBN:
    """Validate ``parents`` against ``nodes`` and build the DBN.

    Raises:
        DBNError: naming the offending edge and the valid names, when a name is not a node,
            a key is not a Next node, or a parent is not a Now node.
    """
    # Alternative spellings, with whitespace removed from the keys so lookups are uniform.
    alias = {normalise(k): v for k, v in (aliases or {}).items()}
    # Valid names of the two slices; many names are in both (state nodes that can change).
    now = {n.name for n in nodes.now}
    nxt = {n.name for n in nodes.next}

    def resolve(text: str) -> str:
        """Canonical node name for ``text``: whitespace removed, then alias applied."""
        name = normalise(text)
        return alias.get(name, name)

    # Every Next node gets an entry, possibly with no parents, so callers can index freely.
    result: dict[str, set[str]] = {name: set() for name in nxt}
    for child_text, parent_texts in parents.items():
        child = resolve(child_text)
        for parent_text in parent_texts:
            parent = resolve(parent_text)
            # The edge as it was written, for error messages the author can recognise.
            edge = f"{parent_text} -> {child_text}"
            # First reject names that are no node at all, and show the valid vocabulary.
            for name in (parent, child):
                if name not in now and name not in nxt:
                    raise DBNError(
                        f"unknown node {name!r} in edge {edge}; "
                        f"valid Now nodes: {', '.join(n.name for n in nodes.now)}"
                    )
            # Then check the direction: the child must be in Next (not ``action`` or a
            # static node) and the parent in Now (not ``reward`` or ``terminated``).
            if child not in nxt:
                raise DBNError(f"edge {edge}: {child!r} is not a Next node")
            if parent not in now:
                raise DBNError(f"edge {edge}: {parent!r} is not a Now node")
            result[child].add(parent)
        # A key with an empty parent list never entered the loop above, so the key itself
        # is checked here: unknown names and Now-only names are both errors.
        if child not in nxt:
            if child not in now:
                raise DBNError(
                    f"unknown node {child!r}; valid Next nodes: "
                    f"{', '.join(n.name for n in nodes.next)}"
                )
            raise DBNError(f"{child!r} is not a Next node")
    # Freeze the parent sets so the DBN is immutable.
    return DBN(nodes, {name: frozenset(ps) for name, ps in result.items()})


@traced
def load_dbn(
    path: str | Path, nodes: NodeSet, *, aliases: Mapping[str, str] | None = None
) -> DBN:
    """Read a DBN from JSON with keys ``operator`` and ``parents``.

    Args:
        path: File written by ``reprel/llm_start/generate/edges_to_dbn.py`` or by the refinement scripts.
        nodes: Node set of the operator the DBN is for.
        aliases: Other spellings of node names -> canonical names.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    # The operator the file says it is for; a file without the key is taken on trust.
    declared = normalise(str(data.get("operator", nodes.operator)))
    # Accept the bare name ("pickup") or the name with its roles ("pickup(P)").
    expected = f"{nodes.operator}({','.join(nodes.roles)})"
    # Refuse a DBN written for another operator: its node names would mean something else.
    if declared not in (nodes.operator, expected):
        raise DBNError(f"{path}: DBN is for operator {declared!r}, expected {expected!r}")
    # A missing ``parents`` key gives a DBN without edges.
    return make_dbn(nodes, data.get("parents", {}), aliases=aliases)


# Translation table that deletes invisible characters (zero-width spaces and joiners, word
# joiner, byte-order mark, soft hyphen). LLM responses sometimes contain them, and they
# would stop a heading or a node name from being recognised.
_INVISIBLE = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad"))
# One edge line: optional list marker ("-", "*", "3." or "3)"), then "Now <parent>", an
# arrow ("->", the Unicode arrow or "=>"), "Next <child>", and optionally ": <rationale>",
# which is ignored. Group 1 is the parent, group 2 the child.
_EDGE = re.compile(
    r"\s*[-*\d.)]*\s*now\s+(.+?)\s*(?:->|\u2192|=>)\s*next\s+([^:]+?)\s*(?::.*)?$", re.IGNORECASE
)


def _heading(line: str) -> str:
    """The line reduced to a bare heading word: ``## **Edges:**`` -> ``EDGES``."""
    # Remove invisible characters, then Markdown decoration and colons, then compare in
    # upper case so that the heading is found however the response formats it.
    return line.translate(_INVISIBLE).strip().strip("#*: ").strip().upper()


@traced
def parse_edges(
    text: str, nodes: NodeSet, *, aliases: Mapping[str, str] | None = None
) -> DBN:
    """Read a DBN from a response with an ``EDGES`` section of ``Now x -> Next y`` lines.

    Lines up to a ``RATIONALES`` heading are read; anything that is not an edge line is
    ignored. Unlike a lenient reader, an edge that names an unknown node is an error, so a
    response in the wrong vocabulary is noticed.

    Raises:
        DBNError: if there is no ``EDGES`` heading or an edge is malformed.
    """
    # Clean the whole response of invisible characters once, then work line by line.
    lines = text.translate(_INVISIBLE).splitlines()
    # Index of the EDGES heading; text before it (reasoning, preamble) is not read.
    start = next((i for i, line in enumerate(lines) if _heading(line) == "EDGES"), None)
    if start is None:
        raise DBNError("the response has no EDGES section")
    # Child text -> parent texts, as written in the response.
    parents: dict[str, list[str]] = {}
    for line in lines[start + 1 :]:
        # The RATIONALES section explains the edges in prose and must not be parsed.
        if _heading(line) == "RATIONALES":
            break
        # Keep edge lines and skip everything else (blank lines, remarks). Backticks and
        # spaces around a node name are code formatting, not part of the name.
        match = _EDGE.match(line)
        if match is not None:
            parents.setdefault(match.group(2), []).append(match.group(1).strip("` "))
    # The same cleaning for the child names, then validate against the node set.
    cleaned = {child.strip("` "): ps for child, ps in parents.items()}
    return make_dbn(nodes, cleaned, aliases=aliases)
