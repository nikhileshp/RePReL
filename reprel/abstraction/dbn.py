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
        return tuple(sorted((p, child) for child, ps in self.parents.items() for p in ps))

    def with_edges(self, edges: Iterable[tuple[str, str]]) -> DBN:
        """A DBN with ``edges`` (Now name, Next name) added; existing edges are kept."""
        merged: dict[str, list[str]] = {child: sorted(ps) for child, ps in self.parents.items()}
        for parent, child in edges:
            merged.setdefault(child, []).append(parent)
        return make_dbn(self.nodes, merged)

    def kept(self, max_depth: int | None = None) -> frozenset[str]:
        """Names of the state nodes the DBN makes relevant.

        Starts from the parents of ``reward`` and ``terminated`` and repeatedly adds the
        parents of the Next counterpart of every node already kept, until nothing changes
        or ``max_depth`` further rounds were made (0 keeps the direct parents only). This is
        the unrolling of the two-slice DBN. ``action`` and static nodes are followed but not
        returned.
        """
        relevant = set(self.parents[REWARD] | self.parents[TERMINATED])
        depth = 0
        while max_depth is None or depth < max_depth:
            grown = set(relevant)
            for name in relevant:
                grown |= self.parents.get(name, frozenset())
            if grown == relevant:
                break
            relevant = grown
            depth += 1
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
    alias = {normalise(k): v for k, v in (aliases or {}).items()}
    now = {n.name for n in nodes.now}
    nxt = {n.name for n in nodes.next}

    def resolve(text: str) -> str:
        name = normalise(text)
        return alias.get(name, name)

    result: dict[str, set[str]] = {name: set() for name in nxt}
    for child_text, parent_texts in parents.items():
        child = resolve(child_text)
        for parent_text in parent_texts:
            parent = resolve(parent_text)
            edge = f"{parent_text} -> {child_text}"
            for name in (parent, child):
                if name not in now and name not in nxt:
                    raise DBNError(
                        f"unknown node {name!r} in edge {edge}; "
                        f"valid Now nodes: {', '.join(n.name for n in nodes.now)}"
                    )
            if child not in nxt:
                raise DBNError(f"edge {edge}: {child!r} is not a Next node")
            if parent not in now:
                raise DBNError(f"edge {edge}: {parent!r} is not a Now node")
            result[child].add(parent)
        if child not in nxt:
            if child not in now:
                raise DBNError(
                    f"unknown node {child!r}; valid Next nodes: "
                    f"{', '.join(n.name for n in nodes.next)}"
                )
            raise DBNError(f"{child!r} is not a Next node")
    return DBN(nodes, {name: frozenset(ps) for name, ps in result.items()})


@traced
def load_dbn(
    path: str | Path, nodes: NodeSet, *, aliases: Mapping[str, str] | None = None
) -> DBN:
    """Read a DBN from JSON with keys ``operator`` and ``parents``.

    Args:
        path: File written by ``Generate/edges_to_dbn.py`` or by the refinement scripts.
        nodes: Node set of the operator the DBN is for.
        aliases: Other spellings of node names -> canonical names.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    declared = normalise(str(data.get("operator", nodes.operator)))
    expected = f"{nodes.operator}({','.join(nodes.roles)})"
    if declared not in (nodes.operator, expected):
        raise DBNError(f"{path}: DBN is for operator {declared!r}, expected {expected!r}")
    return make_dbn(nodes, data.get("parents", {}), aliases=aliases)


_INVISIBLE = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad"))
_EDGE = re.compile(
    r"\s*[-*\d.)]*\s*now\s+(.+?)\s*(?:->|\u2192|=>)\s*next\s+([^:]+?)\s*(?::.*)?$", re.IGNORECASE
)


def _heading(line: str) -> str:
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
    lines = text.translate(_INVISIBLE).splitlines()
    start = next((i for i, line in enumerate(lines) if _heading(line) == "EDGES"), None)
    if start is None:
        raise DBNError("the response has no EDGES section")
    parents: dict[str, list[str]] = {}
    for line in lines[start + 1 :]:
        if _heading(line) == "RATIONALES":
            break
        match = _EDGE.match(line)
        if match is not None:
            parents.setdefault(match.group(2), []).append(match.group(1).strip("` "))
    cleaned = {child.strip("` "): ps for child, ps in parents.items()}
    return make_dbn(nodes, cleaned, aliases=aliases)
