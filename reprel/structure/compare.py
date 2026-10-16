"""Compare a learned D-FOCI spec with a hand-written one: statement edges and relevant sets."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from reprel.abstraction.dfoci import DFOCISpec
from reprel.core.atoms import Literal, is_variable

Edge = tuple[str, str, str]
GLOBAL = "global"
REWARD_TARGET = "R"


def shape(lit: Literal, roles: set[str]) -> str:
    """Literal with its non-role variables renamed ``V0, V1, ...`` in order of appearance."""
    canon: dict[str, str] = {}
    args = []
    for a in lit.atom.args:
        if is_variable(a) and a not in roles:
            canon.setdefault(a, f"V{len(canon)}")
            args.append(canon[a])
        else:
            args.append(a)
    text = f"{lit.atom.pred}({','.join(args)})"
    return text if lit.positive else f"not {text}"


def edges_of(spec: DFOCISpec) -> frozenset[Edge]:
    """``(scope, target pred, influence pred)`` triples; scope is ``global`` or an operator."""
    edges: set[Edge] = set()
    for s in spec.statements:
        scope = s.operator or GLOBAL
        for lit in (*s.influences, *s.context):
            edges.add((scope, s.target.atom.pred, lit.atom.pred))
    for lit in spec.reward_parents:
        edges.add((GLOBAL, REWARD_TARGET, lit.atom.pred))
    for name, parents in spec.operators.items():
        for lit in parents.reward_parents:
            edges.add((name, REWARD_TARGET, lit.atom.pred))
    return frozenset(edges)


def closure_of(spec: DFOCISpec) -> dict[str, frozenset[str]]:
    """Operator -> shapes of its relevant literals (what the abstraction keys on)."""
    out: dict[str, frozenset[str]] = {}
    for name, parents in spec.operators.items():
        roles = set(parents.args)
        out[name] = frozenset(shape(lit, roles) for lit in spec.relevant_literals(name))
    return out


def _pr(reference: frozenset[Any], found: frozenset[Any]) -> tuple[float, float]:
    if not found or not reference:
        same = 1.0 if found == reference else 0.0
        return same, same
    hit = len(reference & found)
    return hit / len(found), hit / len(reference)


@dataclass(frozen=True)
class CompareReport:
    edges_hand: frozenset[Edge]
    edges_learned: frozenset[Edge]
    closure_hand: Mapping[str, frozenset[str]]
    closure_learned: Mapping[str, frozenset[str]]

    def precision_recall(self, view: str) -> tuple[float, float]:
        if view == "edges":
            return _pr(self.edges_hand, self.edges_learned)
        if view == "closure":
            hand = frozenset(f"{op}:{s}" for op, ss in self.closure_hand.items() for s in ss)
            learned = frozenset(
                f"{op}:{s}" for op, ss in self.closure_learned.items() for s in ss
            )
            return _pr(hand, learned)
        raise ValueError(f"unknown view {view!r}")

    def to_markdown(self) -> str:
        lines = [
            "| view | precision | recall | extra (learned only) | missing (hand only) |",
            "|---|---|---|---|---|",
        ]
        p, r = self.precision_recall("edges")
        extra = sorted("/".join(e) for e in self.edges_learned - self.edges_hand)
        missing = sorted("/".join(e) for e in self.edges_hand - self.edges_learned)
        lines.append(
            f"| edges | {p:.2f} | {r:.2f} | {', '.join(extra) or '-'} | "
            f"{', '.join(missing) or '-'} |"
        )
        p, r = self.precision_recall("closure")
        lines.append(f"| closure | {p:.2f} | {r:.2f} | | |")
        lines += ["", "| operator | extra literals | missing literals |", "|---|---|---|"]
        for op in sorted(set(self.closure_hand) | set(self.closure_learned)):
            hand = self.closure_hand.get(op, frozenset())
            learned = self.closure_learned.get(op, frozenset())
            lines.append(
                f"| {op} | {', '.join(sorted(learned - hand)) or '-'} | "
                f"{', '.join(sorted(hand - learned)) or '-'} |"
            )
        return "\n".join(lines)


def compare_specs(hand: DFOCISpec, learned: DFOCISpec) -> CompareReport:
    return CompareReport(edges_of(hand), edges_of(learned), closure_of(hand), closure_of(learned))
