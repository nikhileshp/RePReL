"""The three tests of the spec (Figure 5) on one pooled table.

- Grow-shrink, I(T ; p | PA, a): a search heuristic. Backward drops parents whose
  statistic is under their bar; forward adds the best candidate while it passes.
- Joint test, I(T ; W | V, a) with W every scope column not kept: certifies sufficiency
  (Proposition A). Deterministic: leftover = H(T | V, a). Stochastic: subtract the noise
  floor H(T | whole state, a).
- Full conditioning, I(T ; p | S \\ p, a): certifies necessity (Proposition B).

"Algorithm: search with grow-shrink; stop only when the joint test passes for every target;
report an atom as necessary only if the full-conditioning test fires."
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from reprel.abstraction.nodes import ACTION

from .graph import LiftedGraph
from .stats import EdgeTest, cells, conditional_entropy, edge_test, joint_codes
from .table import PooledTable


@dataclass(frozen=True)
class CISettings:
    """Knobs of the tests.

    Attributes:
        test: ``bic`` or ``gtest``.
        alpha: Level of the G-test.
        min_support: Least rows in which a candidate varies inside a conditioning cell for
            its edge to be testable; an existing edge with less is kept as untested.
        condition_on_action: Condition every test on the action (spec: "| PA, a"). With
            ``False`` the action is an ordinary candidate parent (optional action node).
        max_forward: Most parents added to one target in one forward phase.
    """

    test: str = "bic"
    alpha: float = 0.01
    min_support: int = 30
    condition_on_action: bool = True
    max_forward: int = 8


@dataclass
class TargetReport:
    """What grow-shrink did to one target in one round."""

    target: str
    removed: list[tuple[str, EdgeTest]] = field(default_factory=list)
    added: list[tuple[str, EdgeTest]] = field(default_factory=list)
    untested: list[str] = field(default_factory=list)


def _cols(table: PooledTable, names: Sequence[str]) -> list[np.ndarray]:
    return [table.now(n) for n in names]


def _base(settings: CISettings) -> list[str]:
    return [ACTION] if settings.condition_on_action else []


def support(table: PooledTable, candidate: str, given: Sequence[str]) -> int:
    """Rows in conditioning cells where ``candidate`` takes more than one value."""
    n = table.n_in_scope
    if n == 0:
        return 0
    z = joint_codes(_cols(table, given), n)
    x = table.now(candidate)
    rows = 0
    for cell in np.unique(z):
        sel = z == cell
        if np.unique(x[sel]).size > 1:
            rows += int(sel.sum())
    return rows


def score_edge(
    table: PooledTable,
    graph: LiftedGraph,
    candidate: str,
    target: str,
    given: Sequence[str],
    settings: CISettings,
    extra_penalty: float = 0.0,
) -> EdgeTest:
    """2N I(T ; candidate | given) against the prior-shifted bar of the edge."""
    return edge_test(
        table.target(target),
        table.now(candidate),
        _cols(table, given),
        graph.prior(candidate, target),
        test=settings.test,
        alpha=settings.alpha,
        extra_penalty=extra_penalty,
    )


def candidates(table: PooledTable, settings: CISettings) -> list[str]:
    """Every candidate parent: the table's columns, and the action unless conditioned on."""
    names = table.column_names()
    return names if settings.condition_on_action else [*names, ACTION]


def backward(
    table: PooledTable, graph: LiftedGraph, target: str, settings: CISettings
) -> TargetReport:
    """Drop every parent whose statistic, given the other parents, is under its bar."""
    report = TargetReport(target)
    changed = True
    while changed:
        changed = False
        scored = []
        for p in sorted(graph.pa(target)):
            if p == ACTION and settings.condition_on_action:
                continue
            rest = [*_base(settings), *sorted(graph.pa(target) - {p, ACTION})]
            if not settings.condition_on_action and ACTION in graph.pa(target) and p != ACTION:
                rest.append(ACTION)
            if support(table, p, rest) < settings.min_support:
                graph.untested.add((p, target))
                if p not in report.untested:
                    report.untested.append(p)
                continue
            t = score_edge(table, graph, p, target, rest, settings)
            if not t.passes:
                scored.append((t.statistic - t.threshold, p, t))
        if scored:
            # Remove the weakest first, then retest the others without it.
            _, p, t = min(scored)
            graph.remove(p, target)
            report.removed.append((p, t))
            changed = True
    return report


def forward(
    table: PooledTable,
    graph: LiftedGraph,
    target: str,
    settings: CISettings,
    report: TargetReport | None = None,
) -> TargetReport:
    """Add the best candidate while it passes its bar given the current parents."""
    report = report or TargetReport(target)
    for _ in range(settings.max_forward):
        given = [*_base(settings), *sorted(graph.pa(target))]
        best: tuple[float, str, EdgeTest] | None = None
        for p in candidates(table, settings):
            if p in graph.pa(target):
                continue
            if support(table, p, given) < settings.min_support:
                continue
            t = score_edge(table, graph, p, target, given, settings)
            if t.passes and (best is None or t.statistic - t.threshold > best[0]):
                best = (t.statistic - t.threshold, p, t)
        if best is None:
            break
        _, p, t = best
        graph.add(p, target)
        report.added.append((p, t))
    return report


def grow_shrink(
    table: PooledTable, graph: LiftedGraph, target: str, settings: CISettings
) -> TargetReport:
    """Backward, then forward, then backward again (spec: backward before forward)."""
    report = backward(table, graph, target, settings)
    forward(table, graph, target, settings, report)
    again = backward(table, graph, target, settings)
    report.removed += again.removed
    return report


@dataclass(frozen=True)
class JointResult:
    """Joint test of one target.

    Attributes:
        leftover: H(T | V, a) minus the noise floor (0 in deterministic mode), nats.
        floor: H(T | whole state, a).
        mixed_share: Share of rows in (V, a) groups where T is not constant.
        passes: leftover <= epsilon.
    """

    target: str
    leftover: float
    floor: float
    mixed_share: float
    passes: bool


def joint_test(
    table: PooledTable,
    kept: Sequence[str],
    target: str,
    settings: CISettings,
    epsilon: float,
    *,
    stochastic: bool,
) -> JointResult:
    """Is T a function (deterministic) or in distribution a function (stochastic) of (V, a)?"""
    y = table.target(target)
    given = [*_base(settings), *sorted(kept)]
    if not settings.condition_on_action and ACTION not in given:
        given.append(ACTION)
    cols = _cols(table, given)
    h = conditional_entropy(y, cols)
    floor = conditional_entropy(y, [table.now(ACTION), table.world()]) if stochastic else 0.0
    leftover = max(0.0, h - floor)
    z = joint_codes(cols, len(y))
    mixed = 0
    for cell in np.unique(z):
        sel = z == cell
        if np.unique(y[sel]).size > 1:
            mixed += int(sel.sum())
    share = mixed / max(1, len(y))
    return JointResult(target, leftover, floor, share, leftover <= epsilon)


def necessary(
    table: PooledTable, graph: LiftedGraph, p: str, target: str, settings: CISettings
) -> EdgeTest:
    """Full-conditioning test I(T ; p | S \\ p, a): fires only if no abstraction can omit p."""
    rest = [*_base(settings), *[c for c in table.column_names() if c != p]]
    return score_edge(table, graph, p, target, rest, settings)


def conflicts(
    table: PooledTable, kept: Sequence[str], target: str, settings: CISettings, limit: int = 5
) -> list[tuple[int, int]]:
    """Pairs of row indices (in-scope rows) equal on (V, a) with different T."""
    y = table.target(target)
    given = [*_base(settings), *sorted(kept)]
    z = joint_codes(_cols(table, given), len(y))
    pairs: list[tuple[int, int]] = []
    seen_cell: dict[int, dict[int, int]] = {}
    for i, (c, v) in enumerate(zip(z.tolist(), y.tolist(), strict=True)):
        by_value = seen_cell.setdefault(c, {})
        if v not in by_value:
            by_value[v] = i
            if len(by_value) == 2:
                a, b = list(by_value.values())
                pairs.append((a, b))
                if len(pairs) >= limit:
                    break
    return pairs


def n_cells(table: PooledTable, names: Sequence[str]) -> int:
    """Number of observed abstract classes of (names) among in-scope rows."""
    return cells(_cols(table, names), table.n_in_scope)
