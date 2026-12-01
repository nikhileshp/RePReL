"""Automatic refinement of a kept set by the verifier: add what is blamed, prune what is idle.

This is the baseline the LLM-driven loop is compared with. It needs no LLM: counterexamples
name the responsible nodes, which are added; then every kept node is removed in turn and
stays out if nothing new breaks and the verifier had enough evidence to say so. Pruning passes
repeat until one removes nothing, because a node can be needed only while another is kept.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from reprel.abstraction.abstraction import Abstraction
from reprel.abstraction.node_abstraction import NodeAbstraction
from reprel.core.state import State
from reprel.logging.runlog import note, traced
from reprel.planning.operators import OperatorInstance, OperatorSpec

from .counters import Counters
from .exceptions import ExceptionPolicy
from .report import COVERED, SUFFICIENT, Counterexample, OperatorReport
from .verifier import Verifier

MIN_PRUNE_ORDERS = 3


@dataclass(frozen=True)
class RefineStep:
    """One decision of the loop.

    Attributes:
        action: ``add``, ``prune``, ``keep`` or ``skip`` (a counterexample left alone).
        node: The node concerned (for ``skip``, the responsible nodes joined by `` & ``).
        reason: Why: ``violation``, ``no new violation``, a coverage status, ``exception``.
        counterexample: The evidence, when there is one.
        counters: Cumulative cost when the step was taken.
    """

    action: str
    node: str
    reason: str
    counterexample: Counterexample | None
    counters: Counters

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "node": self.node,
            "reason": self.reason,
            "counterexample": self.counterexample.to_dict() if self.counterexample else None,
            "counters": self.counters.to_dict(),
        }


@dataclass(frozen=True)
class RefineResult:
    """Outcome of :func:`refine`.

    Attributes:
        initial, grown, final: The starting set, the set after the add phase, and the set
            after pruning in generation order.
        final_by_order: Pruned set for every order tried.
        order_invariant: The pruned sets are equal.
        partition_invariant: The pruned sets group the explored states identically (two
            different sets can be the same abstraction).
        residual: Counterexamples of the final set that the policy left alone.
        report: The verifier's report on ``final``.
    """

    operator: str
    initial: frozenset[str]
    grown: frozenset[str]
    final: frozenset[str]
    final_by_order: Mapping[str, frozenset[str]]
    order_invariant: bool
    partition_invariant: bool
    steps: tuple[RefineStep, ...]
    residual: tuple[Counterexample, ...]
    counters: Counters
    report: OperatorReport

    def to_dict(self) -> dict[str, Any]:
        return {
            "operator": self.operator,
            "initial": sorted(self.initial),
            "grown": sorted(self.grown),
            "final": sorted(self.final),
            "final_by_order": {k: sorted(v) for k, v in self.final_by_order.items()},
            "order_invariant": self.order_invariant,
            "partition_invariant": self.partition_invariant,
            "steps": [s.to_dict() for s in self.steps],
            "residual": [c.to_dict() for c in self.residual],
            "counters": self.counters.to_dict(),
            "report": self.report.to_dict(),
        }


def partitions_agree(
    bases: Sequence[tuple[State, OperatorInstance]], abstractions: Sequence[Abstraction]
) -> bool:
    """True if all ``abstractions`` group the given states into the same classes."""

    def grouping(abstraction: Abstraction) -> tuple[int, ...]:
        first: dict[Hashable, int] = {}
        return tuple(
            first.setdefault(abstraction.abstract(state, op), i)
            for i, (state, op) in enumerate(bases)
        )

    groupings = {grouping(a) for a in abstractions}
    return len(groupings) <= 1


@traced
def refine(
    verifier: Verifier,
    spec: OperatorSpec,
    initial: frozenset[str],
    *,
    policy: ExceptionPolicy | None = None,
    prune_orders: int = 3,
    seed: int = 0,
    max_iters: int = 50,
    other_names: str = "kept",
) -> RefineResult:
    """Refine ``initial`` into a set with no violation the policy acts on.

    Args:
        verifier: Supplies the reports; its counters accumulate the cost.
        spec: The operator.
        initial: Names of the state nodes kept at the start.
        policy: What to do with exception-set violations (default: leave them alone).
        prune_orders: Number of pruning orders, at least 3: generation order, its reverse,
            and seeded shuffles.
        seed: Seed of the shuffles.
        max_iters: Guard on the number of add steps.
        other_names: Form of other-object nodes in the key (see ``NodeAbstraction``).

    Raises:
        RuntimeError: if ``max_iters`` add steps did not remove every acted-on violation.
        ValueError: if ``prune_orders`` is below 3.
    """
    if prune_orders < MIN_PRUNE_ORDERS:
        raise ValueError(f"prune_orders must be at least {MIN_PRUNE_ORDERS}, got {prune_orders}")
    policy = policy or ExceptionPolicy("never")
    cache: dict[tuple[frozenset[str], str | None], OperatorReport] = {}
    steps: list[RefineStep] = []

    def make(kept: frozenset[str]) -> NodeAbstraction:
        return NodeAbstraction({spec.name: kept}, verifier.node_sets, other_names=other_names)

    def report_for(kept: frozenset[str], focus: str | None = None) -> OperatorReport:
        """Report on ``kept``; with ``focus``, only pairs differing in that node are tested."""
        if (kept, focus) not in cache:
            only = None if focus is None else frozenset({focus})
            cache[(kept, focus)] = verifier.verify(spec, make(kept), focus=only)
        return cache[(kept, focus)]

    def record(action: str, node: str, reason: str, cx: Counterexample | None) -> None:
        steps.append(RefineStep(action, node, reason, cx, verifier.counters.snapshot()))
        note(f"{spec.name}: {action} {node} ({reason})")

    # ---------------------------------------------------------------- add phase
    kept = frozenset(initial)
    for _ in range(max_iters + 1):
        pending = _acted_on(report_for(kept), policy)
        new = [name for cx in pending[:1] for name in cx.responsible if name not in kept]
        if not new:
            break
        if len([s for s in steps if s.action == "add"]) >= max_iters:
            raise RuntimeError(
                f"max_iters={max_iters} reached; pending counterexample blames "
                f"{', '.join(pending[0].responsible)}"
            )
        for name in new:
            record("add", name, "violation", pending[0])
        kept = kept | frozenset(new)
    grown = kept
    seen: set[tuple[str, ...]] = set()
    for cx in report_for(grown).counterexamples:
        if not policy.acts_on(cx) and cx.responsible not in seen:
            seen.add(cx.responsible)
            record("skip", " & ".join(cx.responsible), "exception", cx)

    # ---------------------------------------------------------------- pruning
    generation = [n.name for n in verifier.node_sets[spec.name].state_nodes() if n.name in grown]
    orders: dict[str, list[str]] = {"generation": generation, "reverse": generation[::-1]}
    rng = np.random.default_rng(seed)
    for k in range(1, prune_orders - 1):
        orders[f"shuffle_{k}"] = [generation[int(i)] for i in rng.permutation(len(generation))]
    final_by_order: dict[str, frozenset[str]] = {}
    for name, order in orders.items():
        current = grown
        removed_one = True
        while removed_one:  # repeat until a whole pass removes nothing: no single node can go
            removed_one = False
            for node in order:
                if node not in current:
                    continue
                trial = current - {node}
                report = report_for(trial, focus=node)
                pending = _acted_on(report, policy)
                status = report.coverage.get(node, COVERED)
                evidence: Counterexample | None = None
                if pending:
                    decision, reason, evidence = "keep", "violation", pending[0]
                elif status in SUFFICIENT:
                    reason = "no new violation" if status == COVERED else status
                    decision = "prune"
                    current = trial
                    removed_one = True
                else:
                    decision, reason = "keep", status
                if name == "generation":
                    record(decision, node, reason, evidence)
        final_by_order[name] = current
        note(f"{spec.name}: pruning order {name} ends at {sorted(current)}")
    final = final_by_order["generation"]
    final_report = report_for(final)
    residual = tuple(cx for cx in final_report.counterexamples if not policy.acts_on(cx))
    distinct = set(final_by_order.values())
    counters = verifier.counters.snapshot()
    if steps:
        steps[-1] = RefineStep(**{**steps[-1].__dict__, "counters": counters})
    return RefineResult(
        operator=spec.name,
        initial=frozenset(initial),
        grown=grown,
        final=final,
        final_by_order=final_by_order,
        order_invariant=len(distinct) == 1,
        partition_invariant=partitions_agree(
            verifier.bases(spec.name), [make(kept_set) for kept_set in distinct]
        ),
        steps=tuple(steps),
        residual=residual,
        counters=counters,
        report=final_report,
    )


def _acted_on(report: OperatorReport, policy: ExceptionPolicy) -> list[Counterexample]:
    """Stored counterexamples the policy acts on, smallest and fully reduced causes first."""
    pending = [cx for cx in report.counterexamples if policy.acts_on(cx)]
    return sorted(pending, key=lambda cx: (len(cx.responsible), not cx.minimal))
