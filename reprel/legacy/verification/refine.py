"""Automatic refinement of a kept set by the verifier: add what is blamed, prune what is idle.

This is the baseline the LLM-driven loop is compared with. It needs no LLM: counterexamples
name the responsible nodes, which are added; then every kept node is removed in turn and
stays out if nothing new breaks and the verifier had enough evidence to say so. Pruning passes
repeat until one removes nothing, because a node can be needed only while another is kept.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field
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

# Fewest pruning orders allowed: generation order, its reverse, and at least one shuffle.
# With fewer, "the result does not depend on the order" would rest on too little.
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
        """The step as JSON-ready data."""
        # The nested objects have their own ``to_dict``; a step without evidence stores None.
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
        initial, grown, final: The starting set, the set after the add phase, and the
            pruned set of ``final_order``.
        final_by_order: Pruned set for every order tried, confirmed or not.
        confirmed_by_order: Whether each order's pruned set met the pass rule in the final
            check. An order that did not is discarded: its set is not reported as ``final``
            and takes no part in the two comparisons below.
        final_order: The order whose set is reported: the first confirmed one (generation
            order first), or ``generation`` when no order was confirmed.
        order_invariant: The pruned sets of the confirmed orders are equal (of all orders
            when none was confirmed).
        partition_invariant: Those sets group the explored states identically (two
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
    # Counterexamples of the final set that the policy acts on and that adding a node could
    # fix: the loop ended although these were found (in the final checks). Empty normally.
    unresolved: tuple[Counterexample, ...] = ()
    # Hidden node -> how well it was tested in the end, after a focused check of every node
    # the final report had too few pairs for.
    evidence: Mapping[str, str] = field(default_factory=dict)
    # The loop's verdict: nothing left to act on, and sufficient evidence for every hidden
    # node. False means "no violation found, but not enough was tested to say more".
    passed: bool = False
    # Pruning order -> its pruned set met the pass rule (see the class docstring).
    confirmed_by_order: Mapping[str, bool] = field(default_factory=dict)
    # The order whose pruned set is ``final``.
    final_order: str = "generation"

    def to_dict(self) -> dict[str, Any]:
        """The result as JSON-ready data."""
        # Sets are written as sorted lists so that two runs give identical files.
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
            "unresolved": [c.to_dict() for c in self.unresolved],
            "evidence": dict(self.evidence),
            "passed": self.passed,
            "confirmed_by_order": dict(self.confirmed_by_order),
            "final_order": self.final_order,
        }


def partitions_agree(
    bases: Sequence[tuple[State, OperatorInstance]], abstractions: Sequence[Abstraction]
) -> bool:
    """True if all ``abstractions`` group the given states into the same classes."""

    def grouping(abstraction: Abstraction) -> tuple[int, ...]:
        """For each base state, the position of the first base state with the same key."""
        # Keys of two abstractions cannot be compared directly (they are different atom
        # sets). Replacing each key by the index of the first state that had it gives a
        # description of the grouping that does not depend on what the keys look like.
        first: dict[Hashable, int] = {}
        return tuple(
            first.setdefault(abstraction.abstract(state, op), i)
            for i, (state, op) in enumerate(bases)
        )

    # All abstractions agree when they produce one single grouping (or there are none).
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
    # Refuse a run that could not support the order-invariance claim (see the constant).
    if prune_orders < MIN_PRUNE_ORDERS:
        raise ValueError(f"prune_orders must be at least {MIN_PRUNE_ORDERS}, got {prune_orders}")
    # Default policy: exceptions (wrong-object violations) are reported, not refined on.
    policy = policy or ExceptionPolicy("never")
    # Verifier reports already computed, keyed by (kept set, focus node). The same kept set
    # is asked about many times, above all across pruning orders, and a report is costly.
    cache: dict[tuple[frozenset[str], str | None], OperatorReport] = {}
    # The log of decisions, in the order they were taken.
    steps: list[RefineStep] = []

    def make(kept: frozenset[str]) -> NodeAbstraction:
        """The abstraction of this operator whose key consists of the nodes in ``kept``."""
        # Only this operator gets a kept set; the verifier is asked about nothing else.
        return NodeAbstraction({spec.name: kept}, verifier.node_sets, other_names=other_names)

    def report_for(kept: frozenset[str], focus: str | None = None) -> OperatorReport:
        """Report on ``kept``; with ``focus``, only pairs differing in that node are tested."""
        if (kept, focus) not in cache:
            # The verifier takes a set of focus nodes; here it is one node or no focus.
            only = None if focus is None else frozenset({focus})
            cache[(kept, focus)] = verifier.verify(spec, make(kept), focus=only)
        return cache[(kept, focus)]

    def record(action: str, node: str, reason: str, cx: Counterexample | None) -> None:
        """Append one decision to ``steps`` and write it to the run log."""
        # The snapshot fixes the cumulative cost at this moment, so that the steps give a
        # cost curve of the run.
        steps.append(RefineStep(action, node, reason, cx, verifier.counters.snapshot()))
        note(f"{spec.name}: {action} {node} ({reason})")

    # ---------------------------------------------------------------- add phase
    # Grow the kept set until the verifier finds no violation the policy acts on. One
    # counterexample is handled per iteration; the range allows ``max_iters`` add steps plus
    # one final check.
    kept = frozenset(initial)
    for _ in range(max_iters + 1):
        # Counterexamples to act on, the one with the fewest responsible nodes first.
        # A counterexample that blames only kept nodes cannot be fixed by adding a node (it
        # arises with erased names, where the identity of another object matters); those
        # are set aside here and reported below.
        pending = _fixable(_acted_on(report_for(kept), policy), kept)
        # The nodes blamed by the first counterexample only (``pending[:1]`` is empty when
        # there is none). The others are left for the next report: adding these nodes
        # often resolves them as well.
        new = [name for cx in pending[:1] for name in cx.responsible if name not in kept]
        # The broad sample shows nothing to add. A rare violation can still be missing from
        # it, so before leaving the add phase run the focused checks of ``confirm`` (one per
        # thinly sampled hidden node) and act on whatever they find.
        if not new:
            _, found, _ = confirm(verifier, spec, make(kept), kept, report_for(kept), policy)
            pending = sorted(found, key=lambda cx: (len(cx.responsible), not cx.minimal))
            new = [name for cx in pending[:1] for name in cx.responsible if name not in kept]
        # Nothing to add: no pending counterexample that a new node could fix.
        if not new:
            break
        # There is still something to add after ``max_iters`` iterations that added
        # nodes: give up loudly rather than return a set known to be wrong.
        if len([s for s in steps if s.action == "add"]) >= max_iters:
            raise RuntimeError(
                f"max_iters={max_iters} reached; pending counterexample blames "
                f"{', '.join(pending[0].responsible)}"
            )
        # Log one ``add`` step per node, with the counterexample as evidence, then keep them.
        for name in new:
            record("add", name, "violation", pending[0])
        kept = kept | frozenset(new)
    # ``grown`` is the result of the add phase and the starting point of every pruning order.
    grown = kept
    # Log the counterexamples the policy leaves alone (exceptions), once per distinct tuple
    # of responsible nodes, so the output says what was seen and deliberately not fixed.
    seen: set[tuple[str, ...]] = set()
    for cx in report_for(grown).counterexamples:
        if cx.responsible in seen:
            continue
        if not policy.acts_on(cx):
            seen.add(cx.responsible)
            record("skip", " & ".join(cx.responsible), "exception", cx)
        elif not _fixable([cx], grown):
            # Acted on in principle, but every node it blames is already kept.
            seen.add(cx.responsible)
            record("skip", " & ".join(cx.responsible), "already kept", cx)

    # ---------------------------------------------------------------- pruning
    # The add phase can keep nodes that are not needed (the initial set may contain some,
    # and a node added early can be made redundant by a later one). Try to remove each kept
    # node. The result may depend on the order of the attempts, so several orders are run
    # and compared. "Generation order" is the order in which the node set lists its nodes.
    generation = [n.name for n in verifier.node_sets[spec.name].state_nodes() if n.name in grown]
    orders: dict[str, list[str]] = {"generation": generation, "reverse": generation[::-1]}
    # The remaining orders are seeded random shuffles: ``prune_orders - 2`` of them.
    rng = np.random.default_rng(seed)
    for k in range(1, prune_orders - 1):
        orders[f"shuffle_{k}"] = [generation[int(i)] for i in rng.permutation(len(generation))]
    # The pruned set each order ends with.
    final_by_order: dict[str, frozenset[str]] = {}
    for name, order in orders.items():
        # The sequence itself goes to the run log: a shuffle cannot be told otherwise.
        note(f"{spec.name}: pruning order {name} tries {order}")
        # Every order starts again from the full grown set.
        current = grown
        removed_one = True
        while removed_one:  # repeat until a whole pass removes nothing: no single node can go
            removed_one = False
            for node in order:
                # Already pruned in an earlier pass of this order.
                if node not in current:
                    continue
                # Hide this one node and ask the verifier whether that breaks anything. The
                # focus spends the whole test budget on pairs that differ in this node.
                trial = current - {node}
                report = report_for(trial, focus=node)
                # Counterexamples that no node could fix were there before the removal and
                # say nothing about this node, so they do not keep it.
                pending = _fixable(_acted_on(report, policy), trial)
                # How well the verifier could test the hidden node. A node missing from
                # the coverage table is treated as covered.
                status = report.coverage.get(node, COVERED)
                evidence: Counterexample | None = None
                if pending:
                    # Hiding the node produced a violation: the node is needed.
                    decision, reason, evidence = "keep", "violation", pending[0]
                elif status in SUFFICIENT:
                    # No violation, and the evidence is enough to believe it: either many
                    # clean pairs differed in the node (covered), or the node cannot vary
                    # where the operator runs (fixed, no groundings). The node goes.
                    reason = "no new violation" if status == COVERED else status
                    decision = "prune"
                    current = trial
                    removed_one = True
                else:
                    # No violation, but too few pairs tested the node. A node is dropped
                    # only on enough evidence, otherwise a rarely sampled node would be
                    # pruned by accident. The reason records the coverage status.
                    decision, reason = "keep", status
                # Only the generation order is stored step by step in the result; the
                # other orders serve as a check and write their decisions to the run log.
                if name == "generation":
                    record(decision, node, reason, evidence)
                else:
                    note(f"{spec.name}: [{name}] {decision} {node} ({reason})")
        # This order is finished: no single remaining node can be removed.
        final_by_order[name] = current
        note(f"{spec.name}: pruning order {name} ends at {sorted(current)}")
    # A pruning trial tests one node on one sample, and a rare violation can be missing
    # from it. So the pruned set of EVERY order gets the loop's final check: an unfocused
    # report, then a focused check of every hidden node that report sampled too little.
    # Orders that end at the same set share one check.
    checks: dict[frozenset[str], tuple[dict[str, str], tuple[Counterexample, ...], bool]] = {}
    confirmed_by_order: dict[str, bool] = {}
    for name, pruned in final_by_order.items():
        if pruned not in checks:
            checks[pruned] = confirm(
                verifier, spec, make(pruned), pruned, report_for(pruned), policy
            )
        confirmed_by_order[name] = checks[pruned][2]
        # An order whose set fails the check is discarded; the log says so and why.
        note(
            f"{spec.name}: final check of order {name}: passed={checks[pruned][2]} "
            f"unresolved={len(checks[pruned][1])} set={sorted(pruned)}"
        )
    # The reported set: that of the first confirmed order, generation order first. When no
    # order is confirmed, the generation order's set is reported with ``passed`` False.
    final_order = next((n for n, ok in confirmed_by_order.items() if ok), "generation")
    final = final_by_order[final_order]
    final_report = report_for(final)
    final_evidence, unresolved, passed = checks[final]
    note(f"{spec.name}: final set from order {final_order}; passed={passed}")
    # What is still wrong with the final set but the policy chose to leave alone.
    # That includes counterexamples no added node can fix (they blame kept nodes only).
    residual = tuple(
        cx
        for cx in final_report.counterexamples
        if not policy.acts_on(cx) or not _fixable([cx], final)
    )
    # The different pruned sets among the confirmed orders (among all orders when none was
    # confirmed); a single one means the order did not matter.
    distinct = {s for n, s in final_by_order.items() if confirmed_by_order[n]} or set(
        final_by_order.values()
    )
    # Total cost of the run. It can exceed the last logged step's cost: only the generation
    # order is logged step by step, and the other pruning orders are paid for as well.
    counters = verifier.counters.snapshot()
    # Two different kept sets may still be the same abstraction (the same grouping of
    # states), so the partitions are compared as well, on the verifier's explored states.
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
        unresolved=unresolved,
        evidence=final_evidence,
        passed=passed,
        confirmed_by_order=confirmed_by_order,
        final_order=final_order,
    )


def _acted_on(report: OperatorReport, policy: ExceptionPolicy) -> list[Counterexample]:
    """Stored counterexamples the policy acts on, smallest and fully reduced causes first."""
    # Drop the counterexamples the exception policy says to leave alone.
    pending = [cx for cx in report.counterexamples if policy.acts_on(cx)]
    # Fewest responsible nodes first, so the add phase adds as little as possible; among
    # equals, pairs reduced to a minimal difference before those that could not be reduced
    # (``not cx.minimal`` is False, which sorts first, for a minimal pair).
    return sorted(pending, key=lambda cx: (len(cx.responsible), not cx.minimal))


def _fixable(
    counterexamples: Sequence[Counterexample], kept: frozenset[str]
) -> list[Counterexample]:
    """The counterexamples that blame at least one node outside ``kept``.

    Only those can be resolved by adding a node. One that blames kept nodes alone means the
    key cannot separate the two states whatever is added.
    """
    return [cx for cx in counterexamples if any(name not in kept for name in cx.responsible)]


def confirm(
    verifier: Verifier,
    spec: OperatorSpec,
    abstraction: Abstraction,
    kept: frozenset[str],
    report: OperatorReport,
    policy: ExceptionPolicy,
) -> tuple[dict[str, str], tuple[Counterexample, ...], bool]:
    """Decide whether a kept set meets the pass rule, topping up thin evidence first.

    An unfocused report spreads its pairs over all hidden nodes, so some are usually
    "under_sampled" or "never_contrasted". For each such node one focused call is made, in
    which every tested pair differs in that node. A kept set passes when no counterexample
    is left that the policy acts on and a node could fix, the report is not vacuous, base
    states exist, and every hidden node ends with sufficient evidence.

    Returns:
        The final evidence per hidden node, the counterexamples still to act on, and the
        verdict.
    """
    evidence = dict(report.coverage)
    unresolved = _fixable(_acted_on(report, policy), kept)
    for node, status in report.coverage.items():
        if status in SUFFICIENT:
            continue
        # All pairs of this call differ in ``node``: the whole budget answers one question.
        focused = verifier.verify(spec, abstraction, focus=frozenset({node}))
        evidence[node] = focused.coverage.get(node, status)
        # A focused draw can also turn up a violation the unfocused one missed.
        unresolved += _fixable(_acted_on(focused, policy), kept)
    # The same pair may be found by several calls; report each once.
    distinct: dict[tuple[str, State, State], Counterexample] = {}
    for cx in unresolved:
        distinct.setdefault((cx.action, cx.state_a, cx.state_b), cx)
    remaining = tuple(distinct.values())
    passed = (
        not remaining
        and not report.vacuous
        and report.base_states > 0
        and all(status in SUFFICIENT for status in evidence.values())
    )
    return evidence, remaining, passed
