"""Restricted versions of the answer key's comparison (``derive_truth``), behind options.

``derive_truth`` compares every pair of situations built from every enumerated state and
every operator instance whose precondition holds. Two optional restrictions, each a filter
on (ground state, operator instance), applied by wrapping the lifter so that
``derive_truth`` itself is unchanged:

- **region** (option A): keep an instance only where its subtask can still run: its
  termination condition does not hold yet (a subtask that has ended is not run again),
  and any extra literals given for the operator hold (literals a domain's precondition
  leaves out, such as ``not delivered(X)`` in Office). Under the learner's semantics a
  subtask also fails when its precondition breaks, so "the negated failure condition"
  is the precondition itself, which ``in_scope`` already requires.
- **reachable** (option B): keep an instance only if its (ground state, arguments) appears
  among the in-scope rows of the run's trajectories (``reprel.legacy.dynabs.rows.ground_digest``).
- **same context** (option B'): ``ContextLifter`` adds the part of the ground state no
  predicate in scope shows (``reprel.legacy.dynabs.rows.out_of_scope``: the other objects) as one
  more key column, so two situations are compared only when they also agree on it, as a
  pair of ground states that differ in one predicate only. Without it a situation's
  outcome is the set over every ground state with its predicate values, and on a subset of
  the states (option B) two such sets can differ by which contexts happened to be visited.

Nothing here changes the verifier, the node generator, the DBN code, the executor or the
planner; the default answer key is built as before.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Hashable, Mapping, Sequence
from dataclasses import replace
from typing import Any

from reprel.core.atoms import Literal
from reprel.core.query import satisfied
from reprel.core.state import State
from reprel.legacy.data_driven.rows import GroundStep, LiftedRow, Lifter
from reprel.planning.operators import OperatorInstance

Keep = Callable[[State, OperatorInstance], bool]

# Literals a domain's preconditions leave out, per domain and operator (option A only).
REGION_EXTRA: dict[str, dict[str, tuple[str, ...]]] = {
    "office": {"pickup": ("not delivered(X)",), "deliver": ("not delivered(X)",)},
}

# Name of the extra key column of ``ContextLifter``; dropped from every result.
CONTEXT = "__context__"

__all__ = ["CONTEXT", "REGION_EXTRA", "ContextLifter", "RestrictedLifter", "both",
           "reachable", "region", "without_context"]  # fmt: skip


class RestrictedLifter:
    """A lifter whose ``instances`` keeps only the (state, instance) pairs ``keep`` accepts.

    Everything else (columns, ``lift``, ...) is the wrapped lifter's.
    """

    def __init__(self, inner: Lifter, keep: Keep) -> None:
        self._inner = inner
        self._keep = keep
        self.kept = 0
        self.dropped = 0

    def instances(self, state: State, *, in_scope: bool = True) -> list[OperatorInstance]:
        found = self._inner.instances(state, in_scope=in_scope)
        out = [op for op in found if self._keep(state, op)]
        self.kept += len(out)
        self.dropped += len(found) - len(out)
        return out

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class ContextLifter:
    """A lifter with one more column: the out-of-scope part of the state (option B')."""

    def __init__(self, inner: Any, context: Callable[[Any, Any], Hashable]) -> None:
        self._inner = inner
        self._context = context
        self.columns = (*inner.columns, CONTEXT)

    def lift(self, step: GroundStep, op: OperatorInstance) -> LiftedRow:
        row: LiftedRow = self._inner.lift(step, op)
        return replace(row, now=(*row.now, self._context(step.state, op)),
                       next=(*row.next, self._context(step.next_state, op)))  # fmt: skip

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def without_context(parents: Mapping[str, Collection[str]]) -> dict[str, list[str]]:
    """Parents per target without the context column and without its own target."""
    return {t: sorted(p for p in found if p != CONTEXT)
            for t, found in parents.items() if not t.endswith(CONTEXT)}  # fmt: skip


def region(domain: Any, extra: Sequence[str] = ()) -> Keep:
    """Option A: the termination does not hold and every ``extra`` literal holds."""
    literals = tuple(Literal.parse(t) for t in extra)
    signature = domain.predicates

    def keep(state: State, op: OperatorInstance) -> bool:
        if op.is_terminated(state, signature=signature):
            return False
        return not literals or satisfied(literals, state, op.binding, signature=signature)

    return keep


def reachable(digests: Collection[str], digest: Callable[[State, Sequence[str]], str]) -> Keep:
    """Option B: the (state, arguments) digest is among ``digests``."""

    def keep(state: State, op: OperatorInstance) -> bool:
        return digest(state, op.args) in digests

    return keep


def both(*keeps: Keep) -> Keep:
    """Every filter accepts."""

    def keep(state: State, op: OperatorInstance) -> bool:
        return all(k(state, op) for k in keeps)

    return keep


def extra_for(
    domain_name: str,
    operator: str,
    table: Mapping[str, Mapping[str, Sequence[str]]] = REGION_EXTRA,
) -> tuple[str, ...]:
    """The extra region literals of one operator (none when the domain lists none)."""
    return tuple(table.get(domain_name, {}).get(operator, ()))
