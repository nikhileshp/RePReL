"""Store of the counterexamples found so far, re-tested against each new abstraction."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

from reprel.abstraction.abstraction import Abstraction
from reprel.execution.subtask import subtask_step

from .report import Counterexample
from .verifier import Verifier, compare_outcomes

Identity = tuple[str, tuple[str, ...], str, object, object]


def _identity(cx: Counterexample) -> Identity:
    return cx.operator, cx.args, cx.action, cx.state_a, cx.state_b


class CounterexampleBank:
    """Counterexamples in the order they were found, each stored once."""

    def __init__(self) -> None:
        self._items: dict[Identity, Counterexample] = {}
        self._resolved: set[Identity] = set()

    def __len__(self) -> int:
        return len(self._items)

    def add(self, counterexamples: Iterable[Counterexample]) -> None:
        for cx in counterexamples:
            self._items.setdefault(_identity(cx), cx)

    def _fails(self, cx: Counterexample, verifier: Verifier, abstraction: Abstraction) -> bool:
        spec = next(s for s in verifier.planner.operator_specs if s.name == cx.operator)
        op = spec.instantiate(cx.args)
        if abstraction.abstract(cx.state_a, op) != abstraction.abstract(cx.state_b, op):
            return False
        rng = np.random.default_rng(0)
        out_a = subtask_step(verifier.domain, op, cx.state_a, cx.action, rng, verifier.semantics)
        out_b = subtask_step(verifier.domain, op, cx.state_b, cx.action, rng, verifier.semantics)
        verifier.counters.test_steps += 2
        next_a = abstraction.abstract(out_a.next_state, op)
        next_b = abstraction.abstract(out_b.next_state, op)
        return bool(compare_outcomes(out_a, out_b, next_a, next_b))

    def retest(self, verifier: Verifier, abstraction: Abstraction) -> tuple[Counterexample, ...]:
        """Stored counterexamples that still fail under ``abstraction`` (two steps each)."""
        failing: list[Counterexample] = []
        for identity, cx in self._items.items():
            if self._fails(cx, verifier, abstraction):
                failing.append(cx)
            else:
                self._resolved.add(identity)
        return tuple(failing)

    def reopened(self, verifier: Verifier, abstraction: Abstraction) -> tuple[Counterexample, ...]:
        """Counterexamples that an earlier abstraction had resolved and that fail again."""
        return tuple(
            cx
            for identity, cx in self._items.items()
            if identity in self._resolved and self._fails(cx, verifier, abstraction)
        )

    @staticmethod
    def select(candidates: Sequence[Counterexample], max_examples: int) -> list[Counterexample]:
        """Up to ``max_examples`` counterexamples, one per distinct cause before a second."""
        chosen: list[Counterexample] = []
        causes: set[tuple[str, ...]] = set()
        for cx in candidates:
            if cx.responsible not in causes and len(chosen) < max_examples:
                causes.add(cx.responsible)
                chosen.append(cx)
        for cx in candidates:
            if len(chosen) >= max_examples:
                break
            if cx not in chosen:
                chosen.append(cx)
        return chosen
