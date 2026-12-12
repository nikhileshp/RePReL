"""Store of the counterexamples found so far, re-tested against each new abstraction."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

from reprel.abstraction.abstraction import Abstraction
from reprel.execution.subtask import subtask_step

from .report import Counterexample
from .verifier import Verifier, compare_outcomes

# What makes two counterexamples "the same": operator name, its arguments, the action, and
# the two states. The outcomes and the blamed nodes are left out because they follow from
# these (the domain is deterministic) or depend on the abstraction being tested.
Identity = tuple[str, tuple[str, ...], str, object, object]


def _identity(cx: Counterexample) -> Identity:
    """The dictionary key under which ``cx`` is stored (see ``Identity``)."""
    # The same pair found again in a later round maps to the same key and is stored once.
    return cx.operator, cx.args, cx.action, cx.state_a, cx.state_b


class CounterexampleBank:
    """Counterexamples in the order they were found, each stored once."""

    def __init__(self) -> None:
        """Start with an empty bank."""
        # Every counterexample seen so far; a dict keeps insertion order, so the oldest
        # counterexample comes first when the bank is walked.
        self._items: dict[Identity, Counterexample] = {}
        # Identities that some abstraction has already told apart or made agree. Needed to
        # recognise a counterexample that comes back ("reopened") after having been fixed.
        self._resolved: set[Identity] = set()

    def __len__(self) -> int:
        """Number of distinct counterexamples stored."""
        # Resolved ones are still counted: nothing is ever removed from the bank.
        return len(self._items)

    def add(self, counterexamples: Iterable[Counterexample]) -> None:
        """Store the counterexamples that are not in the bank yet."""
        # ``setdefault`` keeps the first copy, so a pair found again does not replace the
        # stored one and does not change its position.
        for cx in counterexamples:
            self._items.setdefault(_identity(cx), cx)

    def _fails(self, cx: Counterexample, verifier: Verifier, abstraction: Abstraction) -> bool:
        """True if ``cx`` is still a counterexample under ``abstraction``."""
        # Rebuild the operator instance the counterexample was found for, from its name and
        # arguments (a counterexample stores these as text, not the instance itself).
        spec = next(s for s in verifier.planner.operator_specs if s.name == cx.operator)
        op = spec.instantiate(cx.args)
        # If the new abstraction gives the two states different keys, the agent can tell
        # them apart and the pair is no longer a counterexample. No simulator step is needed.
        if abstraction.abstract(cx.state_a, op) != abstraction.abstract(cx.state_b, op):
            return False
        # Same key: replay the action from both states. The domain is deterministic, so the
        # generator is only there because ``subtask_step`` requires one.
        rng = np.random.default_rng(0)
        out_a = subtask_step(verifier.domain, op, cx.state_a, cx.action, rng, verifier.semantics)
        out_b = subtask_step(verifier.domain, op, cx.state_b, cx.action, rng, verifier.semantics)
        # Charge the two simulator steps to the verifier's cost counters.
        verifier.counters.test_steps += 2
        # The next keys must be recomputed too: they depend on the abstraction, so a pair
        # can stop (or start) failing only because the next states are now keyed differently.
        next_a = abstraction.abstract(out_a.next_state, op)
        next_b = abstraction.abstract(out_b.next_state, op)
        # The pair fails if reward, ending or next key differ (the verifier's own test).
        return bool(compare_outcomes(out_a, out_b, next_a, next_b))

    def retest(self, verifier: Verifier, abstraction: Abstraction) -> tuple[Counterexample, ...]:
        """Stored counterexamples that still fail under ``abstraction`` (two steps each)."""
        failing: list[Counterexample] = []
        # Test every stored pair. One that no longer fails is remembered as resolved, so
        # that ``reopened`` can report it if a later abstraction breaks it again.
        for identity, cx in self._items.items():
            if self._fails(cx, verifier, abstraction):
                failing.append(cx)
            else:
                self._resolved.add(identity)
        # A tuple, in the order the counterexamples were first found.
        return tuple(failing)

    def reopened(self, verifier: Verifier, abstraction: Abstraction) -> tuple[Counterexample, ...]:
        """Counterexamples that an earlier abstraction had resolved and that fail again."""
        # Only pairs marked resolved by an earlier ``retest`` are tried, so this must be
        # called before ``retest`` is called with the same abstraction. With add-only edges
        # the key only gets finer and the result should be empty; a non-empty result is a
        # warning sign.
        return tuple(
            cx
            for identity, cx in self._items.items()
            if identity in self._resolved and self._fails(cx, verifier, abstraction)
        )

    @staticmethod
    def select(candidates: Sequence[Counterexample], max_examples: int) -> list[Counterexample]:
        """Up to ``max_examples`` counterexamples, one per distinct cause before a second."""
        chosen: list[Counterexample] = []
        # A "cause" is the tuple of nodes the verifier found responsible for a pair.
        causes: set[tuple[str, ...]] = set()
        # First pass: take the first counterexample of each cause. The prompt has room for
        # only a few examples, and several with one cause would teach the LLM one thing.
        for cx in candidates:
            if cx.responsible not in causes and len(chosen) < max_examples:
                causes.add(cx.responsible)
                chosen.append(cx)
        # Second pass: if there were fewer causes than places, fill the remaining places
        # with further examples in their original order.
        for cx in candidates:
            # Stop as soon as the prompt is full.
            if len(chosen) >= max_examples:
                break
            # Skip the ones the first pass already took.
            if cx not in chosen:
                chosen.append(cx)
        return chosen
