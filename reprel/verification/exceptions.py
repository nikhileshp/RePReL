"""Violations caused by a step that affects an object the operator is not about.

An ordinary violation is a missing fact about the operator's own objects. An *exception* is a
pair whose two sides differ in what the step did to another object of a role's type (an
ungrounded action taking effect on the wrong object). The difference is what counts: a step
that affects another object in the same way on both sides is not an exception.

An exception is a label, not a verdict. Whether it matters is decided by a policy.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from reprel.core.atoms import Atom
from reprel.core.state import State
from reprel.planning.operators import OperatorInstance

from .report import Counterexample

MODES = ("never", "always", "dominated")


def other_effects(
    op: OperatorInstance, state: State, next_state: State
) -> tuple[frozenset[Atom], frozenset[Atom]]:
    """Atoms (added, removed) by a step that mention another object of a role's type."""
    role_types = {type_name for _, type_name in op.spec.params}
    own = set(op.args)
    types = state.types()

    def about_other(atom: Atom) -> bool:
        return any(types.get(arg) in role_types and arg not in own for arg in atom.args)

    added, removed = state.diff(next_state)
    return (
        frozenset(a for a in added if about_other(a)),
        frozenset(a for a in removed if about_other(a)),
    )


def touches_other(op: OperatorInstance, state: State, next_state: State) -> bool:
    added, removed = other_effects(op, state, next_state)
    return bool(added or removed)


def is_exception(op: OperatorInstance, cx: Counterexample) -> bool:
    """True if the two sides of ``cx`` differ in their effects on other objects."""
    side_a = other_effects(op, cx.state_a, cx.outcome_a.next_state)
    side_b = other_effects(op, cx.state_b, cx.outcome_b.next_state)
    return side_a != side_b


@dataclass(frozen=True)
class ExceptionPolicy:
    """What to do with violations in the exception set.

    Attributes:
        mode: ``never`` leaves them alone (they are reported as residual); ``always`` treats
            them like any other violation; ``dominated`` leaves one alone only when
            ``dominated(cx)`` says the action is strictly worse than the best action on both
            sides, so it cannot change what an optimal agent does.
        dominated: The test used by ``dominated``; built from an exact solution.
    """

    mode: str = "never"
    dominated: Callable[[Counterexample], bool] | None = None

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"exception policy must be one of {MODES}, got {self.mode!r}")
        if self.mode == "dominated" and self.dominated is None:
            raise ValueError(
                "policy 'dominated' needs an exact solution of the subtask, which exists "
                "only for domains whose adapter can enumerate states"
            )

    def acts_on(self, cx: Counterexample) -> bool:
        """True if the loop should refine on ``cx``."""
        if not cx.in_exception_set or self.mode == "always":
            return True
        if self.mode == "never":
            return False
        assert self.dominated is not None
        return not self.dominated(cx)
