"""What the verifier reports: counterexamples, coverage, and what a pass may claim."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from reprel.core.state import State
from reprel.execution.subtask import SubtaskOutcome

from .counters import Counters

COVERED, UNDER_SAMPLED, FIXED = "covered", "under_sampled", "fixed"
NO_GROUNDINGS, NEVER_CONTRASTED = "no_groundings", "never_contrasted"
SUFFICIENT = (COVERED, FIXED, NO_GROUNDINGS)


def upper_bound(clean_pairs: int, confidence: float = 0.95) -> float:
    """One-sided upper bound on a violation rate after ``clean_pairs`` pairs with none found.

    With no clean pair nothing is known and the bound is 1. The value is about ``3 / n`` at
    95% confidence, and holds for states drawn the way the verifier draws them.
    """
    if clean_pairs <= 0:
        return 1.0
    return float(1.0 - (1.0 - confidence) ** (1.0 / clean_pairs))


def coverage_status(
    has_groundings: bool, attempts: int, in_scope: int, contrasted: int, bound: float,
    max_violation_rate: float,
) -> str:  # fmt: skip
    """Coverage of one hidden node.

    ``no_groundings``: no object fits the node. ``fixed``: every attempt to vary it gave an
    illegal or out-of-scope state, so it is constant where the operator runs.
    ``never_contrasted``: it could vary but no tested pair differed in it.
    ``under_sampled``: tested and clean, on too few pairs for the bound. ``covered``:
    otherwise.
    """
    if not has_groundings:
        return NO_GROUNDINGS
    if in_scope == 0 and attempts > 0:
        return FIXED
    if contrasted == 0:
        return NEVER_CONTRASTED
    return COVERED if bound <= max_violation_rate else UNDER_SAMPLED


@dataclass(frozen=True)
class Counterexample:
    """Two states with one key and different outcomes for one action.

    ``state_a`` and ``state_b`` are the minimal pair: they differ only in the atoms of the
    ``responsible`` nodes, unless ``minimal`` is false (the pair could not be reduced).
    """

    operator: str
    args: tuple[str, ...]
    action: str
    state_a: State
    state_b: State
    outcome_a: SubtaskOutcome
    outcome_b: SubtaskOutcome
    differs_in: tuple[str, ...]
    responsible: tuple[str, ...]
    minimal: bool = True
    in_exception_set: bool = False

    def to_text(self, describe: Callable[[State], str]) -> str:
        lines = [
            f"{self.operator}({','.join(self.args)}), action {self.action}: "
            f"differs in {', '.join(self.differs_in)}; responsible: {', '.join(self.responsible)}"
            + ("; exception" if self.in_exception_set else ""),
        ]
        for label, state, out in (
            ("A", self.state_a, self.outcome_a),
            ("B", self.state_b, self.outcome_b),
        ):
            ended = "completed" if out.terminated else "failed" if out.failed else "continues"
            lines.append(f"  {label}: {describe(state)} -> reward {out.reward:g}, {ended}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        def outcome(out: SubtaskOutcome) -> dict[str, Any]:
            return {
                "reward": out.reward,
                "env_reward": out.env_reward,
                "terminated": out.terminated,
                "failed": out.failed,
                "done": out.done,
                "next_state": out.next_state.to_strings(),
            }

        return {
            "operator": self.operator,
            "args": list(self.args),
            "action": self.action,
            "state_a": self.state_a.to_strings(),
            "state_b": self.state_b.to_strings(),
            "outcome_a": outcome(self.outcome_a),
            "outcome_b": outcome(self.outcome_b),
            "differs_in": list(self.differs_in),
            "responsible": list(self.responsible),
            "minimal": self.minimal,
            "in_exception_set": self.in_exception_set,
        }


@dataclass(frozen=True)
class OperatorReport:
    """Result of verifying one abstraction for one operator.

    ``violations`` counts minimal counterexamples; ``counterexamples`` holds a bounded sample
    of them and ``blame`` counts all of them by responsible nodes.
    """

    operator: str
    kept: tuple[str, ...]
    hidden: tuple[str, ...]
    base_states: int
    abstract_states: int
    pairs_tested: int
    pairs_rejected: int
    out_of_scope: int
    proposals: int
    invalid_proposals: int
    violations: int
    exception_violations: int
    contrasted: Mapping[str, int]
    bound: Mapping[str, float]
    coverage: Mapping[str, str]
    blame: Mapping[tuple[str, ...], int]
    vacuous: bool
    max_violation_rate: float
    counters: Counters
    counterexamples: tuple[Counterexample, ...]

    @property
    def passed(self) -> bool:
        """No violation outside the exception set, on sufficient evidence for every node."""
        return (
            self.violations == self.exception_violations
            and not self.vacuous
            and self.base_states > 0
            and all(status in SUFFICIENT for status in self.coverage.values())
        )

    @property
    def sound(self) -> bool:
        """Passed with no violation at all, exceptions included."""
        return self.passed and self.exception_violations == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "operator": self.operator,
            "kept": list(self.kept),
            "hidden": list(self.hidden),
            "base_states": self.base_states,
            "abstract_states": self.abstract_states,
            "pairs_tested": self.pairs_tested,
            "pairs_rejected": self.pairs_rejected,
            "out_of_scope": self.out_of_scope,
            "proposals": self.proposals,
            "invalid_proposals": self.invalid_proposals,
            "violations": self.violations,
            "exception_violations": self.exception_violations,
            "contrasted": dict(self.contrasted),
            "bound": dict(self.bound),
            "coverage": dict(self.coverage),
            "blame": {" & ".join(k): v for k, v in self.blame.items()},
            "vacuous": self.vacuous,
            "max_violation_rate": self.max_violation_rate,
            "passed": self.passed,
            "sound": self.sound,
            "counters": self.counters.to_dict(),
            "counterexamples": [c.to_dict() for c in self.counterexamples],
        }
