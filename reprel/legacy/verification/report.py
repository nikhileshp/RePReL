"""What the verifier reports: counterexamples, coverage, and what a pass may claim."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from reprel.core.state import State
from reprel.execution.subtask import SubtaskOutcome

from .counters import Counters

# Coverage statuses of a hidden node; their meaning is given in ``coverage_status`` below.
COVERED, UNDER_SAMPLED, FIXED = "covered", "under_sampled", "fixed"
NO_GROUNDINGS, NEVER_CONTRASTED = "no_groundings", "never_contrasted"
# Statuses that allow a pass: the node was tested on enough pairs, or it cannot vary at all.
# ``under_sampled`` and ``never_contrasted`` mean too little evidence, and block a pass.
SUFFICIENT = (COVERED, FIXED, NO_GROUNDINGS)
# Real attempts to vary a node, all failing, needed before it is called fixed.
MIN_FIXED_ATTEMPTS = 30


def upper_bound(clean_pairs: int, confidence: float = 0.95) -> float:
    """One-sided upper bound on a violation rate after ``clean_pairs`` pairs with none found.

    The formula treats the pairs as independent draws. They are not quite: several pairs
    share a base state. Read the bound as a guide to how much was tested, per sampled pair.

    With no clean pair nothing is known and the bound is 1. The value is about ``3 / n`` at
    95% confidence, and holds for states drawn the way the verifier draws them.
    """
    # No evidence at all: the rate could be anything up to 1.
    if clean_pairs <= 0:
        return 1.0
    # If the true rate is p, n independent pairs are all clean with probability (1 - p)^n.
    # The bound is the p at which that probability drops to 1 - confidence:
    # p = 1 - (1 - confidence)^(1 / n).
    return float(1.0 - (1.0 - confidence) ** (1.0 / clean_pairs))


def coverage_status(
    has_groundings: bool, can_change: bool, attempts: int, in_scope: int, contrasted: int,
    bound: float, max_violation_rate: float, min_attempts: int = MIN_FIXED_ATTEMPTS,
) -> str:  # fmt: skip
    """Coverage of one hidden node.

    ``no_groundings``: no object fits the node. ``fixed``: it is constant where the operator
    runs, either because the domain's ranges allow it no other value (``can_change`` false)
    or because at least ``min_attempts`` real attempts to vary it all gave an illegal or
    out-of-scope state. ``never_contrasted``: no tested pair differed in it, and there is
    not enough evidence to call it fixed. ``under_sampled``: tested, on too few clean pairs
    for the bound. ``covered``: otherwise.
    """
    # The order of the checks matters: each one assumes the earlier ones did not apply.
    # No object fits the node at this problem size, so it cannot be tested (and says
    # nothing about larger problems).
    if not has_groundings:
        return NO_GROUNDINGS
    # No legal state within the operator's precondition differed in the node. It is called
    # constant there if the domain's ranges say so, or after enough real attempts; a
    # handful of failed attempts is not evidence and falls through to "never contrasted".
    if in_scope == 0 and (not can_change or attempts >= min_attempts):
        return FIXED
    # Legal, in-scope states that differ in the node exist (or it was never tried), but no
    # same-key pair differing in it was tested: no evidence either way.
    if contrasted == 0:
        return NEVER_CONTRASTED
    # Tested: enough pairs if the bound on the violation rate is at or below the threshold.
    return COVERED if bound <= max_violation_rate else UNDER_SAMPLED


@dataclass(frozen=True)
class Counterexample:
    """Two states with one key and different outcomes for one action.

    ``state_a`` and ``state_b`` are the minimal pair: they differ only in the atoms of the
    ``responsible`` nodes, unless ``minimal`` is false (the pair could not be reduced).
    """

    # The operator instance under which the pair was tested: its name and its objects.
    operator: str
    args: tuple[str, ...]
    # The primitive action whose result differs between the two states.
    action: str
    # ``state_a`` is the recorded base state, ``state_b`` the manufactured one (reduced).
    state_a: State
    state_b: State
    # What the action did in each state, seen from the subtask.
    outcome_a: SubtaskOutcome
    outcome_b: SubtaskOutcome
    # Which parts of the outcome differ: any of "reward", "terminal", "next_key".
    differs_in: tuple[str, ...]
    # Names of the hidden nodes that cause the difference.
    responsible: tuple[str, ...]
    # False when a smaller set of responsible nodes could not be ruled out.
    minimal: bool = True
    # True when the difference comes from the action taking effect on an object the
    # operator is not about (set by ``Verifier.classify``).
    in_exception_set: bool = False

    def to_text(self, describe: Callable[[State], str]) -> str:
        """The counterexample as a few lines of text; ``describe`` renders a state."""
        # Header: operator instance, action, what differs and which nodes are responsible,
        # with a mark if it is an exception.
        lines = [
            f"{self.operator}({','.join(self.args)}), action {self.action}: "
            f"differs in {', '.join(self.differs_in)}; responsible: {', '.join(self.responsible)}"
            + ("; exception" if self.in_exception_set else ""),
        ]
        # One line per side: the state in words, the subtask reward, and how the step ended.
        for label, state, out in (
            ("A", self.state_a, self.outcome_a),
            ("B", self.state_b, self.outcome_b),
        ):
            # Completion is checked first; a subtask step is never both completed and failed.
            ended = "completed" if out.terminated else "failed" if out.failed else "continues"
            lines.append(f"  {label}: {describe(state)} -> reward {out.reward:g}, {ended}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """The counterexample as JSON-serialisable data (states as lists of atom strings)."""

        def outcome(out: SubtaskOutcome) -> dict[str, Any]:
            """One side's outcome as a dict."""
            # Every field of the outcome; the next state is written as atom strings.
            return {
                "reward": out.reward,
                "env_reward": out.env_reward,
                "terminated": out.terminated,
                "failed": out.failed,
                "done": out.done,
                "next_state": out.next_state.to_strings(),
            }

        # Tuples become lists and states become atom strings, so ``json.dumps`` accepts it.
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

    # Name of the lifted operator, and the node names in its key (kept) and outside it.
    operator: str
    kept: tuple[str, ...]
    hidden: tuple[str, ...]
    # Recorded (state, instance) pairs available, and the number of distinct keys they map
    # to. Few of either means the operator was rarely met in exploration.
    base_states: int
    abstract_states: int
    # Same-key pairs compared; proposed states whose key differed from the base's; and
    # proposed states in which the operator's precondition does not hold.
    pairs_tested: int
    pairs_rejected: int
    out_of_scope: int
    # Draws made by the perturber during this call, and how many gave an illegal state.
    proposals: int
    invalid_proposals: int
    # Counterexamples found (one per pair, action and attribution), and how many of them
    # are exceptions.
    violations: int
    exception_violations: int
    # Per hidden node: tested pairs that differed in it, the upper bound on its violation
    # rate, and its coverage status.
    contrasted: Mapping[str, int]
    # Of those, pairs that showed no ordinary violation at all: the evidence for the bound.
    clean_pairs: Mapping[str, int]
    bound: Mapping[str, float]
    coverage: Mapping[str, str]
    # Number of counterexamples per set of responsible nodes.
    blame: Mapping[tuple[str, ...], int]
    # True when no pair was tested for a reason that makes the result empty: nothing is
    # hidden, or every proposed state had a different key.
    vacuous: bool
    # The threshold the bounds were compared with, kept so the report explains itself.
    max_violation_rate: float
    # Cost so far (a copy taken when the report was made), and a sample of counterexamples.
    counters: Counters
    counterexamples: tuple[Counterexample, ...]

    @property
    def passed(self) -> bool:
        """No violation outside the exception set, on sufficient evidence for every node."""
        # Four conditions, all needed: every violation found is an exception; pairs were
        # really tested; the operator was met in exploration; and every hidden node is
        # either tested on enough pairs or unable to vary. A pass is a statistical
        # statement about the states the verifier samples, not a proof.
        return (
            self.violations == self.exception_violations
            and not self.vacuous
            and self.base_states > 0
            and all(status in SUFFICIENT for status in self.coverage.values())
        )

    @property
    def sound(self) -> bool:
        """Passed with no violation at all, exceptions included."""
        # Stricter than ``passed``: exceptions are tolerated there, but not here.
        return self.passed and self.exception_violations == 0

    def to_dict(self) -> dict[str, Any]:
        """The report as JSON-serialisable data, with ``passed`` and ``sound`` included."""
        # Mappings and tuples are copied into plain dicts and lists. A blame key is a tuple
        # of node names, which JSON cannot use as a key, so the names are joined with " & ".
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
            "clean_pairs": dict(self.clean_pairs),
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
