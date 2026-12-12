"""Cost counters: every verifier call and every simulator step, by what it was spent on."""

from __future__ import annotations

from dataclasses import dataclass, replace


# Not frozen: one Counters object is shared by the verifier and its helpers, and each of
# them adds to it in place. The numbers are the cost reported next to every result.
@dataclass
class Counters:
    """Attributes:
    verifier_calls: Calls to ``Verifier.verify``.
    explore_steps: Simulator steps spent collecting base states.
    test_steps: Simulator steps spent comparing the two states of a pair.
    attribution_steps: Simulator steps spent reducing a violating pair.
    solve_steps: Simulator steps spent by the exact solver.
    """

    # How often an abstraction was tested (one per operator and call of ``verify``).
    verifier_calls: int = 0
    # Random play that collects base states, plus the steps of the determinism check.
    explore_steps: int = 0
    # One step per action for each state of a tested pair.
    test_steps: int = 0
    # Extra steps on intermediate states while a violation is narrowed to its cause.
    attribution_steps: int = 0
    # Steps used to build the exact model of a subtask in an enumerable domain.
    solve_steps: int = 0

    @property
    def simulator_steps(self) -> int:
        """All simulator steps, whatever they were spent on."""
        # The four step counters do not overlap, so the total is their sum.
        return (
            self.explore_steps + self.test_steps + self.attribution_steps + self.solve_steps
        )

    def snapshot(self) -> Counters:
        """An independent copy of the current values."""
        # ``replace`` with no changes copies the dataclass. A report stores this copy so that
        # its numbers stay as they were when later calls keep counting.
        return replace(self)

    def to_dict(self) -> dict[str, int]:
        """The counters as a plain dict for JSON output, with the total included."""
        # Written out field by field so the derived total can be added under its own name.
        return {
            "verifier_calls": self.verifier_calls,
            "explore_steps": self.explore_steps,
            "test_steps": self.test_steps,
            "attribution_steps": self.attribution_steps,
            "solve_steps": self.solve_steps,
            "simulator_steps": self.simulator_steps,
        }
