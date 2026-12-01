"""Cost counters: every verifier call and every simulator step, by what it was spent on."""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass
class Counters:
    """Attributes:
    verifier_calls: Calls to ``Verifier.verify``.
    explore_steps: Simulator steps spent collecting base states.
    test_steps: Simulator steps spent comparing the two states of a pair.
    attribution_steps: Simulator steps spent reducing a violating pair.
    solve_steps: Simulator steps spent by the exact solver.
    """

    verifier_calls: int = 0
    explore_steps: int = 0
    test_steps: int = 0
    attribution_steps: int = 0
    solve_steps: int = 0

    @property
    def simulator_steps(self) -> int:
        return (
            self.explore_steps + self.test_steps + self.attribution_steps + self.solve_steps
        )

    def snapshot(self) -> Counters:
        """An independent copy of the current values."""
        return replace(self)

    def to_dict(self) -> dict[str, int]:
        return {
            "verifier_calls": self.verifier_calls,
            "explore_steps": self.explore_steps,
            "test_steps": self.test_steps,
            "attribution_steps": self.attribution_steps,
            "solve_steps": self.solve_steps,
            "simulator_steps": self.simulator_steps,
        }
