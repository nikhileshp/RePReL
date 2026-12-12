"""Taxi knowledge the data-driven check needs, kept outside its core.

Taxi's actions name no object, so the action rule is the default one. The agent is the taxi;
a passenger has a cell while it waits or after it was delivered, and none while it rides.
"""

from __future__ import annotations

from collections.abc import Hashable

from reprel.core.state import State
from reprel.domains.taxi import TAXI
from reprel.planning.operators import OperatorInstance

from .rows import DomainHints, Lifter
from .synthetic import cell

# A column used for one negative control only (E1, failure off, rows outside the scope): at
# least one other passenger is in the taxi. It is not one of the three fixed summary columns.
OTHERS_IN_TAXI = "others:in_taxi"


def taxi_hints() -> DomainHints:
    """Hints for Taxi: where the taxi is and where a passenger is."""
    return DomainHints(agent_cell=lambda state: cell(state, TAXI), object_cell=cell)


class TaxiControlLifter(Lifter):
    """A lifter with the extra column ``others:in_taxi`` after the summary columns."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        """Build the lifter and append the extra column."""
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self.columns = (*self.columns, OTHERS_IN_TAXI)

    def values(self, state: State, op: OperatorInstance) -> tuple[Hashable, ...]:
        """The usual values followed by "another passenger is in the taxi"."""
        riding = any(atom.args[0] not in op.args for atom in state.atoms_with("in"))
        return (*super().values(state, op), riding)
