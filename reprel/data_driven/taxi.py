"""Taxi knowledge the data-driven check needs, kept outside its core.

Taxi's actions name no object, so the action rule is the default one. The agent is the taxi;
a passenger has a cell while it waits or after it was delivered, and none while it rides.
"""

from __future__ import annotations

from reprel.domains.taxi import TAXI

from .rows import DomainHints
from .synthetic import cell


def taxi_hints() -> DomainHints:
    """Hints for Taxi: where the taxi is and where a passenger is."""
    return DomainHints(agent_cell=lambda state: cell(state, TAXI), object_cell=cell)
