"""Per-domain rules for the synthetic test domains, kept outside the core of the check.

The rules are plain functions over strings and states; nothing here imports a domain.
"""

from __future__ import annotations

from collections.abc import Mapping

from reprel.core.state import State

from .rows import DomainHints


def lift_named_action(action: str, roles: Mapping[str, str]) -> str:
    """Rename the object an action names: ``flip_s1`` becomes ``flip_S`` or ``flip_other``.

    ``roles`` maps the operator's own objects to their role names. An action of the form
    ``<verb>_<object>`` whose object is not one of them names another object. An action
    without an underscore names no object and is returned unchanged.
    """
    verb, sep, target = action.partition("_")
    if not sep:
        return action
    return f"{verb}_{roles.get(target, 'other')}"


# Switches and its variants: actions name their switch; there is no agent position.
SWITCHES_HINTS = DomainHints(lift_action=lift_named_action)


def cell(state: State, thing: str) -> str | None:
    """The position ``thing`` is at according to the ``at`` atoms, or ``None``."""
    for atom in state.atoms_with("at"):
        if atom.args[0] == thing:
            return atom.args[1]
    return None


def grabber_hints(hand: str = "hand") -> DomainHints:
    """Grabber: actions name no object; the agent is the hand."""
    return DomainHints(agent_cell=lambda state: cell(state, hand), object_cell=cell)
