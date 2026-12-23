"""What Office World supplies to the verifier: legal states, argument ranges, a listing.

This is the complete domain knowledge the verification of Office World relies on, together
with the predicate signature and ``static_predicates`` of :class:`OfficeDomain`.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from itertools import combinations

from reprel.core.atoms import Atom
from reprel.core.state import State
from reprel.legacy.verification.adapter import register_adapter

from reprel.domains.office import AGENT, DELIVERABLE, OfficeDomain, loc_name
from reprel.domains.office_layout import HEIGHT, ITEMS, WIDTH

# The item whose cell delivers what the agent holds.
OFFICE = "office"


@register_adapter("office")
class OfficeAdapter:
    """Legal Office World states to act in.

    The rules follow from how :meth:`OfficeDomain.step` works:

    - the agent is on exactly one cell of the map;
    - every item is on exactly the cells the layout gives it (items never move);
    - ``with`` is about items only, ``delivered`` about mail and coffee only;
    - the agent stands on an item's cell only with ``with(item)`` true (entering sets it);
    - on the office cell the agent holds neither mail nor coffee (entering delivers them);
    - something is delivered only if ``with(office)`` is true (the office was entered);
    - the task's goal does not hold yet: once it does the episode is over, so no action is
      ever taken from such a state.

    ``with(X)`` and ``delivered(X)`` can both be true: after a delivery the agent can walk
    over the item again.
    """

    def __init__(self, domain: OfficeDomain) -> None:
        """Read from ``domain`` the cells, the items and the fixed part of a state."""
        self.domain = domain
        # Names of all cells of the map, sorted for a reproducible order.
        self.cells = tuple(sorted(loc_name((x, y)) for x in range(WIDTH) for y in range(HEIGHT)))
        # Item names, and for every item the cells the layout puts it on.
        self.items = tuple(sorted(ITEMS))
        self._item_cells = {
            item: frozenset(loc_name(c) for c in cells) for item, cells in ITEMS.items()
        }
        # Cell -> items lying on it (the reverse of the mapping above).
        self._items_on: dict[str, tuple[str, ...]] = {}
        for item in self.items:
            for cell in sorted(self._item_cells[item]):
                self._items_on[cell] = (*self._items_on.get(cell, ()), item)
        # Item positions, walls, plants and the office flag: the same in every state.
        self._static = domain._static
        self._objects = domain._objects

    def is_valid(self, state: State) -> bool:
        """True if ``state`` satisfies every rule in the class description.

        The verifier calls this on states it constructs (by editing a state or by moving
        atoms from a donor state) and discards the illegal ones.
        """
        # Thing (agent or item) -> all cells it is said to be at.
        where: dict[str, set[str]] = {}
        for atom in state.atoms_with("at"):
            where.setdefault(atom.args[0], set()).add(atom.args[1])
        # The agent is on exactly one cell, and that cell is on the map.
        agent = where.get(AGENT, set())
        if len(agent) != 1 or not agent <= set(self.cells):
            return False
        here = next(iter(agent))
        # Every item is exactly where the layout puts it.
        if any(where.get(item, set()) != self._item_cells[item] for item in self.items):
            return False
        held = {a.args[0] for a in state.atoms_with("with")}
        delivered = {a.args[0] for a in state.atoms_with("delivered")}
        # ``with`` is about items; only mail and coffee can be delivered.
        if not held <= set(self.items) or not delivered <= set(DELIVERABLE):
            return False
        # Entering a cell sets ``with`` for every item on it.
        if any(item not in held for item in self._items_on.get(here, ())):
            return False
        # Entering the office turns held mail and coffee into delivered ones.
        if here in self._item_cells[OFFICE] and held & set(DELIVERABLE):
            return False
        # Nothing is delivered without the office having been entered.
        if delivered and OFFICE not in held:
            return False
        # A state in which the goal holds ends the episode; nothing acts from it.
        return not self.domain.is_success(state)

    def argument_values(self, state: State, atom: Atom, index: int) -> Sequence[str]:
        """Values argument ``index`` of ``atom`` may be changed to when a state is edited.

        A single value means the argument cannot vary.
        """
        # The agent's cell ranges over the whole map. An item's cell is fixed by the layout,
        # and the thing an atom is about is never edited.
        if atom.pred == "at" and index == 1 and atom.args[0] == AGENT:
            return self.cells
        return (atom.args[index],)

    def describe(self, state: State) -> str:
        """The state in one line of words, for counterexample reports and prompts."""
        # "?" stands for a missing agent position in a malformed state.
        here = sorted(a.args[1] for a in state.atoms_with("at") if a.args[0] == AGENT)
        held = sorted(a.args[0] for a in state.atoms_with("with"))
        delivered = sorted(a.args[0] for a in state.atoms_with("delivered"))
        return (
            f"agent at {', '.join(here) or '?'}; with {', '.join(held) or 'nothing'}; "
            f"delivered {', '.join(delivered) or 'nothing'}"
        )

    def enumerate_states(self) -> Iterator[State]:
        """Every legal state of this task, each once."""
        # All subsets of the items for ``with`` and of mail and coffee for ``delivered``.
        held_sets = [c for r in range(len(self.items) + 1) for c in combinations(self.items, r)]
        done_sets = [c for r in range(len(DELIVERABLE) + 1) for c in combinations(DELIVERABLE, r)]
        for held in held_sets:
            for done in done_sets:
                # The part of the state shared by all agent positions.
                flags = {Atom("with", (i,)) for i in held} | {Atom("delivered", (i,)) for i in done}
                fixed = self._static | flags
                for cell in self.cells:
                    state = State(frozenset(fixed | {Atom("at", (AGENT, cell))}), self._objects)
                    # The rules that tie the flags to the agent's cell are applied here.
                    if self.is_valid(state):
                        yield state
