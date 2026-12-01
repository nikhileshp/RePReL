"""What the Taxi domain supplies to the verifier: legal states, argument ranges, a listing.

This is the complete domain knowledge the verification of Taxi relies on, together with the
predicate signature and ``static_predicates`` of :class:`TaxiDomain`.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from itertools import product

from reprel.core.atoms import Atom
from reprel.core.state import State
from reprel.verification.adapter import register_adapter

from .taxi import TAXI, TaxiDomain, loc_name, passenger_name


@register_adapter("taxi")
class TaxiAdapter:
    """Legal Taxi states.

    The taxi is on exactly one free cell. Every passenger has one destination depot and is
    in exactly one condition: waiting at a depot other than its destination, riding, or
    delivered at its destination. At most one passenger rides. With
    ``TaxiConfig.distinct_pickups`` no two waiting passengers share a depot.
    """

    def __init__(self, domain: TaxiDomain) -> None:
        self.domain = domain
        self.cells = tuple(sorted(loc_name(c) for c in domain.grid.free_cells))
        self.depots = tuple(loc_name(c) for _, c in sorted(domain.grid.depots.items()))
        self.passengers = tuple(
            passenger_name(i) for i in range(1, domain.cfg.num_passengers + 1)
        )
        self._static = frozenset(a for a in domain._static_atoms)
        self._objects = domain._objects

    def is_valid(self, state: State) -> bool:
        where: dict[str, list[str]] = {}
        for atom in state.atoms_with("at"):
            where.setdefault(atom.args[0], []).append(atom.args[1])
        taxi = where.get(TAXI, [])
        if len(taxi) != 1 or taxi[0] not in self.cells:
            return False
        dest: dict[str, list[str]] = {}
        for atom in state.atoms_with("dest"):
            dest.setdefault(atom.args[0], []).append(atom.args[1])
        riding = {a.args[0] for a in state.atoms_with("in")}
        delivered = {a.args[0] for a in state.atoms_with("delivered")}
        if len(riding) > 1:
            return False
        waiting: list[str] = []
        for p in self.passengers:
            goal = dest.get(p, [])
            if len(goal) != 1 or goal[0] not in self.depots:
                return False
            spots = where.get(p, [])
            if p in riding:
                if spots or p in delivered:
                    return False
            elif p in delivered:
                if spots != goal:
                    return False
            else:
                if len(spots) != 1 or spots[0] not in self.depots or spots == goal:
                    return False
                waiting.append(spots[0])
        return not self.domain.cfg.distinct_pickups or len(set(waiting)) == len(waiting)

    def argument_values(self, state: State, atom: Atom, index: int) -> Sequence[str]:
        if index == 1 and atom.pred == "at":
            return self.cells if atom.args[0] == TAXI else self.depots
        if index == 1 and atom.pred == "dest":
            return self.depots
        return (atom.args[index],)

    def describe(self, state: State) -> str:
        parts: list[str] = []
        where = {a.args[0]: a.args[1] for a in state.atoms_with("at")}
        dest = {a.args[0]: a.args[1] for a in state.atoms_with("dest")}
        riding = {a.args[0] for a in state.atoms_with("in")}
        delivered = {a.args[0] for a in state.atoms_with("delivered")}
        parts.append(f"taxi at {where.get(TAXI, '?')}")
        for p in self.passengers:
            if p in delivered:
                status = "delivered"
            elif p in riding:
                status = "riding"
            else:
                status = f"waiting at {where.get(p, '?')}"
            parts.append(f"{p} {status} (to {dest.get(p, '?')})")
        return "; ".join(parts)

    def enumerate_states(self) -> Iterator[State]:
        """Every legal state of this configuration, each once."""
        conditions = [("ride", ""), ("done", ""), *(("wait", d) for d in self.depots)]
        per_passenger = [
            (goal, kind, spot)
            for goal in self.depots
            for kind, spot in conditions
            if not (kind == "wait" and spot == goal)
        ]
        distinct = self.domain.cfg.distinct_pickups
        for combo in product(per_passenger, repeat=len(self.passengers)):
            if sum(kind == "ride" for _, kind, _ in combo) > 1:
                continue
            spots = [spot for _, kind, spot in combo if kind == "wait"]
            if distinct and len(set(spots)) != len(spots):
                continue
            atoms: set[Atom] = set()
            for p, (goal, kind, spot) in zip(self.passengers, combo, strict=True):
                atoms.add(Atom("dest", (p, goal)))
                if kind == "ride":
                    atoms.add(Atom("in", (p, TAXI)))
                elif kind == "done":
                    atoms |= {Atom("delivered", (p,)), Atom("at", (p, goal))}
                else:
                    atoms.add(Atom("at", (p, spot)))
            fixed = self._static | atoms
            for cell in self.cells:
                yield State(frozenset(fixed | {Atom("at", (TAXI, cell))}), self._objects)
