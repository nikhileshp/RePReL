"""What the Taxi domain supplies to the verifier: legal states, argument ranges, a listing.

This is the complete domain knowledge the verification of Taxi relies on, together with the
predicate signature and ``static_predicates`` of :class:`TaxiDomain`.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from itertools import product

from reprel.core.atoms import Atom
from reprel.core.state import State
from reprel.planning.operators import OperatorInstance
from reprel.legacy.verification.adapter import register_adapter

from reprel.domains.taxi import FIXED, TAXI, TaxiDomain, loc_name, passenger_name


@register_adapter("taxi")
class TaxiAdapter:
    """Legal Taxi states.

    The taxi is on exactly one free cell. Every passenger has one destination depot and is
    in exactly one condition: waiting at a depot other than its destination, riding, or
    delivered at its destination. At most one passenger rides. With
    ``TaxiConfig.distinct_pickups`` no two waiting passengers share a depot.

    With ``TaxiConfig.fickle_prob`` a passenger also carries ``dest-fixed`` once the taxi has
    left its pickup cell with it aboard: never while waiting, always once delivered (the
    destination is never the pickup depot, so delivering needs that move), and a rider
    without it is still on its pickup cell: a depot that is not its destination.
    """

    def __init__(self, domain: TaxiDomain) -> None:
        """Read from ``domain`` the cells, depots, passengers and the fixed part of a state."""
        self.domain = domain
        # Names of all cells the taxi can stand on, sorted for a reproducible order.
        self.cells = tuple(sorted(loc_name(c) for c in domain.grid.free_cells))
        # Names of the depot cells, ordered by depot label.
        self.depots = tuple(loc_name(c) for _, c in sorted(domain.grid.depots.items()))
        # p1 .. pN, in the same naming as TaxiDomain.
        self.passengers = tuple(
            passenger_name(i) for i in range(1, domain.cfg.num_passengers + 1)
        )
        # The wall atoms and the object set are the same in every state; enumerate_states
        # reuses them for each state it builds.
        self._static = frozenset(a for a in domain._static_atoms)
        self._objects = domain._objects

    def is_valid(self, state: State) -> bool:
        """True if ``state`` satisfies every rule in the class description.

        The verifier calls this on states it constructs (by editing a state or by moving
        atoms from a donor state) and discards the illegal ones.
        """
        # Thing (taxi or passenger) -> all locations it is said to be at.
        where: dict[str, list[str]] = {}
        for atom in state.atoms_with("at"):
            where.setdefault(atom.args[0], []).append(atom.args[1])
        # The taxi is at exactly one location, and that location is a free cell.
        taxi = where.get(TAXI, [])
        if len(taxi) != 1 or taxi[0] not in self.cells:
            return False
        # Passenger -> all destinations it is given.
        dest: dict[str, list[str]] = {}
        for atom in state.atoms_with("dest"):
            dest.setdefault(atom.args[0], []).append(atom.args[1])
        # Passengers inside the taxi, and passengers already delivered.
        riding = {a.args[0] for a in state.atoms_with("in")}
        delivered = {a.args[0] for a in state.atoms_with("delivered")}
        # The taxi carries at most one passenger.
        if len(riding) > 1:
            return False
        if not self._fixed_is_valid(state, taxi[0], dest, riding, delivered):
            return False
        # Depots at which a passenger waits, collected for the distinct-pickups rule.
        waiting: list[str] = []
        for p in self.passengers:
            # Exactly one destination, and it is a depot.
            goal = dest.get(p, [])
            if len(goal) != 1 or goal[0] not in self.depots:
                return False
            spots = where.get(p, [])
            if p in riding:
                # Riding: the passenger has no location of its own and is not delivered.
                if spots or p in delivered:
                    return False
            elif p in delivered:
                # Delivered: the passenger stands at its destination and nowhere else.
                if spots != goal:
                    return False
            else:
                # Waiting: at exactly one depot, which is not the destination (a passenger
                # is never created at its destination).
                if len(spots) != 1 or spots[0] not in self.depots or spots == goal:
                    return False
                waiting.append(spots[0])
        # With distinct_pickups, two waiting passengers at one depot make the state illegal;
        # without it, any combination of waiting depots is fine.
        return not self.domain.cfg.distinct_pickups or len(set(waiting)) == len(waiting)

    def _fixed_is_valid(
        self,
        state: State,
        taxi: str,
        dest: dict[str, list[str]],
        riding: set[str],
        delivered: set[str],
    ) -> bool:
        """The ``dest-fixed`` rules of the class description (none without fickle_prob)."""
        fixed = {a.args[0] for a in state.atoms_with(FIXED)}
        if not self.domain.fickle:
            return not fixed
        for p in self.passengers:
            if p in delivered and p not in fixed:
                return False
            if p not in delivered and p not in riding and p in fixed:
                return False
            if p in riding and p not in fixed:
                if taxi not in self.depots or [taxi] == dest.get(p):
                    return False
        return True

    def argument_values(self, state: State, atom: Atom, index: int) -> Sequence[str]:
        """Values argument ``index`` of ``atom`` may be changed to when a state is edited.

        A single value means the argument cannot vary.
        """
        # The location of the taxi ranges over all free cells; that of a passenger over
        # the depots only, because passengers wait and are delivered at depots.
        if index == 1 and atom.pred == "at":
            return self.cells if atom.args[0] == TAXI else self.depots
        # A destination is always a depot.
        if index == 1 and atom.pred == "dest":
            return self.depots
        # Everything else (who an atom is about, the taxi in ``in``) is fixed.
        return (atom.args[index],)

    def describe(self, state: State) -> str:
        """The state in one line of words, for counterexample reports and prompts."""
        parts: list[str] = []
        # Thing -> location and passenger -> destination (one each in a legal state).
        where = {a.args[0]: a.args[1] for a in state.atoms_with("at")}
        dest = {a.args[0]: a.args[1] for a in state.atoms_with("dest")}
        # Passengers inside the taxi, and passengers already delivered.
        riding = {a.args[0] for a in state.atoms_with("in")}
        delivered = {a.args[0] for a in state.atoms_with("delivered")}
        # The taxi first; "?" stands for a value missing from a malformed state.
        parts.append(f"taxi at {where.get(TAXI, '?')}")
        for p in self.passengers:
            # Delivered is tested first: a delivered passenger also has an ``at`` atom and
            # would otherwise be reported as waiting.
            if p in delivered:
                status = "delivered"
            elif p in riding:
                status = "riding"
                if self.domain.fickle and not state.holds(Atom(FIXED, (p,))):
                    status += ", may still change destination"
            else:
                status = f"waiting at {where.get(p, '?')}"
            # One phrase per passenger: its condition and where it wants to go.
            parts.append(f"{p} {status} (to {dest.get(p, '?')})")
        return "; ".join(parts)

    def exception_kind(self, op: OperatorInstance, state: State) -> str:
        """Label a wrong pickup: ``tie`` if the taxi is on the operator passenger's cell.

        On that cell another passenger can only board by winning the lowest-number
        tie-break; anywhere else (``away``) the agent pressed pickup in the wrong place.
        """
        # Where the operator's own passenger is waiting, if it is waiting at all.
        own = [a.args[1] for a in state.atoms_with("at") if a.args[0] == op.args[0]]
        # Where the taxi is.
        taxi = [a.args[1] for a in state.atoms_with("at") if a.args[0] == TAXI]
        return "tie" if own and taxi and own[0] == taxi[0] else "away"

    def enumerate_states(self) -> Iterator[State]:
        """Every legal state of this configuration, each once."""
        # The conditions a passenger can be in, as (kind, depot): riding, delivered, or
        # waiting at one particular depot. The depot is unused for the first two.
        conditions = [("ride", ""), ("done", ""), *(("wait", d) for d in self.depots)]
        # A fickle rider also differs by whether its destination is fixed yet.
        if self.domain.fickle:
            conditions.insert(1, ("ride-unfixed", ""))
        # Everything one passenger can be: a destination combined with a condition,
        # except waiting at the destination itself, which is not a legal state.
        per_passenger = [
            (goal, kind, spot)
            for goal in self.depots
            for kind, spot in conditions
            if not (kind == "wait" and spot == goal)
        ]
        distinct = self.domain.cfg.distinct_pickups
        # One choice per passenger; the rules that span several passengers are applied next.
        for combo in product(per_passenger, repeat=len(self.passengers)):
            # At most one passenger rides.
            if sum(kind.startswith("ride") for _, kind, _ in combo) > 1:
                continue
            # With distinct_pickups, no two waiting passengers share a depot.
            spots = [spot for _, kind, spot in combo if kind == "wait"]
            if distinct and len(set(spots)) != len(spots):
                continue
            # Write the passengers' part of the state as atoms.
            atoms: set[Atom] = set()
            for p, (goal, kind, spot) in zip(self.passengers, combo, strict=True):
                atoms.add(Atom("dest", (p, goal)))
                if kind.startswith("ride"):
                    # Riding: inside the taxi, with no location of its own.
                    atoms.add(Atom("in", (p, TAXI)))
                    if kind == "ride" and self.domain.fickle:
                        atoms.add(Atom(FIXED, (p,)))
                elif kind == "done":
                    # Delivered: flagged and standing at its destination.
                    atoms |= {Atom("delivered", (p,)), Atom("at", (p, goal))}
                    if self.domain.fickle:
                        atoms.add(Atom(FIXED, (p,)))
                else:
                    # Waiting at the chosen depot.
                    atoms.add(Atom("at", (p, spot)))
            # Walls plus passengers are shared by all taxi positions; one state is yielded
            # per free cell the taxi can stand on.
            fixed = self._static | atoms
            # A rider whose destination is not fixed yet is still on its pickup depot, which
            # is not its destination.
            unfixed = [goal for goal, kind, _ in combo if kind == "ride-unfixed"]
            cells = [d for d in self.depots if d not in unfixed] if unfixed else self.cells
            for cell in cells:
                yield State(frozenset(fixed | {Atom("at", (TAXI, cell))}), self._objects)
