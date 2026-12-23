"""HTN model of Miconic, the same shape as Taxi's: serve each passenger by board then depart."""

from __future__ import annotations

from dataclasses import replace

from reprel.core.atoms import Atom, Literal
from reprel.core.state import State
from reprel.planning.htn_gtpyhop import GTPyhopPlanner, Method, Task
from reprel.planning.operators import Goal, OperatorSpec
from reprel.planning.registry import register_planner

from .miconic import MiconicDomain, passenger_order


def _lits(*texts: str) -> tuple[Literal, ...]:
    return tuple(Literal.parse(t) for t in texts)


def _atoms(*texts: str) -> tuple[Atom, ...]:
    return tuple(Atom.parse(t) for t in texts)


# Go to P's floor and board it (the lift must be empty).
BOARD = OperatorSpec(
    name="board",
    params=(("P", "passenger"),),
    preconditions=_lits("lift-at(F0)", "origin(P,F)", "not boarded(Q)"),
    add=_atoms("boarded(P)", "lift-at(F)"),
    delete=_atoms("origin(P,F)", "lift-at(F0)"),
    termination=_lits("boarded(P)"),
)

# Carry the boarded P to its destination and let it out.
DEPART = OperatorSpec(
    name="depart",
    params=(("P", "passenger"),),
    preconditions=_lits("lift-at(F0)", "boarded(P)", "destin(P,F)"),
    add=_atoms("served(P)", "lift-at(F)"),
    delete=_atoms("boarded(P)", "lift-at(F0)"),
    termination=_lits("served(P)"),
)

MICONIC_OPERATORS: tuple[OperatorSpec, ...] = (BOARD, DEPART)


# ------------------------------------------------------------------ task methods
def m_achieve(state: State, goal: Goal) -> list[Task] | None:
    """Serve whoever is aboard, else the lowest-index passenger still to be served.

    The lift carries one passenger at a time, so a passenger already aboard (possibly
    boarded by the RL agent out of plan order) must be let out before anyone else boards.
    """
    aboard = [a.args[0] for a in state.atoms_with("boarded")]
    if aboard:
        return [("serve", aboard[0]), ("achieve", goal)]
    pending = sorted(
        (
            lit.atom.args[0]
            for lit in goal
            if lit.positive and lit.atom.pred == "served" and not state.holds(lit.atom)
        ),
        key=passenger_order,
    )
    if not pending:
        return []
    return [("serve", pending[0]), ("achieve", goal)]


def m_serve_aboard(state: State, p: str) -> list[Task] | None:
    if state.holds(Atom("boarded", (p,))):
        return [("depart", p)]
    return None


def m_serve_waiting(state: State, p: str) -> list[Task] | None:
    if state.holds(Atom("served", (p,))):
        return None
    return [("board", p), ("depart", p)]


MICONIC_METHODS: dict[str, list[Method]] = {
    "achieve": [m_achieve],
    "serve": [m_serve_aboard, m_serve_waiting],
}


@register_planner("miconic")
def make_miconic_planner(terminal_reward: float = 1.0) -> GTPyhopPlanner:
    """Build a planner for Miconic; ``terminal_reward`` is tR for both operators."""
    operators = tuple(replace(op, terminal_reward=terminal_reward) for op in MICONIC_OPERATORS)
    return GTPyhopPlanner(
        operators,
        MICONIC_METHODS,
        root_task=lambda goal: [("achieve", goal)],
        signature=MiconicDomain.predicates,
        name="miconic",
    )
