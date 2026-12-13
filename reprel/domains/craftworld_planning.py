"""HTN model of CraftWorld: fetch the tool, then use it on the nearest material.

Build house: ``pick(hammer)`` then ``go_to(S)`` for sticks S. Make bread: ``pick(axe)`` then
``go_to(W)`` for wheat W (operator names as in Hybrid Deep RePReL, FUSION 2022). The planner chooses the material nearest (Manhattan) to the tool, or to the agent
when it already holds the tool. Paths, obstacles and dropping another held object are left to
the learners.
"""

from __future__ import annotations

from dataclasses import replace

from reprel.core.atoms import Atom, Literal
from reprel.core.state import State
from reprel.planning.htn_gtpyhop import GTPyhopPlanner, Method, Task
from reprel.planning.operators import Goal, OperatorSpec

from .craftworld import AGENT, TASKS, CraftWorldDomain, cell_of


def _lits(*texts: str) -> tuple[Literal, ...]:
    return tuple(Literal.parse(t) for t in texts)


def _atoms(*texts: str) -> tuple[Atom, ...]:
    return tuple(Atom.parse(t) for t in texts)


def _pick(name: str, var: str, typ: str) -> OperatorSpec:
    return OperatorSpec(
        name=name,
        params=((var, typ),),
        preconditions=_lits(f"at({var},C)", f"not holding({var})"),
        add=_atoms(f"holding({var})"),
        delete=(),
        termination=_lits(f"holding({var})"),
    )


def _use(name: str, var: str, typ: str, flag: str) -> OperatorSpec:
    return OperatorSpec(
        name=name,
        params=((var, typ),),
        preconditions=_lits(f"at({var},C)", "holding(T)", f"not {flag}({var})"),
        add=_atoms(f"{flag}({var})"),
        delete=(),
        termination=_lits(f"{flag}({var})"),
    )


# Operator names follow Hybrid Deep RePReL's CraftWorld (Kokel et al., FUSION 2022):
# pick(P) and go_to(P).
OPERATORS: dict[str, tuple[OperatorSpec, OperatorSpec]] = {
    "build_house": (_pick("pick", "P", "hammer"), _use("go_to", "P", "sticks", "built")),
    "make_bread": (_pick("pick", "P", "axe"), _use("go_to", "P", "wheat", "baked")),
}


def _nearest(state: State, origin: str, typ: str, flag: str) -> str | None:
    r0, c0 = cell_of(origin)
    best = None
    for a in sorted(state.atoms_with("at"), key=str):
        obj, cell = a.args
        if obj.startswith(typ + "_") and not state.holds(Atom(flag, (obj,))):
            r, c = cell_of(cell)
            d = abs(r - r0) + abs(c - c0)
            if best is None or d < best[0]:
                best = (d, obj)
    return None if best is None else best[1]


def _achieve(task: str) -> Method:
    tool, typ, flag = TASKS[task]
    pick, use = OPERATORS[task]

    def m_achieve(state: State, goal: Goal) -> list[Task] | None:
        if any(True for _ in state.atoms_with(flag)):
            return []
        holding = state.holds(Atom("holding", (tool,)))
        origin = CraftWorldDomain.cell_of_object(state, AGENT if holding else tool)
        if origin is None:
            return None
        target = _nearest(state, origin, typ, flag)
        if target is None:
            return None
        if holding:
            return [(use.name, target)]
        return [(pick.name, tool), (use.name, target)]

    return m_achieve


def make_craftworld_planner(terminal_reward: float = 1.0, task: str = "build_house"):  # noqa: ANN201
    operators = tuple(replace(op, terminal_reward=terminal_reward) for op in OPERATORS[task])
    return GTPyhopPlanner(
        operators,
        {"achieve": [_achieve(task)]},
        root_task=lambda goal: [("achieve", goal)],
        signature=CraftWorldDomain.predicates,
        name="craftworld",
    )
