"""HTN model of Blocksworld: "move one block" operators and the classic block-stacking method.

Operators (each one RL subtask of two primitive actions when done right, ``put_down`` one):

* ``move_to_table(X, Z)``: take X off Z and put it on the table.
* ``move_from_table(X, Y)``: pick X up from the table and stack it on Y.
* ``move_block(X, Z, Y)``: take X off Z and stack it on Y.
* ``put_down(X)``: put the held block X on the table (one primitive action). Plans only start
  with it when they are made with a block in hand: after a subtask failed because the agent
  picked up a block the subtask needed (``clear(Y)`` broken by taking Y).

Clearing a block is not an operator of its own: the method clears it by moving the blocks
above it to the table one at a time, so every operator has an exact STRIPS effect for the
planner (a single "clear X" would move any number of blocks).

Preconditions are deliberately weak. Halfway through every operator the arm holds X, and the
executor fails a subtask whose precondition stops holding before its termination condition
does. So a precondition may only name what stays true during the move: ``not on-table(X)``
while X goes to the table, and ``clear(Y), not on(X, Y)`` while X goes onto Y. The source block
Z is an argument, not an existential variable, for the same reason (``on(X, Z)`` stops holding
at the first primitive step). The method only picks an operator whose full PDDL precondition
holds, so the planner's simulated state stays exact.

The method (``m_achieve``) is the near-optimal block-stacking algorithm of Gupta and Nau, as in
GTPyhop's ``blocks_htn`` example. A block is *done* if it and every block below it already sit
where the goal wants them (blocks the goal says nothing about only need the blocks below them
done, and must not sit on a block the goal reserves for another). Each round, among the
clear blocks that are not done: one whose goal position is done and clear is moved there;
else one the goal does not place is moved to the table; else one waiting for its destination
is moved to the table. A block in hand (only after a failed subtask) is put down first.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from reprel.core.atoms import Atom, Literal
from reprel.core.state import State
from reprel.planning.htn_gtpyhop import GTPyhopPlanner, Method, Task
from reprel.planning.operators import Goal, OperatorSpec
from reprel.planning.registry import register_planner

from .blocksworld import BlocksworldDomain

TABLE = "table"


def _lits(*texts: str) -> tuple[Literal, ...]:
    return tuple(Literal.parse(t) for t in texts)


def _atoms(*texts: str) -> tuple[Atom, ...]:
    return tuple(Atom.parse(t) for t in texts)


MOVE_TO_TABLE = OperatorSpec(
    name="move_to_table",
    params=(("X", "block"), ("Z", "block")),
    preconditions=_lits("not on-table(X)"),
    add=_atoms("on-table(X)", "clear(Z)"),
    delete=_atoms("on(X,Z)"),
    termination=_lits("on-table(X)"),
)

MOVE_FROM_TABLE = OperatorSpec(
    name="move_from_table",
    params=(("X", "block"), ("Y", "block")),
    preconditions=_lits("clear(Y)", "not on(X,Y)"),
    add=_atoms("on(X,Y)"),
    delete=_atoms("on-table(X)", "clear(Y)"),
    termination=_lits("on(X,Y)"),
)

MOVE_BLOCK = OperatorSpec(
    name="move_block",
    params=(("X", "block"), ("Z", "block"), ("Y", "block")),
    preconditions=_lits("clear(Y)", "not on(X,Y)"),
    add=_atoms("on(X,Y)", "clear(Z)"),
    delete=_atoms("on(X,Z)", "clear(Y)"),
    termination=_lits("on(X,Y)"),
)

PUT_DOWN = OperatorSpec(
    name="put_down",
    params=(("X", "block"),),
    preconditions=_lits("holding(X)"),
    add=_atoms("on-table(X)", "clear(X)", "arm-empty()"),
    delete=_atoms("holding(X)"),
    termination=_lits("on-table(X)"),
)

BLOCKSWORLD_OPERATORS: tuple[OperatorSpec, ...] = (
    MOVE_TO_TABLE, MOVE_FROM_TABLE, MOVE_BLOCK, PUT_DOWN,
)  # fmt: skip


def _positions(state: State) -> dict[str, str]:
    """Block -> the block it sits on, or ``TABLE``. A held block has no entry."""
    pos = {a.args[0]: a.args[1] for a in state.atoms_with("on")}
    pos.update({a.args[0]: TABLE for a in state.atoms_with("on-table")})
    return pos


def _is_done(block: str, pos: Mapping[str, str], target: Mapping[str, str]) -> bool:
    """True if ``block`` and every block below it are where the goal wants them.

    A block also is not done when it sits on a block the goal reserves for another one: with
    the partial goal ``on(a, b)`` a block the goal does not mention must still leave ``b``.
    """
    reserved = {below: above for above, below in target.items()}
    while block != TABLE:
        if block in target and pos[block] != target[block]:
            return False
        below = pos[block]
        if below in reserved and reserved[below] != block:
            return False
        block = below
    return True


def _order(name: str) -> int:
    return int(name[1:])


def m_achieve(state: State, goal: Goal) -> list[Task] | None:
    """Move one block (see the module description), then recurse; ``[]`` once the goal holds."""
    if all(state.holds(lit.atom) == lit.positive for lit in goal):
        return []
    held = state.atoms_with("holding")
    if held:
        # A replan after a failed subtask can find a block in hand; the move operators all
        # start with the arm empty.
        return [("put_down", next(iter(held)).args[0]), ("achieve", goal)]
    pos = _positions(state)
    target = {lit.atom.args[0]: lit.atom.args[1] for lit in goal if lit.atom.pred == "on"}
    clear = {a.args[0] for a in state.atoms_with("clear")}
    movable = sorted((b for b in clear if not _is_done(b, pos, target)), key=_order)
    for b in movable:
        dest = target.get(b)
        if dest is not None and dest in clear and _is_done(dest, pos, target):
            if pos[b] == TABLE:
                return [("move_from_table", b, dest), ("achieve", goal)]
            return [("move_block", b, pos[b], dest), ("achieve", goal)]
    # Nothing can go to its goal position yet: clear the way, blocks the goal does not place
    # first, then blocks waiting for their destination. A block on the table that is not done
    # is waiting for its destination, and moving it to the table would change nothing.
    for b in sorted(movable, key=lambda b: (b in target, _order(b))):
        if pos[b] != TABLE:
            return [("move_to_table", b, pos[b]), ("achieve", goal)]
    return None


BLOCKSWORLD_METHODS: dict[str, list[Method]] = {"achieve": [m_achieve]}


@register_planner("blocksworld")
def make_blocksworld_planner(terminal_reward: float = 1.0) -> GTPyhopPlanner:
    operators = tuple(replace(op, terminal_reward=terminal_reward) for op in BLOCKSWORLD_OPERATORS)
    return GTPyhopPlanner(
        operators,
        BLOCKSWORLD_METHODS,
        root_task=lambda goal: [("achieve", goal)],
        signature=BlocksworldDomain.predicates,
        name="blocksworld",
    )
