"""Answer key for experiment E1: the true violating cells of a kept set, by listing states.

THIS MODULE SETS STATE. It takes a list of states (normally every legal state of a small
domain), steps the simulator once from each of them with every action, and compares the
outcomes of states that share a cell. It is used only to know the right answer the logs are
compared with; the instrument never does this.

A *cell* is (values of the kept columns, action), pooled over the instances of one lifted
operator. The *outcome* of a step is its subtask reward, its ending and the next value of
every kept own or global column; the next value of a kept summary column is left out (it is
not certified, E0b decision 4). A cell is *violating* when its states do not all give the
same outcome. Two counts are made, as in ``reprel.legacy.verification.ground``: over the states in
which the operator's precondition holds (*in scope*), and over every state the subtask can
be in (*all reachable*: the in-scope states and whatever follows them until the subtask
ends). No values are computed, so three passengers are within reach.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from reprel.core.domain import Domain
from reprel.core.state import State
from reprel.planning.operators import OperatorInstance

from .rows import COMPLETES, EPISODE_OVER, FAILS, GroundStep, Lifter

# A cell: (values of the kept columns, action).
Cell = tuple[tuple[Hashable, ...], str]


class CachedLifter(Lifter):
    """A lifter that remembers the column values of every (state, instance) it has seen."""

    _cache: dict[tuple[State, tuple[str, ...]], tuple[Hashable, ...]]

    def values(self, state: State, op: OperatorInstance) -> tuple[Hashable, ...]:
        """The value of every column, computed once per state and instance."""
        if not hasattr(self, "_cache"):
            self._cache = {}
        key = (state, op.args)
        found = self._cache.get(key)
        if found is None:
            found = self._cache[key] = super().values(state, op)
        return found

    def share_cache(self, other: CachedLifter) -> None:
        """Use the cache of ``other`` (same domain, operator and column rule)."""
        if not hasattr(other, "_cache"):
            other._cache = {}
        self._cache = other._cache


@dataclass(frozen=True)
class Witness:
    """One step that shows an outcome of a cell."""

    args: tuple[str, ...]
    state: State
    in_scope: bool
    reward: float
    done: str
    next_values: tuple[Hashable, ...]


@dataclass(frozen=True)
class CellCount:
    """Cells and violating cells of one kept set over one set of steps.

    ``violating`` maps every violating cell to two steps with different outcomes.
    """

    cells: int
    violating: dict[Cell, tuple[Witness, Witness]]


@dataclass
class ExactTable:
    """Every step of one lifted operator from a list of states, coded as integers.

    One entry per (instance, state, action). ``now`` and ``next`` index ``values`` (the
    distinct column tuples); ``reward`` and ``done`` index their lists of distinct values.
    """

    columns: tuple[str, ...]
    own_columns: tuple[str, ...]
    actions: tuple[str, ...]
    values: list[tuple[Hashable, ...]]
    rewards: list[float]
    endings: list[str]
    states: list[tuple[State, tuple[str, ...]]]
    now: np.ndarray
    action: np.ndarray
    reward: np.ndarray
    done: np.ndarray
    next: np.ndarray
    in_scope: np.ndarray
    state: np.ndarray

    def count(self, kept: Sequence[str], rows: np.ndarray | None = None) -> CellCount:
        """Cells and violating cells of ``kept`` over the entries selected by ``rows``.

        ``rows`` is a boolean array over the entries (default: the in-scope entries).
        """
        rows = self.in_scope if rows is None else rows
        positions = [self.columns.index(c) for c in kept]
        own = [self.columns.index(c) for c in kept if c in self.own_columns]
        # Distinct column tuple -> number of its projection on the kept columns, and on the
        # kept own columns (for the next value).
        keys: dict[tuple[Hashable, ...], int] = {}
        nexts: dict[tuple[Hashable, ...], int] = {}
        key_of = np.array(
            [keys.setdefault(tuple(v[i] for i in positions), len(keys)) for v in self.values]
        )
        next_of = np.array(
            [nexts.setdefault(tuple(v[i] for i in own), len(nexts)) for v in self.values]
        )
        index = np.flatnonzero(rows)
        cell = key_of[self.now[index]] * len(self.actions) + self.action[index]
        outcome = (self.reward[index] * len(self.endings) + self.done[index]) * len(
            nexts
        ) + next_of[self.next[index]]
        # Distinct (cell, outcome) pairs; a cell that appears in two of them is violating.
        pairs, first = np.unique(np.stack([cell, outcome]), axis=1, return_index=True)
        cells, counts = np.unique(pairs[0], return_counts=True)
        key_list = list(keys)
        violating: dict[Cell, tuple[Witness, Witness]] = {}
        for number in cells[counts > 1]:
            where = first[pairs[0] == number][:2]
            name: Cell = (
                key_list[int(number) // len(self.actions)],
                self.actions[int(number) % len(self.actions)],
            )
            a, b = (self.witness(int(index[w])) for w in where)
            violating[name] = (a, b)
        return CellCount(len(cells), violating)

    def witness(self, entry: int) -> Witness:
        """The step of one entry."""
        state, args = self.states[int(self.state[entry])]
        return Witness(
            args,
            state,
            bool(self.in_scope[entry]),
            self.rewards[int(self.reward[entry])],
            self.endings[int(self.done[entry])],
            self.values[int(self.next[entry])],
        )

    def entries_of(self, allowed: Callable[[State], bool]) -> np.ndarray:
        """Boolean array over the entries: the state of the entry satisfies ``allowed``."""
        ok = np.array([allowed(state) for state, _ in self.states], dtype=bool)
        result: np.ndarray = ok[self.state]
        return result


def build_table(
    domain: Domain, lifter: Lifter, states: Iterable[State], *, follow: bool = True
) -> ExactTable:
    """Step every instance of the lifter's operator from every in-scope state of ``states``.

    With ``follow`` the states that come after an in-scope state are stepped too, until the
    subtask ends (it completes, fails or the episode is over); they are marked out of scope
    when the precondition does not hold in them.
    """
    signature = domain.predicates
    rng = np.random.default_rng(0)  # never used by a deterministic domain
    values: dict[tuple[Hashable, ...], int] = {}
    rewards: dict[float, int] = {}
    endings: dict[str, int] = {}
    seen: dict[tuple[State, tuple[str, ...]], int] = {}
    queue: list[tuple[State, OperatorInstance]] = []
    listed = list(states)
    for state in listed:
        for op in lifter.instances(state, in_scope=True):
            if (state, op.args) not in seen:
                seen[(state, op.args)] = len(queue)
                queue.append((state, op))
    columns: dict[str, list[int]] = {
        k: [] for k in ("now", "action", "reward", "done", "next", "scope", "state")
    }
    i = 0
    while i < len(queue):
        state, op = queue[i]
        scope = op.precondition_holds(state, signature=signature)
        for a, action in enumerate(domain.actions):
            tr = domain.step(state, action, rng)
            row = lifter.lift(
                GroundStep(0, 0, state, action, tr.next_state, tr.reward, tr.done), op
            )
            columns["now"].append(values.setdefault(row.now, len(values)))
            columns["action"].append(a)
            columns["reward"].append(rewards.setdefault(row.reward, len(rewards)))
            columns["done"].append(endings.setdefault(row.done, len(endings)))
            columns["next"].append(values.setdefault(row.next, len(values)))
            columns["scope"].append(int(scope))
            columns["state"].append(i)
            ended = row.done in (COMPLETES, FAILS, EPISODE_OVER)
            if follow and not ended and (tr.next_state, op.args) not in seen:
                seen[(tr.next_state, op.args)] = len(queue)
                queue.append((tr.next_state, op))
        i += 1
    return ExactTable(
        lifter.columns,
        lifter.own_columns,
        tuple(domain.actions),
        list(values),
        list(rewards),
        list(endings),
        [(state, op.args) for state, op in queue],
        np.array(columns["now"], dtype=np.int64),
        np.array(columns["action"], dtype=np.int64),
        np.array(columns["reward"], dtype=np.int64),
        np.array(columns["done"], dtype=np.int64),
        np.array(columns["next"], dtype=np.int64),
        np.array(columns["scope"], dtype=bool),
        np.array(columns["state"], dtype=np.int64),
    )
