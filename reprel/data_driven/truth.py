"""Ground truth for the experiments: the true parents of every target, by brute force.

THIS MODULE SETS STATE. It lists every state of a small domain and steps the simulator from
each one. It is used only to know the right answer the instrument is compared with; the
instrument itself never does this.

A column is a parent of a target if two situations that agree in every other column and in
the action, and differ in that column, give the target different outcomes. Several states
can share all column values; the outcome of a situation is therefore the set of outcomes
over all such states (and, in a stochastic domain, over repeated draws).
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass

import numpy as np

from reprel.core.domain import Domain
from reprel.core.state import State

from .instrument import DONE, NEXT, REWARD
from .rows import GroundStep, Lifter


@dataclass(frozen=True)
class Truth:
    """True parents per target, over the situations that were enumerated.

    Attributes:
        columns: The lifter's columns.
        parents: Target -> columns that change its outcome when changed alone.
        not_a_function: Targets whose outcome differs between states that agree in every
            column and the action (in a deterministic domain: information is missing from
            the columns).
        constant: Columns that take a single value in all enumerated situations.
        never_alone: Columns that never differ between two situations that agree in all
            other columns: whether they are parents cannot be decided by this test.
        situations: Number of distinct (columns, action) situations.
    """

    columns: tuple[str, ...]
    parents: dict[str, frozenset[str]]
    not_a_function: frozenset[str]
    constant: frozenset[str]
    never_alone: frozenset[str]
    situations: int


def derive_truth(
    domain: Domain,
    lifter: Lifter,
    states: Iterable[State],
    *,
    in_scope: bool,
    draws: int = 1,
    seed: int = 0,
) -> Truth:
    """Brute-force parents of reward, done and every column's next value.

    Args:
        states: Every state of the domain (from the adapter's ``enumerate_states``).
        in_scope: Use only instances whose precondition holds in the state (the rows a log
            can contain), or every instance in every state.
        draws: Steps taken per (state, action); more than one for a stochastic domain, whose
            outcome is then the set of outcomes seen.
    """
    columns = lifter.columns
    targets = (REWARD, DONE, *(NEXT + c for c in columns))
    # (column values, action) -> target -> set of outcomes.
    table: dict[tuple[tuple[Hashable, ...], str], dict[str, set[Hashable]]] = {}
    for state in states:
        for op in lifter.instances(state, in_scope=in_scope):
            for action in domain.actions:
                for draw in range(draws):
                    rng = np.random.default_rng([seed, draw])
                    tr = domain.step(state, action, rng)
                    step = GroundStep(0, 0, state, action, tr.next_state, tr.reward, tr.done)
                    row = lifter.lift(step, op)
                    entry = table.setdefault((row.now, row.action), {t: set() for t in targets})
                    entry[REWARD].add(row.reward)
                    entry[DONE].add(row.done)
                    for k, column in enumerate(columns):
                        entry[NEXT + column].add(row.next[k])
    frozen = {key: {t: frozenset(v) for t, v in entry.items()} for key, entry in table.items()}
    parents: dict[str, set[str]] = {t: set() for t in targets}
    never_alone: set[str] = set()
    for k, column in enumerate(columns):
        # Situations that agree in everything but this column.
        rest: dict[tuple[tuple[Hashable, ...], str], list[dict[str, frozenset[Hashable]]]] = {}
        for (now, action), outcomes in frozen.items():
            rest.setdefault(((*now[:k], *now[k + 1 :]), action), []).append(outcomes)
        if all(len(entries) < 2 for entries in rest.values()):
            never_alone.add(column)
        for entries in rest.values():
            for target in targets:
                if len({outcomes[target] for outcomes in entries}) > 1:
                    parents[target].add(column)
    deterministic = draws == 1
    not_a_function = frozenset(
        t for t in targets if deterministic and any(len(e[t]) > 1 for e in frozen.values())
    )
    constant = frozenset(
        c for k, c in enumerate(columns) if len({now[k] for now, _ in frozen}) == 1
    )
    return Truth(
        columns,
        {t: frozenset(p) for t, p in parents.items()},
        not_a_function,
        constant,
        frozenset(never_alone),
        len(frozen),
    )
