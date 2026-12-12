"""Coded rows kept on disk, the operator calls behind them, and the determinism check.

``CallHook`` stands in for the executor's transition logger, as ``LearnerHook`` does, and
records three more things: the *operator call* every row belongs to (a run of consecutive
steps of one operator instance inside one episode), for each call of the chosen operator
whether its precondition held at its first step, and, for the determinism check, whether any
(ground state, action) was ever followed by two different outcomes. Nothing here changes the
executor.

``save_rows`` and ``load_rows`` write a coded table as an ``.npz`` file with the row arrays
and a ``.pkl`` file with the small tables (distinct values, examples, calls).
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from reprel.core.atoms import Atom
from reprel.core.domain import Domain
from reprel.core.state import State

from .coded import CodedRows
from .rows import GroundStep, Lifter

# What follows a (ground state, action): next ground state, environment reward, episode end.
Outcome = tuple[State, float, bool]


@dataclass
class Determinism:
    """Groups of raw steps by (ground state, action), and those with two outcomes."""

    seen: dict[tuple[State, str], Outcome] = field(default_factory=dict)
    steps: int = 0
    two_outcomes: int = 0
    example: tuple[State, str, Outcome, Outcome] | None = None
    _flagged: set[tuple[State, str]] = field(default_factory=set)

    def add(self, state: State, action: str, outcome: Outcome) -> None:
        """Take one raw step."""
        self.steps += 1
        key = (state, action)
        first = self.seen.setdefault(key, outcome)
        if first != outcome and key not in self._flagged:
            self._flagged.add(key)
            self.two_outcomes += 1
            if self.example is None:
                self.example = (state, action, first, outcome)

    def summary(self) -> dict[str, Any]:
        """Counts as plain data."""
        return {"steps": self.steps, "groups": len(self.seen), "two_outcomes": self.two_outcomes}


@dataclass
class Call:
    """One call of the chosen operator: where it started and how many rows it gave."""

    args: tuple[str, ...]
    episode: int
    first_step: int
    started_in_scope: bool
    delivered_at_start: bool
    rows: int = 0


class CallHook:
    """Codes the rows of one operator, with their call, and runs the determinism check."""

    def __init__(self, domain: Domain, lifter: Lifter, table: CodedRows) -> None:
        """Rows of the lifter's operator go to ``table``."""
        self.domain = domain
        self.lifter = lifter
        self.table = table
        self.steps = 0
        self.determinism = Determinism()
        self.calls: list[Call] = []
        self.call_of_row: list[int] = []
        self._last: tuple[int, str, tuple[str, ...]] | None = None

    def log(self, record: Any) -> None:
        """Take one ``TransitionRecord`` from the executor."""
        step_id = self.steps
        self.steps += 1
        self.determinism.add(
            record.state, record.action, (record.next_state, record.reward, record.done)
        )
        key = (record.episode, record.operator, tuple(record.args))
        new_call = key != self._last
        self._last = key
        if record.operator != self.lifter.spec.name:
            return
        op = self.lifter.spec.instantiate(record.args)
        in_scope = op.precondition_holds(record.state, signature=self.domain.predicates)
        if new_call:
            delivered = record.state.holds(Atom("delivered", (record.args[0],)))
            self.calls.append(
                Call(tuple(record.args), record.episode, step_id, in_scope, delivered)
            )
        self.calls[-1].rows += 1
        self.call_of_row.append(len(self.calls) - 1)
        ground = GroundStep(
            record.episode, step_id, record.state, record.action, record.next_state,
            record.reward, record.done,
        )  # fmt: skip
        self.table.add(self.lifter.lift(ground, op), in_scope)


def save_rows(path: Path, table: CodedRows, extra: dict[str, Any] | None = None) -> None:
    """Write ``<path>.npz`` (row arrays) and ``<path>.pkl`` (small tables and ``extra``)."""
    extra = dict(extra or {})
    arrays = table.arrays()
    if "call_of_row" in extra:
        arrays["call"] = np.array(extra.pop("call_of_row"), dtype=np.int64)
    np.savez_compressed(path.with_suffix(".npz"), **arrays)  # type: ignore[arg-type]
    small = {
        "columns": table.columns, "own_columns": table.own_columns, "actions": table.actions,
        "values": list(table.values), "rewards": list(table.rewards),
        "endings": list(table.endings), "examples": table.examples, **extra,
    }  # fmt: skip
    with path.with_suffix(".pkl").open("wb") as handle:
        pickle.dump(small, handle)


def load_rows(path: Path) -> tuple[CodedRows, dict[str, np.ndarray], dict[str, Any]]:
    """Read what ``save_rows`` wrote: (table without row lists, row arrays, extra)."""
    with path.with_suffix(".pkl").open("rb") as handle:
        small = pickle.load(handle)  # noqa: S301 - a file this pipeline wrote
    table = CodedRows(
        small.pop("columns"), small.pop("own_columns"), small.pop("actions"),
        values={v: i for i, v in enumerate(small.pop("values"))},
        rewards={v: i for i, v in enumerate(small.pop("rewards"))},
        endings={v: i for i, v in enumerate(small.pop("endings"))},
        examples=small.pop("examples"),
    )  # fmt: skip
    with np.load(path.with_suffix(".npz")) as data:
        arrays = {name: data[name] for name in data.files}
    return table, arrays, small
