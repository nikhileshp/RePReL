"""Rows of the new pipeline: variables are nodes only, and one hook serves every operator.

``NodeLifter`` builds lifted rows whose variables are the operator's role and global nodes
and nothing else. ``RoundHook`` stands in for the executor's transition logger: it codes the
rows of every operator it was given a lifter for and runs the determinism check on the raw
steps. ``CertHook`` is the hook the loop uses: it also stores, per row, what a later
certificate needs (the full ground state's id, the return-to-go, and how the run ended).
Nothing here changes the executor or the existing lifter.
"""

from __future__ import annotations

import hashlib
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from reprel.abstraction.nodes import NodeSet
from reprel.core.domain import Domain
from reprel.core.state import State
from reprel.legacy.data_driven.coded import CodedRows
from reprel.legacy.data_driven.coded_check import View
from reprel.legacy.data_driven.rows import CONTINUES, DomainHints, GroundStep, LiftedRow, Lifter
from reprel.legacy.data_driven.stored import Determinism
from reprel.execution.subtask import SubtaskSemantics
from reprel.planning.operators import OperatorInstance, OperatorSpec


class NodeLifter(Lifter):
    """A lifter whose variables are the role and global nodes of the operator only."""

    def __init__(
        self,
        domain: Domain,
        spec: OperatorSpec,
        nodes: NodeSet,
        semantics: SubtaskSemantics,
        hints: DomainHints | None = None,
    ) -> None:
        """Fix the variable list: one variable per non-static role or global node."""
        super().__init__(domain, spec, nodes, semantics, hints)
        # The parent appended its extra variables; here every variable is a node.
        self.columns = self.own_columns

    def values(self, state: State, op: OperatorInstance) -> tuple[Hashable, ...]:
        """The value of every variable in ``state`` for the instance ``op``.

        As in the parent: the value of a node is the sorted tuple of bindings of its free
        variables among the atoms of the state that match it.
        """
        binding, types = op.binding, state.types()
        row: list[Hashable] = []
        for node in self._nodes:
            assert node.pattern is not None
            # Positions of the node's free variables among the pattern's arguments.
            free = [i for i, a in enumerate(node.pattern.args) if a in node.free_vars]
            found = sorted(
                tuple(atom.args[i] for i in free)
                for atom in state.atoms_with(node.pattern.pred)
                if node.matches(atom, binding, types)
            )
            row.append(tuple(found))
        return tuple(row)


# One other object: its atoms, with its own name replaced. A state's out-of-scope part: the
# sorted signatures of all its other objects.
OTHER = "Q"
Hidden = tuple[tuple[str, ...], ...]


def out_of_scope(state: State, op: OperatorInstance, static: frozenset[str]) -> Hidden:
    """The part of a ground state that no variable in scope shows.

    The variables in scope are about the operator's own objects and the global objects.
    What is left is every other object of a role's type (another passenger under
    ``pickup(p1)``). Each gives the sorted tuple of its non-static atoms, written with its
    name replaced by ``Q`` and each role object by its role. The result is the sorted tuple
    of those, so it does not depend on the names of the other objects.
    """
    types = state.types()
    role_of = {arg: role for role, arg in op.binding.items()}
    role_types = {types[arg] for arg in op.args}
    others: dict[str, list[str]] = {
        name: [] for name, kind in types.items() if kind in role_types and name not in role_of
    }
    for atom in state.atoms:
        if atom.pred in static:
            continue
        for name in atom.args:
            if name in others:
                shown = (OTHER if a == name else role_of.get(a, a) for a in atom.args)
                others[name].append(f"{atom.pred}({','.join(shown)})")
    return tuple(sorted(tuple(sorted(atoms)) for atoms in others.values()))


@dataclass
class LiftedActionRows(CodedRows):
    """A coded table that learns its actions from the rows and codes the hidden part.

    A lifted action names a role in place of an object (``flip_s1`` under ``turn_on(s1)``
    becomes a flip of ``S``), so the lifted actions are not the domain's action list.
    ``hidden`` holds, per row, the code of the out-of-scope part of the row's ground state
    (see :func:`out_of_scope`); ``hidden_values`` maps each such part to its code.
    """

    hidden: list[int] = field(default_factory=list)
    hidden_values: dict[Hidden, int] = field(default_factory=dict)

    def add(self, row: LiftedRow, in_scope: bool, hidden: Hidden = ()) -> None:
        """Append one lifted row, adding its action to the table's actions if new."""
        if row.action not in self.actions:
            self.actions = (*self.actions, row.action)
        super().add(row, in_scope)
        self.hidden.append(self.hidden_values.setdefault(hidden, len(self.hidden_values)))

    def arrays(self) -> dict[str, np.ndarray]:
        """The row columns as arrays, with ``hidden``."""
        out = super().arrays()
        out["hidden"] = np.array(self.hidden, dtype=np.int64)
        return out


class GroundView(View):
    """A view that also knows the out-of-scope part of every row's ground state."""

    def __init__(
        self,
        table: CodedRows,
        arrays: Mapping[str, np.ndarray],
        rows: np.ndarray,
        columns: Sequence[str],
        hidden_values: Sequence[Hidden],
    ) -> None:
        """``arrays`` must have ``hidden``; ``hidden_values`` is indexed by its codes."""
        super().__init__(table, dict(arrays), rows, columns)
        self.hidden = arrays["hidden"][np.flatnonzero(rows)]
        self.hidden_values = list(hidden_values)


def view_of(
    table: CodedRows, arrays: Mapping[str, np.ndarray], rows: np.ndarray, columns: Sequence[str]
) -> View:
    """A view of the rows; one with the hidden part when the table recorded it."""
    if "hidden" in arrays and isinstance(table, LiftedActionRows):
        return GroundView(table, arrays, rows, columns, list(table.hidden_values))
    return View(table, dict(arrays), rows, columns)


class RoundHook:
    """Codes the rows of several operators from one training run.

    The executor calls ``log`` once per environment step with the running operator. The
    step number counts every call, so it is the environment step of the run. The trajectory
    of a row is its episode.
    """

    def __init__(self, domain: Domain, lifters: Mapping[str, NodeLifter]) -> None:
        """One empty table per operator that has a lifter."""
        self.domain = domain
        self.lifters = dict(lifters)
        self.tables = {
            name: LiftedActionRows(lifter.columns, lifter.own_columns, ())
            for name, lifter in self.lifters.items()
        }
        self.steps = 0
        self.determinism = Determinism()

    def log(self, record: Any) -> None:
        """Take one ``TransitionRecord`` from the executor."""
        step_id = self.steps
        self.steps += 1
        # Every raw step enters the determinism check, whichever operator is running.
        self.determinism.add(
            record.state, record.action, (record.next_state, record.reward, record.done)
        )
        lifter = self.lifters.get(record.operator)
        if lifter is None:
            return
        op = lifter.spec.instantiate(record.args)
        in_scope = op.precondition_holds(record.state, signature=self.domain.predicates)
        ground = GroundStep(
            record.episode, step_id, record.state, record.action, record.next_state,
            record.reward, record.done,
        )  # fmt: skip
        hidden = out_of_scope(record.state, op, self.domain.static_predicates)
        self.tables[record.operator].add(lifter.lift(ground, op), in_scope, hidden)


def ground_digest(state: State, args: Sequence[str]) -> str:
    """A fixed id of a full ground state as seen by one operator instance.

    The first 16 hex digits of the SHA-256 of the state's atoms (all of them, sorted as
    text) and the instance's arguments. It does not depend on the process or on
    ``PYTHONHASHSEED``. The step counter is not part of it: the step limit lives in the
    executor and cuts a run short without changing any step's reward or ending.
    """
    text = "\n".join(sorted(str(atom) for atom in state.atoms)) + "|" + ",".join(args)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


@dataclass
class CertRows(LiftedActionRows):
    """Coded rows that also carry what a certificate needs.

    Per row: ``ground`` (code of the full ground state and instance; ``ground_ids`` lists
    the digest of each code), ``ended`` (the subtask ended with this row: it completed, it
    failed, or the environment ended), ``truncated`` (the run of this row was cut before
    the subtask ended: by the episode's step limit, an operator budget, a new plan or the
    end of training), ``g`` (the discounted sum of the subtask rewards from this row to the
    last row of its run) and ``to_go`` (the number of rows in that sum). For a truncated
    run ``g`` holds the rewards so far only.
    """

    ground: list[int] = field(default_factory=list)
    ground_ids: list[str] = field(default_factory=list)
    ended: list[bool] = field(default_factory=list)
    truncated: list[bool] = field(default_factory=list)
    g: list[float] = field(default_factory=list)
    to_go: list[int] = field(default_factory=list)
    # (state, arguments) -> code, so that a state seen again is not hashed again.
    _codes: dict[tuple[State, tuple[str, ...]], int] = field(default_factory=dict, repr=False)

    def add(self, row: LiftedRow, in_scope: bool, hidden: Hidden = ()) -> None:
        """Append one lifted row; its return-to-go is filled in when its run closes."""
        super().add(row, in_scope, hidden)
        key = (row.step.state, tuple(row.args))
        code = self._codes.get(key)
        if code is None:
            code = self._codes[key] = len(self.ground_ids)
            self.ground_ids.append(ground_digest(*key))
        self.ground.append(code)
        self.ended.append(row.done != CONTINUES)
        self.truncated.append(False)
        self.g.append(0.0)
        self.to_go.append(0)

    def arrays(self) -> dict[str, np.ndarray]:
        """The row columns as arrays, with the five certificate columns."""
        out = super().arrays()
        out["ground"] = np.array(self.ground, dtype=np.int64)
        out["ended"] = np.array(self.ended, dtype=bool)
        out["truncated"] = np.array(self.truncated, dtype=bool)
        out["g"] = np.array(self.g, dtype=np.float64)
        out["to_go"] = np.array(self.to_go, dtype=np.int64)
        return out


class CertHook(RoundHook):
    """A round hook whose rows can be certified later (see :class:`CertRows`).

    A *run* is the rows of one call of an operator: consecutive steps of the same episode,
    operator and arguments, up to a row that ends the subtask. Call ``finish`` after
    training, so that the last run is closed.
    """

    def __init__(self, domain: Domain, lifters: Mapping[str, NodeLifter], gamma: float) -> None:
        """``gamma`` is the learner's discount; it discounts the return-to-go."""
        super().__init__(domain, lifters)
        self.tables: dict[str, LiftedActionRows] = {
            name: CertRows(lifter.columns, lifter.own_columns, ())
            for name, lifter in self.lifters.items()
        }
        self.gamma = gamma
        # The call the last record belonged to, and the rows of the run still open:
        # (operator, row index, subtask reward).
        self._call: tuple[int, str, tuple[str, ...]] | None = None
        self._open: list[tuple[str, int, float]] = []

    def log(self, record: Any) -> None:
        """Take one ``TransitionRecord``; close the open run when another call starts."""
        call = (record.episode, record.operator, tuple(record.args))
        if call != self._call:
            self._close(truncated=True)
        self._call = call
        table = self.tables.get(record.operator)
        before = len(table) if table is not None else 0
        super().log(record)
        if table is None or len(table) == before:
            return
        assert isinstance(table, CertRows)
        # The subtask reward of the row just added, read back from its code.
        reward = next(r for r, code in table.rewards.items() if code == table.reward[-1])
        self._open.append((record.operator, before, reward))
        if table.ended[-1]:
            self._close(truncated=False)

    def finish(self) -> None:
        """Close the run that training stopped in."""
        self._close(truncated=True)
        self._call = None

    def _close(self, truncated: bool) -> None:
        """Fill in the return-to-go of the open run, last row first."""
        total, count = 0.0, 0
        for operator, index, reward in reversed(self._open):
            table = self.tables[operator]
            assert isinstance(table, CertRows)
            total = reward + self.gamma * total
            count += 1
            table.g[index], table.to_go[index] = total, count
            table.truncated[index] = truncated
        self._open = []
