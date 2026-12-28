"""Pooled lifted tables: every grounding of an operator adds rows to the same table.

Spec ("Pooling groundings makes the tests lifted"): pickup(p1), pickup(p2), ... are bound
to ``pickup(P)`` and give one table, so one edge decision holds for every passenger and
for one never seen in training.

A column is a function ``(state, binding) -> hashable value``. The base columns are the
operator's role and global nodes (``reprel.abstraction.nodes``): the value of a node is the
sorted tuple of bindings of its free variables among the matching atoms, as in the old
lifter. Derived nodes (aggregates over other objects) are columns of the same kind, added
with :meth:`PooledTable.add_column`; their values are computed from the stored ground
states, so adding one needs no new environment step.

Targets: ``reward`` (the subtask's reward), ``terminated`` (``continues`` / ``completes``
/ ``fails``) and the next value of every non-static column.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from reprel.abstraction.nodes import ACTION, REWARD, TERMINATED, Node, NodeSet
from reprel.core.domain import Domain
from reprel.core.state import State
from reprel.execution.subtask import SubtaskSemantics, subtask_step
from reprel.planning.operators import OperatorInstance, OperatorSpec

# A column: its value in a state for one grounding (role -> object).
ColumnFn = Callable[[State, Mapping[str, str]], Hashable]
CONTINUES, COMPLETES, FAILS = "continues", "completes", "fails"


def node_column(node: Node, types_of: Callable[[State], Mapping[str, str]],
                nameless: Collection[str] = ()) -> ColumnFn:
    """The column of one node: sorted bindings of its free variables among matching atoms.
    Variables of a type in ``nameless`` are left out of the bindings, as other objects ``Q`` are."""
    assert node.pattern is not None
    pattern = node.pattern
    kinds = dict(node.var_types)
    free = [i for i, a in enumerate(pattern.args)
            if a in node.free_vars and kinds[a] not in nameless]

    def value(state: State, binding: Mapping[str, str]) -> Hashable:
        types = types_of(state)
        return tuple(
            sorted(
                tuple(atom.args[i] for i in free)
                for atom in state.atoms_with(pattern.pred)
                if node.matches(atom, binding, types)
            )
        )

    return value


@dataclass(frozen=True)
class Column:
    """One candidate parent.

    Attributes:
        name: Node name (shared by the Now and Next slices).
        fn: Its value in a state for a grounding.
        static: Never changes; it is a candidate parent but never a target.
        derived: A derived node (aggregate), not an atom of the scope.
        bases: For a derived node, the columns it is computed from (when in the scope).
        other: About other objects of a role's type (a name-free set over them).
    """

    name: str
    fn: ColumnFn
    static: bool = False
    derived: bool = False
    bases: tuple[str, ...] = ()
    other: bool = False


def scope_columns(nodes: NodeSet, *, others: bool = True) -> list[Column]:
    """The base columns of an operator: its role and global nodes, static ones included.

    With ``others``, every ``other`` node (about any other object of a role's type, such as
    ``at(Q,Location)``) is a column too, name-free: its value is the sorted multiset of the
    free-variable bindings over all other objects (the cells where other passengers wait),
    so it means the same for any number of objects and pooling still holds.
    """
    cache: dict[int, Mapping[str, str]] = {}

    def types_of(state: State) -> Mapping[str, str]:
        key = id(state)
        if key not in cache:
            if len(cache) > 4:
                cache.clear()
            cache[key] = state.types()
        return cache[key]

    kinds = ("role", "global", "other") if others else ("role", "global")
    cols = [
        Column(n.name, node_column(n, types_of), static=n.static, other=n.kind == "other")
        for n in nodes.now
        if n.pattern is not None and n.kind in kinds
    ]
    return cols


class _Coder:
    """Value -> small integer, in order of first appearance."""

    def __init__(self) -> None:
        self.codes: dict[Hashable, int] = {}

    def __call__(self, value: Hashable) -> int:
        return self.codes.setdefault(value, len(self.codes))

    def values(self) -> list[Hashable]:
        return list(self.codes)


@dataclass
class PooledTable:
    """All rows of one lifted operator, from every grounding.

    Ground states are kept (one reference per row) so that a new column can be computed
    on the stored rows.
    """

    operator: str
    columns: list[Column]
    states: list[State] = field(default_factory=list)
    next_states: list[State] = field(default_factory=list)
    bindings: list[Mapping[str, str]] = field(default_factory=list)
    actions: list[int] = field(default_factory=list)
    rewards: list[int] = field(default_factory=list)
    outcomes: list[int] = field(default_factory=list)
    in_scope: list[bool] = field(default_factory=list)
    episodes: list[int] = field(default_factory=list)
    _now: dict[str, list[int]] = field(default_factory=dict)
    _next: dict[str, list[int]] = field(default_factory=dict)
    _coders: dict[str, _Coder] = field(default_factory=dict)
    static_preds: frozenset[str] = frozenset()
    _others: list[int] = field(default_factory=list)
    _others_coder: _Coder = field(default_factory=_Coder)
    _world: list[int] = field(default_factory=list)
    _world_coder: _Coder = field(default_factory=_Coder)

    def __post_init__(self) -> None:
        for c in self.columns:
            self._init_column(c)
        for name in (ACTION, REWARD, TERMINATED):
            self._coders[name] = _Coder()

    def _init_column(self, c: Column) -> None:
        self._coders[c.name] = _Coder()
        self._now[c.name] = []
        if not c.static:
            self._next[c.name] = []

    @property
    def n(self) -> int:
        """Number of rows."""
        return len(self.actions)

    @property
    def n_in_scope(self) -> int:
        """Rows in which the operator's precondition held (the ones the tests use)."""
        return int(sum(self.in_scope))

    def others(self, only_in_scope: bool = True) -> np.ndarray:
        """Codes of the part of each row's ground state no scope column shows: every other
        object of a role's type, as the sorted signatures of its non-static atoms (names
        replaced, so the code does not depend on which object is which)."""
        if len(self._others) < self.n:
            start = len(self._others)
            for s, b in zip(self.states[start:], self.bindings[start:], strict=True):
                self._others.append(self._others_coder(out_of_scope(s, b, self.static_preds)))
        return np.asarray(self._others, dtype=np.int64)[self._mask(only_in_scope)]

    def world(self, only_in_scope: bool = True) -> np.ndarray:
        """Codes of the whole ground state of each row (the stochastic noise floor's
        conditioning set: everything, including objects outside the scope)."""
        if len(self._world) < self.n:
            start = len(self._world)
            for s, b in zip(self.states[start:], self.bindings[start:], strict=True):
                self._world.append(self._world_coder((s.atoms, tuple(sorted(b.items())))))
        return np.asarray(self._world, dtype=np.int64)[self._mask(only_in_scope)]

    def add(
        self,
        state: State,
        binding: Mapping[str, str],
        action: str,
        reward: float,
        outcome: str,
        next_state: State,
        *,
        in_scope: bool = True,
        episode: int = -1,
    ) -> None:
        """Add one step of one grounding."""
        self.states.append(state)
        self.next_states.append(next_state)
        self.bindings.append(dict(binding))
        self.actions.append(self._coders[ACTION](action))
        self.rewards.append(self._coders[REWARD](round(reward, 9)))
        self.outcomes.append(self._coders[TERMINATED](outcome))
        self.in_scope.append(in_scope)
        self.episodes.append(episode)
        for c in self.columns:
            code = self._coders[c.name]
            self._now[c.name].append(code(c.fn(state, binding)))
            if not c.static:
                self._next[c.name].append(code(c.fn(next_state, binding)))

    def add_column(self, column: Column) -> None:
        """Add a column (a derived node) computed on every stored row."""
        if column.name in self._coders:
            raise ValueError(f"column {column.name!r} exists")
        self.columns.append(column)
        self._init_column(column)
        code = self._coders[column.name]
        for s, s2, b in zip(self.states, self.next_states, self.bindings, strict=True):
            self._now[column.name].append(code(column.fn(s, b)))
            if not column.static:
                self._next[column.name].append(code(column.fn(s2, b)))

    def drop_column(self, name: str) -> None:
        """Remove a column (a rejected derived node)."""
        self.columns = [c for c in self.columns if c.name != name]
        self._now.pop(name, None)
        self._next.pop(name, None)
        self._coders.pop(name, None)

    # --- arrays for the tests -----------------------------------------------------------
    def _mask(self, only_in_scope: bool) -> np.ndarray:
        return np.asarray(self.in_scope, dtype=bool) if only_in_scope else np.ones(self.n, bool)

    def now(self, name: str, only_in_scope: bool = True) -> np.ndarray:
        """Codes of a column (or ``action``) at t."""
        raw = self.actions if name == ACTION else self._now[name]
        return np.asarray(raw, dtype=np.int64)[self._mask(only_in_scope)]

    def target(self, name: str, only_in_scope: bool = True) -> np.ndarray:
        """Codes of a target: ``reward``, ``terminated`` or a column's next value."""
        raw = {REWARD: self.rewards, TERMINATED: self.outcomes}.get(name)
        if raw is None:
            raw = self._next[name]
        return np.asarray(raw, dtype=np.int64)[self._mask(only_in_scope)]

    def column_names(self, *, include_static: bool = True) -> list[str]:
        """Names of the candidate parents (``action`` not included)."""
        return [c.name for c in self.columns if include_static or not c.static]

    def derived(self) -> dict[str, tuple[str, ...]]:
        """Derived (logical) columns and their base columns, for ``LiftedGraph.kept``."""
        return {c.name: tuple(c.bases) for c in self.columns if c.derived}

    def target_names(self) -> list[str]:
        """``reward``, ``terminated`` and every non-static column."""
        return [REWARD, TERMINATED, *[c.name for c in self.columns if not c.static]]

    def values(self, name: str) -> list[Hashable]:
        """Decoded values of a column, in code order."""
        return self._coders[name].values()


def out_of_scope(
    state: State, binding: Mapping[str, str], static: frozenset[str]
) -> tuple[tuple[str, ...], ...]:
    """Other objects of a role's type, each as its sorted non-static atoms with its own name
    written ``Q`` and each role object as its role (from the old ``dynabs.rows``), plus its
    name order relative to the role objects of its type."""
    types = state.types()
    role_of = {obj: role for role, obj in binding.items()}
    role_types = {types[o] for o in binding.values() if o in types}
    others: dict[str, list[str]] = {
        name: [] for name, kind in types.items() if kind in role_types and name not in role_of
    }
    for atom in state.atoms:
        if atom.pred in static:
            continue
        for name in atom.args:
            if name in others:
                shown = ("Q" if a == name else role_of.get(a, a) for a in atom.args)
                others[name].append(f"{atom.pred}({','.join(shown)})")
    # Whether the other object's name sorts before each role object: domains break ties by
    # object order (Taxi lets "the lowest-numbered" passenger in), so two rows that differ
    # in that order do not have the same state outside the scope.
    for name, atoms in others.items():
        for obj, role in role_of.items():
            if types.get(obj) == types[name]:
                atoms.append(f"precedes(Q,{role})" if name < obj else f"follows(Q,{role})")
    return tuple(sorted(tuple(sorted(atoms)) for atoms in others.values()))


def outcome_of(terminated: bool, failed: bool) -> str:
    """Code of how a subtask step ended."""
    return COMPLETES if terminated else FAILS if failed else CONTINUES


class RowHook:
    """Stands in for the executor's transition logger and fills one table per operator.

    The subtask reward and outcome are recomputed from the logged step with the learner's
    semantics, so the targets are what the learner is trained on.
    """

    def __init__(
        self,
        domain: Domain,
        specs: Iterable[OperatorSpec],
        node_sets: Mapping[str, NodeSet],
        semantics: SubtaskSemantics,
        columns: Callable[[NodeSet], list[Column]] | None = None,
        cap: int | None = None,
    ) -> None:
        self.domain = domain
        # Stop recording an operator once it has ``cap`` in-scope rows (bounds memory when
        # one operator is reached far more often than another).
        self.cap = cap
        self.specs = {s.name: s for s in specs}
        self.semantics = semantics
        make = columns or scope_columns
        self.tables = {
            name: PooledTable(
                name, make(node_sets[name]), static_preds=domain.static_predicates
            )
            for name in self.specs
        }

    def log(self, record: Any) -> None:
        """Take one ``TransitionRecord``."""
        table = self.tables.get(record.operator)
        if table is None or (self.cap is not None and table.n_in_scope >= self.cap):
            return
        op: OperatorInstance = self.specs[record.operator].instantiate(record.args)
        sig = self.domain.predicates
        terminated = op.is_terminated(record.next_state, signature=sig)
        failed = (
            self.semantics.fail_on_precondition_break
            and not terminated
            and not op.precondition_holds(record.next_state, signature=sig)
        )
        base = record.reward if self.semantics.reward == "env" else self.semantics.step_cost
        reward = base + (op.spec.terminal_reward if terminated else 0.0)
        if failed:
            pen = self.semantics.failure_reward
            reward += -op.spec.terminal_reward if pen is None else pen
        table.add(
            record.state,
            op.binding,
            record.action,
            reward,
            outcome_of(terminated, failed),
            record.next_state,
            in_scope=op.precondition_holds(record.state, signature=sig),
            episode=record.episode,
        )


def replay_step(
    table: PooledTable,
    domain: Domain,
    op: OperatorInstance,
    state: State,
    action: str,
    rng: np.random.Generator,
    semantics: SubtaskSemantics,
) -> State:
    """Step the simulator for ``op`` and add the row (for tests and scripted data)."""
    out = subtask_step(domain, op, state, action, rng, semantics)
    table.add(
        state,
        op.binding,
        action,
        out.reward,
        outcome_of(out.terminated, out.failed),
        out.next_state,
        in_scope=op.precondition_holds(state, signature=domain.predicates),
    )
    return out.next_state


def columns_by_name(table: PooledTable, names: Sequence[str]) -> list[np.ndarray]:
    """Now-codes of several columns (``action`` allowed)."""
    return [table.now(n) for n in names]
