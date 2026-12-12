"""Logged ground steps and the lifted rows built from them.

A lifted row is one transition seen from one operator instance: the operator's own objects
are renamed to their roles, and other objects of the same type appear only through summary
columns. Rows from all instances of one lifted operator share one table.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from reprel.abstraction.nodes import Node, NodeSet
from reprel.core.domain import Domain
from reprel.core.state import State
from reprel.execution.subtask import SubtaskSemantics
from reprel.planning.operators import OperatorInstance, OperatorSpec

# Names of the three summary columns about objects the operator is not for.
OTHERS_REQUIRED = "others:required"  # at least one other is in the state required of P
# At least one other is on the agent's cell. Two definitions (``Lifter(on_cell=...)``):
# "any" (E0 and E0b: any other object, whatever its state) and "required" (only others in
# the state required of P count).
OTHERS_ON_CELL = "others:on_agent_cell"
ON_CELL_RULES = ("any", "required")
OTHERS_COUNT = "others:count"  # how many others are in the required state, capped
COUNT_CAP = 3
# Values of the ``done`` target.
CONTINUES, COMPLETES, FAILS, EPISODE_OVER = "continues", "completes", "fails", "episode_over"


@dataclass(frozen=True)
class GroundStep:
    """One logged environment step. ``step_id`` is unique within a log."""

    trajectory_id: int
    step_id: int
    state: State
    action: str
    next_state: State
    env_reward: float
    done: bool


def _same_action(action: str, roles: Mapping[str, str]) -> str:
    """Default action rule: the action names no object, so it is left as it is."""
    return action


@dataclass(frozen=True)
class DomainHints:
    """Domain knowledge the lifting needs, supplied from outside the core.

    Attributes:
        lift_action: ``(action, object -> role)`` to the action with object names replaced
            by roles. Needed when actions name their object (``flip_s1``).
        agent_cell: The agent's cell in a state, for the "on the agent's cell" column.
            ``None`` for a domain without an agent position; the column is then left out.
        object_cell: The cell of an object in a state, or ``None`` if it is on no cell.
    """

    lift_action: Callable[[str, Mapping[str, str]], str] = _same_action
    agent_cell: Callable[[State], str | None] | None = None
    object_cell: Callable[[State, str], str | None] | None = None


@dataclass(frozen=True)
class LiftedRow:
    """One transition seen from one operator instance.

    ``now`` and ``next`` are aligned with the lifter's ``columns``. ``trajectory_id`` and
    ``step_id`` are those of the ground step, so rows built from the same step can be traced.
    """

    trajectory_id: int
    step_id: int
    operator: str
    args: tuple[str, ...]
    now: tuple[Hashable, ...]
    action: str
    next: tuple[Hashable, ...]
    reward: float
    done: str
    step: GroundStep


class Lifter:
    """Builds the lifted rows of one operator.

    Columns: one per non-static role or global node of the operator (the value is the sorted
    tuple of bindings of the node's free variables among the state's atoms, so a boolean node
    is ``()`` or ``((),)``), followed by the summary columns about other objects.

    Args:
        domain: Supplies the predicate signature.
        spec: The lifted operator.
        nodes: The operator's node set (from ``build_node_sets``).
        semantics: Subtask reward and ending; the checks use the intrinsic reward.
        hints: Domain knowledge (see :class:`DomainHints`).
        on_cell: Which others count for ``others:on_agent_cell``: ``"any"`` (the definition
            of E0 and E0b) or ``"required"`` (only others in the state required of P).
    """

    def __init__(
        self,
        domain: Domain,
        spec: OperatorSpec,
        nodes: NodeSet,
        semantics: SubtaskSemantics,
        hints: DomainHints | None = None,
        *,
        on_cell: str = "any",
    ) -> None:
        """Fix the column list of the operator."""
        self.domain = domain
        self.spec = spec
        self.semantics = semantics
        self.hints = hints or DomainHints()
        if on_cell not in ON_CELL_RULES:
            raise ValueError(f"on_cell must be one of {ON_CELL_RULES}, got {on_cell!r}")
        self.on_cell = on_cell
        # Columns about the operator's own objects and about global things.
        self._nodes: tuple[Node, ...] = tuple(
            n for n in nodes.state_nodes() if n.kind in ("role", "global")
        )
        summary = [OTHERS_REQUIRED, OTHERS_COUNT]
        # The "on the agent's cell" column needs an agent position.
        if self.hints.agent_cell is not None and self.hints.object_cell is not None:
            summary.insert(1, OTHERS_ON_CELL)
        self.columns: tuple[str, ...] = (*(n.name for n in self._nodes), *summary)
        # Columns that mention only the operator's own objects or global things.
        self.own_columns: tuple[str, ...] = tuple(n.name for n in self._nodes)

    # ------------------------------------------------------------------ instances
    def instances(self, state: State, *, in_scope: bool = True) -> list[OperatorInstance]:
        """Instances of the operator in ``state``; with ``in_scope`` only applicable ones."""
        found: list[OperatorInstance] = []
        self._ground(state, 0, [], found)
        if not in_scope:
            return found
        signature = self.domain.predicates
        return [op for op in found if op.precondition_holds(state, signature=signature)]

    def _ground(
        self, state: State, index: int, chosen: list[str], out: list[OperatorInstance]
    ) -> None:
        """Depth-first enumeration of all ways to fill the operator's parameters."""
        if index == len(self.spec.params):
            out.append(self.spec.instantiate(tuple(chosen)))
            return
        _, type_name = self.spec.params[index]
        for name in sorted(state.objects_of_type(type_name)):
            # One object fills one parameter at most.
            if name not in chosen:
                self._ground(state, index + 1, [*chosen, name], out)

    # ------------------------------------------------------------------ columns
    def _others(self, state: State, op: OperatorInstance) -> list[tuple[int, str]]:
        """(parameter index, object) for every object that could stand in a role but does not."""
        pairs: list[tuple[int, str]] = []
        for index, (_, type_name) in enumerate(self.spec.params):
            for name in sorted(state.objects_of_type(type_name)):
                if name not in op.args:
                    pairs.append((index, name))
        return pairs

    def values(self, state: State, op: OperatorInstance) -> tuple[Hashable, ...]:
        """The value of every column in ``state`` for the instance ``op``."""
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
        # Others in the state required of the operator's object: the precondition holds
        # with the other object in its place.
        signature = self.domain.predicates
        others = self._others(state, op)
        required = sorted(
            {
                name
                for index, name in others
                if self.spec.instantiate(
                    (*op.args[:index], name, *op.args[index + 1 :])
                ).precondition_holds(state, signature=signature)
            }
        )
        row.append(bool(required))
        if OTHERS_ON_CELL in self.columns:
            assert self.hints.agent_cell is not None and self.hints.object_cell is not None
            here = self.hints.agent_cell(state)
            # Under "required" only the others in the required state count.
            names = required if self.on_cell == "required" else [name for _, name in others]
            row.append(
                here is not None
                and any(self.hints.object_cell(state, name) == here for name in names)
            )
        row.append(min(len(required), COUNT_CAP))
        return tuple(row)

    # ------------------------------------------------------------------ rows
    def lift(self, step: GroundStep, op: OperatorInstance) -> LiftedRow:
        """The lifted row of ``step`` for ``op``. Nothing is simulated: both states are logged."""
        signature = self.domain.predicates
        # The subtask's view of the step, computed as ``subtask_step`` does.
        completed = op.is_terminated(step.next_state, signature=signature)
        failed = (
            self.semantics.fail_on_precondition_break
            and not completed
            and not op.precondition_holds(step.next_state, signature=signature)
        )
        base = step.env_reward if self.semantics.reward == "env" else self.semantics.step_cost
        reward = base + (op.spec.terminal_reward if completed else 0.0)
        if failed:
            penalty = self.semantics.failure_reward
            reward += -op.spec.terminal_reward if penalty is None else penalty
        if completed:
            done = COMPLETES
        elif failed:
            done = FAILS
        else:
            done = EPISODE_OVER if step.done else CONTINUES
        # Object -> role name, for the action rule.
        roles = {obj: role for role, obj in op.binding.items()}
        return LiftedRow(
            step.trajectory_id,
            step.step_id,
            op.name,
            op.args,
            self.values(step.state, op),
            self.hints.lift_action(step.action, roles),
            self.values(step.next_state, op),
            round(reward, 9),
            done,
            step,
        )

    def rows(self, steps: Sequence[GroundStep]) -> list[LiftedRow]:
        """One row per step and per instance whose precondition holds in the step's state."""
        return [self.lift(step, op) for step in steps for op in self.instances(step.state)]


def collect_random(domain: Domain, n_steps: int, rng: np.random.Generator) -> list[GroundStep]:
    """``n_steps`` steps of uniformly random actions. States come from ``reset`` only.

    An episode ends when the environment reports it as over or at the domain's step limit;
    the next one starts from a fresh ``reset``.
    """
    steps: list[GroundStep] = []
    trajectory = -1
    state: State | None = None
    age = 0
    while len(steps) < n_steps:
        if state is None:
            state, age, trajectory = domain.reset(rng), 0, trajectory + 1
        action = domain.actions[int(rng.integers(len(domain.actions)))]
        tr = domain.step(state, action, rng)
        steps.append(
            GroundStep(trajectory, len(steps), state, action, tr.next_state, tr.reward, tr.done)
        )
        age += 1
        state = None if tr.done or age >= domain.max_steps else tr.next_state
    return steps
