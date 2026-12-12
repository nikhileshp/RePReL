"""Role-based actions for the learner, as wrappers: the executor and planner are unchanged.

The key of an operator instance renames the operator's own objects to their roles, so
``turn_on(s1)`` and ``turn_on(s2)`` share one Q-table. When the domain's actions name an
object (``flip_s1``), the same Q-table entry would need ``flip_s1`` in one instance and
``flip_s2`` in the other. With ``Problem.lift_actions`` on, the learner's actions are
renamed by the same substitution the key and the log use (``DomainHints.lift_action``):
``flip_s1`` under ``turn_on(s1)`` is ``flip_S``.

Assumption (written in the README): operators do not need actions on other objects. Under
an instance the learner is offered only the actions that name no object or only the
operator's own objects; ``flip_s2`` is not offered under ``turn_on(s1)``.

How it fits without changing the executor, which calls ``abstraction.abstract(state, op)``
before every ``agent.act``, after every step (the next key) and before ``agent.update``:

- ``LiftedKeys`` returns the inner abstraction's key and notes the current instance;
- ``LiftedAgent`` learns over the lifted actions of its operator and turns the chosen one
  into the domain's action index for the current instance (``act``), and back (``update``);
- ``AgreementCheck`` wraps the round's logger: for every logged step it checks that the
  learner updated the same instance and key, under the action name the log gives that
  step (``DomainHints.lift_action``, as the log's rows use). A difference stops the run
  (``ActionMismatch``).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from reprel.abstraction.abstraction import Abstraction
from reprel.agents.agent_pool import AgentPool
from reprel.agents.q_learning import Agent, QLearningAgent
from reprel.core.state import State
from reprel.legacy.data_driven.rows import DomainHints
from reprel.execution.executor import RePReLExecutor
from reprel.planning.operators import OperatorInstance

from .problem import Problem


class ActionMismatch(RuntimeError):
    """The learner and the log name a step differently."""


def _roles(op: OperatorInstance) -> dict[str, str]:
    """Object -> role name of ``op``."""
    return {obj: role for role, obj in op.binding.items()}


def allowed_actions(
    actions: Sequence[str], hints: DomainHints, op: OperatorInstance
) -> dict[str, str]:
    """Lifted name -> domain action, for the actions the learner may take under ``op``.

    An action names no object when the lifting leaves it as it is without any role; it
    names only the operator's own objects when lifting with the roles changes it further.
    Actions on other objects are left out. Order: the domain's.
    """
    roles = _roles(op)
    found: dict[str, str] = {}
    for action in actions:
        bare = hints.lift_action(action, {})
        lifted = hints.lift_action(action, roles)
        if bare == action or lifted != bare:
            found.setdefault(lifted, action)
    return found


@dataclass
class Current:
    """The instance the executor works on, and the learner's last update."""

    op: OperatorInstance | None = None
    updated: tuple[OperatorInstance, Hashable, str] | None = None


class LiftedKeys(Abstraction):
    """The inner abstraction's key; notes the instance for ``LiftedAgent``."""

    def __init__(self, inner: Abstraction, current: Current) -> None:
        self.inner = inner
        self.current = current

    def abstract(self, state: State, op: OperatorInstance) -> Hashable:
        self.current.op = op
        return self.inner.abstract(state, op)


class LiftedAgent(Agent):
    """A Q-learner over the lifted actions of one operator.

    The lifted action list is fixed by the first instance seen; another instance with a
    different list is an error (the operator would need actions the others do not have).
    """

    def __init__(
        self,
        current: Current,
        actions: Sequence[str],
        hints: DomainHints,
        make: Callable[[int], QLearningAgent],
    ) -> None:
        self.current = current
        self.domain_actions = tuple(actions)
        self.hints = hints
        self.make = make
        self.actions: tuple[str, ...] = ()
        self.inner: QLearningAgent | None = None
        self.n_actions = 0

    def _allowed(self) -> dict[str, str]:
        op = self.current.op
        if op is None:
            raise RuntimeError("no operator instance: abstract() was not called first")
        allowed = allowed_actions(self.domain_actions, self.hints, op)
        if self.inner is None:
            self.actions = tuple(allowed)
            self.n_actions = len(self.actions)
            self.inner = self.make(self.n_actions)
        elif tuple(allowed) != self.actions:
            raise ActionMismatch(f"{op} has the actions {tuple(allowed)}, not {self.actions}")
        return allowed

    def act(self, key: Hashable, rng: np.random.Generator, epsilon: float) -> int:
        allowed = self._allowed()
        assert self.inner is not None
        lifted = self.actions[self.inner.act(key, rng, epsilon)]
        return self.domain_actions.index(allowed[lifted])

    def update(
        self, key: Hashable, action: int, reward: float, next_key: Hashable, *, terminal: bool
    ) -> None:
        allowed = self._allowed()
        assert self.inner is not None and self.current.op is not None
        lifted = self.hints.lift_action(self.domain_actions[action], _roles(self.current.op))
        if allowed.get(lifted) != self.domain_actions[action]:
            raise ActionMismatch(f"{self.domain_actions[action]} is not offered under "
                                 f"{self.current.op}")  # fmt: skip
        self.inner.update(key, self.actions.index(lifted), reward, next_key, terminal=terminal)
        self.current.updated = (self.current.op, key, lifted)

    def greedy(self, key: Hashable) -> str:
        """The lifted action with the highest value in ``key`` (first on a tie)."""
        assert self.inner is not None
        return self.actions[int(np.argmax(self.inner._row(key)))]

    def state_dict(self) -> dict[str, Any]:
        inner = self.inner.state_dict() if self.inner is not None else None
        return {"actions": self.actions, "inner": inner}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.actions = tuple(state["actions"])
        self.n_actions = len(self.actions)
        self.inner = self.make(self.n_actions)
        self.inner.load_state_dict(state["inner"])

    @property
    def n_keys(self) -> int:
        return self.inner.n_keys if self.inner is not None else 0


class AgreementCheck:
    """Wraps a logger: every logged step must be the learner's last update, same names."""

    def __init__(
        self, inner: Any, current: Current, abstraction: Abstraction, hints: DomainHints
    ) -> None:
        self.inner = inner
        self.current = current
        self.abstraction = abstraction
        self.hints = hints
        self.checked = 0

    def log(self, record: Any) -> None:
        updated, self.current.updated = self.current.updated, None
        op = self.current.op
        if updated is None or op is None:
            raise ActionMismatch(f"step {record.t} was logged but not learned")
        logged = self.hints.lift_action(record.action, _roles(op))
        key = self.abstraction.abstract(record.state, op)
        if (record.operator, tuple(record.args)) != (op.name, tuple(op.args)) or updated[0] != op:
            raise ActionMismatch(f"the log has {record.operator}{record.args}, the learner {op}")
        if (key, logged) != updated[1:]:
            raise ActionMismatch(f"the learner updated {updated[1:]}, the log has {(key, logged)}")
        self.checked += 1
        self.inner.log(record)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


def learner(
    problem: Problem,
    made: Abstraction,
    logger: Any = None,
    learn_hints: DomainHints | None = None,
    make_agent: Callable[[int], QLearningAgent] | None = None,
) -> tuple[RePReLExecutor, AgentPool, Any]:
    """The executor, agent pool and logger of one training run of ``problem``.

    Without ``problem.lift_actions`` these are the plain ones. With it, the learner's
    actions are lifted (``learn_hints``, default the problem's) and ``logger``, if given, is
    wrapped in an ``AgreementCheck`` that lifts the log's actions with the problem's hints.
    ``make_agent`` (default: a plain Q-learner with the problem's alpha and gamma) makes the
    Q-learner of ``n`` actions; :mod:`reprel.legacy.dynabs.warm` passes a warm-started one.
    """
    domain = problem.domain

    def make(n: int) -> QLearningAgent:
        if make_agent is not None:
            return make_agent(n)
        return QLearningAgent(n, problem.alpha, problem.gamma)

    if not problem.lift_actions:
        pool = AgentPool(lambda: make(domain.n_actions))
        return RePReLExecutor(domain, problem.planner, made, pool, problem.executor), pool, logger
    current = Current()
    hints = learn_hints or problem.hints
    keys = LiftedKeys(made, current)
    pool = AgentPool(lambda: LiftedAgent(current, domain.actions, hints, make))
    executor = RePReLExecutor(domain, problem.planner, keys, pool, problem.executor)
    check = None if logger is None else AgreementCheck(logger, current, made, problem.hints)
    return executor, pool, check


def describe(problem: Problem) -> Mapping[str, Any]:
    """What a run record says about the learner's actions, its evaluations and, where the
    domain has a configuration (Box World's grid and colours), that configuration."""
    found: dict[str, Any] = {"learner_actions": "lifted" if problem.lift_actions else "domain",
                             "eval_episodes": problem.eval_episodes}  # fmt: skip
    cfg = getattr(problem.domain, "cfg", None)
    if dataclasses.is_dataclass(cfg) and not isinstance(cfg, type):
        found["domain_config"] = dataclasses.asdict(cfg)
    return found
