"""Exact solution of a subtask on a small domain, and what it says about an abstraction.

The solver lists every state the subtask can be in and computes the true value of every
action by value iteration: no learning and no sampling. It answers the question the sampling
verifier cannot: when an action's outcome is unpredictable from the key, could that action
ever be a best action? It values one operator in isolation; what the planner does after the
subtask ends is not part of the calculation.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np

from reprel.abstraction.abstraction import Abstraction
from reprel.core.domain import Action, Domain
from reprel.core.state import State
from reprel.execution.subtask import SubtaskSemantics, subtask_step
from reprel.logging.runlog import traced
from reprel.planning.operators import OperatorInstance, OperatorSpec

from .adapter import DomainAdapter, is_enumerable
from .counters import Counters
from .exceptions import touches_other
from .report import Counterexample
from .sources import is_deterministic

OPTIMALITY_TOLERANCE = 1e-6


@dataclass(frozen=True)
class GroundSolution:
    """Optimal action values of one operator instance over every reachable state.

    Attributes:
        op: The operator instance.
        states: Reachable states; ``in_scope[i]`` says whether the precondition holds.
        actions: Primitive actions, in the domain's order.
        q: Optimal values, shape (states, actions).
        next_index: Index of the next state, or -1 when the step ends the subtask.
        reward, terminated, failed, touches: Per (state, action): the subtask reward, whether
            it completed, whether it failed, and whether the step affected an object the
            operator is not about.
    """

    op: OperatorInstance
    states: tuple[State, ...]
    actions: tuple[Action, ...]
    q: np.ndarray[Any, np.dtype[np.float64]]
    next_index: np.ndarray[Any, np.dtype[np.int64]]
    reward: np.ndarray[Any, np.dtype[np.float64]]
    terminated: np.ndarray[Any, np.dtype[np.bool_]]
    failed: np.ndarray[Any, np.dtype[np.bool_]]
    touches: np.ndarray[Any, np.dtype[np.bool_]]
    in_scope: np.ndarray[Any, np.dtype[np.bool_]]

    def index(self, state: State) -> int:
        index = self._index.get(state)
        if index is None:
            raise KeyError("state is not among the solved states")
        return index

    @property
    def _index(self) -> dict[State, int]:
        cached: dict[State, int] | None = self.__dict__.get("_index_cache")
        if cached is None:
            cached = {s: i for i, s in enumerate(self.states)}
            object.__setattr__(self, "_index_cache", cached)
        return cached

    def v(self) -> np.ndarray[Any, np.dtype[np.float64]]:
        values: np.ndarray[Any, np.dtype[np.float64]] = self.q.max(axis=1)
        return values


@traced
def solve_subtask(
    domain: Domain,
    op: OperatorInstance,
    starts: Iterable[State],
    semantics: SubtaskSemantics,
    gamma: float,
    counters: Counters,
    tol: float = 1e-9,
    max_states: int = 2_000_000,
) -> GroundSolution:
    """Value iteration over every state reachable from ``starts`` under ``op``.

    A step that completes or fails the subtask, or ends the episode, is absorbing.

    Raises:
        ValueError: for a stochastic domain, a discount outside [0, 1), or more than
            ``max_states`` reachable states.
    """
    if not 0.0 <= gamma < 1.0:
        raise ValueError(f"the exact solver needs a discount in [0, 1), got {gamma}")
    states: list[State] = []
    index: dict[State, int] = {}

    def add(state: State) -> int:
        if state not in index:
            if len(states) >= max_states:
                raise ValueError(
                    f"the subtask {op} reaches more than {max_states} states; the exact "
                    "solver is for small problems only"
                )
            index[state] = len(states)
            states.append(state)
        return index[state]

    for state in starts:
        add(state)
    sample = [(s, domain.actions[i % domain.n_actions]) for i, s in enumerate(states[:200])]
    if not is_deterministic(domain, sample, counters):
        raise ValueError(
            f"domain {domain.name!r} is not deterministic; the exact solver cannot be used"
        )
    signature = domain.predicates
    rng = np.random.default_rng(0)
    rows_next: list[list[int]] = []
    rows_reward: list[list[float]] = []
    rows_term: list[list[bool]] = []
    rows_fail: list[list[bool]] = []
    rows_touch: list[list[bool]] = []
    i = 0
    while i < len(states):
        state = states[i]
        nxt, rew, term, fail, touch = [], [], [], [], []
        for action in domain.actions:
            out = subtask_step(domain, op, state, action, rng, semantics)
            counters.solve_steps += 1
            nxt.append(-1 if out.terminal else add(out.next_state))
            rew.append(out.reward)
            term.append(out.terminated)
            fail.append(out.failed)
            touch.append(touches_other(op, state, out.next_state))
        rows_next.append(nxt)
        rows_reward.append(rew)
        rows_term.append(term)
        rows_fail.append(fail)
        rows_touch.append(touch)
        i += 1
    next_index = np.array(rows_next, dtype=np.int64).reshape(len(states), domain.n_actions)
    reward = np.array(rows_reward, dtype=np.float64).reshape(len(states), domain.n_actions)
    q = _value_iteration(next_index, reward, gamma, tol)
    scope = np.array([op.precondition_holds(s, signature=signature) for s in states], dtype=bool)
    shape = (len(states), domain.n_actions)
    return GroundSolution(
        op=op,
        states=tuple(states),
        actions=domain.actions,
        q=q,
        next_index=next_index,
        reward=reward,
        terminated=np.array(rows_term, dtype=bool).reshape(shape),
        failed=np.array(rows_fail, dtype=bool).reshape(shape),
        touches=np.array(rows_touch, dtype=bool).reshape(shape),
        in_scope=scope,
    )


def _value_iteration(
    next_index: np.ndarray[Any, np.dtype[np.int64]],
    reward: np.ndarray[Any, np.dtype[np.float64]],
    gamma: float,
    tol: float,
) -> np.ndarray[Any, np.dtype[np.float64]]:
    continuing = next_index >= 0
    safe = np.where(continuing, next_index, 0)
    v = np.zeros(reward.shape[0], dtype=np.float64)
    q = reward.copy()
    for _ in range(1_000_000):
        q = reward + gamma * np.where(continuing, v[safe], 0.0)
        new_v = q.max(axis=1) if q.size else v
        if not q.size or float(np.max(np.abs(new_v - v))) < tol:
            break
        v = new_v
    return q


@dataclass(frozen=True)
class DominanceReport:
    """An abstraction compared with the exact solution of one operator instance.

    A *cell* is a (key, action) pair over the in-scope states; it is *violating* when its
    member states do not all have the same reward, ending and next key.

    Attributes:
        states: Reachable states.
        cells, violating_cells: Number of cells, and of violating ones.
        exception_pairs: (state, action) members of violating cells whose step affects
            another object.
        exception_pairs_optimal: Of those, in achievable states, the ones that are a best
            action. Zero means such steps never change what an optimal agent does.
        min_gap: Smallest amount by which a member of a violating cell loses to the best
            action, over achievable states (infinite when there is none).
        unachievable_states: In-scope states from which the subtask cannot be completed
            without a step that affects another object.
        aggregated_max_error: Largest gap between the value per key (uniform average over
            its states) and the true value, over non-violating cells.
        policy_optimal_on_achievable: Acting greedily on the per-key values is optimal in
            every achievable in-scope state.
    """

    states: int
    cells: int
    violating_cells: int
    exception_pairs: int
    exception_pairs_optimal: int
    min_gap: float
    unachievable_states: int
    aggregated_max_error: float
    policy_optimal_on_achievable: bool

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@traced
def dominance_report(
    solution: GroundSolution, abstraction: Abstraction, gamma: float
) -> DominanceReport:
    """Compare ``abstraction`` with the exact ``solution`` (see :class:`DominanceReport`)."""
    op = solution.op
    n_states, n_actions = solution.q.shape
    keys: list[Hashable] = [abstraction.abstract(s, op) for s in solution.states]
    key_ids: dict[Hashable, int] = {}
    key_of = np.array([key_ids.setdefault(k, len(key_ids)) for k in keys], dtype=np.int64)
    v = solution.v()
    achievable = _achievable(solution)
    cells: dict[tuple[int, int], set[tuple[float, bool, bool, int]]] = {}
    for s in range(n_states):
        if not solution.in_scope[s]:
            continue
        for a in range(n_actions):
            nxt = int(solution.next_index[s, a])
            outcome = (
                round(float(solution.reward[s, a]), 9),
                bool(solution.terminated[s, a]),
                bool(solution.failed[s, a]),
                -1 if nxt < 0 else int(key_of[nxt]),
            )
            cells.setdefault((int(key_of[s]), a), set()).add(outcome)
    violating = {cell for cell, outcomes in cells.items() if len(outcomes) > 1}
    exception_pairs = optimal = 0
    min_gap = float("inf")
    for s in range(n_states):
        if not solution.in_scope[s]:
            continue
        for a in range(n_actions):
            if (int(key_of[s]), a) not in violating:
                continue
            gap = float(v[s] - solution.q[s, a])
            if achievable[s]:
                min_gap = min(min_gap, gap)
            if solution.touches[s, a]:
                exception_pairs += 1
                if achievable[s] and gap <= OPTIMALITY_TOLERANCE:
                    optimal += 1
    q_agg = _aggregated(solution, key_of, len(key_ids), gamma)
    error = 0.0
    policy_ok = True
    greedy = q_agg.argmax(axis=1) if q_agg.size else np.zeros(0, dtype=np.int64)
    for s in range(n_states):
        if not solution.in_scope[s]:
            continue
        k = int(key_of[s])
        for a in range(n_actions):
            if (k, a) not in violating:
                error = max(error, abs(float(q_agg[k, a] - solution.q[s, a])))
        if achievable[s] and solution.q[s, int(greedy[k])] < v[s] - OPTIMALITY_TOLERANCE:
            policy_ok = False
    scope = solution.in_scope
    return DominanceReport(
        states=n_states,
        cells=len(cells),
        violating_cells=len(violating),
        exception_pairs=exception_pairs,
        exception_pairs_optimal=optimal,
        min_gap=min_gap,
        unachievable_states=int(np.sum(scope & ~achievable)),
        aggregated_max_error=error,
        policy_optimal_on_achievable=policy_ok,
    )


def _achievable(solution: GroundSolution) -> np.ndarray[Any, np.dtype[np.bool_]]:
    """States from which the subtask can be completed without touching another object."""
    clean = ~solution.touches
    ok: np.ndarray[Any, np.dtype[np.bool_]] = (solution.terminated & clean).any(axis=1)
    continuing = (solution.next_index >= 0) & clean
    safe = np.where(solution.next_index >= 0, solution.next_index, 0)
    while True:
        grown = ok | (continuing & ok[safe]).any(axis=1)
        if bool((grown == ok).all()):
            return ok
        ok = grown


def _aggregated(
    solution: GroundSolution,
    key_of: np.ndarray[Any, np.dtype[np.int64]],
    n_keys: int,
    gamma: float,
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Values of the MDP in which states with one key are merged with uniform weights."""
    n_actions = solution.q.shape[1]
    counts = np.bincount(key_of, minlength=n_keys).astype(np.float64)
    continuing = solution.next_index >= 0
    next_key = key_of[np.where(continuing, solution.next_index, 0)]
    q = np.zeros((n_keys, n_actions), dtype=np.float64)
    for _ in range(100_000):
        v = q.max(axis=1) if q.size else np.zeros(n_keys)
        target = solution.reward + gamma * np.where(continuing, v[next_key], 0.0)
        new_q = np.zeros_like(q)
        np.add.at(new_q, key_of, target)
        new_q /= np.maximum(counts, 1.0)[:, None]
        if not q.size or float(np.max(np.abs(new_q - q))) < 1e-9:
            return new_q
        q = new_q
    return q


class ExactSolutions:
    """Exact solutions per operator instance, computed on first use.

    Args:
        domain, adapter: The domain and an adapter that can enumerate its states.
        specs: The planner's operators.
        semantics: Subtask reward and termination.
        gamma: Discount, in [0, 1).
        counters: Receives the solver's simulator steps.
    """

    def __init__(
        self,
        domain: Domain,
        adapter: DomainAdapter,
        specs: Iterable[OperatorSpec],
        semantics: SubtaskSemantics,
        gamma: float,
        counters: Counters,
        max_states: int = 2_000_000,
    ) -> None:
        if not is_enumerable(adapter):
            raise ValueError(
                f"the adapter of domain {domain.name!r} cannot enumerate states, so there is "
                "no exact solution and the 'dominated' policy is not available"
            )
        self.domain = domain
        self.adapter = adapter
        self.semantics = semantics
        self.gamma = gamma
        self.counters = counters
        self.max_states = max_states
        self._solutions: dict[tuple[str, tuple[str, ...]], GroundSolution] = {}
        self._specs = {spec.name: spec for spec in specs}

    @traced
    def solution(self, op: OperatorInstance) -> GroundSolution:
        if op.key not in self._solutions:
            signature = self.domain.predicates
            listed = self.adapter.enumerate_states()  # type: ignore[attr-defined]
            starts = [s for s in listed if op.precondition_holds(s, signature=signature)]
            self._solutions[op.key] = solve_subtask(
                self.domain, op, starts, self.semantics, self.gamma, self.counters,
                max_states=self.max_states,
            )  # fmt: skip
        return self._solutions[op.key]

    def dominated(self, cx: Counterexample) -> bool:
        """True if the action of ``cx`` is strictly worse than the best on both sides."""
        solution = self.solution(self._specs[cx.operator].instantiate(cx.args))
        action = solution.actions.index(cx.action)
        v = solution.v()
        for state in (cx.state_a, cx.state_b):
            try:
                i = solution.index(state)
            except KeyError:
                return False
            if solution.q[i, action] >= v[i] - OPTIMALITY_TOLERANCE:
                return False
        return True
