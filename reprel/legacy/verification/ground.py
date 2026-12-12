"""Exact solution of a subtask on a small domain, and what it says about an abstraction.

The solver lists every state the subtask can be in and computes the true value of every
action by value iteration: no learning and no sampling. It answers the question the sampling
verifier cannot: when an action's outcome is unpredictable from the key, could that action
ever be a best action? It values one operator in isolation; what the planner does after the
subtask ends is not part of the calculation.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass, field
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

# An action counts as "a best action" when its value is within this distance of the best
# value. It absorbs the rounding error left by value iteration (which stops at 1e-9) and
# is meant to be far below any real difference between the values of two actions.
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
        """Row of ``state`` in the arrays; ``KeyError`` if the solver never reached it."""
        # Look the state up in the cached state -> row table.
        index = self._index.get(state)
        # A state outside the solved set has no values; the caller decides what that means.
        if index is None:
            raise KeyError("state is not among the solved states")
        return index

    @property
    def _index(self) -> dict[State, int]:
        """State -> row table, built on first use and then reused."""
        # The dataclass is frozen and has no field for the table, so it is kept directly in
        # the instance ``__dict__`` under a private name.
        cached: dict[State, int] | None = self.__dict__.get("_index_cache")
        if cached is None:
            # First use: invert ``states``. ``object.__setattr__`` is the way to store an
            # attribute on a frozen dataclass.
            cached = {s: i for i, s in enumerate(self.states)}
            object.__setattr__(self, "_index_cache", cached)
        return cached

    def v(self) -> np.ndarray[Any, np.dtype[np.float64]]:
        """Optimal value of every state: the value of its best action."""
        # Maximum over the action axis; the annotated local keeps mypy's strict mode happy.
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
    # With a discount of 1 the values of a subtask that never ends would not be finite and
    # value iteration would not converge.
    if not 0.0 <= gamma < 1.0:
        raise ValueError(f"the exact solver needs a discount in [0, 1), got {gamma}")
    # The states found so far, in order of discovery, and the row number of each. The list
    # doubles as the queue of the breadth-first search below.
    states: list[State] = []
    index: dict[State, int] = {}

    def add(state: State) -> int:
        """Row of ``state``, registering it as a new state if it was not seen before."""
        if state not in index:
            # Refuse to continue past the limit: the arrays below hold one row per state
            # and the solver is meant for problems that can be listed in full.
            if len(states) >= max_states:
                raise ValueError(
                    f"the subtask {op} reaches more than {max_states} states; the exact "
                    "solver is for small problems only"
                )
            # A new state gets the next free row and joins the end of the queue.
            index[state] = len(states)
            states.append(state)
        return index[state]

    # Seed the search with the start states (normally all states where the precondition
    # of ``op`` holds).
    for state in starts:
        add(state)
    # The solver stores one next state per (state, action), which is only right for a
    # deterministic domain. Check this on up to 200 start states, cycling through the
    # actions so that every action is tried.
    sample = [(s, domain.actions[i % domain.n_actions]) for i, s in enumerate(states[:200])]
    if not is_deterministic(domain, sample, counters):
        raise ValueError(
            f"domain {domain.name!r} is not deterministic; the exact solver cannot be used"
        )
    # Predicate signature, needed to evaluate the operator's precondition.
    signature = domain.predicates
    # The domain is deterministic, so this generator never matters; ``subtask_step`` just
    # requires one.
    rng = np.random.default_rng(0)
    # One list per state (row), holding one entry per action, for each quantity that
    # ``GroundSolution`` stores. They are turned into arrays once the search is over.
    rows_next: list[list[int]] = []
    rows_reward: list[list[float]] = []
    rows_term: list[list[bool]] = []
    rows_fail: list[list[bool]] = []
    rows_touch: list[list[bool]] = []
    # Breadth-first search. A ``while`` with an explicit counter is used because ``states``
    # grows inside the loop, each time ``add`` meets a new next state.
    i = 0
    while i < len(states):
        state = states[i]
        # The entries of this state's row, one per action.
        nxt, rew, term, fail, touch = [], [], [], [], []
        for action in domain.actions:
            # One simulator step of the subtask, with the subtask's own reward and ending.
            out = subtask_step(domain, op, state, action, rng, semantics)
            counters.solve_steps += 1
            # A step that ends the subtask (completed, failed or episode over) has no next
            # state as far as the subtask is concerned: -1 marks it as absorbing. Otherwise
            # the next state is registered, which may extend the queue.
            nxt.append(-1 if out.terminal else add(out.next_state))
            # Reward and the two kinds of ending, as the subtask sees them.
            rew.append(out.reward)
            term.append(out.terminated)
            fail.append(out.failed)
            # Did the step change a fact about an object the operator is not about (for
            # example pick up the wrong passenger)? Such steps are the "exception" steps.
            touch.append(touches_other(op, state, out.next_state))
        # Store the finished row of each quantity.
        rows_next.append(nxt)
        rows_reward.append(rew)
        rows_term.append(term)
        # Likewise the failure flags and the touches-another-object flags.
        rows_fail.append(fail)
        rows_touch.append(touch)
        i += 1
    # Turn the transition table and the rewards into arrays. The explicit reshape keeps the
    # shape (states, actions) even when there are no states at all.
    next_index = np.array(rows_next, dtype=np.int64).reshape(len(states), domain.n_actions)
    reward = np.array(rows_reward, dtype=np.float64).reshape(len(states), domain.n_actions)
    # The true optimal action values of the subtask.
    q = _value_iteration(next_index, reward, gamma, tol)
    # A state is "in scope" when the operator's precondition holds there, i.e. the planner
    # could start the operator in it. States only passed through need not be in scope.
    scope = np.array([op.precondition_holds(s, signature=signature) for s in states], dtype=bool)
    shape = (len(states), domain.n_actions)
    # Pack everything into the immutable result, converting the flag lists to arrays.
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
    """Optimal Q-values of a deterministic MDP given as a next-state table and rewards.

    ``next_index[s, a]`` is the row of the next state, or -1 when the step is absorbing.
    """
    # True where the step leads to another state rather than ending the subtask.
    continuing = next_index >= 0
    # ``v[next_index]`` would misread -1 as "the last row". Replace -1 by row 0, a valid
    # index; the value read there is discarded by the ``np.where`` in the update below.
    safe = np.where(continuing, next_index, 0)
    # Start from value 0 everywhere. The initial ``q`` is only returned if the loop below
    # never assigns it, which cannot happen; it gives ``q`` its type and shape.
    v = np.zeros(reward.shape[0], dtype=np.float64)
    q = reward.copy()
    # The bound on the number of sweeps is only a guard; with gamma < 1 the loop stops by
    # the tolerance test long before.
    for _ in range(1_000_000):
        # Bellman optimality update: reward now, plus the discounted value of the next
        # state, or nothing when the step is absorbing.
        q = reward + gamma * np.where(continuing, v[safe], 0.0)
        # New state values. An empty problem (no states) has nothing to maximise over.
        new_v = q.max(axis=1) if q.size else v
        # Stop when no state value moved by more than ``tol`` (or there is no state).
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
        violating_cells_reachable: Violating cells when every reachable state is counted,
            including states outside the operator's precondition. Larger than
            ``violating_cells`` exactly when the subtask can run on outside its scope.
        exception_pairs: (state, action) members of violating cells whose step affects
            another object.
        exception_pairs_optimal: Of those, in achievable states, the ones that are a best
            action. Zero means such steps never change what an optimal agent does in a
            state from which the subtask can be completed. It says nothing about states
            where it cannot (see ``exception_pairs_best_anywhere``).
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
    violating_cells_reachable: int
    exception_pairs: int
    exception_pairs_optimal: int
    min_gap: float
    unachievable_states: int
    aggregated_max_error: float
    policy_optimal_on_achievable: bool
    # Exception pairs that are a best action in their own state, achievable or not. A tie
    # state is such a case: the wrong grab fails, yet nothing better exists there.
    exception_pairs_best_anywhere: int = 0
    # Label -> (exception pairs, of which optimal in an achievable state, of which a best
    # action in their own state), when the domain supplies a labelling.
    by_kind: Mapping[str, tuple[int, int, int]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """The fields as a plain dictionary, for writing to JSON."""
        # Numbers and booleans are copied as they are; the per-label counts become lists.
        data = dict(self.__dict__)
        data["by_kind"] = {label: list(counts) for label, counts in self.by_kind.items()}
        return data


@traced
def dominance_report(
    solution: GroundSolution,
    abstraction: Abstraction,
    gamma: float,
    kind: Callable[[OperatorInstance, State], str] | None = None,
) -> DominanceReport:
    """Compare ``abstraction`` with the exact ``solution`` (see :class:`DominanceReport`)."""
    op = solution.op
    n_states, n_actions = solution.q.shape
    # The key the abstraction gives to every solved state.
    keys: list[Hashable] = [abstraction.abstract(s, op) for s in solution.states]
    # Number the distinct keys 0, 1, 2, ... in order of first appearance, so that keys can
    # index arrays; ``key_of[s]`` is the key number of state ``s``.
    key_ids: dict[Hashable, int] = {}
    key_of = np.array([key_ids.setdefault(k, len(key_ids)) for k in keys], dtype=np.int64)
    # True optimal state values, and the states from which the subtask can be completed
    # without ever touching another object.
    v = solution.v()
    achievable = _achievable(solution)
    # Part 1: find the violating cells. For every (key, action) cell, collect the set of
    # distinct outcomes its member states produce. This is the verifier's test done on all
    # states instead of on sampled pairs.
    cells: dict[tuple[int, int], set[tuple[float, bool, bool, int]]] = {}
    # The same over every reachable state, in scope or not. Without failure termination a
    # subtask runs on after its precondition has broken, and its learner acts there too.
    cells_reachable: dict[tuple[int, int], set[tuple[float, bool, bool, int]]] = {}
    for s in range(n_states):
        for a in range(n_actions):
            nxt = int(solution.next_index[s, a])
            # What the agent can observe of the step: reward (rounded so that float noise
            # does not make equal rewards look different), the two endings, and the key of
            # the next state (-1 when the step is absorbing).
            outcome = (
                round(float(solution.reward[s, a]), 9),
                bool(solution.terminated[s, a]),
                bool(solution.failed[s, a]),
                -1 if nxt < 0 else int(key_of[nxt]),
            )
            # File the outcome under the state's (key, action) cell: always in the count
            # over reachable states, and in the main count only for states where the
            # operator can be started (as in the sampling verifier).
            cells_reachable.setdefault((int(key_of[s]), a), set()).add(outcome)
            if solution.in_scope[s]:
                cells.setdefault((int(key_of[s]), a), set()).add(outcome)
    # A cell with more than one outcome is unpredictable from the key: a violation.
    violating = {cell for cell, outcomes in cells.items() if len(outcomes) > 1}
    violating_reachable = sum(len(outcomes) > 1 for outcomes in cells_reachable.values())
    # Part 2: ask whether the unpredictable actions could ever be chosen by an optimal
    # agent. Counters for the report, and the smallest loss seen so far.
    exception_pairs = optimal = best_anywhere = 0
    by_kind: dict[str, tuple[int, int, int]] = {}
    min_gap = float("inf")
    for s in range(n_states):
        # Again in-scope states only.
        if not solution.in_scope[s]:
            continue
        for a in range(n_actions):
            # Only members of violating cells are of interest here.
            if (int(key_of[s]), a) not in violating:
                continue
            # How much worse this action is than the best action in this state (0 = best).
            gap = float(v[s] - solution.q[s, a])
            # The smallest gap is taken over achievable states only: in an unachievable
            # state every way forward touches another object, so nothing can be concluded.
            if achievable[s]:
                min_gap = min(min_gap, gap)
            # Members whose step affects another object are the exception pairs; among
            # them, count those that are a best action in an achievable state. If that
            # count is zero, exceptions never matter to an optimal agent.
            if solution.touches[s, a]:
                exception_pairs += 1
                best_here = gap <= OPTIMALITY_TOLERANCE
                best = bool(achievable[s]) and best_here
                if best:
                    optimal += 1
                if best_here:
                    best_anywhere += 1
                # With a labelling from the domain, keep the same two counts per label.
                if kind is not None:
                    label = kind(op, solution.states[s])
                    count, count_best, count_here = by_kind.get(label, (0, 0, 0))
                    by_kind[label] = (
                        count + 1,
                        count_best + int(best),
                        count_here + int(best_here),
                    )
    # Part 3: what would an agent learn with one table entry per key? Solve the MDP in
    # which all states of a key are merged, then compare it with the true values.
    q_agg = _aggregated(solution, key_of, len(key_ids), gamma)
    error = 0.0
    policy_ok = True
    # The action the per-key table would choose for each key (empty if there are no keys).
    greedy = q_agg.argmax(axis=1) if q_agg.size else np.zeros(0, dtype=np.int64)
    for s in range(n_states):
        # In-scope states only; ``k`` is the key number of the state.
        if not solution.in_scope[s]:
            continue
        k = int(key_of[s])
        # Value error of the per-key table, measured on the predictable cells only: on a
        # violating cell the member states have different true values by construction.
        for a in range(n_actions):
            if (k, a) not in violating:
                error = max(error, abs(float(q_agg[k, a] - solution.q[s, a])))
        # The per-key greedy action must be a truly best action in every achievable state;
        # one state where it is not makes the abstraction's policy suboptimal.
        if achievable[s] and solution.q[s, int(greedy[k])] < v[s] - OPTIMALITY_TOLERANCE:
            policy_ok = False
    scope = solution.in_scope
    # Collect the numbers. Unachievable states are counted among in-scope states only.
    return DominanceReport(
        states=n_states,
        cells=len(cells),
        violating_cells=len(violating),
        violating_cells_reachable=violating_reachable,
        exception_pairs=exception_pairs,
        exception_pairs_optimal=optimal,
        min_gap=min_gap,
        unachievable_states=int(np.sum(scope & ~achievable)),
        aggregated_max_error=error,
        policy_optimal_on_achievable=policy_ok,
        exception_pairs_best_anywhere=best_anywhere,
        by_kind=by_kind,
    )


def _achievable(solution: GroundSolution) -> np.ndarray[Any, np.dtype[np.bool_]]:
    """States from which the subtask can be completed without touching another object."""
    # (state, action) steps that leave every other object alone.
    clean = ~solution.touches
    # Base case: states with a clean action that completes the subtask in one step.
    ok: np.ndarray[Any, np.dtype[np.bool_]] = (solution.terminated & clean).any(axis=1)
    # Clean steps that lead to another state, and a next-state table in which the -1 of an
    # absorbing step is replaced by row 0 so that it can be used as an index (the entries
    # concerned are masked out by ``continuing``).
    continuing = (solution.next_index >= 0) & clean
    safe = np.where(solution.next_index >= 0, solution.next_index, 0)
    # Backward reachability: a state is achievable if some clean step leads to an
    # achievable state. Repeat until the set stops growing.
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
    # Number of states that share each key, as floats for the division below.
    counts = np.bincount(key_of, minlength=n_keys).astype(np.float64)
    # Where a step continues, and the key of the state it leads to. For absorbing steps
    # the -1 is replaced by row 0 to stay a valid index; that value is masked out later.
    continuing = solution.next_index >= 0
    next_key = key_of[np.where(continuing, solution.next_index, 0)]
    # One Q-value per (key, action), started at 0. This is the table a tabular learner
    # would hold if it visited the states of a key equally often.
    q = np.zeros((n_keys, n_actions), dtype=np.float64)
    # Value iteration on the merged MDP; the sweep limit is only a guard.
    for _ in range(100_000):
        # Value of each key under the current table (nothing to maximise if no keys).
        v = q.max(axis=1) if q.size else np.zeros(n_keys)
        # Bellman target of every ground (state, action): its own reward plus the
        # discounted value of the key it lands in.
        target = solution.reward + gamma * np.where(continuing, v[next_key], 0.0)
        # Average the targets over the states of each key: ``np.add.at`` sums the rows of
        # ``target`` into the row of their key (it handles repeated keys, which plain
        # fancy-index assignment does not), then divide by the number of states. The
        # ``maximum`` guards against a division by zero for a key with no state.
        new_q = np.zeros_like(q)
        np.add.at(new_q, key_of, target)
        new_q /= np.maximum(counts, 1.0)[:, None]
        # Converged (or nothing to compute): return the table.
        if not q.size or float(np.max(np.abs(new_q - q))) < 1e-9:
            return new_q
        q = new_q
    # Reached only if the sweep limit was hit before convergence.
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
        """Store the inputs; nothing is solved until ``solution`` is first called."""
        # The solver needs the full list of states. Fail at construction, with a message
        # that names the consequence, rather than at the first use.
        if not is_enumerable(adapter):
            raise ValueError(
                f"the adapter of domain {domain.name!r} cannot enumerate states, so there is "
                "no exact solution and the 'dominated' policy is not available"
            )
        # Everything ``solve_subtask`` will need later.
        self.domain = domain
        self.adapter = adapter
        self.semantics = semantics
        # Discount, the cost counters the solver reports to, and the state limit.
        self.gamma = gamma
        self.counters = counters
        self.max_states = max_states
        # Cache of solutions, keyed by (operator name, arguments): solving is expensive and
        # the same instance is asked about for every counterexample.
        self._solutions: dict[tuple[str, tuple[str, ...]], GroundSolution] = {}
        # Operator name -> spec, to rebuild an instance from a counterexample's text fields.
        self._specs = {spec.name: spec for spec in specs}

    @traced
    def solution(self, op: OperatorInstance) -> GroundSolution:
        """The exact solution for ``op``, solved on the first request and cached."""
        if op.key not in self._solutions:
            signature = self.domain.predicates
            # List every state of the domain. ``enumerate_states`` exists because the
            # constructor checked ``is_enumerable``; the type checker cannot see that.
            listed = self.adapter.enumerate_states()  # type: ignore[attr-defined]
            # The subtask can only start where its precondition holds; the solver then
            # follows every action from there to find the rest.
            starts = [s for s in listed if op.precondition_holds(s, signature=signature)]
            # Solve once and remember the result under the instance's key.
            self._solutions[op.key] = solve_subtask(
                self.domain, op, starts, self.semantics, self.gamma, self.counters,
                max_states=self.max_states,
            )  # fmt: skip
        return self._solutions[op.key]

    def dominated(self, cx: Counterexample) -> bool:
        """True if the action of ``cx`` is strictly worse than the best on both sides."""
        # Exact solution of the operator instance the counterexample belongs to.
        solution = self.solution(self._specs[cx.operator].instantiate(cx.args))
        # Column of the counterexample's action, and the best value of every state.
        action = solution.actions.index(cx.action)
        v = solution.v()
        # The action must lose in both states of the pair: if it is a best action in
        # either one, an optimal agent may take it and the unpredictable outcome matters.
        for state in (cx.state_a, cx.state_b):
            # A state the solver never reached has no known values. Answer "not dominated"
            # then, the cautious side: the loop will act on the counterexample.
            try:
                i = solution.index(state)
            except KeyError:
                return False
            # Within the tolerance of the best value means the action is (one of) the best.
            if solution.q[i, action] >= v[i] - OPTIMALITY_TOLERANCE:
                return False
        return True
