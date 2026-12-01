"""Tests of the exact solver and of the dominance report built on it.

The sampling verifier can say that an action's outcome is unpredictable from the state key.
It cannot say whether that matters. On a problem small enough to list every state, the exact
solver computes the true value of every action, and the dominance report then answers: is
the unpredictable action ever a best action? If never, an optimal agent is not affected.
"""

import numpy as np
import pytest

from reprel.abstraction.node_abstraction import NodeAbstraction
from reprel.abstraction.nodes import build_node_sets
from reprel.core.atoms import Atom
from reprel.core.state import State
from reprel.execution.subtask import SubtaskSemantics
from reprel.verification.adapter import make_adapter
from reprel.verification.counters import Counters
from reprel.verification.exceptions import ExceptionPolicy
from reprel.verification.ground import ExactSolutions, dominance_report, solve_subtask
from reprel.verification.refine import refine
from tests.synthetic_domains import (
    GET,
    TURN_ON,
    CountingSwitches,
    Grabber,
    GrabberPlanner,
    Noisy,
    Switches,
    SwitchesPlanner,
)
from tests.verification_helpers import GRABBER_ROLE, make_verifier

# Discount used throughout; it must be below 1 for value iteration to converge.
GAMMA = 0.9
# Subtask semantics under which a step that breaks the operator's precondition (for example
# grabbing the wrong item) ends the subtask as failed, with a penalty.
FAIL = SubtaskSemantics(fail_on_precondition_break=True)


def switches_solution(dom: Switches | None = None) -> tuple[Switches, object]:
    """Exact solution of ``turn_on(s1)`` in Switches (two switches unless ``dom`` is given).

    The solution is returned as ``object``, which is why its uses below carry a
    ``type: ignore``.
    """
    dom = dom or Switches(n=2)
    op = TURN_ON.instantiate(("s1",))
    # start states: every legal state in which the operator can start (s1 is off)
    starts = [s for s in make_adapter(dom).enumerate_states() if op.precondition_holds(s)]  # type: ignore[attr-defined]
    return dom, solve_subtask(dom, op, starts, SubtaskSemantics(), GAMMA, Counters())


# ------------------------------------------------------------------ A7c: exact solver
def test_values_match_the_hand_computed_ones() -> None:
    """The solver's values equal those worked out by hand for two simple states."""
    dom, sol = switches_solution()
    objects = dom.reset(np.random.default_rng(0)).objects
    # two states: nothing is true (s1 is off and can be flipped), and s1 is off and locked
    free = State(frozenset(), objects)
    locked = State(frozenset({Atom.parse("locked(s1)")}), objects)
    v = sol.v()  # type: ignore[attr-defined]
    # free: one flip completes the subtask: step reward -1 plus terminal reward 10
    assert v[sol.index(free)] == pytest.approx(-1.0 + 10.0, abs=1e-8)  # type: ignore[attr-defined]
    # locked: the switch can never be turned on, so the agent pays -1 per step for ever, a
    # geometric series with sum -1 / (1 - gamma)
    assert v[sol.index(locked)] == pytest.approx(-1.0 / (1 - GAMMA), abs=1e-6)  # type: ignore[attr-defined]
    # the action value of flipping s1 in the free state is that same 9
    flip = dom.actions.index("flip_s1")
    assert sol.q[sol.index(free), flip] == pytest.approx(9.0)  # type: ignore[attr-defined]


def test_solver_refuses_a_stochastic_domain() -> None:
    """The solver stores one next state per action, so a random domain must be refused."""
    # in Noisy a flip works only half of the time
    dom = Noisy(n=2)
    op = TURN_ON.instantiate(("s1",))
    starts = [dom.reset(np.random.default_rng(k)) for k in range(5)]
    with pytest.raises(ValueError, match="deterministic"):
        solve_subtask(dom, op, starts, SubtaskSemantics(), GAMMA, Counters())


def test_solver_stops_when_there_are_too_many_states() -> None:
    """Past ``max_states`` the solver gives up with a clear error instead of filling memory."""
    # three switches with three boolean predicates each: far more than 10 states
    dom = Switches(n=3)
    op = TURN_ON.instantiate(("s1",))
    starts = [s for s in make_adapter(dom).enumerate_states() if op.precondition_holds(s)]  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match=r"more than 10 states"):
        solve_subtask(dom, op, starts, SubtaskSemantics(), GAMMA, Counters(), max_states=10)


def test_solver_steps_are_counted() -> None:
    """Every simulator step the solver takes is recorded in the cost counters.

    The cost of the exact check is reported next to that of the sampling verifier, so the
    count has to be complete.
    """
    # CountingSwitches counts the calls to step() itself, independently of the counters
    dom = CountingSwitches(n=2)
    counters = Counters()
    op = TURN_ON.instantiate(("s1",))
    starts = [s for s in make_adapter(dom).enumerate_states() if op.precondition_holds(s)]  # type: ignore[attr-defined]
    solve_subtask(dom, op, starts, SubtaskSemantics(), GAMMA, counters)
    # solve_steps are the solver's own steps; the determinism check before it books its
    # steps as explore_steps. Together they account for every call the domain saw.
    assert counters.solve_steps + counters.explore_steps == dom.calls > 0
    assert counters.simulator_steps == dom.calls


# ------------------------------------------------------------------ A7d: dominance report
def test_with_no_violating_cell_the_aggregated_values_are_exact() -> None:
    """For a correct abstraction, one value per key equals the true value of every state."""
    dom, sol = switches_solution()
    node_sets = build_node_sets(dom, SwitchesPlanner().operator_specs)
    # keeping locked(S) alone is enough here: on(S) is false wherever turn_on can start
    abstraction = NodeAbstraction({"turn_on": frozenset({"locked(S)"})}, node_sets)
    report = dominance_report(sol, abstraction, GAMMA)  # type: ignore[arg-type]
    # no (key, action) cell mixes different outcomes, hence no exception either
    assert report.violating_cells == 0 and report.exception_pairs == 0
    # the per-key values match the true values, and acting greedily on them is optimal
    assert report.aggregated_max_error < 1e-6 and report.policy_optimal_on_achievable
    assert report.unachievable_states > 0  # a locked switch can never be turned on


def grabber_case(**cfg: float) -> tuple[Grabber, ExactSolutions, NodeAbstraction]:
    """Grabber with two items on distinct positions, its lazy exact solver, and the
    abstraction of ``get`` that keeps only the hand's and the own item's position."""
    dom = Grabber(n_items=2, distinct=True, **cfg)  # type: ignore[arg-type]
    planner = GrabberPlanner(terminal_reward=cfg.get("terminal", 10.0))
    node_sets = build_node_sets(dom, planner.operator_specs)
    # solutions are computed per operator instance when first asked for
    solutions = ExactSolutions(
        dom, make_adapter(dom), planner.operator_specs, FAIL, GAMMA, Counters()
    )
    return dom, solutions, NodeAbstraction({"get": GRABBER_ROLE}, node_sets)


def test_wrong_object_action_that_always_loses_is_reported_as_never_optimal() -> None:
    """With default rewards, grabbing the wrong item is unpredictable but never worth doing."""
    _, solutions, abstraction = grabber_case()
    # get(i2): a grab takes i1 instead whenever i1 lies under the hand, and the key
    # (hand and i2 positions) does not say where i1 is
    sol = solutions.solution(GET.instantiate(("i2",)))
    report = dominance_report(sol, abstraction, GAMMA)
    # the abstraction does have unpredictable cells, and some are wrong-item grabs
    assert report.violating_cells > 0 and report.exception_pairs > 0
    # but none of those grabs is a best action, and unpredictable actions lose by a
    # positive margin (grabbing the wrong item fails the subtask and costs the penalty)
    assert report.exception_pairs_optimal == 0 and report.min_gap > 0
    # so the greedy policy on per-key values is still optimal
    assert report.policy_optimal_on_achievable


def test_wrong_object_action_that_pays_is_reported_as_optimal_somewhere() -> None:
    """The report does not always say "harmless": it follows the rewards.

    This is the control for the test above, with rewards chosen so that grabbing any item
    pays more than completing the subtask.
    """
    # a grab that takes something earns 50, while completing or failing get moves the
    # reward by only 1
    dom = Grabber(n_items=2, distinct=True, grab_reward=50.0)
    planner = GrabberPlanner(terminal_reward=1.0)
    node_sets = build_node_sets(dom, planner.operator_specs)
    solutions = ExactSolutions(
        dom, make_adapter(dom), planner.operator_specs, FAIL, GAMMA, Counters()
    )
    op = planner.get.instantiate(("i2",))
    report = dominance_report(
        solutions.solution(op), NodeAbstraction({"get": GRABBER_ROLE}, node_sets), GAMMA
    )
    # now a wrong-item grab is a best action somewhere, and the per-key policy, which
    # cannot see the other item, is no longer optimal
    assert report.exception_pairs_optimal > 0 and not report.policy_optimal_on_achievable


def test_dominated_policy_leaves_harmless_exceptions_and_refines_on_harmful_ones() -> None:
    """Under the ``dominated`` policy the ``refine`` loop adds the other-item node only when
    the exact solution says the wrong-item grab can be a best action."""
    # case 1, default rewards: the wrong-item grab always loses
    harmless_dom = Grabber(n_items=2, distinct=True)
    v = make_verifier(harmless_dom, pairs=320, semantics=FAIL)
    specs = v.planner.operator_specs
    # the solver shares the verifier's counters, so its steps appear in the run's cost
    solutions = ExactSolutions(harmless_dom, v.adapter, specs, FAIL, GAMMA, v.counters)
    policy = ExceptionPolicy("dominated", solutions.dominated)
    result = refine(v, GET, frozenset(), policy=policy)
    # the loop stops at the two role nodes and reports the exceptions as residual
    assert result.final == GRABBER_ROLE and result.residual

    # case 2, a paying grab: the same exceptions now matter
    paying = Grabber(n_items=2, distinct=True, grab_reward=50.0)
    planner = GrabberPlanner(terminal_reward=1.0)
    from reprel.verification.verifier import Verifier

    # built by hand because make_verifier always uses the planner's default terminal reward
    v2 = Verifier(paying, planner, make_adapter(paying),
                  build_node_sets(paying, planner.operator_specs), FAIL, pairs=320,
                  explore_episodes=60)  # fmt: skip
    solutions2 = ExactSolutions(
        paying, v2.adapter, planner.operator_specs, FAIL, GAMMA, v2.counters
    )
    result2 = refine(
        v2, planner.get, frozenset(), policy=ExceptionPolicy("dominated", solutions2.dominated)
    )
    # the loop acted on the exceptions and added the position of the other items
    assert "at(Q,Pos)" in result2.final


def test_exact_solutions_need_an_adapter_that_lists_states() -> None:
    """Without ``enumerate_states`` there is no exact solution, and the error says so."""

    class NoList:
        """An adapter that can judge states but cannot list them."""

        def is_valid(self, state: State) -> bool:
            """Accept every state; never called in this test."""
            return True

    # refused when the object is built, not at the first request for a solution
    with pytest.raises(ValueError, match="enumerate"):
        ExactSolutions(Switches(), NoList(), [TURN_ON], SubtaskSemantics(), GAMMA, Counters())  # type: ignore[arg-type]
