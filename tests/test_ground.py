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

GAMMA = 0.9
FAIL = SubtaskSemantics(fail_on_precondition_break=True)


def switches_solution(dom: Switches | None = None) -> tuple[Switches, object]:
    dom = dom or Switches(n=2)
    op = TURN_ON.instantiate(("s1",))
    starts = [s for s in make_adapter(dom).enumerate_states() if op.precondition_holds(s)]  # type: ignore[attr-defined]
    return dom, solve_subtask(dom, op, starts, SubtaskSemantics(), GAMMA, Counters())


# ------------------------------------------------------------------ A7c: exact solver
def test_values_match_the_hand_computed_ones() -> None:
    dom, sol = switches_solution()
    objects = dom.reset(np.random.default_rng(0)).objects
    free = State(frozenset(), objects)
    locked = State(frozenset({Atom.parse("locked(s1)")}), objects)
    v = sol.v()  # type: ignore[attr-defined]
    assert v[sol.index(free)] == pytest.approx(-1.0 + 10.0, abs=1e-8)  # type: ignore[attr-defined]
    assert v[sol.index(locked)] == pytest.approx(-1.0 / (1 - GAMMA), abs=1e-6)  # type: ignore[attr-defined]
    flip = dom.actions.index("flip_s1")
    assert sol.q[sol.index(free), flip] == pytest.approx(9.0)  # type: ignore[attr-defined]


def test_solver_refuses_a_stochastic_domain() -> None:
    dom = Noisy(n=2)
    op = TURN_ON.instantiate(("s1",))
    starts = [dom.reset(np.random.default_rng(k)) for k in range(5)]
    with pytest.raises(ValueError, match="deterministic"):
        solve_subtask(dom, op, starts, SubtaskSemantics(), GAMMA, Counters())


def test_solver_stops_when_there_are_too_many_states() -> None:
    dom = Switches(n=3)
    op = TURN_ON.instantiate(("s1",))
    starts = [s for s in make_adapter(dom).enumerate_states() if op.precondition_holds(s)]  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match=r"more than 10 states"):
        solve_subtask(dom, op, starts, SubtaskSemantics(), GAMMA, Counters(), max_states=10)


def test_solver_steps_are_counted() -> None:
    dom = CountingSwitches(n=2)
    counters = Counters()
    op = TURN_ON.instantiate(("s1",))
    starts = [s for s in make_adapter(dom).enumerate_states() if op.precondition_holds(s)]  # type: ignore[attr-defined]
    solve_subtask(dom, op, starts, SubtaskSemantics(), GAMMA, counters)
    assert counters.solve_steps + counters.explore_steps == dom.calls > 0
    assert counters.simulator_steps == dom.calls


# ------------------------------------------------------------------ A7d: dominance report
def test_with_no_violating_cell_the_aggregated_values_are_exact() -> None:
    dom, sol = switches_solution()
    node_sets = build_node_sets(dom, SwitchesPlanner().operator_specs)
    abstraction = NodeAbstraction({"turn_on": frozenset({"locked(S)"})}, node_sets)
    report = dominance_report(sol, abstraction, GAMMA)  # type: ignore[arg-type]
    assert report.violating_cells == 0 and report.exception_pairs == 0
    assert report.aggregated_max_error < 1e-6 and report.policy_optimal_on_achievable
    assert report.unachievable_states > 0  # a locked switch can never be turned on


def grabber_case(**cfg: float) -> tuple[Grabber, ExactSolutions, NodeAbstraction]:
    dom = Grabber(n_items=2, distinct=True, **cfg)  # type: ignore[arg-type]
    planner = GrabberPlanner(terminal_reward=cfg.get("terminal", 10.0))
    node_sets = build_node_sets(dom, planner.operator_specs)
    solutions = ExactSolutions(
        dom, make_adapter(dom), planner.operator_specs, FAIL, GAMMA, Counters()
    )
    return dom, solutions, NodeAbstraction({"get": GRABBER_ROLE}, node_sets)


def test_wrong_object_action_that_always_loses_is_reported_as_never_optimal() -> None:
    _, solutions, abstraction = grabber_case()
    sol = solutions.solution(GET.instantiate(("i2",)))
    report = dominance_report(sol, abstraction, GAMMA)
    assert report.violating_cells > 0 and report.exception_pairs > 0
    assert report.exception_pairs_optimal == 0 and report.min_gap > 0
    assert report.policy_optimal_on_achievable


def test_wrong_object_action_that_pays_is_reported_as_optimal_somewhere() -> None:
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
    assert report.exception_pairs_optimal > 0 and not report.policy_optimal_on_achievable


def test_dominated_policy_leaves_harmless_exceptions_and_refines_on_harmful_ones() -> None:
    harmless_dom = Grabber(n_items=2, distinct=True)
    v = make_verifier(harmless_dom, pairs=320, semantics=FAIL)
    specs = v.planner.operator_specs
    solutions = ExactSolutions(harmless_dom, v.adapter, specs, FAIL, GAMMA, v.counters)
    policy = ExceptionPolicy("dominated", solutions.dominated)
    result = refine(v, GET, frozenset(), policy=policy)
    assert result.final == GRABBER_ROLE and result.residual

    paying = Grabber(n_items=2, distinct=True, grab_reward=50.0)
    planner = GrabberPlanner(terminal_reward=1.0)
    from reprel.verification.verifier import Verifier

    v2 = Verifier(paying, planner, make_adapter(paying),
                  build_node_sets(paying, planner.operator_specs), FAIL, pairs=320,
                  explore_episodes=60)  # fmt: skip
    solutions2 = ExactSolutions(
        paying, v2.adapter, planner.operator_specs, FAIL, GAMMA, v2.counters
    )
    result2 = refine(
        v2, planner.get, frozenset(), policy=ExceptionPolicy("dominated", solutions2.dominated)
    )
    assert "at(Q,Pos)" in result2.final


def test_exact_solutions_need_an_adapter_that_lists_states() -> None:
    class NoList:
        def is_valid(self, state: State) -> bool:
            return True

    with pytest.raises(ValueError, match="enumerate"):
        ExactSolutions(Switches(), NoList(), [TURN_ON], SubtaskSemantics(), GAMMA, Counters())  # type: ignore[arg-type]
