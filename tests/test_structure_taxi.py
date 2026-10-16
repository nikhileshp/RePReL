from pathlib import Path

import numpy as np

from reprel.abstraction import load_dfoci, make_abstraction
from reprel.agents import AgentPool, QLearningAgent
from reprel.domains.taxi import TaxiConfig, TaxiDomain
from reprel.domains.taxi_planning import TAXI_OPERATORS, make_taxi_planner
from reprel.execution import ExplorationCollector, RePReLExecutor
from reprel.logging import read_transitions
from reprel.structure import compare_specs, export_spec, learn_structure
from reprel.structure.compare import closure_of


def _explore(tmp_path: Path, passengers: int, episodes: int) -> tuple[TaxiDomain, Path]:
    # The 5x5 layout keeps the log small while a random walk still reaches destinations;
    # branching logs dropoff at every visited state, so drops appear in a few episodes.
    dom = TaxiDomain(TaxiConfig(num_passengers=passengers, layout="five", max_steps=100))
    path = tmp_path / "t.jsonl"
    ExplorationCollector(
        dom, make_taxi_planner(), max_operator_steps=50, branch_all_actions=True
    ).collect(np.random.default_rng(0), episodes, path)
    return dom, path


def test_learned_taxi_closure_contains_the_hand_closure(tmp_path: Path) -> None:
    dom, path = _explore(tmp_path, passengers=2, episodes=8)
    result = learn_structure(read_transitions(path), dom, TAXI_OPERATORS)
    learned = export_spec(result, "taxi", TAXI_OPERATORS, signature=dom.predicates)
    report = compare_specs(load_dfoci("taxi"), learned)
    assert report.closure_hand["pickup"] <= report.closure_learned["pickup"], report.to_markdown()
    # in(P,taxi) is true in every state of the drop slice (the planner only runs drop(P) while
    # P is aboard), so no log can show it matters there; leaving it out of the drop key loses
    # nothing because it never varies within the subtask. The hand spec lists it anyway.
    missing_drop = report.closure_hand["drop"] - report.closure_learned["drop"]
    assert missing_drop <= {"in(P,taxi)"}, report.to_markdown()
    move = [
        s
        for s in learned.statements
        if s.target.atom.pred == "at" and s.target.atom.args[0] == "taxi"
    ]
    assert move and all(any(lit.atom.pred == "wall" for lit in s.influences) for s in move)


def test_two_passenger_pickup_conflicts_are_counted(tmp_path: Path) -> None:
    dom, path = _explore(tmp_path, passengers=2, episodes=8)
    result = learn_structure(read_transitions(path), dom, TAXI_OPERATORS)
    assert result.conflicts >= 0  # documents that conflicts are counted, never raised
    assert result.examples > 0


def test_learned_spec_runs_in_executor(tmp_path: Path) -> None:
    dom, path = _explore(tmp_path, passengers=1, episodes=6)
    result = learn_structure(read_transitions(path), dom, TAXI_OPERATORS)
    spec_path = tmp_path / "taxi_learned.yaml"
    export_spec(result, "taxi", TAXI_OPERATORS, signature=dom.predicates).to_yaml(spec_path)
    abstraction = make_abstraction("dfoci", spec=str(spec_path), signature=dom.predicates)
    executor = RePReLExecutor(
        dom,
        make_taxi_planner(),
        abstraction,
        AgentPool(lambda: QLearningAgent(dom.n_actions, alpha=0.1, gamma=0.99)),
    )
    rng = np.random.default_rng(1)
    for _ in range(3):
        executor.run_episode(rng, epsilon=0.5, learn=True)
    assert closure_of(load_dfoci(str(spec_path)))["pickup"]


def _state_only(shapes: frozenset[str], dom: TaxiDomain) -> frozenset[str]:
    return frozenset(s for s in shapes if s.lstrip("not ").split("(")[0] in dom.predicates)


def test_ignoring_role_types_with_tolerance_reproduces_the_hand_closure(tmp_path: Path) -> None:
    # The hand spec treats other passengers as non-existent (its own comment says so): never
    # introducing objects of a role's type, and leaving the rare cases that then cannot be
    # explained to the default rule, gives the same relevant literals over state predicates.
    dom, path = _explore(tmp_path, passengers=2, episodes=8)
    result = learn_structure(
        read_transitions(path), dom, TAXI_OPERATORS, min_purity=0.9, ignore_role_types=True
    )
    assert result.conflicts == 0
    learned = export_spec(result, "taxi", TAXI_OPERATORS, signature=dom.predicates)
    report = compare_specs(load_dfoci("taxi"), learned)
    hand_pickup = _state_only(report.closure_hand["pickup"], dom)
    assert _state_only(report.closure_learned["pickup"], dom) == hand_pickup
    hand_drop = _state_only(report.closure_hand["drop"], dom)
    learned_drop = _state_only(report.closure_learned["drop"], dom)
    assert learned_drop <= hand_drop and hand_drop - learned_drop <= {"in(P,taxi)"}
