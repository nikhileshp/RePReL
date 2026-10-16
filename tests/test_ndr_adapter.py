from pathlib import Path

import numpy as np
import pytest

from reprel.domains.taxi import TaxiConfig, TaxiDomain
from reprel.domains.taxi_planning import TAXI_OPERATORS, make_taxi_planner
from reprel.execution import ExplorationCollector
from reprel.logging import read_transitions
from reprel.structure import export_spec
from reprel.structure.external import ndr_adapter

pytestmark = pytest.mark.skipif(
    not ndr_adapter.available(), reason="tomsilver/ndr clone or pddlgym missing"
)


def test_reference_ndr_learner_finds_the_pickup_rule_on_wall_free_states(tmp_path: Path) -> None:
    # On full Taxi states PDDLGym's assignment search does not terminate (the static wall
    # atoms give the reference learner's nearby-object step dozens of free variables), so the
    # bridge hides `wall`. Movement then has no learnable rule for it (the taxi's new cell is a
    # fresh object every time, and its effects must be over referenced objects); pickup has.
    dom = TaxiDomain(TaxiConfig(num_passengers=1, layout="five", max_steps=100))
    log = tmp_path / "t.jsonl"
    ExplorationCollector(
        dom, make_taxi_planner(), max_operator_steps=50, branch_all_actions=True
    ).collect(np.random.default_rng(0), 4, log)
    result = ndr_adapter.learn_with_ndr(
        read_transitions(log), dom, TAXI_OPERATORS, exclude=("wall",)
    )
    spec = export_spec(result, "taxi", TAXI_OPERATORS, signature=dom.predicates)
    pickup = [s for s in spec.statements if s.operator == "pickup" and s.target.atom.pred == "in"]
    assert pickup and all(any(lit.atom.pred == "at" for lit in s.influences) for s in pickup)
    assert not spec.reward_parents  # the reference learner has no reward target
