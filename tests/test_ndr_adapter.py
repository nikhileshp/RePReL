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


def test_reference_ndr_learner_keeps_wall_in_move_rules(tmp_path: Path) -> None:
    dom = TaxiDomain(TaxiConfig(num_passengers=1, layout="five", max_steps=100))
    log = tmp_path / "t.jsonl"
    ExplorationCollector(
        dom, make_taxi_planner(), max_operator_steps=50, branch_all_actions=True
    ).collect(np.random.default_rng(0), 4, log)
    result = ndr_adapter.learn_with_ndr(read_transitions(log), dom, TAXI_OPERATORS)
    spec = export_spec(result, "taxi", TAXI_OPERATORS, signature=dom.predicates)
    move = [
        s
        for s in spec.statements
        if s.target.atom.pred == "at" and s.target.atom.args[0] == "taxi"
    ]
    assert move and any(any(lit.atom.pred == "wall" for lit in s.influences) for s in move)
    assert not spec.reward_parents  # the reference learner has no reward target
