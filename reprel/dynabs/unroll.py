"""Unrolling: from a DBN to the variables kept in the abstract state.

This is the only unrolling in the new code. It is ``DBN.kept`` with no depth limit: the
closure runs until nothing is added.
"""

from __future__ import annotations

from reprel.abstraction.dbn import DBN
from reprel.abstraction.node_abstraction import NodeAbstraction

from .model import ModelSet


def unroll(dbn: DBN) -> frozenset[str]:
    """Names of the variables the DBN keeps: the closure from reward and termination."""
    return dbn.kept()


def abstraction(model_set: ModelSet) -> NodeAbstraction:
    """The abstraction the learner uses: for every operator, the unrolled variables."""
    kept = {operator: unroll(dbn) for operator, dbn in model_set.dbns.items()}
    node_sets = {operator: dbn.nodes for operator, dbn in model_set.dbns.items()}
    return NodeAbstraction(kept, node_sets)
