"""Pooled tables, the lifted graph and grow-shrink on small synthetic data."""

from __future__ import annotations

import numpy as np

from reprel.abstraction.nodes import build_node_sets
from reprel.largo.cmi import CISettings, conflicts, grow_shrink, joint_test, necessary
from reprel.largo.graph import LiftedGraph
from reprel.largo.table import Column, PooledTable, replay_step, scope_columns
from reprel.problems import make_problem


def _bit(i: int):  # type: ignore[no-untyped-def]
    return lambda s, b: s[i]


def _xor_table(n: int = 4_000, seed: int = 0) -> PooledTable:
    """Rows over three bits a, b, c; the outcome is a XOR b, c is noise."""
    cols = [Column(k, _bit(i), static=True) for i, k in enumerate("abc")]
    t = PooledTable("op", cols)
    rng = np.random.default_rng(seed)
    for _ in range(n):
        s = tuple(int(v) for v in rng.integers(0, 2, 3))
        t.add(s, {}, "go", 0.0, "completes" if s[0] ^ s[1] else "continues", s)
    return t


def test_pooling_three_groundings_gives_one_table() -> None:
    p = make_problem("taxi", passengers=3)
    nodes = build_node_sets(p.domain, p.planner.operator_specs)
    spec = {s.name: s for s in p.planner.operator_specs}["pickup"]
    table = PooledTable("pickup", scope_columns(nodes["pickup"]))
    rng = np.random.default_rng(0)
    state = p.domain.reset(rng)
    for who in ("p1", "p2", "p3"):
        op = spec.instantiate((who,))
        s = state
        for _ in range(5):
            s = replay_step(table, p.domain, op, s, "north", rng, p.executor.semantics)
    assert table.n == 15
    assert {b["P"] for b in table.bindings} == {"p1", "p2", "p3"}
    # The column is lifted: P's cell, whoever P is.
    assert "at(P,Location)" in table.column_names()


def test_added_column_is_computed_on_stored_rows() -> None:
    t = _xor_table(100)
    t.add_column(Column("a_xor_b", lambda s, b: s[0] ^ s[1], static=True, derived=True))
    assert t.now("a_xor_b").tolist() == [s[0] ^ s[1] for s in t.states]


def test_grow_shrink_alone_stops_short_on_xor_and_the_joint_test_says_so() -> None:
    """Chain rule: no single atom passes, so grow-shrink adds nothing; joint test fails."""
    t = _xor_table()
    g = LiftedGraph.from_edges([], default_prior=0.5)
    grow_shrink(t, g, "terminated", CISettings())
    assert g.pa("terminated") == set()
    assert not joint_test(t, [], "terminated", CISettings(), 1e-3, stochastic=False).passes
    assert conflicts(t, [], "terminated", CISettings())
    # Full conditioning still shows both atoms are necessary, and c is not.
    s = CISettings()
    assert necessary(t, g, "a", "terminated", s).passes
    assert necessary(t, g, "b", "terminated", s).passes
    assert not necessary(t, g, "c", "terminated", s).passes


def test_starting_from_the_right_graph_keeps_it_and_drops_noise() -> None:
    t = _xor_table()
    g = LiftedGraph.from_edges([("a", "terminated"), ("b", "terminated"), ("c", "terminated")])
    grow_shrink(t, g, "terminated", CISettings())
    assert g.pa("terminated") == {"a", "b"}
    assert joint_test(t, ["a", "b"], "terminated", CISettings(), 1e-3, stochastic=False).passes


def test_unroll_follows_next_value_parents() -> None:
    g = LiftedGraph.from_edges([("x", "reward"), ("y", "x"), ("action", "y"), ("w", "z")])
    assert g.kept() == {"x", "y"}
    assert g.targets() == ["reward", "terminated", "x", "y"]


def test_join_nodes_come_from_the_signature_alone() -> None:
    from reprel.largo.scope import join_columns

    p = make_problem("taxi", passengers=2)
    nodes = build_node_sets(p.domain, p.planner.operator_specs)
    names = {c.name for c in join_columns(nodes["pickup"])}
    assert len(names) == 9
    assert "exists Location. at(taxi,Location) & at(P,Location)" in names
    # "another passenger on the taxi's cell", generated without being named
    assert "exists Location. at(taxi,Location) & at(Q,Location)" in names
