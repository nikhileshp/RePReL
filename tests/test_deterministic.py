"""Deterministic mode: singleton counterexamples add, unsupported edges go, no threshold."""

from __future__ import annotations

import numpy as np

from reprel.largo.deterministic import (
    DeterministicSettings,
    counterexamples,
    derived_tie,
    no_counterexample_left,
    refine_target,
)
from reprel.largo.graph import LiftedGraph
from reprel.largo.table import Column, PooledTable


class _S:
    """A fake state: three bits; ``atoms`` and ``types`` for the out-of-scope code."""

    def __init__(self, bits: tuple[int, ...]) -> None:
        self.bits = bits
        self.atoms = frozenset()

    def types(self) -> dict[str, str]:
        return {}

    def __getitem__(self, i: int) -> int:
        return self.bits[i]


def _bit(i: int):  # type: ignore[no-untyped-def]
    return lambda s, b: s[i]


def _table(rule, n: int = 400, seed: int = 0, derived: bool = False) -> PooledTable:  # type: ignore[no-untyped-def]
    cols = [Column(k, _bit(i), static=True) for i, k in enumerate("abc")]
    if derived:
        cols.append(
            Column("a_and_b", lambda s, b: s[0] & s[1], static=True, derived=True, bases=("a", "b"))
        )
    t = PooledTable("op", cols)
    rng = np.random.default_rng(seed)
    for _ in range(n):
        s = _S(tuple(int(v) for v in rng.integers(0, 2, 3)))
        t.add(s, {}, "go", 0.0, "completes" if rule(s) else "continues", s)  # type: ignore[arg-type]
    return t


def test_singleton_adds_the_parent_and_nothing_else() -> None:
    t = _table(lambda s: s[0])
    g = LiftedGraph.from_edges([])
    report = refine_target(t, g, "terminated", DeterministicSettings(cmi_fallback=False))
    assert g.pa("terminated") == {"a"}
    assert report.added == [("a", "singleton")]


def test_and_is_found_one_singleton_at_a_time() -> None:
    t = _table(lambda s: s[0] & s[1])
    g = LiftedGraph.from_edges([])
    refine_target(t, g, "terminated", DeterministicSettings(cmi_fallback=False))
    assert g.pa("terminated") == {"a", "b"}
    assert no_counterexample_left(t, g)


def test_unsupported_edge_is_removed() -> None:
    t = _table(lambda s: s[0])
    g = LiftedGraph.from_edges([("a", "terminated"), ("c", "terminated")])
    report = refine_target(t, g, "terminated", DeterministicSettings())
    assert g.pa("terminated") == {"a"}
    assert "c" in report.removed


def test_derived_node_wins_a_tie_with_its_own_bases() -> None:
    t = _table(lambda s: s[0] & s[1], derived=True)
    assert derived_tie(t, frozenset({"a", "a_and_b"})) == "a_and_b"
    assert derived_tie(t, frozenset({"c", "a_and_b"})) is None
    g = LiftedGraph.from_edges([])
    refine_target(t, g, "terminated", DeterministicSettings(cmi_fallback=False))
    assert "a_and_b" in g.pa("terminated")
    assert no_counterexample_left(t, g)


def test_rows_equal_on_scope_with_different_outcome_are_unexplained() -> None:
    t = _table(lambda s: 0)
    t.add(_S((0, 0, 0)), {}, "go", 0.0, "completes", _S((0, 0, 0)))  # type: ignore[arg-type]
    cx = counterexamples(t, LiftedGraph.from_edges([]), "terminated", DeterministicSettings())
    assert cx.unexplained >= 1
    assert all(n < DeterministicSettings().min_support for n in cx.singletons.values())
