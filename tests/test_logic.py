"""The formula language of ``reprel.rddl.logic``: evaluation, printing and bracket check."""

import pytest

from reprel.rddl import logic_library as lib
from reprel.rddl.logic import World, compiled, show


def _world() -> World:
    w = World((2, 2), {"key": [(0, 3)], "box": [(2, 1)]}, {"P": "key"})
    w.vec = {"N": (-1, 0), "S": (1, 0), "W": (0, -1), "E": (0, 1)}
    w.test["open"] = lambda c: c != (1, 2)
    return w


@pytest.mark.parametrize(("formula", "value"), [
    ("toward(N, P)", True), ("toward(S, P)", False), ("gap2(N, P)", True), ("gap2(E, P)", False),
    ("beside(box)", True), ("aligned(P)", False),
    ("exists(d, vertical(d) & toward(d, P) & open(go(1, d)))", False),
    ("atleast(3, d, open(go(1, d)))", True), ("atleast(4, d, open(go(1, d)))", False),
])
def test_formula(formula: str, value: bool) -> None:
    assert compiled(formula)(_world()) is value


def test_brackets_are_required() -> None:
    with pytest.raises(ValueError, match="brackets"):
        compiled("act(pickup) & arg == P")


def test_every_formula_compiles_and_prints() -> None:
    for table in (lib.FEATURES, lib.ACTIONS):
        for _, _, formulas in table.values():
            for f in formulas:
                compiled(f)
                assert show(f)
