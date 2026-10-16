from pathlib import Path

from reprel.abstraction.dfoci import DFOCISpec
from reprel.core.atoms import Atom, Literal
from reprel.planning.operators import OperatorSpec
from reprel.structure.export import canonical, export_spec
from reprel.structure.rules import Context, Rule
from tests.test_learn import GET, learn


def test_canonical_renumbers_existentials_per_type_but_not_roles() -> None:
    ctx = Context("get", Atom("move", ("Dir1",)))
    rule = Rule(
        ctx,
        (
            Literal(Atom("wall", ("Cell7", "Dir1"))),
            Literal(Atom("at", ("a", "Cell7"))),
            Literal(Atom("at", ("K", "Cell3"))),
        ),
        frozenset(),
    )
    canon = canonical(rule)
    assert {str(lit) for lit in canon.preconditions} == {
        "at(K,Cell1)",
        "at(a,Cell2)",
        "wall(Cell2,Dir1)",
    }
    assert canonical(canon) == canon


def test_export_writes_statements_reward_and_termination_parents(tmp_path: Path) -> None:
    spec = export_spec(learn(), "chain", [GET], learned_from={"log": "x.jsonl", "episodes": 1})
    assert spec.source == "learned" and spec.domain == "chain"
    assert spec.learned_from == {"log": "x.jsonl", "episodes": 1}
    move = [s for s in spec.statements if str(s.target).startswith("at(a,")]
    assert move and all(s.operator is None for s in move)  # role-free, single operator
    assert any("wall(Cell1,Dir1)" in map(str, s.influences) for s in move)
    assert all(Literal(Atom("move", ("Dir1",))) in s.influences for s in move)
    hold = [s for s in spec.statements if str(s.target) == "hold(K)"]
    assert hold and hold[0].operator == "get" and hold[0].operator_args == ("K",)
    assert spec.operators["get"].termination_parents == (Literal(Atom("hold", ("K",))),)
    assert Literal(Atom("pick", ())) in spec.operators["get"].reward_parents
    assert spec.types["K"] == "key"
    assert spec.types["Cell1"] == "cell" and spec.types["Dir1"] == "dir"
    path = tmp_path / "chain_learned.yaml"
    spec.to_yaml(path)
    back = DFOCISpec.from_yaml(path)
    assert back == spec
    assert "hold(K)" in {str(lit) for lit in back.relevant_literals("get")}


def test_operators_without_examples_still_get_termination_parents() -> None:
    gone = Literal(Atom("hold", ("K",)), False)
    other = OperatorSpec("drop", (("K", "key"),), (), (), (), (gone,))
    spec = export_spec(learn(), "chain", [GET, other])
    assert spec.operators["drop"].termination_parents == (gone,)
    assert spec.relevant_literals("drop")  # at least the termination parent itself


def test_canonical_keeps_roles_whose_names_end_in_a_digit() -> None:
    ctx = Context("get", Atom("pick", ()))
    rule = Rule(ctx, (Literal(Atom("at", ("B2", "Cell3"))), Literal(Atom("at", ("a", "Cell3")))),
                frozenset())
    canon = canonical(rule, roles=frozenset({"B2"}))
    assert {str(lit) for lit in canon.preconditions} == {"at(B2,Cell1)", "at(a,Cell1)"}
