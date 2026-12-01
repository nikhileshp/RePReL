"""The committed Taxi prompts are exactly what the generator produces from the text files."""

from pathlib import Path

import pytest

from reprel.abstraction.dbn import load_dbn
from reprel.abstraction.nodes import NodeSet, build_node_sets
from reprel.domains.taxi import TaxiDomain
from reprel.domains.taxi_planning import make_taxi_planner
from reprel.verification.feedback import PromptText, render_prompt

PROMPTS = Path(__file__).resolve().parents[1] / "Generate" / "prompts"
DATA = Path(__file__).parent / "data"
STATE_NODES = [
    "at(taxi,Location)",
    "at(P,Location)", "in(P,taxi)", "dest(P,Location)", "delivered(P)",
    "at(Q,Location)", "in(Q,taxi)", "dest(Q,Location)", "delivered(Q)",
]  # fmt: skip
LEGACY_ALIASES = {
    "taxi_at(L)": "at(taxi,Location)",
    "at(P,L)": "at(P,Location)", "in_taxi(P)": "in(P,taxi)",
    "dest(P,L)": "dest(P,Location)", "at_dest(P)": "delivered(P)",
    "at(Q,L)": "at(Q,Location)", "in_taxi(Q)": "in(Q,taxi)",
    "dest(Q,L)": "dest(Q,Location)", "at_dest(Q)": "delivered(Q)",
}  # fmt: skip


def taxi_node_sets() -> dict[str, NodeSet]:
    dom = TaxiDomain(num_passengers=2, layout="five")
    return build_node_sets(dom, make_taxi_planner().operator_specs)


def text(operator: str) -> PromptText:
    return PromptText(
        (PROMPTS / "taxi_rules.txt").read_text(),
        (PROMPTS / f"taxi_{operator}.txt").read_text(),
        (PROMPTS / "taxi_predicates.txt").read_text(),
    )


# ------------------------------------------------------------------ N1
@pytest.mark.parametrize("operator", ["pickup", "drop"])
def test_generated_taxi_nodes_are_the_expected_table(operator: str) -> None:
    nodes = taxi_node_sets()[operator]
    assert [n.name for n in nodes.state_nodes()] == STATE_NODES
    assert [n.name for n in nodes.static_nodes()] == ["wall(Location,Dir)"]
    assert [n.name for n in nodes.now] == [*STATE_NODES, "wall(Location,Dir)", "action"]
    assert [n.name for n in nodes.next] == [*STATE_NODES, "reward", "terminated"]
    assert (nodes.roles, nodes.role_types) == (("P",), ("passenger",))


# ------------------------------------------------------------------ N2
def test_the_first_llm_built_dbn_loads_through_the_old_spelling() -> None:
    nodes = taxi_node_sets()["pickup"]
    dbn = load_dbn(DATA / "pickup_sample.json", nodes, aliases=LEGACY_ALIASES)
    assert dbn.kept() == {"at(taxi,Location)", "at(P,Location)"}
    assert len(dbn.edges()) == 14


# ------------------------------------------------------------------ prompts
@pytest.mark.parametrize("operator", ["pickup", "drop"])
def test_committed_prompt_is_what_the_generator_produces(operator: str) -> None:
    generated = render_prompt(taxi_node_sets()[operator], text(operator))
    assert (PROMPTS / f"taxi_{operator}_prompt.txt").read_text() == generated
    listed = generated.split("## Nodes")[1].split("## Task")[0]
    assert "  wall(Location,Dir)\n" in listed and "  at(Q,Location)\n" in listed


def test_rules_text_describes_what_actions_do_and_not_what_matters() -> None:
    rules = (PROMPTS / "taxi_rules.txt").read_text().lower()
    operators = (PROMPTS / "taxi_pickup.txt").read_text() + (PROMPTS / "taxi_drop.txt").read_text()
    for phrase in ("depends only on", "is irrelevant", "does not matter", "can be ignored"):
        assert phrase not in rules and phrase not in operators.lower()
    assert "lowest-numbered" in rules and "costs 0.1" in rules and "pays 20" in rules
