"""The committed Office World prompts are exactly what the generator produces."""

from pathlib import Path

import pytest

from reprel.abstraction.dbn import load_dbn
from reprel.abstraction.nodes import NodeSet, build_node_sets
from reprel.domains.office import OfficeDomain
from reprel.domains.office_planning import make_office_planner
from reprel.verification.feedback import PromptText, render_prompt

ROOT = Path(__file__).resolve().parents[1]
# Folder with the hand-written Office texts and the prompts generated from them.
PROMPTS = ROOT / "Generate" / "prompts"
OPERATORS = ["pickup", "deliver"]
# The state nodes expected for both operators, in generation order: one global node, three
# about the operator's own item X, three about any other item Q.
STATE_NODES = [
    "at(agent,Location)",
    "at(X,Location)", "with(X)", "delivered(X)",
    "at(Q,Location)", "with(Q)", "delivered(Q)",
]  # fmt: skip
STATIC_NODES = ["office(Location)", "plant(Location)", "wall(Location,Dir)"]


def office_node_sets() -> dict[str, NodeSet]:
    """Node sets of the Office operators."""
    return build_node_sets(OfficeDomain(task="deliver_both"), make_office_planner().operator_specs)


def text(operator: str) -> PromptText:
    """The hand-written prompt text of ``operator``, read from the three text files."""
    return PromptText(
        (PROMPTS / "office_rules.txt").read_text(),
        (PROMPTS / f"office_{operator}.txt").read_text(),
        (PROMPTS / "office_predicates.txt").read_text(),
    )


@pytest.mark.parametrize("operator", OPERATORS)
def test_generated_office_nodes(operator: str) -> None:
    """The node generator needs nothing Office-specific: roles, others, statics by rule."""
    nodes = office_node_sets()[operator]
    assert [n.name for n in nodes.state_nodes()] == STATE_NODES
    assert sorted(n.name for n in nodes.static_nodes()) == STATIC_NODES
    assert (nodes.roles, nodes.role_types) == (("X",), ("item",))


@pytest.mark.parametrize("operator", OPERATORS)
def test_committed_prompt_is_what_the_generator_produces(operator: str) -> None:
    """The prompt files in the repository are up to date with the code and the text files."""
    generated = render_prompt(office_node_sets()[operator], text(operator))
    assert (PROMPTS / f"office_{operator}_prompt.txt").read_text() == generated
    # the node list of the prompt holds exactly the generated node names
    listed = generated.split("## Nodes")[1].split("## Task")[0]
    for name in [*STATE_NODES, *STATIC_NODES]:
        assert f"  {name}\n" in listed


def test_rules_text_describes_what_actions_do_and_not_what_matters() -> None:
    """The hand-written texts state the rules without giving the answer away."""
    rules = (PROMPTS / "office_rules.txt").read_text().lower()
    operators = "".join((PROMPTS / f"office_{op}.txt").read_text() for op in OPERATORS).lower()
    for phrase in ("depends only on", "is irrelevant", "does not matter", "can be ignored"):
        assert phrase not in rules and phrase not in operators
    # the facts needed to work it out are stated
    assert "costs 1" in rules and "pays 100" in rules and "plant" in rules


@pytest.mark.parametrize("operator", OPERATORS)
def test_hand_written_dbn_loads_and_keeps_the_dfoci_variables(operator: str) -> None:
    """The DBN start of the baseline loads against the generated nodes."""
    nodes = office_node_sets()[operator]
    kept = load_dbn(ROOT / "Generate" / "dbn" / "office" / f"{operator}.json", nodes).kept()
    expected = {
        "pickup": {"at(agent,Location)", "at(X,Location)", "with(X)"},
        "deliver": {"at(agent,Location)", "with(X)", "delivered(X)"},
    }
    assert kept == expected[operator]
