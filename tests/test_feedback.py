import numpy as np
import pytest

from reprel.abstraction.dbn import DBNError, make_dbn, parse_edges
from reprel.abstraction.nodes import NodeSet, build_node_sets
from reprel.core.atoms import Atom
from reprel.core.state import State
from reprel.execution.subtask import SubtaskSemantics, subtask_step
from reprel.verification.feedback import (
    PromptText,
    render_counterexample,
    render_prompt,
    render_round_prompt,
)
from reprel.verification.report import Counterexample
from tests.synthetic_domains import GET, GRABBER_DBN, Grabber, GrabberPlanner

DOM = Grabber(n_items=3)
OBJECTS = DOM.reset(np.random.default_rng(0)).objects
NODES: NodeSet = build_node_sets(DOM, GrabberPlanner().operator_specs)["get"]
TEXT = PromptText(
    rules="A hand moves on a line of five positions and can grab the item under it.",
    operator="Starts when item X lies somewhere and nothing is held. Ends when X is held.",
    predicates="- at(O, Pos): object O is on position Pos\n- held(I): item I is in the hand",
)
FAIL = SubtaskSemantics(fail_on_precondition_break=True)


def state(*texts: str) -> State:
    return State(frozenset(Atom.parse(t) for t in ("at(m1,x4)", *texts)), OBJECTS)


def example() -> Counterexample:
    op = GET.instantiate(("i2",))
    a = state("at(hand,x2)", "at(i1,x2)", "at(i2,x3)", "at(i3,x1)")
    b = state("at(hand,x2)", "at(i1,x4)", "at(i2,x3)", "at(i3,x1)")
    rng = np.random.default_rng(0)
    return Counterexample(
        "get", ("i2",), "grab", a, b,
        subtask_step(DOM, op, a, "grab", rng, FAIL), subtask_step(DOM, op, b, "grab", rng, FAIL),
        ("reward", "terminal"), ("at(Q,Pos)",), True, True,
    )  # fmt: skip


# ------------------------------------------------------------------ first prompt
def test_first_prompt_lists_exactly_the_generated_nodes() -> None:
    prompt = render_prompt(NODES, TEXT)
    for section in ("## Setup", "## Domain", "## Predicates", "## Operator", "## Nodes", "## Task"):
        assert section in prompt
    listed = prompt.split("## Nodes")[1].split("## Task")[0]
    for node in (*NODES.now, *NODES.next):
        assert f"  {node.name}\n" in listed
    assert "get(X)" in prompt and TEXT.rules in prompt and TEXT.operator in prompt
    assert "X is the item this operator is for" in prompt
    assert "Q stands for every other item" in prompt
    assert "Now <node> -> Next <node>" in prompt


def test_first_prompt_is_a_pure_function_of_its_inputs() -> None:
    assert render_prompt(NODES, TEXT) == render_prompt(NODES, TEXT)


def test_static_nodes_are_listed_as_never_changing() -> None:
    from reprel.abstraction.nodes import generate_nodes

    objects = {"i1": "item", "i2": "item", "x0": "pos", "x1": "pos"}
    nodes = generate_nodes(
        GET, {"held": ("item",), "link": ("pos", "pos")}, objects, static=frozenset({"link"})
    )
    prompt = render_prompt(nodes, TEXT)
    assert "Never changes (may be a parent, has no Next node):\n  link(Pos,Pos2)\n" in prompt


# ------------------------------------------------------------------ response parsing
RESPONSE = """Some preamble the model was told not to write.

**EDGES**
Now at(hand,Pos) -> Next reward
- Now at(X, Pos) -> Next reward
2. Now action -> Next terminated

RATIONALES
Now at(hand,Pos) -> Next reward: the grab only works under the hand.
"""


def test_edges_are_parsed_from_the_edges_section() -> None:
    dbn = parse_edges(RESPONSE, NODES)
    assert dbn.edges() == (
        ("action", "terminated"), ("at(X,Pos)", "reward"), ("at(hand,Pos)", "reward"),
    )  # fmt: skip


def test_response_without_an_edges_section_or_with_an_unknown_node_is_an_error() -> None:
    with pytest.raises(DBNError, match="EDGES"):
        parse_edges("I think the answer is at(hand,Pos).", NODES)
    with pytest.raises(DBNError, match=r"fuel\(X\)"):
        parse_edges("EDGES\nNow fuel(X) -> Next reward\nRATIONALES\n", NODES)


# ------------------------------------------------------------------ counterexample block
BLOCK_NONE = """\
COUNTEREXAMPLE 1
operator: get(i2)
action: grab
state A
  kept:   at(hand,x2) at(i2,x3)
  hidden: at(i1,x2) at(i3,x1) at(m1,x4)
state B
  kept:   at(hand,x2) at(i2,x3)
  hidden: at(i1,x4) at(i3,x1) at(m1,x4)
outcome A: reward -6.0, terminated: yes (failure)
outcome B: reward -3.0, terminated: no, next kept: at(hand,x2) at(i2,x3)
"""


def test_counterexample_block_is_built_from_atoms_and_outcomes() -> None:
    kept = frozenset({"at(hand,Pos)", "at(X,Pos)"})
    assert render_counterexample(example(), 1, NODES, kept, hint="none") == BLOCK_NONE
    diff = render_counterexample(example(), 1, NODES, kept, hint="diff")
    assert diff == BLOCK_NONE + "differs: A has at(i1,x2); B has at(i1,x4)\n"
    node = render_counterexample(example(), 1, NODES, kept, hint="node")
    assert node == diff + "responsible node: at(Q,Pos)\n"


def test_unknown_hint_is_an_error() -> None:
    with pytest.raises(ValueError, match="hint"):
        render_counterexample(example(), 1, NODES, frozenset(), hint="everything")


# ------------------------------------------------------------------ round prompt
def test_round_prompt_joins_first_prompt_edges_examples_and_instruction() -> None:
    base = render_prompt(NODES, TEXT)
    dbn = make_dbn(NODES, GRABBER_DBN["get"])
    prompt = render_round_prompt(base, dbn, [example()], hint="none")
    assert prompt.startswith(base)
    head, rest = prompt[len(base):].split("## Counterexamples")
    assert "## Current edges" in head
    for parent, child in dbn.edges():
        assert f"Now {parent} -> Next {child}\n" in head
    assert BLOCK_NONE in rest and "do not remove" in rest.lower()
    assert "kept nodes: at(X,Pos), at(hand,Pos)" in rest
    assert prompt == render_round_prompt(base, dbn, [example()], hint="none")


# ------------------------------------------------------------------ baseline summary
def test_baseline_summary_lists_additions_prunings_and_what_is_left() -> None:
    from reprel.verification.feedback import render_feedback
    from reprel.verification.refine import refine
    from tests.synthetic_domains import TURN_ON
    from tests.verification_helpers import make_verifier

    v = make_verifier(pairs=320)
    result = refine(v, TURN_ON, frozenset({"dusty(S)"}))
    text = render_feedback(result, v.node_sets["turn_on"])
    assert text.startswith("Operator turn_on: kept locked(S)\n")
    assert "Added (1):\n- locked(S)\n    COUNTEREXAMPLE 1" in text
    assert "responsible node: locked(S)" in text
    assert "Pruned (1): dusty(S)" in text and "Left unfixed (0):" in text
