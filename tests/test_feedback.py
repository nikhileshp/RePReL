"""Tests of the texts exchanged with the LLM: the prompts sent and the edge list read back.

Every prompt is produced by fixed templates from the verifier's data, so the same inputs
must give the same characters; several tests therefore compare text exactly. The examples
use the operator ``get(X)`` of the made-up Grabber domain.
"""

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

# Grabber with three items: one is the operator's own, two are "other" items.
DOM = Grabber(n_items=3)
# The typed objects of the domain, needed to build states by hand.
OBJECTS = DOM.reset(np.random.default_rng(0)).objects
# The generated nodes of get(X); these are the names a prompt lists and an answer may use.
NODES: NodeSet = build_node_sets(DOM, GrabberPlanner().operator_specs)["get"]
# The hand-written part of a prompt, which a real domain supplies as text files.
TEXT = PromptText(
    rules="A hand moves on a line of five positions and can grab the item under it.",
    operator="Starts when item X lies somewhere and nothing is held. Ends when X is held.",
    predicates="- at(O, Pos): object O is on position Pos\n- held(I): item I is in the hand",
)
# Subtask semantics under which grabbing the wrong item ends get(X) as a failure.
FAIL = SubtaskSemantics(fail_on_precondition_break=True)


def state(*texts: str) -> State:
    """A Grabber state from atom texts; the marker's fixed position is always added."""
    return State(frozenset(Atom.parse(t) for t in ("at(m1,x4)", *texts)), OBJECTS)


def example() -> Counterexample:
    """A hand-built counterexample for ``get(i2)``: the grab lands on i1 in A, on nothing in B.

    The two states agree on the hand and on i2 and differ only in where i1 lies.
    """
    op = GET.instantiate(("i2",))
    # A: i1 lies under the hand, so the grab takes i1 and the subtask fails
    a = state("at(hand,x2)", "at(i1,x2)", "at(i2,x3)", "at(i3,x1)")
    # B: nothing lies under the hand, so the grab is merely illegal and the subtask goes on
    b = state("at(hand,x2)", "at(i1,x4)", "at(i2,x3)", "at(i3,x1)")
    rng = np.random.default_rng(0)
    # fields in order: operator, args, action, the two states, the two outcomes, what
    # differs, the responsible node, minimal=True, in_exception_set=True
    return Counterexample(
        "get", ("i2",), "grab", a, b,
        subtask_step(DOM, op, a, "grab", rng, FAIL), subtask_step(DOM, op, b, "grab", rng, FAIL),
        ("reward", "terminal"), ("at(Q,Pos)",), True, True,
    )  # fmt: skip


# ------------------------------------------------------------------ first prompt
def test_first_prompt_lists_exactly_the_generated_nodes() -> None:
    """The first prompt has every section and names every node the answer may use."""
    prompt = render_prompt(NODES, TEXT)
    for section in ("## Setup", "## Domain", "## Predicates", "## Operator", "## Nodes", "## Task"):
        assert section in prompt
    # the text between the Nodes and Task headings is the node list
    listed = prompt.split("## Nodes")[1].split("## Task")[0]
    # every Now and Next node is there on a line of its own, indented by two spaces
    for node in (*NODES.now, *NODES.next):
        assert f"  {node.name}\n" in listed
    # the operator with its role, and the hand-written texts unchanged
    assert "get(X)" in prompt and TEXT.rules in prompt and TEXT.operator in prompt
    # generated explanations of the role variable X and of the other-object variable Q
    assert "X is the item this operator is for" in prompt
    assert "Q stands for every other item" in prompt
    # the answer format the parser expects is spelled out
    assert "Now <node> -> Next <node>" in prompt


def test_first_prompt_is_a_pure_function_of_its_inputs() -> None:
    """Rendering twice gives identical text, so a stored transcript can be replayed."""
    assert render_prompt(NODES, TEXT) == render_prompt(NODES, TEXT)


def test_static_nodes_are_listed_as_never_changing() -> None:
    """Nodes of a static predicate get their own list and are not offered as Next nodes."""
    from reprel.abstraction.nodes import generate_nodes

    # a tiny signature made up for this test: link(pos,pos) is declared static
    objects = {"i1": "item", "i2": "item", "x0": "pos", "x1": "pos"}
    nodes = generate_nodes(
        GET, {"held": ("item",), "link": ("pos", "pos")}, objects, static=frozenset({"link"})
    )
    prompt = render_prompt(nodes, TEXT)
    # the static node appears under its own heading, which tells the LLM it has no Next node
    assert "Never changes (may be a parent, has no Next node):\n  link(Pos,Pos2)\n" in prompt


# ------------------------------------------------------------------ response parsing
# A response with the imperfections seen in practice: text before the sections, a heading in
# bold, a bullet and a number in front of edges, and a space inside a node name.
RESPONSE = """Some preamble the model was told not to write.

**EDGES**
Now at(hand,Pos) -> Next reward
- Now at(X, Pos) -> Next reward
2. Now action -> Next terminated

RATIONALES
Now at(hand,Pos) -> Next reward: the grab only works under the hand.
"""


def test_edges_are_parsed_from_the_edges_section() -> None:
    """The three edges are read despite the decoration; the RATIONALES lines are not edges."""
    dbn = parse_edges(RESPONSE, NODES)
    # exactly three (Now, Next) edges, sorted; the rationale line that repeats an edge
    # comes after the RATIONALES heading and is not read
    assert dbn.edges() == (
        ("action", "terminated"), ("at(X,Pos)", "reward"), ("at(hand,Pos)", "reward"),
    )  # fmt: skip


def test_response_without_an_edges_section_or_with_an_unknown_node_is_an_error() -> None:
    """An unusable response raises ``DBNError``; the loop then asks the LLM again."""
    # prose with no EDGES heading
    with pytest.raises(DBNError, match="EDGES"):
        parse_edges("I think the answer is at(hand,Pos).", NODES)
    # the right format, but fuel(X) is not a node: the error names it instead of dropping it
    with pytest.raises(DBNError, match=r"fuel\(X\)"):
        parse_edges("EDGES\nNow fuel(X) -> Next reward\nRATIONALES\n", NODES)


# ------------------------------------------------------------------ counterexample block
# The exact text for example() with hint "none" when the hand's and the item's position are
# kept. In A the reward is -1 (step) + 5 (a grab that took something) - 10 (failure) = -6;
# in B it is -1 (step) - 2 (illegal grab) = -3.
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
    """The block is exact text, and each hint level adds one line to the level below it."""
    kept = frozenset({"at(hand,Pos)", "at(X,Pos)"})
    # hint "none": the two states split into kept and hidden atoms, and the two outcomes
    assert render_counterexample(example(), 1, NODES, kept, hint="none") == BLOCK_NONE
    # hint "diff" adds the atoms in which the two states differ
    diff = render_counterexample(example(), 1, NODES, kept, hint="diff")
    assert diff == BLOCK_NONE + "differs: A has at(i1,x2); B has at(i1,x4)\n"
    # hint "node" adds the node the verifier blamed
    node = render_counterexample(example(), 1, NODES, kept, hint="node")
    assert node == diff + "responsible node: at(Q,Pos)\n"


def test_unknown_hint_is_an_error() -> None:
    """A hint level that does not exist is refused instead of being treated as "none"."""
    with pytest.raises(ValueError, match="hint"):
        render_counterexample(example(), 1, NODES, frozenset(), hint="everything")


# ------------------------------------------------------------------ round prompt
def test_round_prompt_joins_first_prompt_edges_examples_and_instruction() -> None:
    """A round prompt is the first prompt, the current edges, the counterexamples, the task."""
    base = render_prompt(NODES, TEXT)
    # the hand-written DBN of get: it keeps the position of the hand and of the item X
    dbn = make_dbn(NODES, GRABBER_DBN["get"])
    prompt = render_round_prompt(base, dbn, [example()], hint="none")
    # the first prompt comes first, unchanged
    assert prompt.startswith(base)
    # split what follows into the part before and the part after the counterexamples heading
    head, rest = prompt[len(base):].split("## Counterexamples")
    # before it: every current edge, in the format the LLM is asked to answer in
    assert "## Current edges" in head
    for parent, child in dbn.edges():
        assert f"Now {parent} -> Next {child}\n" in head
    # after it: the block itself and the instruction not to remove edges (edges are add-only)
    assert BLOCK_NONE in rest and "do not remove" in rest.lower()
    # the kept set derived from the current edges is stated, so "kept" and "hidden" in the
    # blocks can be understood
    assert "kept nodes: at(X,Pos), at(hand,Pos)" in rest
    # deterministic: rendering again gives the same characters
    assert prompt == render_round_prompt(base, dbn, [example()], hint="none")


# ------------------------------------------------------------------ baseline summary
def test_baseline_summary_lists_additions_prunings_and_what_is_left() -> None:
    """``render_feedback`` turns a run of the automatic ``refine`` loop into a readable text."""
    from reprel.verification.feedback import render_feedback
    from reprel.verification.refine import refine
    from tests.synthetic_domains import TURN_ON
    from tests.verification_helpers import make_verifier

    # Switches, starting from the wrong kept set {dusty(S)}: the loop has to add locked(S)
    # (it matters) and prune dusty(S) (it does not)
    v = make_verifier(pairs=320)
    result = refine(v, TURN_ON, frozenset({"dusty(S)"}))
    text = render_feedback(result, v.node_sets["turn_on"])
    # first line: the final kept set
    assert text.startswith("Operator turn_on: kept locked(S)\n")
    # the addition is listed with the counterexample that caused it, indented below it
    assert "Added (1):\n- locked(S)\n    COUNTEREXAMPLE 1" in text
    assert "responsible node: locked(S)" in text
    # the pruned node is named, and nothing is left unfixed
    assert "Pruned (1): dusty(S)" in text and "Left unfixed (0):" in text
