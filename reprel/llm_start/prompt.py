"""The first prompt for an operator's starting DBN, produced by fixed templates.

Nothing here calls an LLM: the same inputs always give the same characters. States are
printed as their ground atoms, not as prose.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from reprel.abstraction.nodes import NodeSet
from reprel.logging.runlog import traced

# How much help a counterexample block gives the LLM: ``none`` shows only the two states
# and outcomes, ``diff`` also lists the atoms in which the states differ, ``node`` also
# names the node the verifier found responsible (which gives the answer away).
HINTS = ("none", "diff", "node")

# Opening paragraph of the first prompt: the role the LLM is to take, what a DBN is used
# for here, and the instruction to trust the given domain rules over its own knowledge of
# the domain. Prompt text: tests compare it character by character.
SETUP = (
    "You are a knowledge engineer who builds dynamic Bayesian networks (DBNs) for planning and "
    "reinforcement learning (RL) domains. A planner breaks each task into operators, and a "
    "separate RL policy learns to carry out each operator. Your task is to say, for ONE "
    "operator, which state variables directly influence which others from one time step to "
    "the next. Treat the domain rules below as the complete and only truth about this domain; "
    "if they contradict what you know, follow the given rules. Reason step by step, and "
    "justify each edge in the rationales."
)

# Closing section of the first prompt: the definition of a direct influence, the two
# constraints on edges, and the output format (an EDGES section, then RATIONALES) that
# ``parse_edges`` reads. ``{operator}`` is filled with the operator and its roles, e.g.
# ``pickup(P)``. Prompt text: do not change a character.
TASK = """\
List the direct influences for operator {operator} with the constraints below:

A Now node X directly influences a Next node Y if changing X alone, holding everything else \
fixed, can change Y in at least one state the operator can face.

1. Every edge must go from a Now node to a Next node. No other edges are allowed.
2. Include only direct influences, not indirect ones.

Output exactly two sections and nothing else. Put all your reasoning in the rationales.

EDGES
One edge per line, as Now <node> -> Next <node>, using the node names exactly as listed above.

RATIONALES
One line per edge, in the same order, as <edge>: <one-sentence reason>.
"""

# Closing section of a refinement-round prompt, placed after the counterexamples: it says
# what the pairs prove (the kept nodes miss something), asks for edges to be added and none
# removed, and asks for the full edge list in the same format. Prompt text: do not change
# a character.
REVISION = """\
The pairs above show that the current edges leave out something that matters: the two \
states of each pair agree on every kept node, yet the same action gives a different reward, \
a different ending of the operator, or different kept facts afterwards.

Add the edges needed so that the states of each pair no longer look the same. Do not remove \
any current edge. Output the complete edge list, the current edges and the new ones, in the \
same two sections as before (EDGES, then RATIONALES) and nothing else.
"""


@dataclass(frozen=True)
class PromptText:
    """Hand-written text a domain supplies for one operator.

    Attributes:
        rules: What the actions do, the rewards, when the task ends. It must not say which
            variables matter.
        operator: When the operator starts, completes and fails, and its reward.
        predicates: Optional one-line meanings of the predicates.
    """

    rules: str
    operator: str
    predicates: str = ""


def _variable_notes(nodes: NodeSet) -> str:
    """One sentence per kind of variable that appears in the node names."""
    # Variable name -> type name, collected over all Now nodes: every variable, the
    # "other" variables (any object of the type except the operator's own, e.g. another
    # passenger) and the free variables (any object of the type, e.g. any location).
    other: dict[str, str] = {}
    free: dict[str, str] = {}
    for node in nodes.now:
        # ``var_types`` is stored on the node as pairs; a dict gives lookup by name.
        var_types = dict(node.var_types)
        # File each variable of this node under its kind, with its type.
        for name in node.other_vars:
            other[name] = var_types[name]
        for name in node.free_vars:
            free[name] = var_types[name]
    lines: list[str] = []
    # "Other" variables need the longer explanation: a node about another object and an
    # edge from such a node are the least obvious things in the node list. Names are
    # sorted so that the prompt is the same on every run.
    for name in sorted(other):
        lines.append(
            f"{name} stands for every other {other[name]}: a {name} node means the value of "
            f"this variable for some {other[name]} the operator is not for, and an edge from a "
            f"{name} node means that another {other[name]}'s value can matter."
        )
    # Free variables get one short sentence each.
    for name in sorted(free):
        lines.append(f"{name} stands for any {free[name]}.")
    return "\n".join(lines)


@traced
def render_prompt(nodes: NodeSet, text: PromptText) -> str:
    """The first prompt for one operator: rules, operator, the generated nodes, the task."""
    # The operator with its lifted roles, e.g. ``pickup(P)``.
    operator = f"{nodes.operator}({','.join(nodes.roles)})"
    # One sentence per role saying what kind of object it is.
    role_lines = [
        f"{role} is the {type_name} this operator is for."
        for role, type_name in zip(nodes.roles, nodes.role_types, strict=True)
    ]
    # Static nodes (facts that never change, such as walls) are listed apart from the Now
    # nodes that can change: a static node can be a parent but has no Next counterpart.
    static = nodes.static_nodes()
    dynamic_now = [n for n in nodes.now if not n.static]
    # The prompt is assembled as a list of lines and joined at the end. First the setup
    # paragraph and the domain's hand-written rules.
    parts = ["## Setup", SETUP, "", "## Domain", text.rules.strip(), ""]
    # The predicate glossary is optional; the section is left out when there is none.
    if text.predicates.strip():
        parts += ["## Predicates", text.predicates.strip(), ""]
    # The operator: its signature, the domain's description of it, what each role is, and
    # what the other and free variables in the node names stand for.
    parts += ["## Operator", operator, text.operator.strip(), *role_lines, _variable_notes(nodes)]
    # The node list, which fixes the vocabulary the LLM must answer in. A first line
    # explains the two time slices.
    parts += ["", "## Nodes"]
    parts.append("Now = the state before an action is taken. Next = the state right after it.")
    # Now nodes that can change, one per line, indented.
    parts.append("Now:")
    parts += [f"  {n.name}" for n in dynamic_now]
    # Static nodes under their own heading, only if the operator has any.
    if static:
        parts.append("Never changes (may be a parent, has no Next node):")
        parts += [f"  {n.name}" for n in static]
    # Next nodes (these include ``reward`` and ``terminated``).
    parts.append("Next:")
    parts += [f"  {n.name}" for n in nodes.next]
    # Last, the task with the required output format.
    parts += ["", "## Task", TASK.format(operator=operator)]
    return "\n".join(parts)


def load_prompts(
    folder: str | Path, domain: str, operators: Sequence[str]
) -> dict[str, PromptText]:
    """Prompt text per operator from a folder such as ``reprel/llm_start/generate/prompts/exp1``.

    Files: ``<domain>_rules.txt`` and ``<domain>_<operator>.txt`` (both required),
    ``<domain>_predicates.txt`` (optional).
    """
    folder = Path(folder)
    rules = (folder / f"{domain}_rules.txt").read_text(encoding="utf-8")
    glossary = folder / f"{domain}_predicates.txt"
    predicates = glossary.read_text(encoding="utf-8") if glossary.exists() else ""
    return {
        op: PromptText(
            rules, (folder / f"{domain}_{op}.txt").read_text(encoding="utf-8"), predicates
        )
        for op in operators
    }
