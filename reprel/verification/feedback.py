"""Every text sent to the LLM, produced by fixed templates from the verifier's data.

Nothing here calls an LLM: the same inputs always give the same characters. States are
printed as their ground atoms, not as prose.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from reprel.abstraction.dbn import DBN
from reprel.abstraction.nodes import Node, NodeSet
from reprel.core.state import State
from reprel.execution.subtask import SubtaskOutcome
from reprel.logging.runlog import traced

from .refine import RefineResult
from .report import Counterexample

HINTS = ("none", "diff", "node")

SETUP = (
    "You are a knowledge engineer who builds dynamic Bayesian networks (DBNs) for planning and "
    "reinforcement learning (RL) domains. A planner breaks each task into operators, and a "
    "separate RL policy learns to carry out each operator. Your task is to say, for ONE "
    "operator, which state variables directly influence which others from one time step to "
    "the next. Treat the domain rules below as the complete and only truth about this domain; "
    "if they contradict what you know, follow the given rules. Reason step by step, and "
    "justify each edge in the rationales."
)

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
    types: dict[str, str] = {}
    other: dict[str, str] = {}
    free: dict[str, str] = {}
    for node in nodes.now:
        var_types = dict(node.var_types)
        for name in node.other_vars:
            other[name] = var_types[name]
        for name in node.free_vars:
            free[name] = var_types[name]
        types.update(var_types)
    lines: list[str] = []
    for name in sorted(other):
        lines.append(
            f"{name} stands for every other {other[name]}: a {name} node means the value of "
            f"this variable for some {other[name]} the operator is not for, and an edge from a "
            f"{name} node means that another {other[name]}'s value can matter."
        )
    for name in sorted(free):
        lines.append(f"{name} stands for any {free[name]}.")
    return "\n".join(lines)


@traced
def render_prompt(nodes: NodeSet, text: PromptText) -> str:
    """The first prompt for one operator: rules, operator, the generated nodes, the task."""
    operator = f"{nodes.operator}({','.join(nodes.roles)})"
    role_lines = [
        f"{role} is the {type_name} this operator is for."
        for role, type_name in zip(nodes.roles, nodes.role_types, strict=True)
    ]
    static = nodes.static_nodes()
    dynamic_now = [n for n in nodes.now if not n.static]
    parts = ["## Setup", SETUP, "", "## Domain", text.rules.strip(), ""]
    if text.predicates.strip():
        parts += ["## Predicates", text.predicates.strip(), ""]
    parts += ["## Operator", operator, text.operator.strip(), *role_lines, _variable_notes(nodes)]
    parts += ["", "## Nodes"]
    parts.append("Now = the state before an action is taken. Next = the state right after it.")
    parts.append("Now:")
    parts += [f"  {n.name}" for n in dynamic_now]
    if static:
        parts.append("Never changes (may be a parent, has no Next node):")
        parts += [f"  {n.name}" for n in static]
    parts.append("Next:")
    parts += [f"  {n.name}" for n in nodes.next]
    parts += ["", "## Task", TASK.format(operator=operator)]
    return "\n".join(parts)


def _atoms_of(state: State, binding: dict[str, str], group: Sequence[Node]) -> str:
    types = state.types()
    atoms = sorted(
        str(a) for a in state.atoms if any(n.matches(a, binding, types) for n in group)
    )
    return " ".join(atoms) if atoms else "(none)"


def _outcome_line(
    label: str, out: SubtaskOutcome, binding: dict[str, str], kept: Sequence[Node]
) -> str:
    reward = repr(round(float(out.reward), 6))
    if out.terminated:
        return f"outcome {label}: reward {reward}, terminated: yes (success)"
    if out.failed:
        return f"outcome {label}: reward {reward}, terminated: yes (failure)"
    if out.done:
        return f"outcome {label}: reward {reward}, terminated: yes (episode over)"
    after = _atoms_of(out.next_state, binding, kept)
    return f"outcome {label}: reward {reward}, terminated: no, next kept: {after}"


def render_counterexample(
    cx: Counterexample, number: int, nodes: NodeSet, kept: frozenset[str], *, hint: str
) -> str:
    """One counterexample as a block of text.

    The states are split into the atoms of kept nodes and of hidden nodes; static atoms are
    left out. ``hint`` adds nothing (``none``), the atoms that differ (``diff``), or also the
    node the verifier found responsible (``node``).
    """
    if hint not in HINTS:
        raise ValueError(f"hint must be one of {HINTS}, got {hint!r}")
    binding = dict(zip(nodes.roles, cx.args, strict=True))
    state_nodes = nodes.state_nodes()
    kept_nodes = [n for n in state_nodes if n.name in kept]
    hidden_nodes = [n for n in state_nodes if n.name not in kept]
    lines = [
        f"COUNTEREXAMPLE {number}",
        f"operator: {cx.operator}({','.join(cx.args)})",
        f"action: {cx.action}",
    ]
    for label, state in (("A", cx.state_a), ("B", cx.state_b)):
        lines += [
            f"state {label}",
            f"  kept:   {_atoms_of(state, binding, kept_nodes)}",
            f"  hidden: {_atoms_of(state, binding, hidden_nodes)}",
        ]
    lines.append(_outcome_line("A", cx.outcome_a, binding, kept_nodes))
    lines.append(_outcome_line("B", cx.outcome_b, binding, kept_nodes))
    if hint in ("diff", "node"):
        only_a = " ".join(sorted(str(a) for a in cx.state_a.atoms - cx.state_b.atoms)) or "(none)"
        only_b = " ".join(sorted(str(a) for a in cx.state_b.atoms - cx.state_a.atoms)) or "(none)"
        lines.append(f"differs: A has {only_a}; B has {only_b}")
    if hint == "node":
        lines.append(f"responsible node: {', '.join(cx.responsible)}")
    return "\n".join(lines) + "\n"


@traced
def render_round_prompt(
    base_prompt: str, dbn: DBN, shown: Sequence[Counterexample], *, hint: str
) -> str:
    """Prompt of one refinement round: first prompt, current edges, counterexamples, task."""
    kept = dbn.kept()
    parts = [base_prompt.rstrip("\n"), "", "## Current edges"]
    parts += [f"Now {parent} -> Next {child}" for parent, child in dbn.edges()]
    parts += ["", "## Counterexamples", f"kept nodes: {', '.join(sorted(kept)) or '(none)'}"]
    parts.append(
        "In the blocks below, objects have their own names; the operator line says which "
        "object stands for which operator argument."
    )
    for i, cx in enumerate(shown, start=1):
        parts += ["", render_counterexample(cx, i, dbn.nodes, kept, hint=hint).rstrip("\n")]
    parts += ["", "## Task (revision)", REVISION]
    return "\n".join(parts)


def render_feedback(result: RefineResult, nodes: NodeSet) -> str:
    """Summary of a baseline run: what was added and why, what was pruned, what is left."""
    kept = result.final
    lines = [f"Operator {nodes.operator}: kept {', '.join(sorted(kept)) or '(none)'}", ""]
    adds = [s for s in result.steps if s.action == "add"]
    lines.append(f"Added ({len(adds)}):")
    for i, step in enumerate(adds, start=1):
        lines.append(f"- {step.node}")
        if step.counterexample is not None:
            block = render_counterexample(step.counterexample, i, nodes, kept, hint="node")
            lines += [f"    {line}" for line in block.splitlines()]
    pruned = sorted({s.node for s in result.steps if s.action == "prune"} - set(kept))
    lines += ["", f"Pruned ({len(pruned)}): {', '.join(pruned) or '(none)'}", ""]
    lines.append(f"Left unfixed ({len(result.residual)}):")
    for i, cx in enumerate(result.residual, start=1):
        block = render_counterexample(cx, i, nodes, kept, hint="node")
        lines += [f"    {line}" for line in block.splitlines()]
    return "\n".join(lines) + "\n"
