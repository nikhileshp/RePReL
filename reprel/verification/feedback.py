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

A Now node A directly influences a Next node B if changing A alone, holding everything else \
fixed, can change B in at least one state the operator can face.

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


def _atoms_of(state: State, binding: dict[str, str], group: Sequence[Node]) -> str:
    """The atoms of ``state`` that are instances of a node in ``group``, as one line."""
    # Object name -> type, needed to decide whether an atom fits a node's variables.
    types = state.types()
    # Keep the atoms matching at least one node of the group under the operator's binding
    # (role -> object). Sorted, so that the text is the same on every run.
    atoms = sorted(
        str(a) for a in state.atoms if any(n.matches(a, binding, types) for n in group)
    )
    # An explicit marker reads better in the prompt than an empty line.
    return " ".join(atoms) if atoms else "(none)"


def _outcome_line(
    label: str, out: SubtaskOutcome, binding: dict[str, str], kept: Sequence[Node]
) -> str:
    """One line saying what the action did from state ``label``: reward and ending."""
    # Rounding removes float noise (-0.1 rather than -0.10000000000000003); ``repr`` keeps
    # the decimal point, so the reward always prints as a float.
    reward = repr(round(float(out.reward), 6))
    # The three ways a step can end the operator, checked in this order: it completed, it
    # failed, or the whole episode ended. After any of them there is no next key to show.
    if out.terminated:
        return f"outcome {label}: reward {reward}, terminated: yes (success)"
    # Failed: the subtask's failure condition was met (see ``SubtaskSemantics``).
    if out.failed:
        return f"outcome {label}: reward {reward}, terminated: yes (failure)"
    # Neither of the two, but the environment's episode is over.
    if out.done:
        return f"outcome {label}: reward {reward}, terminated: yes (episode over)"
    # The operator goes on: show the kept atoms of the next state, i.e. the next key as the
    # agent would see it. Two sides can differ in this alone.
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
    # A misspelt hint would otherwise silently behave like ``none``.
    if hint not in HINTS:
        raise ValueError(f"hint must be one of {HINTS}, got {hint!r}")
    # Role -> object for this counterexample, e.g. {"P": "p1"}; it decides which ground
    # atoms belong to which lifted node.
    binding = dict(zip(nodes.roles, cx.args, strict=True))
    # Split the state nodes into those in the key and those hidden from the agent. Static
    # nodes are not state nodes, which is how static atoms (walls) stay out of the block.
    state_nodes = nodes.state_nodes()
    kept_nodes = [n for n in state_nodes if n.name in kept]
    hidden_nodes = [n for n in state_nodes if n.name not in kept]
    # Header: the block number, the grounded operator (with real object names, so the
    # reader can map objects to roles) and the action taken in both states.
    lines = [
        f"COUNTEREXAMPLE {number}",
        f"operator: {cx.operator}({','.join(cx.args)})",
        f"action: {cx.action}",
    ]
    # The two states. The kept lines are equal for A and B (that is what "same key"
    # means); the cause of the different outcomes is somewhere in the hidden lines.
    for label, state in (("A", cx.state_a), ("B", cx.state_b)):
        lines += [
            f"state {label}",
            f"  kept:   {_atoms_of(state, binding, kept_nodes)}",
            f"  hidden: {_atoms_of(state, binding, hidden_nodes)}",
        ]
    # What the same action did in each state; these two lines differ.
    lines.append(_outcome_line("A", cx.outcome_a, binding, kept_nodes))
    lines.append(_outcome_line("B", cx.outcome_b, binding, kept_nodes))
    # Hints ``diff`` and ``node``: spell out the atoms present in one state only, so the
    # LLM does not have to find the difference by comparing the hidden lines itself.
    if hint in ("diff", "node"):
        only_a = " ".join(sorted(str(a) for a in cx.state_a.atoms - cx.state_b.atoms)) or "(none)"
        only_b = " ".join(sorted(str(a) for a in cx.state_b.atoms - cx.state_a.atoms)) or "(none)"
        lines.append(f"differs: A has {only_a}; B has {only_b}")
    # Hint ``node`` only: name the node(s) the verifier's attribution found responsible.
    if hint == "node":
        lines.append(f"responsible node: {', '.join(cx.responsible)}")
    # A block ends with a newline; callers strip it when they join blocks themselves.
    return "\n".join(lines) + "\n"


@traced
def render_round_prompt(
    base_prompt: str,
    dbn: DBN,
    shown: Sequence[Counterexample],
    *,
    hint: str,
    kept: frozenset[str] | None = None,
) -> str:
    """Prompt of one refinement round: first prompt, current edges, counterexamples, task.

    ``kept`` is the kept set the verifier tested; it differs from the DBN's full closure
    when a depth limit is in use. When omitted, the full closure is taken.
    """
    # The prompt must describe the key that was tested, or the kept/hidden split shown to
    # the LLM would not match the pairs it is shown.
    if kept is None:
        kept = dbn.kept()
    # Start with the whole first prompt, so that the LLM sees the rules and the node list
    # again (each call is independent and has no memory of earlier rounds). Then the
    # current edges, in the format the LLM itself must answer in.
    parts = [base_prompt.rstrip("\n"), "", "## Current edges"]
    parts += [f"Now {parent} -> Next {child}" for parent, child in dbn.edges()]
    # The counterexample section opens with the kept nodes the edges above lead to.
    parts += ["", "## Counterexamples", f"kept nodes: {', '.join(sorted(kept)) or '(none)'}"]
    # Blocks use ground object names (p1, p2), while node names use roles (P); say so.
    parts.append(
        "In the blocks below, objects have their own names; the operator line says which "
        "object stands for which operator argument."
    )
    # One block per counterexample, numbered from 1, separated by blank lines.
    for i, cx in enumerate(shown, start=1):
        parts += ["", render_counterexample(cx, i, dbn.nodes, kept, hint=hint).rstrip("\n")]
    # Last, the revision task: add edges, remove none, answer with the full list.
    parts += ["", "## Task (revision)", REVISION]
    return "\n".join(parts)


def render_feedback(result: RefineResult, nodes: NodeSet) -> str:
    """Summary of a baseline run: what was added and why, what was pruned, what is left."""
    # The final kept set; every counterexample below is printed relative to it.
    kept = result.final
    # First line: the operator and the nodes it ends up keeping.
    lines = [f"Operator {nodes.operator}: kept {', '.join(sorted(kept)) or '(none)'}", ""]
    # The nodes the add phase added, each followed by the counterexample that caused it.
    adds = [s for s in result.steps if s.action == "add"]
    lines.append(f"Added ({len(adds)}):")
    for i, step in enumerate(adds, start=1):
        lines.append(f"- {step.node}")
        # Print the evidence indented under its node, with the responsible node named.
        if step.counterexample is not None:
            # Show the pair as it looked before this node was added: with the node still
            # hidden, the two states agree on everything that was kept at the time.
            before = kept - {step.node}
            block = render_counterexample(step.counterexample, i, nodes, before, hint="node")
            lines += [f"    {line}" for line in block.splitlines()]
    # Nodes that pruning removed and that are not in the final set. The subtraction
    # guards against listing a node that is in ``kept`` after all.
    pruned = sorted({s.node for s in result.steps if s.action == "prune"} - set(kept))
    lines += ["", f"Pruned ({len(pruned)}): {', '.join(pruned) or '(none)'}", ""]
    # Counterexamples of the final set that the exception policy left alone.
    lines.append(f"Left unfixed ({len(result.residual)}):")
    for i, cx in enumerate(result.residual, start=1):
        block = render_counterexample(cx, i, nodes, kept, hint="node")
        lines += [f"    {line}" for line in block.splitlines()]
    return "\n".join(lines) + "\n"
