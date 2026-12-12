"""The LLM's second job: pick one of several tied variables.

A tie is a conflict whose closest rows differ in several variables at once, so the data
cannot yet say which of them the target depends on. The prompt names the operator, the
target, the tied variables and, when there is one, the two logged rows; the answer must end
with a line ``PICK: <variable>``. Every text sent is built here from fixed templates.
"""

# ruff: noqa: E501 - the prompt templates are written as the LLM receives them

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from reprel.abstraction.dbn import DBN
from reprel.legacy.verification.reviser import Reviser

from .evaluate import Conflict
from .unroll import unroll

# This is prompt text: changing a character changes what the LLM is sent.
TIE_PROMPT = """You are helping to build a dynamic Bayesian network (DBN) for one operator of a planning and reinforcement learning domain.

## Domain
{rules}

## Operator
{operator}

## What is known
The abstract state of this operator keeps these variables: {kept}.
Target: {target}.
{evidence}

## Question
Two situations had the same kept variables and the same action, but the target came out differently. They differ in all of these variables at once, so the data cannot yet tell which one the target depends on:
{candidates}

Pick the ONE variable from this list that the target most directly depends on.
Give one or two sentences of reasoning, then end with a line of exactly this form:
PICK: <variable name copied from the list>
"""
EVIDENCE = (
    "Action: {action}. Values of the kept variables: {key}. "
    "Outcomes of the target that were seen: {outcomes}."
)
NO_EVIDENCE = "No example row is available."
RETRY = (
    "\n\nYour previous answer could not be used: it did not end with 'PICK: <variable>' "
    "naming one variable of the list. Answer again in that form.\n"
)

# Characters of markdown formatting (and spaces) that may surround a label or a name.
FORMATTING = "*` \t"


def parse_pick(text: str, candidates: Sequence[str]) -> str | None:
    """The variable named on the last ``PICK:`` line, if it is one of ``candidates``."""
    for line in reversed(text.splitlines()):
        # Spaces and bold or code marks around the label and the name are not part of them.
        head, sep, rest = line.strip(FORMATTING).partition(":")
        if sep and head.strip(FORMATTING).upper() == "PICK":
            name = rest.strip(FORMATTING).replace(" ", "")
            return name if name in candidates else None
    return None


@dataclass
class LLMTieBreaker:
    """Asks an LLM to pick among tied variables. One retry on an unreadable answer.

    Attributes:
        reviser: Makes the calls (a ``TranscriptReviser`` in a real run).
        rules: The hand-written description of the domain.
        calls: Number of calls made.
        unreadable: Ties for which two answers could not be read (left open).
    """

    reviser: Reviser
    rules: str
    calls: int = 0
    unreadable: list[tuple[str, tuple[str, ...]]] = field(default_factory=list)

    def prompt(
        self, dbn: DBN, target: str, candidates: Sequence[str], conflict: Conflict | None
    ) -> str:
        """The prompt for one tie."""
        nodes = dbn.nodes
        evidence = NO_EVIDENCE
        if conflict is not None:
            evidence = EVIDENCE.format(
                action=conflict.action,
                key=", ".join(map(str, conflict.abstract_key)) or "(none)",
                outcomes=", ".join(map(str, conflict.outcomes)),
            )
        return TIE_PROMPT.format(
            rules=self.rules.strip(),
            operator=f"{nodes.operator}({','.join(nodes.roles)})",
            kept=", ".join(sorted(unroll(dbn))) or "(none)",
            target=target,
            evidence=evidence,
            candidates="\n".join(f"  {name}" for name in candidates),
        )

    def pick(
        self, dbn: DBN, target: str, candidates: Sequence[str], conflict: Conflict | None
    ) -> str | None:
        """The LLM's pick, or ``None`` when two answers could not be read."""
        prompt = self.prompt(dbn, target, candidates, conflict)
        for text in (prompt, prompt + RETRY):
            self.calls += 1
            chosen = parse_pick(self.reviser.revise(text), candidates)
            if chosen is not None:
                return chosen
        self.unreadable.append((target, tuple(candidates)))
        return None
