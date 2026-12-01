"""LLM-driven refinement: the LLM writes the DBN, the verifier tests it, counterexamples go
back in the prompt, and the LLM adds edges. This is the method; :mod:`.refine` is its baseline.

Edges are only ever added: the DBN after a round is the union of the previous edges and the
edges in the response. The key therefore only gets finer, and a counterexample resolved in one
round stays resolved.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from reprel.abstraction.dbn import DBN, DBNError, make_dbn, parse_edges
from reprel.abstraction.node_abstraction import NodeAbstraction
from reprel.abstraction.nodes import NodeSet
from reprel.logging.runlog import note, traced
from reprel.planning.operators import OperatorSpec

from .bank import CounterexampleBank
from .counters import Counters
from .exceptions import ExceptionPolicy
from .feedback import render_round_prompt
from .report import Counterexample, OperatorReport
from .reviser import Reviser
from .verifier import Verifier

STATUSES = ("passed", "round_limit", "parse_failure", "no_change")
RETRY_NOTE = (
    "\n\nYour previous answer could not be used: {error}\n"
    "Answer again in the required format: an EDGES section with one "
    "'Now <node> -> Next <node>' line per edge, using only the node names listed above, "
    "then a RATIONALES section.\n"
)


@dataclass(frozen=True)
class LLMRound:
    """One round: the DBN as it stood, what the verifier found, and what the LLM answered.

    Attributes:
        index: Round number, from 0.
        dbn, kept: The DBN tested in this round and the nodes it keeps.
        report: The verifier's report on it.
        shown: Counterexamples put in the prompt (empty in the last round).
        reopened: Earlier counterexamples that fail again; empty while edges are add-only.
        prompt, response: The texts exchanged (empty when no call was made).
        edges_added: New edges taken from the response.
        edges_omitted: Current edges the response left out; they are kept anyway.
        counters: Cumulative cost at the end of the round.
    """

    index: int
    dbn: DBN
    kept: frozenset[str]
    report: OperatorReport
    shown: tuple[Counterexample, ...]
    reopened: tuple[Counterexample, ...]
    prompt: str
    response: str
    edges_added: int
    edges_omitted: int
    counters: Counters

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "edges": [list(e) for e in self.dbn.edges()],
            "kept": sorted(self.kept),
            "report": self.report.to_dict(),
            "shown": [c.to_dict() for c in self.shown],
            "reopened": [c.to_dict() for c in self.reopened],
            "edges_added": self.edges_added,
            "edges_omitted": self.edges_omitted,
            "counters": self.counters.to_dict(),
        }


@dataclass(frozen=True)
class LLMRefineResult:
    """Outcome of :func:`llm_refine`.

    ``status`` is ``passed`` (no violation the policy acts on is left), ``round_limit``,
    ``no_change`` (a response added no edge) or ``parse_failure`` (a response could not be
    read, twice). ``residual`` holds the counterexamples of the last report.
    """

    operator: str
    rounds: tuple[LLMRound, ...]
    status: str
    final: DBN
    residual: tuple[Counterexample, ...]
    llm_calls: int
    prompt_chars: int
    response_chars: int
    counters: Counters

    def to_dict(self) -> dict[str, Any]:
        return {
            "operator": self.operator,
            "status": self.status,
            "rounds": [r.to_dict() for r in self.rounds],
            "final_edges": [list(e) for e in self.final.edges()],
            "final_kept": sorted(self.final.kept()),
            "residual": [c.to_dict() for c in self.residual],
            "llm_calls": self.llm_calls,
            "prompt_chars": self.prompt_chars,
            "response_chars": self.response_chars,
            "counters": self.counters.to_dict(),
        }


class _Caller:
    """Sends prompts, counts calls and sizes, and retries once on an unreadable answer."""

    def __init__(
        self, reviser: Reviser, nodes: NodeSet, aliases: Mapping[str, str] | None
    ) -> None:
        self.reviser = reviser
        self.nodes = nodes
        self.aliases = aliases
        self.calls = self.prompt_chars = self.response_chars = 0
        self.last_prompt = self.last_response = ""

    @traced
    def _send(self, prompt: str) -> str:
        response = self.reviser.revise(prompt)
        self.calls += 1
        self.prompt_chars += len(prompt)
        self.response_chars += len(response)
        self.last_prompt, self.last_response = prompt, response
        return response

    def ask(self, prompt: str) -> DBN | None:
        """The DBN in the answer to ``prompt``, or None if two answers could not be read."""
        try:
            return parse_edges(self._send(prompt), self.nodes, aliases=self.aliases)
        except DBNError as first:
            retry = prompt + RETRY_NOTE.format(error=first)
        try:
            return parse_edges(self._send(retry), self.nodes, aliases=self.aliases)
        except DBNError:
            return None


@traced
def llm_refine(
    verifier: Verifier,
    spec: OperatorSpec,
    initial: DBN | None,
    reviser: Reviser,
    *,
    base_prompt: str,
    hint: str = "diff",
    max_rounds: int = 10,
    max_examples: int = 3,
    policy: ExceptionPolicy | None = None,
    other_names: str = "kept",
    max_depth: int | None = None,
    aliases: Mapping[str, str] | None = None,
) -> LLMRefineResult:
    """Refine a DBN by showing the LLM counterexamples until the verifier is satisfied.

    Args:
        verifier: Tests each DBN; its counters accumulate the cost.
        spec: The operator.
        initial: Starting DBN. ``None`` sends ``base_prompt`` first and starts from the answer.
        reviser: The LLM call.
        base_prompt: The first prompt of the operator; every round prompt starts with it.
        hint: How much a counterexample block says: ``none``, ``diff`` or ``node``.
        max_rounds: Rounds of feedback and update allowed.
        max_examples: Counterexamples shown per round.
        policy: Which violations are shown (default: exceptions are left alone).
        other_names, max_depth, aliases: As for the ``nodes`` abstraction and the DBN loader.
    """
    policy = policy or ExceptionPolicy("never")
    nodes = verifier.node_sets[spec.name]
    caller = _Caller(reviser, nodes, aliases)
    bank = CounterexampleBank()
    rounds: list[LLMRound] = []

    def finish(status: str, dbn: DBN, residual: tuple[Counterexample, ...]) -> LLMRefineResult:
        return LLMRefineResult(
            operator=spec.name,
            rounds=tuple(rounds),
            status=status,
            final=dbn,
            residual=residual,
            llm_calls=caller.calls,
            prompt_chars=caller.prompt_chars,
            response_chars=caller.response_chars,
            counters=verifier.counters.snapshot(),
        )

    if initial is None:
        first = caller.ask(base_prompt)
        if first is None:
            return finish("parse_failure", make_dbn(nodes, {}), ())
        dbn = first
    else:
        dbn = initial
    status = "round_limit"
    for index in range(max_rounds + 1):
        kept = dbn.kept(max_depth)
        abstraction = NodeAbstraction(
            {spec.name: kept}, verifier.node_sets, other_names=other_names
        )
        report = verifier.verify(spec, abstraction)
        reopened = bank.reopened(verifier, abstraction)
        bank.retest(verifier, abstraction)
        pending = [cx for cx in report.counterexamples if policy.acts_on(cx)]
        bank.add(pending)
        shown: tuple[Counterexample, ...] = ()
        prompt = response = ""
        added: set[tuple[str, str]] = set()
        omitted = 0
        answer: DBN | None = None
        calling = bool(pending) and index < max_rounds
        if calling:
            shown = tuple(CounterexampleBank.select(pending, max_examples))
            answer = caller.ask(render_round_prompt(base_prompt, dbn, shown, hint=hint))
            prompt, response = caller.last_prompt, caller.last_response
            if answer is not None:
                current, proposed = set(dbn.edges()), set(answer.edges())
                added, omitted = proposed - current, len(current - proposed)
        rounds.append(
            LLMRound(
                index, dbn, kept, report, shown, reopened, prompt, response, len(added), omitted,
                verifier.counters.snapshot(),
            )  # fmt: skip
        )
        note(
            f"{spec.name}: round {index} kept={sorted(kept)} violations={report.violations} "
            f"pending={len(pending)} shown={len(shown)} edges_added={len(added)} "
            f"edges_omitted={omitted} llm_calls={caller.calls}"
        )
        if not pending:
            status = "passed"
            break
        if not calling:
            break
        if answer is None:
            status = "parse_failure"
            break
        if not added:
            status = "no_change"
            break
        dbn = dbn.with_edges(sorted(added))
    return finish(status, dbn, tuple(rounds[-1].report.counterexamples))
