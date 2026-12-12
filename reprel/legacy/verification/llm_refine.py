"""LLM-driven refinement: the LLM writes the DBN, the verifier tests it, counterexamples go
back in the prompt, and the LLM adds edges. This is the method; :mod:`.refine` is its baseline.

Edges are only ever added: the DBN after a round is the union of the previous edges and the
edges in the response. The key therefore only gets finer, and a counterexample resolved in one
round stays resolved.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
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
from .refine import confirm
from .report import Counterexample, OperatorReport
from .reviser import Reviser
from .verifier import Verifier

# The four ways a run can end; see ``LLMRefineResult`` for what each one means.
STATUSES = ("passed", "no_violation_found", "round_limit", "parse_failure", "no_change")
# Text appended to a prompt when the first answer could not be parsed. ``{error}`` is
# replaced by the parser's message (for example the unknown node name), so the LLM is told
# what was wrong and is reminded of the required format. This is prompt text: changing a
# character changes what the LLM is sent.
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
        """The round as JSON-ready data, without the prompt and response texts."""
        # The texts are left out because they are long and the transcript on disk already
        # holds them. The DBN is written as its sorted edge list.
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
    # Nodes the final DBN keeps under the run's depth limit (the key that would be used).
    final_kept: frozenset[str]
    residual: tuple[Counterexample, ...]
    llm_calls: int
    prompt_chars: int
    response_chars: int
    counters: Counters
    # Hidden node -> how well it was tested when the run ended with nothing to act on.
    evidence: Mapping[str, str] = field(default_factory=dict)
    # Counterexamples the final focused checks still found (they make the status
    # ``no_violation_found`` instead of ``passed``).
    unresolved: tuple[Counterexample, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """The result as JSON-ready data."""
        # The final DBN is written twice over: as its edges, and as the kept set those
        # edges give (computed without a depth limit).
        return {
            "operator": self.operator,
            "status": self.status,
            "rounds": [r.to_dict() for r in self.rounds],
            "final_edges": [list(e) for e in self.final.edges()],
            "final_kept": sorted(self.final_kept),
            "residual": [c.to_dict() for c in self.residual],
            "llm_calls": self.llm_calls,
            "prompt_chars": self.prompt_chars,
            "response_chars": self.response_chars,
            "evidence": dict(self.evidence),
            "unresolved": [c.to_dict() for c in self.unresolved],
            "counters": self.counters.to_dict(),
        }


class _Caller:
    """Sends prompts, counts calls and sizes, and retries once on an unreadable answer."""

    def __init__(
        self, reviser: Reviser, nodes: NodeSet, aliases: Mapping[str, str] | None
    ) -> None:
        """Remember how to call the LLM and how to read its answers."""
        # ``reviser`` makes the call; ``nodes`` and ``aliases`` are what the parser needs
        # to check that every name in an answer is a node of this operator.
        self.reviser = reviser
        self.nodes = nodes
        self.aliases = aliases
        # Cost of the LLM side of the run: number of calls and characters sent and received.
        self.calls = self.prompt_chars = self.response_chars = 0
        # The texts of the most recent call, so the loop can store them in its round record.
        self.last_prompt = self.last_response = ""

    @traced
    def _send(self, prompt: str) -> str:
        """Make one LLM call and update the counts."""
        response = self.reviser.revise(prompt)
        # Count the call and its sizes. A retry is a call of its own and is counted too.
        self.calls += 1
        self.prompt_chars += len(prompt)
        self.response_chars += len(response)
        # Remember the exchange; after a retry these hold the retry, not the first attempt.
        self.last_prompt, self.last_response = prompt, response
        return response

    def ask(self, prompt: str) -> DBN | None:
        """The DBN in the answer to ``prompt``, or None if two answers could not be read."""
        # First attempt. If the answer has no EDGES section or names an unknown node, build
        # a second prompt: the same prompt followed by the parser's error message.
        try:
            return parse_edges(self._send(prompt), self.nodes, aliases=self.aliases)
        except DBNError as first:
            retry = prompt + RETRY_NOTE.format(error=first)
        # Second and last attempt. The retry is made outside the ``except`` block above so
        # that a failure here is not reported as raised while handling the first one.
        try:
            return parse_edges(self._send(retry), self.nodes, aliases=self.aliases)
        except DBNError:
            # Two unreadable answers: the caller ends the run with ``parse_failure``.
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
    # Default policy: exceptions (wrong-object violations) are not shown to the LLM.
    policy = policy or ExceptionPolicy("never")
    # The candidate nodes of this operator; every DBN in the run is drawn over them.
    nodes = verifier.node_sets[spec.name]
    # The LLM caller with its cost counts, the store of all counterexamples found, and the
    # per-round records.
    caller = _Caller(reviser, nodes, aliases)
    bank = CounterexampleBank()
    rounds: list[LLMRound] = []
    # Filled when a round finds nothing to act on: the evidence per hidden node after the
    # focused checks, and anything those checks still turned up.
    evidence: dict[str, str] = {}
    unresolved: tuple[Counterexample, ...] = ()

    def finish(status: str, dbn: DBN, residual: tuple[Counterexample, ...]) -> LLMRefineResult:
        """Build the result from the final state of the run."""
        # Reads ``rounds`` and ``caller`` as they are at the time of the call, so it must
        # be called last. The counters are a snapshot of the verifier's cumulative cost.
        return LLMRefineResult(
            operator=spec.name,
            rounds=tuple(rounds),
            status=status,
            final=dbn,
            final_kept=dbn.kept(max_depth),
            residual=residual,
            llm_calls=caller.calls,
            prompt_chars=caller.prompt_chars,
            response_chars=caller.response_chars,
            counters=verifier.counters.snapshot(),
            evidence=dict(evidence),
            unresolved=unresolved,
        )

    if initial is None:
        # No starting DBN: ask the LLM for one with the first prompt (no counterexamples).
        first = caller.ask(base_prompt)
        # Without a readable first answer there is nothing to refine. Return an empty DBN
        # and no rounds.
        if first is None:
            return finish("parse_failure", make_dbn(nodes, {}), ())
        dbn = first
    else:
        # A DBN was supplied (for example loaded from a file): start from it, no call.
        dbn = initial
    # The status that stands if the loop runs out of rounds; every other exit sets its own.
    status = "round_limit"
    # Round ``index`` tests the current DBN and, if it fails, asks for more edges. There
    # are ``max_rounds + 1`` passes because the DBN from the last allowed call must still
    # be tested; in that final pass no call is made.
    for index in range(max_rounds + 1):
        # The state key the DBN implies: the nodes that influence reward or termination,
        # directly or through other kept nodes (up to ``max_depth`` steps back).
        kept = dbn.kept(max_depth)
        abstraction = NodeAbstraction(
            {spec.name: kept}, verifier.node_sets, other_names=other_names
        )
        # Let the verifier look for pairs of states with one key and different outcomes.
        report = verifier.verify(spec, abstraction)
        # Check the bank against the new abstraction. ``reopened`` must come first: it
        # reports pairs that were resolved before this round and fail again (not expected
        # while edges are only added). ``retest`` then marks the pairs this abstraction
        # resolves; its return value is not needed here.
        reopened = bank.reopened(verifier, abstraction)
        bank.retest(verifier, abstraction)
        # The violations to work on: those the exception policy does not set aside. They
        # are stored in the bank so that later rounds can re-test them.
        pending = [cx for cx in report.counterexamples if policy.acts_on(cx)]
        # The broad sample shows nothing to act on. A rare violation can be missing from it,
        # so run the focused checks (one per thinly sampled hidden node); what they find is
        # shown to the LLM like any other counterexample.
        confirmed = False
        if not pending:
            evidence, unresolved, confirmed = confirm(
                verifier, spec, abstraction, kept, report, policy
            )
            pending = list(unresolved)
        bank.add(pending)
        # Defaults for the round record, valid when no LLM call is made in this round.
        shown: tuple[Counterexample, ...] = ()
        prompt = response = ""
        # Edges the answer adds, how many current edges it left out, and the parsed answer.
        added: set[tuple[str, str]] = set()
        omitted = 0
        answer: DBN | None = None
        # Call the LLM only if something is wrong and the round budget is not used up.
        calling = bool(pending) and index < max_rounds
        if calling:
            # Pick a few counterexamples with different causes, and build the round prompt:
            # first prompt, current edges, the counterexamples, the revision task.
            shown = tuple(CounterexampleBank.select(pending, max_examples))
            answer = caller.ask(
                render_round_prompt(base_prompt, dbn, shown, hint=hint, kept=kept)
            )
            # Texts of the exchange (of the retry, if there was one) for the record.
            prompt, response = caller.last_prompt, caller.last_response
            if answer is not None:
                # Compare the answer with the current DBN edge by edge. Only the new edges
                # are used. Edges the LLM dropped are counted, to see how well it follows
                # the instruction not to remove any, but they stay in the DBN.
                current, proposed = set(dbn.edges()), set(answer.edges())
                added, omitted = proposed - current, len(current - proposed)
        # Record the round: the DBN that was tested, the verdict, and the exchange.
        rounds.append(
            LLMRound(
                index, dbn, kept, report, shown, reopened, prompt, response, len(added), omitted,
                verifier.counters.snapshot(),
            )  # fmt: skip
        )
        # One line per round in the run log, enough to follow the run without the JSON.
        note(
            f"{spec.name}: round {index} kept={sorted(kept)} violations={report.violations} "
            f"pending={len(pending)} shown={len(shown)} edges_added={len(added)} "
            f"edges_omitted={omitted} llm_calls={caller.calls}"
        )
        # Exit 1: the verifier found nothing the policy acts on. Whether that is a pass
        # depends on the evidence: nodes the report sampled too little get a focused check,
        # and only if every hidden node is then sufficiently tested is the DBN accepted as
        # passed. Otherwise the honest status is "no violation found".
        if not pending:
            status = "passed" if confirmed else "no_violation_found"
            break
        # Exit 2: violations remain but the round budget is spent (status ``round_limit``).
        if not calling:
            break
        # Exit 3: the LLM's answer could not be read, even after the retry.
        if answer is None:
            status = "parse_failure"
            break
        # Exit 4: the answer contained no new edge. The next round would test the same DBN
        # and show the same counterexamples, so stop instead of repeating the call.
        if not added:
            status = "no_change"
            break
        # Otherwise add the new edges (add-only: existing edges stay) and test again.
        # Sorting makes the result independent of set iteration order.
        dbn = dbn.with_edges(sorted(added))
    # ``dbn`` is the DBN tested in the last round on every exit. The residual is everything
    # the last report found, including exceptions the policy left alone.
    return finish(status, dbn, tuple(rounds[-1].report.counterexamples))
