"""Sampling verifier: do states that an abstraction calls the same behave the same?

For one operator it takes recorded base states, manufactures second states that differ only
in hidden nodes, keeps the pairs with equal keys, and compares what every primitive action
does on both sides: the subtask reward, whether the subtask ended, and the next key.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Mapping, Sequence

import numpy as np

from reprel.abstraction.abstraction import Abstraction
from reprel.abstraction.node_abstraction import NodeAbstraction
from reprel.abstraction.nodes import Node, NodeSet
from reprel.core.domain import Action, Domain
from reprel.core.state import State
from reprel.execution.subtask import (
    DEFAULT_SEMANTICS,
    SubtaskOutcome,
    SubtaskSemantics,
    subtask_step,
)
from reprel.logging.runlog import note, traced
from reprel.planning.operators import OperatorInstance, OperatorSpec
from reprel.planning.planner import Planner

from .adapter import DomainAdapter
from .attribution import attribute
from .counters import Counters
from .exceptions import is_exception
from .perturb import (
    Perturbation,
    Perturber,
    can_change,
    groundings,
    perturber_for,
    transplant,
)
from .report import (
    NEVER_CONTRASTED,
    Counterexample,
    OperatorReport,
    coverage_status,
    upper_bound,
)
from .sources import explored_states, is_deterministic

# Two subtask rewards closer than this count as equal. Domains are deterministic, so the
# tolerance only absorbs floating-point noise.
REWARD_TOLERANCE = 1e-9
# At most this many counterexamples are stored per (responsible nodes, exception or not),
# so the stored sample shows different causes instead of one cause many times.
PER_SIGNATURE = 5
# Passes over the base states allowed per call, without and with a focus.
MAX_PASSES = 3
MAX_PASSES_FOCUSED = 10
# Base states inspected to decide whether a node's value range allows any change.
RANGE_SAMPLE = 50
# A base: a recorded state together with the operator instance that was active in it.
Base = tuple[State, OperatorInstance]


def compare_outcomes(
    a: SubtaskOutcome, b: SubtaskOutcome, next_key_a: Hashable, next_key_b: Hashable
) -> tuple[str, ...]:
    """Which of reward, ending and next key differ between two outcomes.

    The next key is compared only while the subtask continues on both sides: after it has
    ended the learner uses nothing beyond that step.
    """
    # Names of the parts that differ; empty means the two sides behave the same.
    differs: list[str] = []
    # The reward the subtask's learner would receive, compared up to rounding noise.
    if abs(a.reward - b.reward) > REWARD_TOLERANCE:
        differs.append("reward")
    # How the step ended: completed, failed, or ended for any reason. One side ending and
    # the other not is a violation in itself. Only when both end the same way and both
    # continue is the next key compared; it must then be the same abstract state.
    if (a.terminated, a.failed, a.terminal) != (b.terminated, b.failed, b.terminal):
        differs.append("terminal")
    elif not a.terminal and next_key_a != next_key_b:
        differs.append("next_key")
    return tuple(differs)


class Verifier:
    """Tests abstractions for the operators of one domain.

    Args:
        domain, planner, adapter: The domain, its planner and its adapter.
        node_sets: Operator name -> node set.
        semantics: Subtask reward and termination, the same object the executor uses.
        pairs: Same-key pairs to test per call.
        per_state: Second states requested per base state.
        explore_episodes: Episodes of random play used to collect base states, once.
        max_violation_rate: A hidden node passes when the 95% upper bound on its violation
            rate is at or below this value.
        max_counterexamples: Counterexamples stored per report (all are counted).
        seed: Seed for exploration and for sampling pairs.
    """

    def __init__(
        self,
        domain: Domain,
        planner: Planner,
        adapter: DomainAdapter,
        node_sets: Mapping[str, NodeSet],
        semantics: SubtaskSemantics = DEFAULT_SEMANTICS,
        *,
        pairs: int = 2000,
        per_state: int = 4,
        explore_episodes: int = 100,
        max_violation_rate: float = 0.01,
        max_counterexamples: int = 50,
        seed: int = 0,
    ) -> None:
        """Store the settings. Nothing is simulated until base states are first needed."""
        # The pieces the verifier works with (see the class docstring).
        self.domain = domain
        self.planner = planner
        self.adapter = adapter
        # A private copy, so a later change to the caller's mapping has no effect here.
        self.node_sets = dict(node_sets)
        self.semantics = semantics
        # Sampling budget and thresholds.
        self.pairs = pairs
        self.per_state = per_state
        self.explore_episodes = explore_episodes
        self.max_violation_rate = max_violation_rate
        self.max_counterexamples = max_counterexamples
        self.seed = seed
        # Cost of everything this verifier does; it keeps growing across calls.
        self.counters = Counters()
        # Base states per operator name and the perturber, both created by ``_prepare`` on
        # first use, because collecting them costs simulator steps.
        self._bases: dict[str, list[Base]] | None = None
        self._perturber: Perturber | None = None

    # ------------------------------------------------------------------ preparation
    def bases(self, operator: str) -> list[Base]:
        """Recorded (state, instance) pairs for ``operator``; collected on first use."""
        # Explore once; every later call reuses the same states.
        if self._bases is None:
            self._prepare()
        # ``_prepare`` has set the attribute; the assert tells the type checker so.
        assert self._bases is not None
        # An operator that was never active during exploration has no base states.
        return self._bases.get(operator, [])

    @traced
    def _prepare(self) -> None:
        """Collect base states by exploration, check determinism and build the perturber."""
        # A generator of its own, so the base states depend only on the seed.
        rng = np.random.default_rng(self.seed)
        # Random play under the planner's operators; the steps are charged to the counters.
        explored = explored_states(
            self.domain, self.planner, rng, self.explore_episodes, self.counters
        )
        # Keep each (state, operator instance) once, in the order first met. Without this
        # the states near the start of an episode would be tested over and over.
        unique: dict[tuple[State, tuple[str, tuple[str, ...]]], Base] = {}
        for state, op in explored:
            unique.setdefault((state, op.key), (state, op))
        pool = list(unique.values())
        # Up to 200 recorded states, each with one random action, for the determinism check.
        samples = [
            (state, self.domain.actions[int(rng.integers(self.domain.n_actions))])
            for state, _ in pool[:200]
        ]
        # The verifier settles a pair by one step from each state. That is the complete
        # outcome only without randomness, so a stochastic domain is refused.
        if not is_deterministic(self.domain, samples, self.counters):
            raise ValueError(
                f"domain {self.domain.name!r} is not deterministic: the same state and action "
                "gave different results for different seeds; the verifier compares single "
                "steps and cannot test it"
            )
        # Group the base states by operator name: an abstraction is tested per lifted
        # operator, over all of its instances together.
        grouped: dict[str, list[Base]] = {}
        for state, op in pool:
            grouped.setdefault(op.name, []).append((state, op))
        self._bases = grouped
        # The perturber gets the whole pool, from which it draws donor states.
        self._perturber = perturber_for(self.adapter, pool)

    # ------------------------------------------------------------------ hooks
    def classify(self, cx: Counterexample) -> bool:
        """Whether ``cx`` is in the exception set.

        Two conditions: the two sides differ in their effect on other objects (see
        :func:`reprel.legacy.verification.exceptions.is_exception`), and every responsible node is
        about other objects. The second keeps a missing fact about the operator's own object
        ordinary even when, as a consequence, the action lands on another object on one side.
        """
        # Node name -> node, to look up the kind of each responsible node.
        nodes = {n.name: n for n in self.node_sets[cx.operator].state_nodes()}
        # A responsible node that is not about another object (kind "role" or "global")
        # makes this an ordinary violation.
        if any(nodes[name].kind != "other" for name in cx.responsible):
            return False
        # Rebuild the operator instance from the name and arguments stored in ``cx``, then
        # compare what the step did to other objects on the two sides.
        spec = next(s for s in self.planner.operator_specs if s.name == cx.operator)
        return is_exception(spec.instantiate(cx.args), cx)

    # ------------------------------------------------------------------ verification
    @traced
    def verify(
        self,
        spec: OperatorSpec,
        abstraction: Abstraction,
        kept: frozenset[str] | None = None,
        focus: frozenset[str] | None = None,
    ) -> OperatorReport:
        """Test ``abstraction`` for the operator ``spec``.

        Args:
            spec: The lifted operator.
            abstraction: Anything that maps (state, instance) to a key.
            kept: Names of the state nodes the abstraction keeps; the others are perturbed.
                Read from a :class:`NodeAbstraction` when omitted; for any other
                abstraction every node is perturbed and the keys decide which pairs count.
            focus: When given, only pairs that differ in one of these hidden nodes are
                tested. Used when one node has just been hidden and the question is whether
                that node matters: the whole budget then goes to pairs that can answer it.
        """
        # Base states of this operator (explored on the first call), and one more call.
        bases = self.bases(spec.name)
        self.counters.verifier_calls += 1
        # ``bases`` above has made sure the perturber exists.
        perturber = self._perturber
        assert perturber is not None
        # A node abstraction knows its own kept set, so the caller need not repeat it.
        if kept is None and isinstance(abstraction, NodeAbstraction):
            kept = abstraction.kept.get(spec.name)
        # Split the operator's state nodes into kept and hidden. With no kept set known,
        # every node counts as hidden and the keys alone decide which pairs are compared.
        state_nodes = self.node_sets[spec.name].state_nodes()
        kept_nodes = [n for n in state_nodes if kept is not None and n.name in kept]
        hidden = [n for n in state_nodes if n not in kept_nodes]
        # Tallies of this call.
        # With other objects' names erased, two states that differ only in WHICH other object
        # has a property share a key. Such pairs exist only if the kept other-object nodes
        # are perturbed too, so they join the perturbed nodes; pairs whose keys then differ
        # are rejected below as usual.
        swappable: list[Node] = []
        if isinstance(abstraction, NodeAbstraction) and abstraction.other_names == "erased":
            swappable = [n for n in kept_nodes if n.other_vars]
        fixed_nodes = [n for n in kept_nodes if n not in swappable]
        run = _Run(self, abstraction, [*hidden, *swappable], focus)
        # The perturber's counts grow over its whole life, so remember where they stand and
        # subtract afterwards to get the numbers of this call only.
        attempts_before = _proposal_counts(perturber)
        totals_before = _totals(perturber)
        # The same generator on every call: two kept sets are compared on the same sampling
        # scheme, and a result can be reproduced from the seed.
        rng = np.random.default_rng([self.seed, 1])
        # Visit the base states in random order, so that a budget smaller than the number of
        # base states does not use only the states met first.
        order = [int(i) for i in rng.permutation(len(bases))] if bases else []
        # Several passes over the base states: one pass may give fewer than ``pairs``
        # same-key pairs, and a new pass draws new perturbations for the same bases. With a
        # focus most proposals are discarded (they do not touch the focus node), so more
        # passes are allowed before giving up.
        for _ in range(MAX_PASSES_FOCUSED if focus is not None else MAX_PASSES):
            # Stop when the budget is used, or when nothing is hidden (nothing to test).
            if run.tested >= self.pairs or not hidden:
                break
            # Remember the count so that a pass which finds no new pair ends the search:
            # every pair that can be made has then been tested.
            tested_before = run.tested
            for i in order:
                # Test this base against a few manufactured second states.
                base, op = bases[i]
                run.test_base(base, op, perturber, fixed_nodes, rng)
                if run.tested >= self.pairs:
                    break
            if run.tested == tested_before:
                break
        # What the perturber did during this call: proposals per node name, total draws
        # and illegal proposals.
        attempts = _proposal_counts(perturber) - attempts_before
        proposals, invalid = (a - b for a, b in zip(_totals(perturber), totals_before, strict=True))
        # Per hidden node: how well it was tested, and the bound on its violation rate.
        coverage: dict[str, str] = {}
        bound: dict[str, float] = {}
        clean: dict[str, int] = {}
        for node in hidden:
            # Clean pairs: tested pairs that differ in this node and showed no ordinary
            # violation at all. The bound follows from their number.
            clean[node.name] = run.contrasted[node.name] - run.dirty[node.name]
            bound[node.name] = upper_bound(clean[node.name])
            # The operator was never met in exploration, so the node was not tested.
            if not bases:
                coverage[node.name] = NEVER_CONTRASTED
                continue
            # Whether any object fits the node is read from the first base state; the
            # objects are assumed to be the same in all of them.
            state, op = bases[0]
            # Attempts to vary this node. A custom perturber may keep no such counts; the
            # in-scope count then stands in, which means "fixed" is never reported.
            tried = attempts.get(node.name, run.in_scope[node.name])
            # Whether the domain's ranges allow the node any other value, checked on a
            # sample of base states (False means constant by the domain's own description).
            changeable = any(
                can_change(node, s, o.binding, self.adapter) for s, o in bases[:RANGE_SAMPLE]
            )
            coverage[node.name] = coverage_status(
                bool(groundings(node, state, op.binding)),
                changeable,
                tried,
                run.in_scope[node.name],
                run.contrasted[node.name],
                bound[node.name],
                self.max_violation_rate,
            )
        # One line in the run log with the main numbers of this call.
        note(
            f"{spec.name}: kept={sorted(n.name for n in kept_nodes)} focus={sorted(focus or [])} "
            f"bases={len(bases)} pairs_tested={run.tested} rejected={run.rejected} "
            f"out_of_scope={run.out_of_scope} violations={run.violations} "
            f"exceptions={run.exception_violations} blame={dict(run.blame)}"
        )
        # Assemble the report. Three fields are computed here: ``abstract_states`` is the
        # number of distinct keys among the base states; ``vacuous`` marks a call that
        # tested no pair because nothing is hidden or every proposal changed the key; and
        # ``counters`` is a copy, so later calls do not alter this report.
        return OperatorReport(
            operator=spec.name,
            kept=tuple(sorted(n.name for n in kept_nodes)),
            hidden=tuple(n.name for n in hidden),
            base_states=len(bases),
            abstract_states=len({abstraction.abstract(s, op) for s, op in bases}),
            pairs_tested=run.tested,
            pairs_rejected=run.rejected,
            out_of_scope=run.out_of_scope,
            proposals=proposals,
            invalid_proposals=invalid,
            violations=run.violations,
            exception_violations=run.exception_violations,
            contrasted={n.name: run.contrasted[n.name] for n in hidden},
            clean_pairs=clean,
            bound=bound,
            coverage=coverage,
            blame=dict(run.blame),
            vacuous=run.tested == 0 and (not hidden or run.rejected > 0),
            max_violation_rate=self.max_violation_rate,
            counters=self.counters.snapshot(),
            counterexamples=tuple(run.stored),
        )


def _proposal_counts(perturber: Perturber) -> Counter[str]:
    """Proposals per node name, when the perturber keeps such counts."""
    counts: Counter[str] = Counter()
    # ``proposals`` is keyed by (kind, node name); add up over the kinds. It is read with
    # getattr because only the default perturber is known to have it.
    for (_, name), n in getattr(perturber, "proposals", {}).items():
        counts[name] += n
    return counts


def _totals(perturber: Perturber) -> tuple[int, int]:
    """The perturber's total draws and illegal proposals so far (zero if it keeps none)."""
    # Read with getattr for the same reason as in ``_proposal_counts``.
    return int(getattr(perturber, "attempts", 0)), int(getattr(perturber, "invalid", 0))


class _Run:
    """Mutable tallies of one ``verify`` call."""

    def __init__(
        self,
        verifier: Verifier,
        abstraction: Abstraction,
        hidden: Sequence[Node],
        focus: frozenset[str] | None = None,
    ) -> None:
        """Remember what is being tested and set every tally to zero."""
        # The verifier supplies the domain, the semantics, the budgets and the counters.
        self.v = verifier
        self.focus = focus
        self.abstraction = abstraction
        # The hidden nodes, as a list for the perturber and by name for attribution.
        self.hidden = list(hidden)
        self.by_name = {n.name: n for n in hidden}
        # Pairs compared; proposals whose key differed from the base's; proposals outside
        # the operator's precondition.
        self.tested = self.rejected = self.out_of_scope = 0
        # Counterexamples found, and how many of them are exceptions.
        self.violations = self.exception_violations = 0
        # Per hidden node name: legal in-scope proposals that differ in the node; tested
        # pairs that differ in it; and tested pairs in which it was blamed for a violation.
        self.in_scope: Counter[str] = Counter()
        self.contrasted: Counter[str] = Counter()
        self.dirty: Counter[str] = Counter()
        # Pairs already tested in this call, so that a pair drawn again is not counted twice
        # (the bound treats tested pairs as separate pieces of evidence).
        self.seen_pairs: set[tuple[State, tuple[str, tuple[str, ...]], State]] = set()
        # Counterexamples per set of responsible nodes, and the sample that is stored.
        self.blame: Counter[tuple[str, ...]] = Counter()
        self.stored: list[Counterexample] = []
        # How many counterexamples are stored per (responsible nodes, exception or not).
        self._per_signature: Counter[tuple[tuple[str, ...], bool]] = Counter()

    def step(self, op: OperatorInstance, state: State, action: Action, attribution: bool) -> (
        tuple[SubtaskOutcome, Hashable]
    ):  # fmt: skip
        """One subtask step from ``state``: its outcome and the key of the next state.

        ``attribution`` says which counter the step is charged to.
        """
        v = self.v
        # The same step function the executor uses, so the verifier judges exactly what the
        # learner would see. The domain is deterministic, so a fixed generator is enough.
        out = subtask_step(v.domain, op, state, action, np.random.default_rng(0), v.semantics)
        # Charge the step to attribution or to pair testing.
        if attribution:
            v.counters.attribution_steps += 1
        else:
            v.counters.test_steps += 1
        # The next key is what the learner would bootstrap from.
        return out, self.abstraction.abstract(out.next_state, op)

    def test_base(
        self,
        base: State,
        op: OperatorInstance,
        perturber: Perturber,
        kept_nodes: Sequence[Node],
        rng: np.random.Generator,
    ) -> None:
        """Pair ``base`` with perturbed states and test every same-key pair on all actions."""
        v = self.v
        # The key of the base; a second state forms a pair only if it has this key too.
        key = self.abstraction.abstract(base, op)
        # Outcomes of the base per action, computed when first needed and reused for every
        # second state of this base.
        base_outcomes: dict[Action, tuple[SubtaskOutcome, Hashable]] = {}
        signature = v.domain.predicates
        # Ask for ``per_state`` legal states that differ from the base in hidden nodes only.
        for p in perturber.perturb(base, op, self.hidden, kept_nodes, rng, v.per_state):
            # The budget of this call is used up.
            if self.tested >= v.pairs:
                return
            # The operator could not be running in a state where its precondition fails,
            # so such a state is outside what the abstraction has to get right.
            if not op.precondition_holds(p.state, signature=signature):
                self.out_of_scope += 1
                continue
            # The state is legal and in scope: each node it changes is shown able to vary.
            for name in p.changed:
                self.in_scope[name] += 1
            # Skip pairs whose keys differ: the abstraction already tells them apart.
            if self.abstraction.abstract(p.state, op) != key:
                self.rejected += 1
                continue
            # With a focus, pairs that differ in none of the focus nodes cannot answer the
            # question asked, so no budget is spent on them.
            if self.focus is not None and not (p.changed & self.focus):
                continue
            # The same pair may be proposed again in a later pass; test it only once.
            pair = (base, op.key, p.state)
            if pair in self.seen_pairs:
                continue
            self.seen_pairs.add(pair)
            # A same-key pair: count it, and count it for every node in which it differs.
            self.tested += 1
            for name in p.changed:
                self.contrasted[name] += 1
            # Nodes found responsible for a violation of this pair, over all actions.
            # Whether any action showed an ordinary violation for this pair.
            violated = False
            for action in v.domain.actions:
                # Step the base once per action; the result serves all its pairs.
                if action not in base_outcomes:
                    base_outcomes[action] = self.step(op, base, action, attribution=False)
                # Compare the two sides for this action; any difference comes back as
                # counterexamples already reduced to the responsible nodes.
                found = self._test_action(base, op, key, p, action, base_outcomes[action])
                # Only ordinary violations count against the evidence. Exceptions are a
                # category of their own: they are counted and reported, and whether to act
                # on them is the policy's decision, not a matter of sampling.
                violated = violated or any(not cx.in_exception_set for cx in found)
            # A violating pair is not clean evidence for ANY node it changes, not only for
            # the nodes blamed: when a node could not be isolated (the state with only that
            # node changed is illegal), the pair says nothing about it either way.
            if violated:
                for name in p.changed:
                    self.dirty[name] += 1

    def _test_action(
        self,
        base: State,
        op: OperatorInstance,
        key: Hashable,
        p: Perturbation,
        action: Action,
        base_result: tuple[SubtaskOutcome, Hashable],
    ) -> list[Counterexample]:
        """Compare one action on both states; return the counterexamples, reduced and counted."""
        v = self.v
        # Outcome and next key of the base (side A).
        out_a, next_a = base_result
        # Outcome and next key per second state. It starts with the perturbed state and is
        # filled with the intermediate states tried during attribution, so no state is
        # stepped twice.
        results: dict[State, tuple[SubtaskOutcome, Hashable]] = {
            p.state: self.step(op, p.state, action, attribution=False)
        }
        # Same reward, same ending, same next key: no violation for this action.
        if not compare_outcomes(out_a, results[p.state][0], next_a, results[p.state][1]):
            return []
        signature = v.domain.predicates

        # The pair violates. The two helpers below are what ``attribute`` needs to find
        # out which of the changed nodes cause it.
        def retest(state: State) -> bool:
            """True if ``state``, paired with the base, still differs for this action."""
            # Step the state unless that was done before; these steps count as attribution.
            if state not in results:
                results[state] = self.step(op, state, action, attribution=True)
            # A violation remains if any part of the outcome differs from the base's.
            out_b, next_b = results[state]
            return bool(compare_outcomes(out_a, out_b, next_a, next_b))

        def apply(names: frozenset[str]) -> State | None:
            """The base with only the nodes ``names`` taken from the perturbed state."""
            # Copy the atoms of just these nodes from the perturbed state into the base.
            state = transplant(base, p.state, op, [self.by_name[n] for n in names])
            # The result is usable only under the conditions of a tested pair: it differs
            # from the base, is legal, lies within the precondition and has the same key.
            if (
                state == base
                or not v.adapter.is_valid(state)
                or not op.precondition_holds(state, signature=signature)
                or self.abstraction.abstract(state, op) != key
            ):
                return None
            return state

        found: list[Counterexample] = []
        # One attribution per separate cause: each node that suffices alone, or else one
        # joint set of nodes.
        for attribution in attribute(p.state, p.changed, retest, apply):
            # Side B is the reduced state; it was stepped during attribution (or it is the
            # perturbed state itself), so its result is in ``results``.
            out_b, next_b = results[attribution.state]
            cx = Counterexample(
                operator=op.name,
                args=op.args,
                action=action,
                state_a=base,
                state_b=attribution.state,
                outcome_a=out_a,
                outcome_b=out_b,
                differs_in=compare_outcomes(out_a, out_b, next_a, next_b),
                responsible=attribution.responsible,
                minimal=attribution.minimal,
            )
            # Decide whether the counterexample is an exception. The dataclass is frozen,
            # so marking it means building a copy with the flag set.
            exception = v.classify(cx)
            if exception:
                cx = Counterexample(**{**cx.__dict__, "in_exception_set": True})
                self.exception_violations += 1
            # Every counterexample is counted, in total and by its responsible nodes.
            self.violations += 1
            self.blame[cx.responsible] += 1
            # Only a bounded sample is stored: limited overall, and limited per cause so
            # that one frequent cause does not fill the sample.
            signature_key = (cx.responsible, exception)
            # The first example of every cause is always stored, even past the overall cap:
            # the loops act on stored examples, so no cause may go unrepresented.
            first_of_its_cause = self._per_signature[signature_key] == 0
            if self._per_signature[signature_key] < PER_SIGNATURE and (
                len(self.stored) < v.max_counterexamples or first_of_its_cause
            ):
                self._per_signature[signature_key] += 1
                self.stored.append(cx)
            # Returned whether stored or not: the caller needs the blamed nodes of all.
            found.append(cx)
        return found
