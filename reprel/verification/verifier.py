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
from .perturb import Perturbation, Perturber, groundings, perturber_for, transplant
from .report import (
    NEVER_CONTRASTED,
    Counterexample,
    OperatorReport,
    coverage_status,
    upper_bound,
)
from .sources import explored_states, is_deterministic

REWARD_TOLERANCE = 1e-9
PER_SIGNATURE = 5
Base = tuple[State, OperatorInstance]


def compare_outcomes(
    a: SubtaskOutcome, b: SubtaskOutcome, next_key_a: Hashable, next_key_b: Hashable
) -> tuple[str, ...]:
    """Which of reward, ending and next key differ between two outcomes.

    The next key is compared only while the subtask continues on both sides: after it has
    ended the learner uses nothing beyond that step.
    """
    differs: list[str] = []
    if abs(a.reward - b.reward) > REWARD_TOLERANCE:
        differs.append("reward")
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
        self.domain = domain
        self.planner = planner
        self.adapter = adapter
        self.node_sets = dict(node_sets)
        self.semantics = semantics
        self.pairs = pairs
        self.per_state = per_state
        self.explore_episodes = explore_episodes
        self.max_violation_rate = max_violation_rate
        self.max_counterexamples = max_counterexamples
        self.seed = seed
        self.counters = Counters()
        self._bases: dict[str, list[Base]] | None = None
        self._perturber: Perturber | None = None

    # ------------------------------------------------------------------ preparation
    def bases(self, operator: str) -> list[Base]:
        """Recorded (state, instance) pairs for ``operator``; collected on first use."""
        if self._bases is None:
            self._prepare()
        assert self._bases is not None
        return self._bases.get(operator, [])

    @traced
    def _prepare(self) -> None:
        rng = np.random.default_rng(self.seed)
        explored = explored_states(
            self.domain, self.planner, rng, self.explore_episodes, self.counters
        )
        unique: dict[tuple[State, tuple[str, tuple[str, ...]]], Base] = {}
        for state, op in explored:
            unique.setdefault((state, op.key), (state, op))
        pool = list(unique.values())
        samples = [
            (state, self.domain.actions[int(rng.integers(self.domain.n_actions))])
            for state, _ in pool[:200]
        ]
        if not is_deterministic(self.domain, samples, self.counters):
            raise ValueError(
                f"domain {self.domain.name!r} is not deterministic: the same state and action "
                "gave different results for different seeds; the verifier compares single "
                "steps and cannot test it"
            )
        grouped: dict[str, list[Base]] = {}
        for state, op in pool:
            grouped.setdefault(op.name, []).append((state, op))
        self._bases = grouped
        self._perturber = perturber_for(self.adapter, pool)

    # ------------------------------------------------------------------ hooks
    def classify(self, cx: Counterexample) -> bool:
        """Whether ``cx`` is in the exception set.

        Two conditions: the two sides differ in their effect on other objects (see
        :func:`reprel.verification.exceptions.is_exception`), and every responsible node is
        about other objects. The second keeps a missing fact about the operator's own object
        ordinary even when, as a consequence, the action lands on another object on one side.
        """
        nodes = {n.name: n for n in self.node_sets[cx.operator].state_nodes()}
        if any(nodes[name].kind != "other" for name in cx.responsible):
            return False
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
        bases = self.bases(spec.name)
        self.counters.verifier_calls += 1
        perturber = self._perturber
        assert perturber is not None
        if kept is None and isinstance(abstraction, NodeAbstraction):
            kept = abstraction.kept.get(spec.name)
        state_nodes = self.node_sets[spec.name].state_nodes()
        kept_nodes = [n for n in state_nodes if kept is not None and n.name in kept]
        hidden = [n for n in state_nodes if n not in kept_nodes]
        run = _Run(self, abstraction, hidden, focus)
        attempts_before = _proposal_counts(perturber)
        totals_before = _totals(perturber)
        rng = np.random.default_rng([self.seed, 1])
        order = [int(i) for i in rng.permutation(len(bases))] if bases else []
        for _ in range(3):
            if run.tested >= self.pairs or not hidden:
                break
            for i in order:
                base, op = bases[i]
                run.test_base(base, op, perturber, kept_nodes, rng)
                if run.tested >= self.pairs:
                    break
        attempts = _proposal_counts(perturber) - attempts_before
        proposals, invalid = (a - b for a, b in zip(_totals(perturber), totals_before, strict=True))
        coverage: dict[str, str] = {}
        bound: dict[str, float] = {}
        for node in hidden:
            clean = run.contrasted[node.name] - run.dirty[node.name]
            bound[node.name] = upper_bound(clean)
            if not bases:
                coverage[node.name] = NEVER_CONTRASTED
                continue
            state, op = bases[0]
            tried = attempts.get(node.name, run.in_scope[node.name])
            coverage[node.name] = coverage_status(
                bool(groundings(node, state, op.binding)),
                tried,
                run.in_scope[node.name],
                run.contrasted[node.name],
                bound[node.name],
                self.max_violation_rate,
            )
        note(
            f"{spec.name}: kept={sorted(n.name for n in kept_nodes)} focus={sorted(focus or [])} "
            f"bases={len(bases)} pairs_tested={run.tested} rejected={run.rejected} "
            f"out_of_scope={run.out_of_scope} violations={run.violations} "
            f"exceptions={run.exception_violations} blame={dict(run.blame)}"
        )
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
    for (_, name), n in getattr(perturber, "proposals", {}).items():
        counts[name] += n
    return counts


def _totals(perturber: Perturber) -> tuple[int, int]:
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
        self.v = verifier
        self.focus = focus
        self.abstraction = abstraction
        self.hidden = list(hidden)
        self.by_name = {n.name: n for n in hidden}
        self.tested = self.rejected = self.out_of_scope = 0
        self.violations = self.exception_violations = 0
        self.in_scope: Counter[str] = Counter()
        self.contrasted: Counter[str] = Counter()
        self.dirty: Counter[str] = Counter()
        self.blame: Counter[tuple[str, ...]] = Counter()
        self.stored: list[Counterexample] = []
        self._per_signature: Counter[tuple[tuple[str, ...], bool]] = Counter()

    def step(self, op: OperatorInstance, state: State, action: Action, attribution: bool) -> (
        tuple[SubtaskOutcome, Hashable]
    ):  # fmt: skip
        v = self.v
        out = subtask_step(v.domain, op, state, action, np.random.default_rng(0), v.semantics)
        if attribution:
            v.counters.attribution_steps += 1
        else:
            v.counters.test_steps += 1
        return out, self.abstraction.abstract(out.next_state, op)

    def test_base(
        self,
        base: State,
        op: OperatorInstance,
        perturber: Perturber,
        kept_nodes: Sequence[Node],
        rng: np.random.Generator,
    ) -> None:
        v = self.v
        key = self.abstraction.abstract(base, op)
        base_outcomes: dict[Action, tuple[SubtaskOutcome, Hashable]] = {}
        signature = v.domain.predicates
        for p in perturber.perturb(base, op, self.hidden, kept_nodes, rng, v.per_state):
            if self.tested >= v.pairs:
                return
            if not op.precondition_holds(p.state, signature=signature):
                self.out_of_scope += 1
                continue
            for name in p.changed:
                self.in_scope[name] += 1
            if self.abstraction.abstract(p.state, op) != key:
                self.rejected += 1
                continue
            if self.focus is not None and not (p.changed & self.focus):
                continue
            self.tested += 1
            for name in p.changed:
                self.contrasted[name] += 1
            blamed: set[str] = set()
            for action in v.domain.actions:
                if action not in base_outcomes:
                    base_outcomes[action] = self.step(op, base, action, attribution=False)
                found = self._test_action(base, op, key, p, action, base_outcomes[action])
                for cx in found:
                    blamed |= set(cx.responsible)
            for name in blamed:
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
        v = self.v
        out_a, next_a = base_result
        results: dict[State, tuple[SubtaskOutcome, Hashable]] = {
            p.state: self.step(op, p.state, action, attribution=False)
        }
        if not compare_outcomes(out_a, results[p.state][0], next_a, results[p.state][1]):
            return []
        signature = v.domain.predicates

        def retest(state: State) -> bool:
            if state not in results:
                results[state] = self.step(op, state, action, attribution=True)
            out_b, next_b = results[state]
            return bool(compare_outcomes(out_a, out_b, next_a, next_b))

        def apply(names: frozenset[str]) -> State | None:
            state = transplant(base, p.state, op, [self.by_name[n] for n in names])
            if (
                state == base
                or not v.adapter.is_valid(state)
                or not op.precondition_holds(state, signature=signature)
                or self.abstraction.abstract(state, op) != key
            ):
                return None
            return state

        found: list[Counterexample] = []
        for attribution in attribute(p.state, p.changed, retest, apply):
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
            exception = v.classify(cx)
            if exception:
                cx = Counterexample(**{**cx.__dict__, "in_exception_set": True})
                self.exception_violations += 1
            self.violations += 1
            self.blame[cx.responsible] += 1
            signature_key = (cx.responsible, exception)
            if (
                len(self.stored) < v.max_counterexamples
                and self._per_signature[signature_key] < PER_SIGNATURE
            ):
                self._per_signature[signature_key] += 1
                self.stored.append(cx)
            found.append(cx)
        return found
