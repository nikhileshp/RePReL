"""Update a DBN from what the evaluation found. Every edge change is recorded with its basis.

``decide`` takes the ledger of the model test and the report of the edge check and returns
the next DBN together with the changes it made and the state that is carried between
decisions (earlier changes, ties seen, LLM picks).

Rules:

- A conflict *explained* by one variable adds the edge variable -> target.
- A *tie* adds nothing under ``tie_break="wait"``. Under ``"llm"`` a tie breaker picks one
  of the tied variables; if a later conflict is explained by another variable of the same
  tie, the picked edge is replaced and the replacement is recorded.
- Under ``tie_break="coarsest"`` a tie adds its suspect with the fewest values, chosen
  among the suspects that change within some subtask run (one operator instance); a tie of
  variables that are constant within every run waits.
- An *unexplained* conflict stays in the ledger. It is never turned into an edge.
- A missing edge found by the edge check is added.
- An unsupported edge is removed only when ``remove_edges`` is on and the model test on the
  same rows finds nothing new without it.

Nothing is done about evidence with less than ``min_support``, and the model-test rules act
only once the ledger has a conflict with ``min_support``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np

from reprel.abstraction.dbn import DBN
from reprel.legacy.data_driven.coded_check import View
from reprel.legacy.data_driven.instrument import DONE
from reprel.legacy.data_driven.rows import CONTINUES

from . import epsilon as eps
from .evaluate import (
    EXPLAINED,
    HIDDEN,
    JOINT,
    MISSING,
    PROVEN,
    SINGLE,
    TIE,
    UNSUPPORTED,
    Conflict,
    EdgeEntry,
    EdgeReport,
    Ledger,
    _varied,
    edge_check,
    model_test,
)
from .model import state_parents, without_edge
from .settings import COARSEST, INFORMATION, LLM, PERSIST, STOCHASTIC, Settings
from .unroll import unroll

# Why an edge was changed.
B_PROVEN, B_EDGE_CHECK, B_TIE_LLM, B_TIE_DATA, B_REMOVAL = (
    "proven", "edge_check_missing", "tie_llm", "tie_data", "removal",
)  # fmt: skip
# The data-only tie rules (``Settings.tie_break`` persist2 and coarsest).
B_TIE_PERSIST, B_TIE_COARSEST = "tie_persisted", "tie_coarsest"
# Under refinement="epsilon": an addition or removal decided by the information rule.
B_CMI = "cmi"
BASES = (B_PROVEN, B_EDGE_CHECK, B_TIE_LLM, B_TIE_DATA, B_REMOVAL, B_TIE_PERSIST,
         B_TIE_COARSEST)  # fmt: skip
# What was done to an edge.
ADD, REMOVE, REPLACE = "add", "remove", "replace"
# State of an LLM pick.
UNCONFIRMED, CONFIRMED, REPLACED = "unconfirmed", "confirmed", "replaced"


class TieBreaker(Protocol):
    """Picks one of several tied variables, or ``None`` to leave the tie open."""

    def pick(
        self, dbn: DBN, target: str, candidates: Sequence[str], conflict: Conflict | None
    ) -> str | None:
        """The chosen variable; it must be one of ``candidates``."""
        ...


@dataclass(frozen=True)
class EdgeChange:
    """One change of one edge ``parent -> target``.

    ``support`` is the support of the evidence (additions), ``coverage`` the number of
    parent value combinations the rows cover and ``varied`` the number of groups in which
    the rows compared two values of the parent (removals), ``replaced`` the parent the new
    edge took the place of. ``step`` and ``round`` are filled by the caller that knows them.
    """

    action: str
    parent: str
    target: str
    basis: str
    support: int | None = None
    coverage: int | None = None
    varied: int | None = None
    replaced: str | None = None
    step: int | None = None
    round: int | None = None


@dataclass(frozen=True)
class OpenTie:
    """A tie that was seen: at least one of ``candidates`` is needed for ``target``."""

    target: str
    candidates: tuple[str, ...]


@dataclass(frozen=True)
class Pick:
    """An LLM pick for a tie and what became of it."""

    target: str
    chosen: str
    candidates: tuple[str, ...]
    status: str = UNCONFIRMED


@dataclass(frozen=True)
class UpdateState:
    """What is carried from one decision to the next."""

    changes: tuple[EdgeChange, ...] = ()
    ties: tuple[OpenTie, ...] = ()
    picks: tuple[Pick, ...] = ()
    hidden: int = 0
    # Under tie_break "persist2": every tie with the round it was first seen in.
    tie_rounds: tuple[tuple[OpenTie, int], ...] = ()

    def counts(self) -> dict[str, int]:
        """Number of edge changes per basis (every basis is listed), and ``hidden``.

        ``hidden`` is not an edge change: it is the number of pairs of rows, at the last
        decision, that differ both in scope and outside it. Nothing is added for them.
        """
        found = {basis: sum(c.basis == basis for c in self.changes) for basis in BASES}
        return {**found, HIDDEN: self.hidden}

    def unconfirmed(self) -> tuple[Pick, ...]:
        """LLM picks that no data has tested."""
        return tuple(p for p in self.picks if p.status == UNCONFIRMED)


@dataclass(frozen=True)
class Decision:
    """Result of one decision: the next DBN, the changes made now, and the state."""

    dbn: DBN
    changes: tuple[EdgeChange, ...]
    state: UpdateState


def open_ties(ledger: Ledger, settings: Settings) -> tuple[OpenTie, ...]:
    """The ties of a ledger, as constraints: "at least one of these is needed"."""
    seen: list[OpenTie] = []
    for conflict in ledger.supported(settings.min_support):
        if ledger.pair_level:
            # A constraint with a variable proven for the target (in any group) is met.
            met = {e.variables[0] for e in ledger.evidence
                   if e.kind == SINGLE and e.target == conflict.target}  # fmt: skip
            sets = [c for c in conflict.constraints if not met & set(c)]
        else:
            sets = [conflict.candidates] if conflict.status == TIE else []
        for names in sets:
            tie = OpenTie(conflict.target, tuple(sorted(names)))
            if tie not in seen:
                seen.append(tie)
    return tuple(seen)


def _distinct(view: View, variable: str) -> int:
    """Distinct values of one variable among the rows of ``view``."""
    codes, _ = view.project([variable])
    return int(np.unique(codes[view.now]).size)


def _subtask_runs(view: View) -> np.ndarray:
    """Index of the subtask run of every row of ``view``.

    A run is one operator instance from its first step to its end: a new run starts at a
    new episode, after a row that ended the subtask, and after a gap in the environment
    steps (another operator ran in between). Rows are in the order they were logged.
    """
    if len(view) == 0:
        return np.zeros(0, dtype=np.int64)
    codes, endings = view.outcome(DONE)
    ended = np.array([str(endings[int(d)]) != CONTINUES for d in codes], dtype=bool)
    start = np.ones(len(view), dtype=bool)
    start[1:] = (
        (view.trajectory[1:] != view.trajectory[:-1])
        | ended[:-1]
        | (view.step[1:] != view.step[:-1] + 1)
    )
    return np.cumsum(start) - 1


def _varies_within_a_subtask(view: View, variable: str) -> bool:
    """True when ``variable`` takes two values within one subtask run of ``view``'s rows.

    Within a run the operator's arguments are fixed, so a lifted variable names the same
    objects throughout; the values before and after every step count.
    """
    codes, _ = view.project([variable])
    runs = _subtask_runs(view)
    pairs = np.unique(np.concatenate([
        np.stack([runs, codes[view.now]], axis=1), np.stack([runs, codes[view.next]], axis=1)
    ]), axis=0)  # fmt: skip
    return bool(np.unique(pairs[:, 0]).size < len(pairs))


def _remove_by_information(
    view: View,
    start: DBN,
    current: DBN,
    operator: str,
    settings: Settings,
    tried: set[tuple[str, str]],
    made: list[EdgeChange],
) -> DBN:
    """Removal under ``refinement="epsilon"``: one edge at a time, as the exact rule.

    Under ``refinement="stochastic"`` the quantities are corrected (``epsilon.removal_tests``)
    and a tie of the trial's model test does not keep the edge: on a stochastic log such
    ties come from pairs that differ by chance.

    An edge X -> T is a candidate when X adds at most epsilon about T given T's other
    parents and the parents explain T to within epsilon (``epsilon.removal_tests``), in the
    order of the targets and then of the columns. The first candidate is removed unless,
    with X out of the kept set, some compared target has information about X beyond
    epsilon or a tie of the trial's model test names X. The quantities are then computed
    again: the first time on ``start`` (the DBN the decision was asked about, as the exact
    rule uses the edge report of that DBN), after that on the current DBN.
    """
    tested = start
    corrected = settings.refinement == STOCHASTIC
    while True:
        candidate = next(
            (
                r
                for r in eps.removal_tests(view, tested, corrected=corrected)
                if (r.variable, r.target) not in tried
                and r.passes(settings.epsilon)
                and r.variable in state_parents(current, r.target)
                and _varied(view, _others(tested, r), r.variable) >= settings.removal_min_varied
            ),
            None,
        )
        if candidate is None:
            return current
        parent, target = candidate.variable, candidate.target
        tried.add((parent, target))
        trial = without_edge(current, parent, target)
        after = model_test(view, trial, operator, settings.full_state, settings.joint_search)
        if parent not in after.kept and (
            any(
                eps.single_cmi(view, parent, t, corrected=corrected) > settings.epsilon
                for t in eps.targets_of(view, trial)
            )
            or (
                not corrected
                and any(parent in e.variables for e in after.evidence if e.kind == JOINT)
            )
        ):
            continue
        current = trial
        made.append(
            EdgeChange(
                REMOVE, parent, target, B_CMI,
                varied=_varied(view, _others(tested, candidate), parent),
            )
        )  # fmt: skip
        tested = current


def _others(dbn: DBN, test: eps.RemovalTest) -> list[str]:
    """The other state parents of the test's target, in the order of the columns."""
    return [p for p in state_parents(dbn, test.target) if p != test.variable]


def _has_edge(dbn: DBN, parent: str, target: str) -> bool:
    """True when the DBN has the edge."""
    return parent in dbn.parents.get(target, frozenset())


def decide(
    ledger: Ledger,
    edge_report: EdgeReport | None,
    dbn: DBN,
    settings: Settings,
    *,
    state: UpdateState | None = None,
    view: View | None = None,
    tie_breaker: TieBreaker | None = None,
    round_index: int | None = None,
) -> Decision:
    """The next DBN from one evaluation (see the module text).

    Args:
        ledger: Model test of ``dbn``.
        edge_report: Edge check of ``dbn``, or ``None`` when it was not run.
        dbn: The current DBN.
        settings: ``min_support``, ``tie_break``, ``remove_edges``.
        state: State from the earlier decisions of the same DBN.
        view: The rows the evaluation was made on; needed only to test a removal.
        tie_breaker: Asked under ``tie_break="llm"``.
        round_index: The round of the rows; needed under ``tie_break="persist2"``.
    """
    state = state or UpdateState()
    first_round = dict(state.tie_rounds)
    minimum = settings.min_support
    made: list[EdgeChange] = []
    ties, picks = list(state.ties), list(state.picks)
    current = dbn

    def add(parent: str, target: str, basis: str, support: int) -> None:
        """Add one edge and record it; an edge already there is left alone."""
        nonlocal current
        if _has_edge(current, parent, target):
            return
        # A pick for the same tie that named another variable is replaced by the data.
        for i, pick in enumerate(picks):
            if (
                pick.status == UNCONFIRMED
                and pick.target == target
                and parent in pick.candidates
                and parent != pick.chosen
                and _has_edge(current, pick.chosen, target)
            ):
                current = without_edge(current, pick.chosen, target).with_edges([(parent, target)])
                picks[i] = replace(pick, status=REPLACED)
                made.append(
                    EdgeChange(REPLACE, parent, target, B_TIE_DATA, support, replaced=pick.chosen)
                )
                return
        current = current.with_edges([(parent, target)])
        made.append(EdgeChange(ADD, parent, target, basis, support))

    def basis_of(parent: str, target: str, default: str) -> str:
        """``tie_data`` when the variable was part of a tie seen earlier for the target."""
        tied = any(t.target == target and parent in t.candidates for t in ties)
        return B_TIE_DATA if tied else default

    # ---- the model test. It acts only once a conflict has the support.
    # Under refinement="epsilon" every addition is decided by the information rule, on the
    # DBN the ledger and the edge report were made for. Those outside the kept set are the
    # model test's; the others are the edge check's, made at the same place as before.
    # Under refinement="stochastic" the same, with corrected quantities, and the ties of the
    # ledger are left alone: on a stochastic log most pairs with different outcomes differ
    # by chance, so a tie names no variable.
    epsilon_mode = settings.refinement in INFORMATION
    stochastic = settings.refinement == STOCHASTIC
    found: list[eps.Influence] = []
    if epsilon_mode:
        if view is None:
            raise ValueError(f"refinement={settings.refinement!r} needs the rows (view)")
        found = eps.additions(
            view, dbn, settings.epsilon, edge_report is None, corrected=stochastic
        )
    kept_before = unroll(dbn)
    if ledger.unresolved(minimum):
        if epsilon_mode:
            # Variables outside the kept set with information about a target beyond epsilon.
            singles_e = [f for f in found if f.variable not in kept_before]
            for f in sorted(singles_e, key=lambda f: (f.variable, f.target)):
                add(f.variable, f.target, basis_of(f.variable, f.target, B_CMI), 1)
            pending = {f.target for f in singles_e}
        else:
            # An edge is added for every variable some pair of rows has proven, whatever the
            # other pairs of its group say. (Under the earlier rule: the variables of the
            # groups labelled explained.)
            proven = {(name, c.target) for c in ledger.conflicts for name in c.proven}
            singles = [
                e
                for e in ledger.evidence
                if e.kind == SINGLE
                and e.support >= minimum
                and (e.variables[0], e.target) in proven
            ]
            # Strongest evidence first; the name breaks a tie, so that the order is fixed.
            for item in sorted(singles, key=lambda e: (-e.support, e.variables[0], e.target)):
                parent = item.variables[0]
                add(parent, item.target, basis_of(parent, item.target, B_PROVEN), item.support)
            # Targets for which some single variable is in sight, even with too little
            # support: their ties wait for it.
            pending = {e.target for e in ledger.evidence if e.kind == SINGLE}
        for item in ledger.evidence:
            if stochastic:
                break
            if item.kind != JOINT or item.support < minimum or item.target in pending:
                continue
            tie = OpenTie(item.target, tuple(sorted(item.variables)))
            if tie not in ties:
                ties.append(tie)
            if settings.tie_break == PERSIST and round_index is not None:
                seen_in = first_round.setdefault(tie, round_index)
                met = any(_has_edge(current, v, item.target) for v in item.variables)
                if seen_in < round_index and not met:
                    for name in tie.candidates:
                        add(name, item.target, B_TIE_PERSIST, item.support)
                continue
            if settings.tie_break == COARSEST and view is not None:
                # Only a suspect that changes within some subtask run can be picked: one that
                # is constant within every run (the target's colour, a destination) differs
                # between the conflicting rows only because they come from different runs,
                # and the tie gives no reason to prefer it. Such a variable is still added
                # when a conflict names it alone. A tie of such variables only waits.
                dynamic = [v for v in tie.candidates if _varies_within_a_subtask(view, v)]
                if dynamic and not any(_has_edge(current, v, item.target) for v in item.variables):
                    # Fewest distinct values among the rows; the first name of equal ones.
                    chosen = min(dynamic, key=lambda v: (_distinct(view, v), v))
                    add(chosen, item.target, B_TIE_COARSEST, item.support)
                continue
            if settings.tie_break != LLM or tie_breaker is None:
                continue
            if any(_has_edge(current, v, item.target) for v in item.variables):
                continue
            example = next(
                (
                    c
                    for c in ledger.conflicts
                    if c.target == item.target
                    and (c.status == TIE or item.variables in c.constraints)
                ),
                None,
            )
            chosen = tie_breaker.pick(current, item.target, item.variables, example)
            if chosen is None or chosen not in item.variables:
                continue
            current = current.with_edges([(chosen, item.target)])
            picks.append(Pick(item.target, chosen, tuple(sorted(item.variables))))
            made.append(EdgeChange(ADD, chosen, item.target, B_TIE_LLM, item.support))

    # ---- the edge check: missing edges named by one variable.
    if edge_report is not None and epsilon_mode:
        for f in sorted(found, key=lambda f: (f.variable, f.target)):
            add(f.variable, f.target, basis_of(f.variable, f.target, B_CMI), 1)
    elif edge_report is not None:
        for entry in edge_report.of_kind(MISSING):
            if entry.status in (EXPLAINED, PROVEN) and entry.support >= minimum and entry.variable:
                add(
                    entry.variable, entry.target,
                    basis_of(entry.variable, entry.target, B_EDGE_CHECK), entry.support,
                )  # fmt: skip

    # ---- removal of unsupported edges, one at a time, each tested on the same rows.
    if edge_report is not None and settings.remove_edges and view is not None:
        # Edges already looked at in this decision (added now, kept, or removed).
        tried = {(c.parent, c.target) for c in made}
        # An edge this loop added stays. Data once showed it to be needed, and under
        # determinism that holds for every later log, also one that does not show it
        # again; an LLM pick is changed by a replacement only. So only edges of the
        # starting DBN can be removed.
        tried |= {(c.parent, c.target) for c in state.changes if c.action in (ADD, REPLACE)}
        if epsilon_mode:
            current = _remove_by_information(
                view, dbn, current, ledger.operator, settings, tried, made
            )
        report = edge_report
        while not epsilon_mode:
            unsupported: EdgeEntry | None = next(
                (
                    e
                    for e in report.of_kind(UNSUPPORTED)
                    if e.variable is not None
                    and (e.variable, e.target) not in tried
                    and e.varied >= settings.removal_min_varied
                    and e.variable in state_parents(current, e.target)
                ),
                None,
            )
            if unsupported is None or unsupported.variable is None:
                break
            parent, target = unsupported.variable, unsupported.target
            tried.add((parent, target))
            trial = without_edge(current, parent, target)
            after = model_test(
                view, trial, ledger.operator, settings.full_state, settings.joint_search
            )
            # "Still passes". If the variable stays kept, the abstract state is the same
            # and so is the model test. If it leaves the abstract state, no conflict of
            # the trial may name it, alone or in a tie, with any support: rows that agree
            # in every variable cannot have been merged by dropping it.
            if parent not in after.kept and (
                any(parent in e.variables for e in after.evidence)
                or any(parent in c.candidates for c in after.conflicts)
            ):
                continue
            current = trial
            made.append(
                EdgeChange(
                    REMOVE, parent, target, B_REMOVAL,
                    coverage=unsupported.coverage, varied=unsupported.varied,
                )
            )  # fmt: skip
            # One removal can make another parent needed: check the edges again.
            report = edge_check(
                view, current, ledger.operator, settings.full_state, settings.joint_search
            )

    changes = tuple(made)
    return Decision(
        current,
        changes,
        UpdateState(
            (*state.changes, *changes),
            tuple(ties),
            tuple(picks),
            ledger.pair_counts(minimum)[HIDDEN],
            tuple(first_round.items()),
        ),  # fmt: skip
    )


def confirm_picks(view: View, dbn: DBN, state: UpdateState, settings: Settings) -> UpdateState:
    """Mark the LLM picks the rows have tested.

    A pick is confirmed when, without its edge, the rows name the picked variable alone as
    the missing edge of the same target with ``min_support``. A pick that stays
    ``unconfirmed`` was never tested by the data.
    """
    picks = list(state.picks)
    for i, pick in enumerate(picks):
        if pick.status != UNCONFIRMED or not _has_edge(dbn, pick.chosen, pick.target):
            continue
        ledger = model_test(
            view,
            without_edge(dbn, pick.chosen, pick.target),
            full_state=settings.full_state,
            limit=settings.joint_search,
        )
        if any(
            e.kind == SINGLE
            and e.target == pick.target
            and e.variables == (pick.chosen,)
            and e.support >= settings.min_support
            for e in ledger.evidence
        ):
            picks[i] = replace(pick, status=CONFIRMED)
    return replace(state, picks=tuple(picks))
