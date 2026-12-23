"""The loop: feed a log to evaluate and update, and repeat over rounds of training.

``feed`` takes the rows of one operator from one log and one DBN, and applies evaluate and
update until nothing changes. With ``check_interval`` set the log is fed in order and a
decision is taken every that many environment steps on the rows seen so far; otherwise one
decision is taken on the whole log and repeated while it changes an edge.

``run`` is the round loop. Round r builds the abstraction from the current best DBN of
every operator, trains a fresh Q-learner on it with a row hook, and so collects one shared
log. Every candidate DBN is evaluated and updated on that shared log, then the candidates
are ranked. No Q-table is carried from one round to the next.

The run stops when a round changes no edge, at the round limit, when a candidate returns
to an earlier DBN (a cycle), or when the log shows a (state, action) with two outcomes:
the single-difference rule is valid only in a deterministic domain. Under
``refinement="stochastic"`` such a log is used like any other and does not stop the run.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from math import ceil
from typing import Any

import numpy as np

from reprel.abstraction.dbn import DBN
from reprel.legacy.data_driven.coded import CodedRows
from reprel.execution.evaluation import train
from reprel.execution.results import TrainingPoint
from reprel.logging.runlog import note, traced

from .actions import learner
from .evaluate import (
    EdgeReport,
    Ledger,
    Ranked,
    edge_check,
    first_supported_step,
    model_test,
    rank,
)
from .fitted import StepScheduledRunner, fitted_schedule, step_schedule
from .model import ModelSet, to_dict
from .problem import Problem
from .rows import CertHook, RoundHook, view_of
from .likelihood import LikelihoodScore, likelihood_score, order_by_likelihood
from .score import Score, order, score
from .settings import LIKELIHOOD, PERSIST, SHARES, STOCHASTIC, Settings
from .unroll import abstraction, unroll
from .update import (
    OpenTie,
    TieBreaker,
    UpdateState,
    confirm_picks,
    decide,
    open_ties,
)
from .warm import WarmStarter

# Why a run stopped.
NO_CHANGE, ROUND_LIMIT, CYCLE, NOT_DETERMINISTIC = (
    "no_change", "round_limit", "cycle", "not_deterministic",
)  # fmt: skip
# Offset of the evaluation generator, as elsewhere in the repository.
EVAL_OFFSET = 10_007
# Last element of the seed of the per-step replay generator (Settings.step_replay).
STEP_REPLAY_STREAM = 20_011


@dataclass(frozen=True)
class FeedResult:
    """What ``feed`` made of one DBN on one log.

    ``ledger`` and ``edge_report`` are those of the final DBN on all the rows; ``checks``
    is the number of decisions taken. ``first_edge_report`` is the edge report of the DBN
    as it came in, before any repair (decisions on the whole log with the edge check only):
    it shows the missing edges that the final report no longer has.
    """

    dbn: DBN
    state: UpdateState
    ledger: Ledger
    edge_report: EdgeReport | None
    open_ties: tuple[OpenTie, ...]
    checks: int
    first_edge_report: EdgeReport | None = None
    # The score of the final DBN on all the rows (``scoring="shares"`` or ``"likelihood"``).
    score: Score | LikelihoodScore | None = None

    def new_changes(self, before: UpdateState | None) -> int:
        """Number of edge changes made by this feed."""
        return len(self.state.changes) - (len(before.changes) if before else 0)


def _stamp(state: UpdateState, since: int, step: int, round_index: int | None) -> UpdateState:
    """Write the step and the round into the changes made since position ``since``."""
    old, new = state.changes[:since], state.changes[since:]
    return replace(state, changes=(*old, *(replace(c, step=step, round=round_index) for c in new)))


def feed(
    table: CodedRows,
    arrays: Mapping[str, np.ndarray],
    rows: np.ndarray,
    dbn: DBN,
    settings: Settings,
    *,
    variables: Sequence[str] | None = None,
    state: UpdateState | None = None,
    tie_breaker: TieBreaker | None = None,
    round_index: int | None = None,
) -> FeedResult:
    """Evaluate and update ``dbn`` on the selected rows of a log until nothing changes.

    Args:
        table: The coded rows of one operator.
        arrays: The table's row arrays.
        rows: Boolean array over the rows: the rows to use.
        dbn: The DBN to start from.
        settings: See :class:`Settings`.
        variables: The variables the rows are seen through; default all of the table's.
        state: Update state from earlier rounds of the same DBN.
        tie_breaker: Asked for ties under ``tie_break="llm"``.
        round_index: Written into the recorded changes.
    """
    columns = [c for c in table.columns if variables is None or c in variables]
    state = state or UpdateState()
    full = settings.full_state
    whole = view_of(table, arrays, rows, columns)
    last = int(arrays["step"].max()) + 1 if len(arrays["step"]) else 0
    checks = 0
    first_report: EdgeReport | None = None
    if settings.check_interval is None:
        # One decision on the whole log, repeated while it changes an edge. No DBN over
        # these variables can change more often than it has possible edges.
        for _ in range(len(columns) * (len(columns) + 2) + 1):
            ledger = model_test(whole, dbn, full_state=full, limit=settings.joint_search)
            report = (
                edge_check(whole, dbn, full_state=full, limit=settings.joint_search)
                if settings.edge_check
                else None
            )
            if checks == 0:
                first_report = report
            done = decide(
                ledger, report, dbn, settings, state=state, view=whole, tie_breaker=tie_breaker,
                round_index=round_index,
            )  # fmt: skip
            checks += 1
            if not done.changes:
                if settings.tie_break == PERSIST:
                    # Keep the rounds the ties were seen in, also without a change.
                    state = done.state
                break
            dbn = done.dbn
            state = _stamp(done.state, len(state.changes), last, round_index)
    else:
        if settings.edge_check:
            raise ValueError(
                "the edge check needs decisions on the whole log (check_interval=None)"
            )
        every = settings.check_interval
        end = ceil(last / every) * every
        index = np.flatnonzero(rows)
        n = every
        while True:
            first, inside = first_supported_step(whole, dbn, settings.min_support)
            if first is None:
                break
            # Only rows in an (abstract state, action) with two outcomes can matter.
            chosen = np.zeros(len(rows), dtype=bool)
            chosen[index[inside]] = True
            arrivals = np.sort(whole.step[inside])
            # The first check at which a conflict has the support.
            n = max(n, ceil((first + 1) / every) * every)
            acted = False
            while n <= end:
                prefix = view_of(table, arrays, chosen & (arrays["step"] < n), columns)
                found = model_test(prefix, dbn, full_state=full, limit=settings.joint_search)
                done = decide(
                    found, None, dbn, settings, state=state, view=prefix, tie_breaker=tie_breaker
                )
                checks += 1
                if done.changes:
                    dbn = done.dbn
                    state = _stamp(done.state, len(state.changes), n, round_index)
                    acted = True
                    break
                # Ties seen at this check are remembered, also when nothing was added.
                state = done.state
                # The next check at which a new row has arrived in such a group.
                later = arrivals[arrivals >= n]
                if len(later) == 0:
                    break
                n = max(n + every, ceil((int(later[0]) + 1) / every) * every)
            if not acted:
                break
    ledger = model_test(whole, dbn, full_state=full, limit=settings.joint_search)
    report = (
        edge_check(whole, dbn, full_state=full, limit=settings.joint_search)
        if settings.edge_check
        else None
    )
    state = confirm_picks(whole, dbn, state, settings)
    scored: Score | LikelihoodScore | None = None
    if settings.scoring == LIKELIHOOD:
        scored = likelihood_score(whole, dbn)
    elif settings.scoring == SHARES:
        checked = (
            report if report is not None
            else edge_check(whole, dbn, full_state=full, limit=settings.joint_search)
        )  # fmt: skip
        scored = score(whole, dbn, ledger, checked, settings.min_support, settings.joint_search)
    return FeedResult(
        dbn, state, ledger, report, open_ties(ledger, settings), checks, first_report, scored
    )


# ------------------------------------------------------------------ rounds
@dataclass(frozen=True)
class CandidateRecord:
    """One candidate DBN of one operator in one round."""

    index: int
    before: dict[str, Any]
    after: dict[str, Any]
    changes: int
    ledger: Ledger
    edge_report: EdgeReport | None
    open_ties: tuple[OpenTie, ...]
    rank: int
    ranked: Ranked
    # The edge report before any repair in this round (see ``FeedResult``).
    first_edge_report: EdgeReport | None = None


@dataclass(frozen=True)
class RoundRecord:
    """One round: the training run, its log, and what every candidate became."""

    round: int
    steps: int
    rows: dict[str, int]
    determinism: dict[str, Any]
    history: tuple[TrainingPoint, ...]
    trained_on: dict[str, Any]
    candidates: dict[str, tuple[CandidateRecord, ...]]
    best: dict[str, int]
    # The round learner's schedule (``Settings.round_schedule``) and, when fitted, the
    # episodes of the counting run and of the fitted schedule.
    schedule: dict[str, Any] | None = None
    # With ``Settings.warm_start`` other than "none": how the round's learner was started
    # (:mod:`reprel.legacy.dynabs.warm`); None otherwise.
    warm: dict[str, Any] | None = None


@dataclass(frozen=True)
class RunResult:
    """A whole run: its rounds, why it stopped, and where every candidate ended."""

    rounds: tuple[RoundRecord, ...]
    stop: str
    detail: str
    final: ModelSet
    candidates: dict[str, tuple[DBN, ...]]
    states: dict[str, tuple[UpdateState, ...]]
    # With ``Settings.warm_start``: the starter after the last round, holding every recorded
    # training step, so the final training can start from it as a round would.
    warm: WarmStarter | None = None


@traced
def collect(
    problem: Problem, model: ModelSet, settings: Settings, seed: Sequence[int]
) -> tuple[RoundHook, list[TrainingPoint]]:
    """Train a fresh Q-learner on the abstraction of ``model`` and log every step."""
    hook, history, _ = collect_with_sizes(problem, model, settings, seed)
    return hook, history


def round_problem(
    problem: Problem, model: ModelSet, settings: Settings, seed: Sequence[int]
) -> tuple[Problem, dict[str, Any]]:
    """The problem a round's learner trains with, and its schedule as plain data.

    With ``round_schedule="fitted"`` the learner is first trained with the domain's
    schedule on the same seeds, nothing logged, to count its episodes; the returned
    problem has the fitted schedule for that count.
    """
    if settings.round_schedule == "domain":
        return problem, {"schedule": "domain"}
    if settings.round_schedule == "steps":
        steps = step_schedule(problem.schedule, settings.steps_per_round)
        return problem, {"schedule": "steps", "start": steps.start, "end": steps.end,
                         "until_step": steps.until}  # fmt: skip
    executor, _, _ = learner(problem, abstraction(model))
    counted = train(
        executor, np.random.default_rng(list(seed)), total_steps=settings.steps_per_round,
        eval_every=problem.eval_every, eval_episodes=problem.eval_episodes,
        eval_epsilon=problem.eval_epsilon, schedule=problem.schedule,
        eval_rng=np.random.default_rng([*seed, EVAL_OFFSET]),
    )  # fmt: skip
    episodes = counted[-1].episodes
    fitted = fitted_schedule(problem.schedule, episodes)
    return replace(problem, schedule=fitted), {
        "schedule": "fitted", "domain_schedule_episodes": episodes,
        "schedule_episodes": fitted.episodes, "start": fitted.start, "end": fitted.end,
    }  # fmt: skip


def collect_with_sizes(
    problem: Problem,
    model: ModelSet,
    settings: Settings,
    seed: Sequence[int],
    warm: WarmStarter | None = None,
) -> tuple[RoundHook, list[TrainingPoint], dict[str, int]]:
    """As ``collect``, and the number of keys in every operator's Q-table at the end.

    With ``warm`` the learner is started as :mod:`reprel.legacy.dynabs.warm` says and the round's
    facts are left in ``warm.last``; without it the learner is a fresh one, as always.
    """
    domain = problem.domain
    lifters = problem.lifters({op: dbn.nodes for op, dbn in model.dbns.items()})
    # The hook also stores what a later certificate needs (ground id, return-to-go, ending).
    hook = CertHook(domain, lifters, problem.gamma)
    made = abstraction(model)
    if warm is None:
        executor, pool, logger = learner(problem, made, logger=hook)
    else:
        tracker, make, info = warm.prepare(made, made.kept, problem.alpha, problem.gamma)
        executor, pool, logger = learner(problem, tracker, logger=hook, make_agent=make)
        # Per-step replay draws on its own generator, never the environment's or the policy's.
        warm.replay_rng = np.random.default_rng([*seed, STEP_REPLAY_STREAM])
        warm.pretrain(executor, info)
    runner: Any = executor
    schedule = problem.schedule
    if settings.round_schedule == "steps":
        runner = StepScheduledRunner(
            executor, step_schedule(problem.schedule, settings.steps_per_round)
        )
        schedule = runner.schedule
    carry = warm is not None and settings.epsilon_schedule == "global"
    history = train(
        runner,
        np.random.default_rng(list(seed)),
        episode_offset=warm.episodes if carry and warm is not None else 0,
        total_steps=settings.steps_per_round,
        eval_every=problem.eval_every,
        eval_episodes=problem.eval_episodes,
        eval_epsilon=problem.eval_epsilon,
        schedule=schedule,
        eval_rng=np.random.default_rng([*seed, EVAL_OFFSET]),
        logger=logger,
    )
    hook.finish()
    if carry and warm is not None:
        warm.episodes = history[-1].episodes
    if warm is not None:
        warm.last = warm.finish(made, made.kept, pool, problem.operators, info)
    return hook, history, {name: pool.get(name).n_keys for name in problem.operators}


@traced
def run(
    problem: Problem,
    candidates: Mapping[str, Sequence[DBN]],
    settings: Settings,
    seed: int,
    *,
    tie_breaker: TieBreaker | None = None,
    on_round: Callable[[int, RoundHook], None] | None = None,
) -> RunResult:
    """The round loop (see the module text).

    Args:
        problem: The domain.
        candidates: Operator name -> its starting DBNs. Every operator of the planner
            needs at least one; the first is trained on in round 0.
        settings: See :class:`Settings`.
        seed: Seed of the run; round r trains with the generator of ``[seed, r]``.
        tie_breaker: Asked for ties under ``tie_break="llm"``.
        on_round: Called with the round number and the hook of its log, before the log is
            evaluated (a script stores the rows with it).
    """
    missing = [op for op in problem.operators if not candidates.get(op)]
    if missing:
        raise ValueError(f"no starting DBN for operator(s) {missing}")
    current = {op: list(candidates[op]) for op in problem.operators}
    states = {op: [UpdateState() for _ in current[op]] for op in problem.operators}
    best = dict.fromkeys(problem.operators, 0)
    if settings.round0 == "largest_kept":
        # The most kept variables; ``max`` keeps the first of equal ones.
        best = {op: max(range(len(current[op])), key=lambda i, op=op: len(unroll(current[op][i])))
                for op in problem.operators}  # fmt: skip
    quiet = 0
    # Every DBN each candidate has been, to notice a return to an earlier one.
    seen = {op: [[dbn.edges()] for dbn in current[op]] for op in problem.operators}
    rounds: list[RoundRecord] = []
    stop, detail = ROUND_LIMIT, f"{settings.round_limit} rounds"
    tracked = bool(settings.step_replay) or settings.epsilon_schedule == "global"
    warm = (WarmStarter(settings.warm_start, settings.warm_sweeps, settings.step_replay,
                        track=tracked)
            if settings.warm_start != "none" else None)  # fmt: skip
    for r in range(settings.round_limit):
        model = ModelSet({op: current[op][best[op]] for op in problem.operators})
        learning, schedule = round_problem(problem, model, settings, [seed, r])
        if warm is None:
            hook, history = collect(learning, model, settings, [seed, r])
        else:
            hook, history, _ = collect_with_sizes(learning, model, settings, [seed, r], warm)
        if on_round is not None:
            on_round(r, hook)
        determinism = hook.determinism.summary()
        records: dict[str, tuple[CandidateRecord, ...]] = {}
        changed = 0
        cycle = ""
        # A stochastic refinement uses a log with several outcomes per (state, action).
        stochastic = settings.refinement == STOCHASTIC
        if settings.refine and (stochastic or not determinism["two_outcomes"]):
            for op in problem.operators:
                table = hook.tables[op]
                arrays = table.arrays()
                rows = arrays["scope"] if settings.in_scope_only else np.ones(len(table), bool)
                fed: list[FeedResult] = []
                before = [to_dict(dbn) for dbn in current[op]]
                made: list[int] = []
                for i, dbn in enumerate(current[op]):
                    result = feed(
                        table, arrays, rows, dbn, settings,
                        state=states[op][i], tie_breaker=tie_breaker, round_index=r,
                    )  # fmt: skip
                    made.append(result.new_changes(states[op][i]))
                    current[op][i], states[op][i] = result.dbn, result.state
                    fed.append(result)
                    if made[-1]:
                        if result.dbn.edges() in seen[op][i]:
                            cycle = f"{op}, candidate {i}, round {r}"
                        seen[op][i].append(result.dbn.edges())
                changed += sum(made)
                if settings.scoring == SHARES:
                    placed = order([f.score for f in fed])  # type: ignore[misc]
                elif settings.scoring == LIKELIHOOD:
                    placed = order_by_likelihood([f.score for f in fed])  # type: ignore[misc]
                else:
                    placed = rank(current[op], [f.ledger for f in fed], settings.min_support)
                best[op] = placed[0].index
                place = {ranked.index: (position, ranked) for position, ranked in enumerate(placed)}
                records[op] = tuple(
                    CandidateRecord(
                        i,
                        before[i],
                        to_dict(current[op][i]),
                        made[i],
                        f.ledger,
                        f.edge_report,
                        f.open_ties,
                        place[i][0],
                        place[i][1],
                        f.first_edge_report,
                    )  # fmt: skip
                    for i, f in enumerate(fed)
                )
        rounds.append(
            RoundRecord(
                r,
                hook.steps,
                {op: len(t) for op, t in hook.tables.items()},
                determinism,
                tuple(history),
                model.to_dict(),
                records,
                dict(best),
                schedule,
                None if warm is None else warm.last,
            )  # fmt: skip
        )
        note(f"round {r}: {hook.steps} steps, {changed} edge change(s), best {best}")
        if determinism["two_outcomes"] and not stochastic:
            stop = NOT_DETERMINISTIC
            detail = f"{determinism['two_outcomes']} (state, action) with two outcomes in round {r}"
            break
        if cycle:
            stop, detail = CYCLE, cycle
            break
        quiet = 0 if changed else quiet + 1
        if quiet >= settings.patience:
            stop = NO_CHANGE
            detail = (f"round {r} changed no edge" if settings.patience == 1
                      else f"rounds {r - quiet + 1} to {r} changed no edge")  # fmt: skip
            break
    final = ModelSet({op: current[op][best[op]] for op in problem.operators})
    return RunResult(
        tuple(rounds), stop, detail, final,
        {op: tuple(dbns) for op, dbns in current.items()},
        {op: tuple(found) for op, found in states.items()},
        warm,
    )  # fmt: skip
