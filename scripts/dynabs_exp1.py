"""Experiment 1, one run: the loop from a starting DBN on the learner's own log.

A run is one domain setting, one seed and one condition:

- ``1a``: the starting DBN of the file, ties wait, no removal;
- ``1e``: the file's DBN with one edge taken away (``--drop "operator|parent|target"``),
  otherwise as 1a.
- ``1g``: one DBN without edges per operator (nothing kept), otherwise as 1b.
- ``1g+action``: as 1g, but over the restricted node set the LLM and PDDL starts use
  (``restrict``: no variables about other objects of a role's type) and with the action as
  the one parent of the reward and of the termination (nothing kept).
- ``1p``: the PDDL start (``reprel/dynabs/pddl_start.py``: each effect atom at t+1 has every
  precondition atom and the action as parents; reward and termination depend on the effect
  atoms), no LLM call, otherwise as 1d (removal on).

- ``1b``: the LLM's starting DBNs (up to three per operator, sampled beforehand by
  ``scripts/dynabs_exp1_generate.py``; a run with seed s uses generation s mod 3), ties
  wait, no removal. At the end the two
  best-placed candidates are each trained on their own and ranked again on their own logs;
- ``1c``: as 1b, and the LLM is asked to pick among tied variables (temperature 0);
- ``1d``: as 1b with removal of unsupported edges on.

This script makes LLM calls in condition 1c only (the tie-break), every one through
``TranscriptReviser`` under ``<out>/transcripts/<run>/``. The endpoint is the one the
starting DBNs came from (``<out>/starts/<domain>/g<g>/generation.json``); the key is read
from the environment variable named there and is never stored.

Settings of every run: support one, pair-level rule, edge check on. Every round's rows are
stored with what a later certificate needs. After the loop a fresh learner is trained on
the final abstraction; its evaluations give the final greedy return.

Nothing here uses an answer key: that is ``scripts/dynabs_exp1_analyse.py``.

Stochastic domains (2026-12-10): ``--slip-prob`` and ``--fickle-prob`` make Taxi the Fickle
Taxi (LLM starts made for it come from ``Generate/prompts/exp1_fickle``: pass that folder as
``--prompt-dir``, against which the stored generation's rules are checked), and ``--refinement stochastic --epsilon E`` runs the loop with stage 2 of
epsilon-refinement (bias-corrected CMI, ranking by penalised likelihood), which uses logs
with several outcomes per (state, action) instead of stopping.

Usage, one run per process:
    PYTHONHASHSEED=0 uv run python scripts/dynabs_exp1.py --domain taxi --passengers 1 \
        --seed 3000 --condition 1a [--drop "pickup|at(P,Location)|reward"] \
        [--out results/dynabs/exp1] [--overwrite]

A run whose record already exists is refused unless ``--overwrite`` is given.

Writes ``<out>/runs/<run>.json`` and ``<out>/raw/<run>/round_<r>_<operator>.npz|.pkl``
(not in git). The run log goes to ``<out>/logs``.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from dynabs_problems import (
    DOMAINS,
    EXP1_PROMPT_DIR,
    STEPS,
    dense_eval,
    llm_problem,
    make_problem,
    setting_name,
)

from reprel.abstraction.dbn import DBN, load_dbn, make_dbn
from reprel.data_driven.coded_check import View
from reprel.data_driven.stored import save_rows
from reprel.dynabs.actions import describe, learner
from reprel.dynabs.claude import ClaudeEndpoint, is_claude
from reprel.dynabs.evaluate import (
    MISSING,
    NO_PARENTS,
    UNSUPPORTED,
    EdgeReport,
    Ledger,
    edge_check,
    model_test,
)
from reprel.dynabs.fitted import FITTED_SHARE, fitted_schedule
from reprel.dynabs.generate import FileGenerator
from reprel.dynabs.loop import EVAL_OFFSET, RoundRecord, RunResult, collect_with_sizes, run
from reprel.dynabs.model import ModelSet, edge_count, restrict, to_dict, without_edge
from reprel.dynabs.pddl_start import pddl_starts
from reprel.dynabs.problem import Problem
from reprel.dynabs.rows import CertRows, RoundHook, view_of
from reprel.dynabs.score import score
from reprel.dynabs.settings import LLM, SHARES, WAIT, Settings
from reprel.dynabs.tiebreak import LLMTieBreaker
from reprel.dynabs.unroll import abstraction, unroll
from reprel.dynabs.update import UpdateState
from reprel.execution.evaluation import train
from reprel.execution.results import TrainingPoint
from reprel.logging.runlog import _git_hash, note, run_log, traced
from reprel.verification.reviser import (
    EndpointConfig,
    EndpointReviser,
    Reviser,
    TranscriptReviser,
)

# Tie-break and removal per condition.
CONDITIONS: dict[str, dict[str, Any]] = {
    "1a": {"tie_break": WAIT, "remove_edges": False},
    "1e": {"tie_break": WAIT, "remove_edges": False},
    "1b": {"tie_break": WAIT, "remove_edges": False},
    "1c": {"tie_break": LLM, "remove_edges": False},
    "1d": {"tie_break": WAIT, "remove_edges": True},
    # From a DBN without edges (nothing kept), otherwise as 1b.
    "1g": {"tie_break": WAIT, "remove_edges": False},
    # As 1g, but the static predicates of the operator's own arguments are kept from the
    # start: each is a parent of the reward and of the termination (``static_role_nodes``).
    "1g+static": {"tie_break": WAIT, "remove_edges": False},
    # As 1g, over the restricted node set, with action -> reward and action -> terminated.
    "1g+action": {"tie_break": WAIT, "remove_edges": False},
    # From the operator's planning definition (``pddl_start``), with removal, as 1d.
    "1p": {"tie_break": WAIT, "remove_edges": True},
}
# The condition that starts from the operators' planning definitions (2026-12-09).
PDDL = "1p"
# 1g with the static predicates of the operator's arguments kept (README 3e, 2026-12-07).
STATIC = "1g+static"
# The condition that starts from a DBN without edges.
EMPTY = "1g"
# 1g over the restricted node set, with the action as parent of reward and termination
# (2026-12-09).
EMPTY_ACTION = "1g+action"
# The conditions that start from the LLM's stored DBNs.
FROM_LLM = ("1b", "1c", "1d")
# Outcome of ranking the two best-placed candidates again on their own logs.
HOLDS, LEVEL, FLIPS, ONE_CANDIDATE = "holds", "level", "flips", "one candidate"
# Independent generations of starting DBNs per domain.
# Stored generations per domain: 0-2 for every prompt, 3-9 for v2 only (one per seed 3000-3009).
GENERATIONS = 10
GENERATION_RULES = ("mod3", "index")
FIRST_SEED = 3000


def generation_of(seed: int, rule: str = "mod3") -> int:
    """The generation of starting DBNs a seed uses: seed modulo three (``mod3``, the default
    of every earlier run), or one generation per seed, seed - 3000 (``index``)."""
    if rule == "mod3":
        return seed % 3
    if rule == "index":
        if not 0 <= seed - FIRST_SEED < GENERATIONS:
            last = FIRST_SEED + GENERATIONS - 1
            raise ValueError(f"seed {seed} has no generation under rule 'index' "
                             f"(seeds {FIRST_SEED}-{last})")
        return seed - FIRST_SEED
    raise ValueError(f"unknown generation rule {rule!r}; one of {GENERATION_RULES}")


def sha256(text: str) -> str:
    """Hash of a text, to notice that a stored file or prompt is not the one used before."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# Seed element of the training run on the final abstraction (the rounds use 0, 1, ...).
FINAL_RUN = 1000
# Success rate of an evaluation from which a task counts as solved.
SOLVED = 0.9
# The fitted schedule of the final training (the default since 2026-12-07, README 1.2):
# exploration falls linearly from the domain's starting value to FITTED_END by FITTED_SHARE
# of the episodes the same final training has with the domain's own schedule. Defined in
# ``reprel.dynabs.fitted`` (the rounds can use it too) and imported here by name.
FINAL_SCHEDULES = ("fitted", "domain")


def fitted_training(
    problem: Problem, model: ModelSet, steps: int, seed: int, episodes: int
) -> dict[str, Any]:
    """The final training again with the fitted schedule: the same seeds, steps and model.

    ``episodes`` is the number of episodes of the final training with the domain's schedule.
    """
    fitted = fitted_schedule(problem.schedule, episodes)
    problem = dataclasses.replace(problem, schedule=fitted)
    executor, _, _ = learner(problem, abstraction(model))
    history = train(
        executor, np.random.default_rng([seed, FINAL_RUN]), total_steps=steps,
        eval_every=problem.eval_every, eval_episodes=problem.eval_episodes,
        eval_epsilon=problem.eval_epsilon, schedule=fitted,
        eval_rng=np.random.default_rng([seed, FINAL_RUN, EVAL_OFFSET]),
    )  # fmt: skip
    evaluations = history_of(history)
    return {
        "schedule": "fitted",
        "schedule_text": f"linear {fitted.start} to {fitted.end} over {fitted.episodes} "
                         f"episodes ({FITTED_SHARE:.0%} of the {episodes} episodes with the "
                         "domain's schedule), then constant",
        "schedule_episodes": fitted.episodes, "domain_schedule_episodes": episodes,
        "steps": steps, "evaluations": evaluations, **reached(evaluations),
    }  # fmt: skip


def settings_of(domain: str, condition: str) -> Settings:
    """The settings of a condition: support one, pair-level rule, edge check on."""
    return Settings(
        min_support=1,
        full_state=True,
        edge_check=True,
        steps_per_round=STEPS[domain],
        scoring=SHARES,
        **CONDITIONS[condition],
    )


def problem_of(
    domain: str, passengers: int, condition: str, slip_prob: float = 0.0, fickle_prob: float = 0.0
) -> Problem:
    """The problem of a run. Learning speed is measured in the LLM conditions and in 1g,
    which is compared with 1b: they evaluate every 5,000 steps (Taxi). ``slip_prob`` and
    ``fickle_prob``: the Fickle Taxi (Taxi only)."""
    problem = make_problem(domain, passengers, slip_prob, fickle_prob)
    dense = (*FROM_LLM, EMPTY, EMPTY_ACTION, STATIC, PDDL)
    return dense_eval(problem) if condition in dense else problem


def run_name(domain: str, passengers: int, condition: str, seed: int, drop: str) -> str:
    """File name of a run."""
    name = f"{condition}_{setting_name(domain, passengers)}_{seed}"
    if drop:
        cleaned = "".join(ch if ch.isalnum() else "_" for ch in drop)
        name += f"_drop_{cleaned}"
    return name


@traced
def load_generation(
    problem: Problem, out: Path, generation: int, prompt_dir: Path = EXP1_PROMPT_DIR
) -> tuple[dict[str, Any], str]:
    """The record of one stored generation and the hash of its file.

    Read before a run starts, so that a generation that was never finished, or one written
    with other rules than today's (those of ``prompt_dir``), stops the run at once and not
    after its training.
    """
    file = out / "starts" / problem.name / f"g{generation}" / "generation.json"
    if not file.exists():
        raise FileNotFoundError(
            f"{file} is missing; run scripts/dynabs_exp1_generate.py --generation "
            f"{generation} first"
        )
    text = file.read_text()
    stored: dict[str, Any] = json.loads(text)
    # The rules of Experiment 1 (intrinsic reward), the same text the generation saw.
    rules = next(iter(llm_problem(problem, prompt_dir).prompts().values())).rules
    if sha256(rules) != stored["rules_sha256"]:
        raise RuntimeError(f"the rules text has changed since {file} was written")
    return stored, sha256(text)


def llm_starting(
    problem: Problem, out: Path, generation: int, prompt_dir: Path = EXP1_PROMPT_DIR
) -> dict[str, list[DBN]]:
    """One generation's stored starting DBNs per operator, in the order first given."""
    load_generation(problem, out, generation, prompt_dir)
    folder = out / "starts" / problem.name / f"g{generation}"
    node_sets = problem.node_sets()
    found: dict[str, list[DBN]] = {}
    for operator in problem.operators:
        files = sorted((folder / operator).glob("candidate_*.json"))
        if not files:
            raise FileNotFoundError(
                f"no stored starting DBN for {operator} under {folder}; run "
                f"scripts/dynabs_exp1_generate.py --generation {generation} first"
            )
        found[operator] = [load_dbn(path, restrict(node_sets[operator])) for path in files]
    return found


def tie_breaker_of(
    problem: Problem,
    out: Path,
    name: str,
    settings: Settings,
    generation: int,
    inner: Reviser | None = None,
    starts: Path | None = None,
    prompt_dir: Path = EXP1_PROMPT_DIR,
) -> LLMTieBreaker:
    """The LLM tie-break of one run, on the endpoint its starting DBNs came from.

    ``inner`` makes the calls; without it the endpoint is called (a test passes a scripted
    reviser). ``starts`` is the folder of the stored generations (default ``out``); the
    transcripts are kept under ``out``.
    """
    stored, used = load_generation(problem, starts or out, generation, prompt_dir)
    rules = next(iter(llm_problem(problem, prompt_dir).prompts().values())).rules
    # Same endpoint and model; only the temperature differs (0 for a pick).
    endpoint = EndpointConfig(**{**stored["endpoint"], "temperature": settings.tie_temperature})
    folder = out / "transcripts" / name
    # A transcript belongs to one generation file: replaying it after the starting DBNs
    # were made anew would pair old answers with other questions.
    mark = folder / "start.json"
    if mark.exists() and json.loads(mark.read_text())["generation_sha256"] != used:
        raise RuntimeError(f"{folder} was recorded with other starting DBNs; keep it and move on")
    if inner is None:
        # A Claude model takes no temperature: its pick is made at the API's default.
        inner = ClaudeEndpoint(endpoint) if is_claude(endpoint.model) else EndpointReviser(endpoint)
    reviser = TranscriptReviser(folder, inner)
    mark.write_text(json.dumps({"generation": generation, "generation_sha256": used}))
    return LLMTieBreaker(reviser, rules=rules)


def own_log_numbers(
    view: View, dbn: DBN, operator: str, settings: Settings, ledger: Ledger | None = None
) -> list[Any]:
    """The numbers the run's ranking orders by, for one candidate on one log.

    Shares: abstraction share, DBN share, kept variables, unsupported edges, edges.
    Earlier ranking: open or unfixable groups, kept variables, edges. ``ledger`` is the
    model test of ``dbn`` on ``view`` when it was already run.
    """
    limit, support = settings.joint_search, settings.min_support
    full = settings.full_state
    if ledger is None:
        ledger = model_test(view, dbn, operator, full_state=full, limit=limit)
    if settings.scoring != SHARES:
        return [ledger.open(support), len(unroll(dbn)), edge_count(dbn)]
    report = edge_check(view, dbn, operator, full_state=full, limit=limit)
    found = score(view, dbn, ledger, report, support, limit)
    return [found.abstraction_share, found.dbn_share, found.kept, found.unsupported, found.edges]


def outcome_of(numbers: list[list[Any]]) -> str:
    """Whether place 0 is still strictly ahead of place 1, level, or behind."""
    first, second = numbers
    return HOLDS if first < second else LEVEL if first == second else FLIPS


@traced
def retrain_top_two(
    problem: Problem, result: RunResult, settings: Settings, seed: int
) -> dict[str, Any] | None:
    """Train the two best-placed candidates on their own and rank them on their own logs.

    The loop ranks every candidate on one shared log, collected with the best candidate's
    abstraction. Here the candidate in place 0 and the one in place 1 (per operator; an
    operator with one candidate uses it twice) each get a training run of their own, the
    model test is run on that candidate's own log, and the same ranking rule is applied.
    """
    last = result.rounds[-1]
    if not last.candidates:
        return None
    support = settings.min_support
    runs = []
    ledgers: dict[str, list[Ledger]] = {op: [] for op in problem.operators}
    views: dict[str, list[View]] = {op: [] for op in problem.operators}
    chosen: dict[str, list[DBN]] = {op: [] for op in problem.operators}
    for place in (0, 1):
        index = {}
        for op in problem.operators:
            order = sorted(last.candidates[op], key=lambda c: c.rank)
            index[op] = order[min(place, len(order) - 1)].index
            chosen[op].append(result.candidates[op][index[op]])
        model = ModelSet({op: chosen[op][place] for op in problem.operators})
        hook, history, sizes = collect_with_sizes(
            problem, model, settings, [seed, FINAL_RUN + 1 + place]
        )
        evaluations = history_of(history)
        for op in problem.operators:
            table = hook.tables[op]
            arrays = table.arrays()
            view = view_of(table, arrays, arrays["scope"], list(table.columns))
            views[op].append(view)
            ledgers[op].append(
                model_test(view, model[op], op, full_state=settings.full_state,
                           limit=settings.joint_search)
            )
        runs.append(
            {"place_on_shared_log": place, "candidate": index, **reached(evaluations),
             "table_sizes": sizes, "determinism": hook.determinism.summary(),
             "own_log": {op: {"groups_by_status": ledgers[op][place].group_counts(support),
                              "open_or_unfixable": ledgers[op][place].open(support),
                              "rows_in_scope": ledgers[op][place].rows,
                              "kept": list(ledgers[op][place].kept)}
                         for op in problem.operators}}
        )  # fmt: skip
    holds: dict[str, dict[str, Any]] = {}
    for op in problem.operators:
        if len(last.candidates[op]) < 2:
            holds[op] = {"outcome": ONE_CANDIDATE}  # nothing to rank
            continue
        # The ranking's numbers of each place, taken on its own log. Three outcomes: the
        # first place is still strictly ahead, the two are level on every number, or the
        # order has turned round. (Kept variables and edges do not depend on the log.)
        numbers = [
            own_log_numbers(views[op][i], chosen[op][i], op, settings, ledgers[op][i])
            for i in (0, 1)
        ]
        name = (
            "numbers_shares_kept_unsupported_edges" if settings.scoring == SHARES
            else "numbers_open_kept_edges"
        )  # fmt: skip
        holds[op] = {"outcome": outcome_of(numbers), name: numbers}
    # On the shared log each candidate was first repaired by the loop; on its own log here
    # the model test is run as it is, with no repair. The two are not the same measure.
    return {"runs": runs, "ranking": holds, "repair_on_own_logs": False}


def _is_variable(name: str) -> bool:
    """Arguments of atoms and node patterns: variables start with an upper-case letter."""
    return name[:1].isupper()


def static_role_nodes(problem: Problem, operator: str) -> list[str]:
    """The static predicates of the operator's own arguments (condition 1g+static).

    A role node (a predicate of the operator's argument) is static when no add or delete
    effect of any operator of the domain description (the planner's operators) can match
    its pattern: same predicate and arity, and at every position equal constants, or
    types that agree (a constant's type from the domain's objects, a variable's from the
    operator's parameters or the node's variable types; an untyped variable matches any).
    Nodes the domain already lists as static are not role nodes of interest and are left out.
    """
    specs = problem.planner.operators
    roles = dict(specs[operator].params)
    state = problem.domain.reset(np.random.default_rng(0))
    kinds = {o.name: o.type for o in state.objects}

    def type_of(arg: str, types: dict[str, str]) -> str | None:
        return types.get(arg) if _is_variable(arg) else kinds.get(arg)

    def matches(pattern: Any, types: dict[str, str], effect: Any, own: dict[str, str]) -> bool:
        if pattern.pred != effect.pred or len(pattern.args) != len(effect.args):
            return False
        for n, e in zip(pattern.args, effect.args, strict=True):
            if not _is_variable(n) and not _is_variable(e):
                if n != e:
                    return False
                continue
            a, b = type_of(n, types), type_of(e, own)
            if a is not None and b is not None and a != b:
                return False
        return True

    effects = [(atom, dict(spec.params)) for spec in specs.values()
               for atom in (*spec.add, *spec.delete)]  # fmt: skip
    found = []
    for node in problem.node_sets()[operator].now:
        if node.kind != "role" or node.static:
            continue
        types = {**dict(node.var_types), **roles}
        if not any(matches(node.pattern, types, atom, own) for atom, own in effects):
            found.append(node.name)
    return found


@traced
def starting(
    problem: Problem, drop: str, condition: str, out: Path, seed: int,
    prompt_dir: Path = EXP1_PROMPT_DIR, generation_rule: str = "mod3",
) -> dict[str, list[DBN]]:
    """The starting DBNs per operator.

    The file's DBN (with ``drop`` one edge of one operator is taken away), or in the LLM
    conditions the stored DBNs of ``scripts/dynabs_exp1_generate.py`` (the generation of
    ``seed``).
    """
    if condition in FROM_LLM:
        return llm_starting(problem, out, generation_of(seed, generation_rule), prompt_dir)
    if condition == EMPTY:
        return {op: [make_dbn(nodes, {})] for op, nodes in problem.node_sets().items()}
    if condition == PDDL:
        return {op: [start.dbn] for op, start in pddl_starts(problem).items()}
    if condition == EMPTY_ACTION:
        return {
            op: [make_dbn(restrict(nodes), {"reward": ["action"], "terminated": ["action"]})]
            for op, nodes in problem.node_sets().items()
        }  # fmt: skip
    if condition == STATIC:
        return {
            op: [make_dbn(nodes, {target: static_role_nodes(problem, op)
                                  for target in ("reward", "terminated")})]
            for op, nodes in problem.node_sets().items()
        }  # fmt: skip
    assert problem.dbn_dir is not None
    generator = FileGenerator(problem.dbn_dir, problem.node_sets())
    found = {op: generator.propose(op) for op in problem.operators}
    if drop:
        operator, parent, target = drop.split("|")
        dbn = found[operator][0]
        if parent not in dbn.parents.get(target, ()):
            raise ValueError(f"the file DBN of {operator} has no edge {parent} -> {target}")
        found[operator] = [without_edge(dbn, parent, target)]
    return found


def history_of(history: Any) -> list[dict[str, Any]]:
    """The evaluations of a training run as plain data."""
    points: list[TrainingPoint] = list(history)
    return [
        {"steps": p.env_steps, "episodes": p.episodes, "return": round(p.eval.return_mean, 4),
         "success": p.eval.success_rate}
        for p in points
    ]  # fmt: skip


def ledger_of(ledger: Ledger, support: int) -> dict[str, Any]:
    """A ledger as plain data: groups by status, pairs by kind, and the groups themselves."""
    return {
        "kept": list(ledger.kept),
        "rows": ledger.rows,
        "groups_seen": ledger.cells,
        "not_compared": list(ledger.not_compared),
        "groups_by_status": ledger.group_counts(support),
        # Each pair of rows once; and once per target it differs in.
        "pairs": ledger.pair_counts(support),
        "pairs_per_target": ledger.pair_counts(support, per_target=True),
        "pairs_compared": ledger.pairs_compared,
        "seconds": ledger.seconds,
        "groups": [
            {"key": repr((c.abstract_key, c.action)), "status": c.status,
             "pairs": dataclasses.asdict(c.pair_counts) if c.pair_counts else None,
             "distinct_ground_states": c.distinct, "rows": c.rows, "support": c.support,
             "proven": list(c.proven), "constraints": [list(s) for s in c.constraints]}
            for c in ledger.joint_supported(support)
        ],
        "conflicts_per_target": [
            {"key": repr((c.abstract_key, c.action)), "target": c.target, "status": c.status,
             "pairs": dataclasses.asdict(c.pair_counts) if c.pair_counts else None}
            for c in ledger.supported(support)
        ],
    }  # fmt: skip


def report_of(report: EdgeReport | None) -> dict[str, Any] | None:
    """An edge report as plain data."""
    if report is None:
        return None
    return {
        "missing": [
            {"target": e.target, "variable": e.variable, "candidates": list(e.candidates),
             "status": e.status, "support": e.support}
            for e in report.of_kind(MISSING)
        ],
        "no_parents": [e.target for e in report.of_kind(NO_PARENTS)],
        "unsupported": [
            {"target": e.target, "parent": e.variable, "coverage": e.coverage, "varied": e.varied}
            for e in report.of_kind(UNSUPPORTED)
        ],
    }  # fmt: skip


def state_of(state: UpdateState) -> dict[str, Any]:
    """The edge changes of one candidate, with counts per basis and the LLM picks."""
    return {
        "changes": [dataclasses.asdict(c) for c in state.changes],
        # Every tie seen so far, also one that a later edge has met.
        "ties_seen": [dataclasses.asdict(t) for t in state.ties],
        "counts_per_basis": state.counts(),
        "picks": [dataclasses.asdict(p) for p in state.picks],
        "unconfirmed_picks": [dataclasses.asdict(p) for p in state.unconfirmed()],
    }


def round_of(record: RoundRecord, support: int) -> dict[str, Any]:
    """One round as plain data."""
    return {
        "round": record.round,
        "steps": record.steps,
        "rows": record.rows,
        "determinism": record.determinism,
        "evaluations": history_of(record.history),
        "trained_on": record.trained_on,
        "best": record.best,
        "schedule": record.schedule,
        # Only with a warm start (Settings.warm_start), so default records are unchanged.
        **({"warm_start": record.warm} if record.warm is not None else {}),
        "candidates": {
            op: [
                {"index": c.index, "before": c.before, "after": c.after, "changes": c.changes,
                 "rank": c.rank, "ranked": dataclasses.asdict(c.ranked),
                 "ledger": ledger_of(c.ledger, support), "edge_report": report_of(c.edge_report),
                 # Before any repair in this round: what the starting DBN was missing.
                 "first_edge_report": report_of(c.first_edge_report),
                 "open_ties": [dataclasses.asdict(t) for t in c.open_ties]}
                for c in found
            ]
            for op, found in record.candidates.items()
        },
    }  # fmt: skip


def store(folder: Path, label: str, hook: RoundHook) -> None:
    """Write the rows of every operator of one training run."""
    folder.mkdir(parents=True, exist_ok=True)
    for operator, table in hook.tables.items():
        assert isinstance(table, CertRows)
        extra = {"hidden_values": list(table.hidden_values), "ground_ids": table.ground_ids}
        save_rows(folder / f"{label}_{operator}", table, extra)


def reached(evaluations: list[dict[str, Any]]) -> dict[str, Any]:
    """The final greedy return and the first evaluation that was at least as good."""
    if not evaluations:
        return {"final_return": None, "steps_to_reach_it": None, "final_success": None,
                "steps_to_success_0.9": None, "best_return": None}  # fmt: skip
    final = evaluations[-1]
    first = next(e["steps"] for e in evaluations if e["return"] >= final["return"])
    # An evaluation is 20 episodes, so one failed episode moves the return a lot; the
    # first evaluation with nine successes in ten is given beside it.
    solved = next((e["steps"] for e in evaluations if e["success"] >= SOLVED), None)
    return {"final_return": final["return"], "steps_to_reach_it": first,
            "final_success": final["success"], "steps_to_success_0.9": solved,
            "best_return": max(e["return"] for e in evaluations)}  # fmt: skip


@traced
def one_run(
    domain: str, passengers: int, seed: int, condition: str, drop: str, out: Path, rows: bool,
    steps: int | None = None, final_steps: int | None = None, starts_dir: Path | None = None,
    final_schedule: str = "fitted",
    loop_changes: dict[str, Any] | None = None,
    total_steps: int | None = None,
    eval_every: int | None = None,
    generation_rule: str = "mod3",
    slip_prob: float = 0.0,
    fickle_prob: float = 0.0,
    prompt_dir: Path = EXP1_PROMPT_DIR,
) -> Path:
    """Run the loop once and write its record.

    ``steps`` sets the steps of each round's learner (default ``STEPS[domain]``),
    ``final_steps`` those of the final training (default: the same as a round), and
    ``starts_dir`` the folder holding the stored LLM generations (default ``out``); the
    step-budget sweep uses all three. With ``final_schedule`` "fitted" (the default) the
    final training is run twice, with the domain's schedule (its rows are stored, its
    episodes counted) and with the fitted schedule; the record's ``final_training`` is the
    fitted one and ``final_training_domain_schedule`` the other. ``total_steps``, if given,
    replaces ``final_steps``: the final training gets what the rounds leave of it.
    ``slip_prob`` and ``fickle_prob`` make Taxi the Fickle Taxi (recorded in the record's
    ``domain_config``). ``prompt_dir``: the prompt text the stored LLM generation was made
    with (its rules are checked; the LLM tie-break uses them).
    """
    if final_schedule not in FINAL_SCHEDULES:
        raise ValueError(f"final_schedule is one of {FINAL_SCHEDULES}, not {final_schedule!r}")
    name = run_name(domain, passengers, condition, seed, drop)
    problem = problem_of(domain, passengers, condition, slip_prob, fickle_prob)
    if eval_every is not None:  # finer evaluation (pilots); the learner is unchanged
        problem = dataclasses.replace(problem, eval_every=eval_every)
    settings = settings_of(domain, condition)
    if steps is not None:
        settings = dataclasses.replace(settings, steps_per_round=steps)
    # Follow-up conditions: patience, round limit, round-0 choice (``Settings``).
    if loop_changes:
        settings = dataclasses.replace(settings, **loop_changes)
    final_settings = (settings if final_steps is None
                      else dataclasses.replace(settings, steps_per_round=final_steps))  # fmt: skip
    # The final training's first run always has the domain's schedule (its fitted run
    # follows below), also when the rounds use the fitted one.
    final_settings = dataclasses.replace(final_settings, round_schedule="domain")
    starts_dir = starts_dir or out
    raw = out / "raw" / name
    began = time.monotonic()
    from_llm = condition in FROM_LLM
    generation = generation_of(seed, generation_rule) if from_llm else None
    # Hash of the generation file as it is before the run (None in the file conditions).
    used = (load_generation(problem, starts_dir, generation, prompt_dir)[1]
            if generation is not None
            else None)  # fmt: skip
    breaker = None
    if condition == "1c":
        assert generation is not None
        breaker = tie_breaker_of(problem, out, name, settings, generation, starts=starts_dir,
                                 prompt_dir=prompt_dir)  # fmt: skip
    starts = starting(problem, drop, condition, starts_dir, seed, prompt_dir=prompt_dir,
                      generation_rule=generation_rule)  # fmt: skip
    result: RunResult = run(
        problem, starts, settings, seed, tie_breaker=breaker,
        on_round=(lambda r, hook: store(raw, f"round_{r}", hook)) if rows else None,
    )  # fmt: skip
    loop_seconds = round(time.monotonic() - began, 1)
    note(f"{name}: stopped ({result.stop}: {result.detail}) after {len(result.rounds)} round(s)")
    if total_steps is not None:
        left = total_steps - len(result.rounds) * settings.steps_per_round
        if left <= 0:
            raise ValueError(f"the rounds used the whole budget of {total_steps} steps")
        final_settings = dataclasses.replace(final_settings, steps_per_round=left)
    # The final training on the final abstraction: a fresh learner, or with a warm start
    # one started from every training step the rounds recorded, as a round would be.
    hook, history, sizes = collect_with_sizes(problem, result.final, final_settings,
                                              [seed, FINAL_RUN], result.warm)  # fmt: skip
    if rows:
        store(raw, "final", hook)
    evaluations = history_of(history)
    domain_final = {
        "schedule": "domain", "schedule_text": repr(problem.schedule),
        "steps": final_settings.steps_per_round,
        "evaluations": evaluations, **reached(evaluations), "table_sizes": sizes,
        "determinism": hook.determinism.summary(), "rows_stored": rows,
        **({"warm_start": result.warm.last} if result.warm is not None else {}),
    }  # fmt: skip
    # The fitted run trains a fresh learner; with a warm start only the warm-started run
    # (the domain's schedule) is made, so the record holds the learner the curves show.
    if final_schedule == "fitted" and result.warm is None:
        final_training = fitted_training(problem, result.final, final_settings.steps_per_round,
                                         seed, evaluations[-1]["episodes"])  # fmt: skip
        other: dict[str, Any] | None = domain_final
    else:
        final_training, other = domain_final, None
    support = settings.min_support
    # Condition 1b only: does the ranking of the shared log hold on the candidates' own logs?
    retrained = retrain_top_two(problem, result, settings, seed) if condition == "1b" else None
    asked = None
    if breaker is not None:
        reviser = breaker.reviser
        assert isinstance(reviser, TranscriptReviser)
        asked = {"calls": breaker.calls, "replayed_from_disk": reviser.replayed,
                 "unreadable": [[t, list(c)] for t, c in breaker.unreadable]}  # fmt: skip
    record = {
        "run": name, "domain": domain, "passengers": passengers if domain == "taxi" else None,
        "seed": seed, "condition": condition, "dropped_edge": drop or None,
        "git_hash": _git_hash(), "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
        "settings": dataclasses.asdict(settings), "eval_every": problem.eval_every,
        **describe(problem),
        "stop": result.stop, "detail": result.detail, "loop_seconds": loop_seconds,
        "rounds": [round_of(r, support) for r in result.rounds],
        "candidates": {
            op: [
                {"final": to_dict(dbn), "kept": sorted(unroll(dbn)), "edges": edge_count(dbn),
                 **state_of(result.states[op][i])}
                for i, dbn in enumerate(found)
            ]
            for op, found in result.candidates.items()
        },
        "final": {
            op: {"dbn": to_dict(dbn), "kept": sorted(unroll(dbn)), "edges": edge_count(dbn)}
            for op, dbn in result.final.dbns.items()
        },
        "final_training": final_training,
        "final_training_domain_schedule": other,
        "tie_breaker": asked,
        "top_two_retrained": retrained,
        # The LLM conditions only (None otherwise): which stored starting DBNs were used.
        "generation": generation,
        "generation_rule": generation_rule if from_llm else None,
        "generation_sha256": used,
        "starts_dir": str(starts_dir) if from_llm else None,
        "prompt_dir": str(prompt_dir) if from_llm else None,
        # The starting DBNs of the LLM and PDDL conditions (None otherwise).
        "starting": {op: [to_dict(d) for d in found] for op, found in starts.items()}
        if from_llm or condition in (PDDL, EMPTY_ACTION) else None,
    }  # fmt: skip
    path = out / "runs" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1, default=str))
    return path


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run inside a run log."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--domain", choices=DOMAINS, required=True)
    parser.add_argument("--passengers", type=int, default=1)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--condition", choices=sorted(CONDITIONS), required=True)
    parser.add_argument("--drop", default="", help='"operator|parent|target" (condition 1e)')
    parser.add_argument("--out", default="results/dynabs/exp1")
    parser.add_argument("--no-rows", action="store_true", help="do not store the rows")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing record")
    parser.add_argument("--steps-per-round", type=int, default=None,
                        help="steps of each round's learner (default: the domain's)")
    parser.add_argument("--final-steps", type=int, default=None,
                        help="steps of the final training (default: as a round)")
    parser.add_argument("--total-steps", type=int, default=None,
                        help="budget of rounds plus final training (replaces --final-steps)")
    parser.add_argument("--patience", type=int, default=None,
                        help="rounds without change before the run stops (default 1)")
    parser.add_argument("--round-limit", type=int, default=None, help="default 10")
    parser.add_argument("--round0", choices=("first", "largest_kept"), default=None,
                        help="candidate trained in round 0 (default first)")
    parser.add_argument("--tie-break", choices=("wait", "llm", "persist2", "coarsest"),
                        default=None, help="tie rule in place of the condition's")
    parser.add_argument("--round-schedule", choices=("domain", "fitted", "steps"), default=None,
                        help="schedule of each round's learner (default domain)")
    parser.add_argument("--warm-start", choices=("none", "projection", "offline"), default=None,
                        help="initialization of each round's learner (default none: fresh)")
    parser.add_argument("--warm-sweeps", type=int, default=None,
                        help="sweeps of the offline warm start (default 10)")
    parser.add_argument("--step-replay", type=int, default=None,
                        help="replay updates after each online update (default 0)")
    parser.add_argument("--epsilon-schedule", choices=("restart", "global"), default=None,
                        help="restart exploration with every learner (default) or continue it")
    parser.add_argument("--refine", choices=("on", "off"), default=None,
                        help="off: keep the starting DBNs (frozen control; default on)")
    parser.add_argument("--eval-every", type=int, default=None,
                        help="steps between evaluations (default: the domain's)")
    parser.add_argument("--final-schedule", choices=FINAL_SCHEDULES, default="fitted",
                        help="schedule of the reported final training (default: fitted)")
    parser.add_argument("--full-state", choices=("on", "off"), default=None,
                        help="the pair-level rule over the full ground state (default on); "
                             "off: the earlier rule, rows compared in scope only")
    parser.add_argument("--starts", default=None,
                        help="folder of the stored LLM generations (default: --out)")
    parser.add_argument("--generation-rule", choices=GENERATION_RULES, default="mod3",
                        help="LLM generation of a seed: seed mod 3 (default) or seed - 3000")
    parser.add_argument("--slip-prob", type=float, default=0.0,
                        help="Taxi: probability a move slips sideways (Fickle Taxi: 0.2)")
    parser.add_argument("--fickle-prob", type=float, default=0.0,
                        help="Taxi: probability a passenger changes destination (Fickle: 0.3)")
    parser.add_argument("--refinement", choices=("exact", "epsilon", "stochastic"),
                        default=None, help="edge rules (default exact); stochastic ranks by "
                        "penalised likelihood")
    parser.add_argument("--epsilon", type=float, default=None,
                        help="tolerance of the epsilon and stochastic refinements, in nats")
    parser.add_argument("--prompt-dir", default=str(EXP1_PROMPT_DIR),
                        help="prompt text the stored LLM generations were made with "
                        "(default Generate/prompts/exp1; Fickle Taxi: Generate/prompts/exp1_fickle)")
    args = parser.parse_args(argv)
    if (args.condition == "1e") != bool(args.drop):
        parser.error("--drop goes with condition 1e, and only with it")
    out = Path(args.out)
    name = run_name(args.domain, args.passengers, args.condition, args.seed, args.drop)
    if (out / "runs" / f"{name}.json").exists() and not args.overwrite:
        parser.error(f"the record of {name} exists; pass --overwrite to replace it")
    with run_log("dynabs_exp1", out, sys.argv[1:] if argv is None else argv):
        path = one_run(
            args.domain,
            args.passengers,
            args.seed,
            args.condition,
            args.drop,
            out,
            not args.no_rows,
            args.steps_per_round,
            args.final_steps,
            Path(args.starts) if args.starts else None,
            args.final_schedule,
            {k: v for k, v in (("patience", args.patience), ("round_limit", args.round_limit),
                               ("round0", args.round0),
                               ("round_schedule", args.round_schedule),
                               ("warm_start", args.warm_start),
                               ("warm_sweeps", args.warm_sweeps),
                               ("step_replay", args.step_replay),
                               ("epsilon_schedule", args.epsilon_schedule),
                               ("refine", None if args.refine is None else args.refine == "on"),
                               ("tie_break", args.tie_break),
                               ("full_state", None if args.full_state is None
                                else args.full_state == "on"),
                               ("refinement", args.refinement), ("epsilon", args.epsilon),
                               ("scoring", "likelihood" if args.refinement == "stochastic"
                                else None)) if v is not None},
            args.total_steps,
            args.eval_every,
            args.generation_rule,
            args.slip_prob,
            args.fickle_prob,
            Path(args.prompt_dir),
        )
        note(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
