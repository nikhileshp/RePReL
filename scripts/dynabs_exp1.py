"""Experiment 1, one run: the loop from a starting DBN on the learner's own log.

A run is one domain setting, one seed and one condition:

- ``1a``: the starting DBN of the file, ties wait, no removal;
- ``1e``: the file's DBN with one edge taken away (``--drop "operator|parent|target"``),
  otherwise as 1a.

- ``1b``: the LLM's starting DBNs (up to three per operator, sampled beforehand by
  ``scripts/dynabs_exp1_generate.py``), ties wait, no removal. At the end the two
  best-placed candidates are each trained on their own and ranked again on their own logs;
- ``1c``: as 1b, and the LLM is asked to pick among tied variables (temperature 0);
- ``1d``: as 1b with removal of unsupported edges on.

This script makes LLM calls in condition 1c only (the tie-break), every one through
``TranscriptReviser`` under ``<out>/transcripts/<run>/``. The endpoint is the one the
starting DBNs came from (``<out>/starts/<domain>/generation.json``); the key is read
from the environment variable named there and is never stored.

Settings of every run: support one, pair-level rule, edge check on. Every round's rows are
stored with what a later certificate needs. After the loop a fresh learner is trained on
the final abstraction; its evaluations give the final greedy return.

Nothing here uses an answer key: that is ``scripts/dynabs_exp1_analyse.py``.

Usage, one run per process:
    PYTHONHASHSEED=0 uv run python scripts/dynabs_exp1.py --domain taxi --passengers 1 \
        --seed 3000 --condition 1a [--drop "pickup|at(P,Location)|reward"] \
        [--out results/dynabs/exp1]

Writes ``<out>/runs/<run>.json`` and ``<out>/raw/<run>/round_<r>_<operator>.npz|.pkl``
(not in git). The run log goes to ``<out>/logs``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from dynabs_problems import DOMAINS, STEPS, make_problem, setting_name

from reprel.abstraction.dbn import DBN, load_dbn
from reprel.data_driven.stored import save_rows
from reprel.dynabs.evaluate import (
    MISSING,
    NO_PARENTS,
    UNSUPPORTED,
    EdgeReport,
    Ledger,
    model_test,
    rank,
)
from reprel.dynabs.generate import FileGenerator
from reprel.dynabs.loop import RoundRecord, RunResult, collect_with_sizes, run
from reprel.dynabs.model import ModelSet, edge_count, restrict, to_dict, without_edge
from reprel.dynabs.problem import Problem
from reprel.dynabs.rows import CertRows, RoundHook, view_of
from reprel.dynabs.settings import LLM, WAIT, Settings
from reprel.dynabs.tiebreak import LLMTieBreaker
from reprel.dynabs.unroll import unroll
from reprel.dynabs.update import UpdateState
from reprel.execution.results import TrainingPoint
from reprel.logging.runlog import _git_hash, note, run_log, traced
from reprel.verification.reviser import EndpointConfig, EndpointReviser, TranscriptReviser

# Tie-break and removal per condition.
CONDITIONS: dict[str, dict[str, Any]] = {
    "1a": {"tie_break": WAIT, "remove_edges": False},
    "1e": {"tie_break": WAIT, "remove_edges": False},
    "1b": {"tie_break": WAIT, "remove_edges": False},
    "1c": {"tie_break": LLM, "remove_edges": False},
    "1d": {"tie_break": WAIT, "remove_edges": True},
}
# The conditions that start from the LLM's stored DBNs.
FROM_LLM = ("1b", "1c", "1d")
# Seed element of the training run on the final abstraction (the rounds use 0, 1, ...).
FINAL_RUN = 1000
# Success rate of an evaluation from which a task counts as solved.
SOLVED = 0.9


def settings_of(domain: str, condition: str) -> Settings:
    """The settings of a condition: support one, pair-level rule, edge check on."""
    return Settings(
        min_support=1,
        full_state=True,
        edge_check=True,
        steps_per_round=STEPS[domain],
        **CONDITIONS[condition],
    )


def run_name(domain: str, passengers: int, condition: str, seed: int, drop: str) -> str:
    """File name of a run."""
    name = f"{condition}_{setting_name(domain, passengers)}_{seed}"
    if drop:
        cleaned = "".join(ch if ch.isalnum() else "_" for ch in drop)
        name += f"_drop_{cleaned}"
    return name


@traced
def llm_starting(problem: Problem, out: Path) -> dict[str, list[DBN]]:
    """The LLM's stored starting DBNs per operator, in the order they were first given."""
    folder = out / "starts" / problem.name
    node_sets = problem.node_sets()
    found: dict[str, list[DBN]] = {}
    for operator in problem.operators:
        files = sorted((folder / operator).glob("candidate_*.json"))
        if not files:
            raise FileNotFoundError(
                f"no stored starting DBN for {operator} under {folder}; run "
                "scripts/dynabs_exp1_generate.py first"
            )
        found[operator] = [load_dbn(path, restrict(node_sets[operator])) for path in files]
    return found


def tie_breaker_of(problem: Problem, out: Path, name: str, settings: Settings) -> LLMTieBreaker:
    """The LLM tie-break of one run, on the endpoint the starting DBNs came from."""
    stored = json.loads((out / "starts" / problem.name / "generation.json").read_text())
    # Same endpoint and model; only the temperature differs (0 for a pick).
    endpoint = EndpointConfig(**{**stored["endpoint"], "temperature": settings.tie_temperature})
    reviser = TranscriptReviser(out / "transcripts" / name, EndpointReviser(endpoint))
    rules = next(iter(problem.prompts().values())).rules
    return LLMTieBreaker(reviser, rules=rules)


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
            ledgers[op].append(
                model_test(view, model[op], op, full_state=True, limit=settings.joint_search)
            )
        runs.append(
            {"place_on_shared_log": place, "candidate": index, **reached(evaluations),
             "table_sizes": sizes, "determinism": hook.determinism.summary(),
             "own_log": {op: {"groups_by_status": ledgers[op][place].group_counts(support),
                              "open_or_unfixable": ledgers[op][place].open(support),
                              "kept": list(ledgers[op][place].kept)}
                         for op in problem.operators}}
        )  # fmt: skip
    holds: dict[str, dict[str, Any] | None] = {}
    for op in problem.operators:
        if len(last.candidates[op]) < 2:
            holds[op] = None  # one candidate only: nothing to rank
            continue
        again = rank(chosen[op], ledgers[op], support)
        # The rule's three numbers per place; "holds" when place 0 is still first.
        holds[op] = {"first_on_own_logs": again[0].index, "holds": again[0].index == 0,
                     "numbers": [dataclasses.asdict(r) for r in again]}  # fmt: skip
    return {"runs": runs, "ranking": holds}


@traced
def starting(problem: Problem, drop: str, condition: str, out: Path) -> dict[str, list[DBN]]:
    """The starting DBNs per operator.

    The file's DBN (with ``drop`` one edge of one operator is taken away), or in the LLM
    conditions the stored DBNs of ``scripts/dynabs_exp1_generate.py``.
    """
    if condition in FROM_LLM:
        return llm_starting(problem, out)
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
        "candidates": {
            op: [
                {"index": c.index, "before": c.before, "after": c.after, "changes": c.changes,
                 "rank": c.rank, "ranked": dataclasses.asdict(c.ranked),
                 "ledger": ledger_of(c.ledger, support), "edge_report": report_of(c.edge_report),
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
    domain: str, passengers: int, seed: int, condition: str, drop: str, out: Path, rows: bool
) -> Path:
    """Run the loop once and write its record."""
    name = run_name(domain, passengers, condition, seed, drop)
    problem = make_problem(domain, passengers)
    settings = settings_of(domain, condition)
    raw = out / "raw" / name
    began = time.monotonic()
    breaker = tie_breaker_of(problem, out, name, settings) if condition == "1c" else None
    result: RunResult = run(
        problem, starting(problem, drop, condition, out), settings, seed, tie_breaker=breaker,
        on_round=(lambda r, hook: store(raw, f"round_{r}", hook)) if rows else None,
    )  # fmt: skip
    loop_seconds = round(time.monotonic() - began, 1)
    note(f"{name}: stopped ({result.stop}: {result.detail}) after {len(result.rounds)} round(s)")
    # A fresh learner on the final abstraction: the final greedy return.
    hook, history, sizes = collect_with_sizes(problem, result.final, settings, [seed, FINAL_RUN])
    if rows:
        store(raw, "final", hook)
    evaluations = history_of(history)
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
        "settings": dataclasses.asdict(settings),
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
        "final_training": {
            "evaluations": evaluations, **reached(evaluations), "table_sizes": sizes,
            "determinism": hook.determinism.summary(),
        },
        "tie_breaker": asked,
        "top_two_retrained": retrained,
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
    args = parser.parse_args(argv)
    if (args.condition == "1e") != bool(args.drop):
        parser.error("--drop goes with condition 1e, and only with it")
    out = Path(args.out)
    with run_log("dynabs_exp1", out, sys.argv[1:] if argv is None else argv):
        path = one_run(
            args.domain,
            args.passengers,
            args.seed,
            args.condition,
            args.drop,
            out,
            not args.no_rows,
        )
        note(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
