"""LARGO on any domain: planner episodes with random actions, refine, then the a*-drop.

For every operator of the domain's planner and every start (empty, PDDL), with the
deterministic rule (remove; singleton, else join tie, else cover; remove):

1. Data: episodes follow the HTN plan, acting at random inside each subtask (the planner's
   own state distribution); every grounding of an operator adds rows to its pooled table.
   Columns: scope atoms, name-free other-object columns and the join nodes.
2. Refine until no edge changes; record the stop test ("no counterexample left").
3. The model-irrelevant kept set (the main result), and, as an extra, the greedy
   a*-irrelevant drop (``reprel.largo.compress``) with the share of (abstract state, action)
   pairs the data cover: the drop assumes the data cover the subtask.

Writes ``summary.md`` (one line per operator x start x seed), start/final DBN pictures and
JSON, and ``kept.json`` (model-irrelevant kept set and final vector per run).

Usage:
    uv run python -m reprel.scripts.largo_run --domain taxi --passengers 3 --rows 15000 \
        --seeds 0,1,2,3,4 --out results/largo/taxi
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from reprel.abstraction.node_abstraction import NodeAbstraction
from reprel.abstraction.nodes import ACTION, build_node_sets
from reprel.abstraction.none import NoAbstraction
from reprel.agents.agent_pool import AgentPool
from reprel.agents.q_learning import CountAgent, RandomAgent
from reprel.execution.executor import ExecutorConfig, RePReLExecutor
from reprel.largo.compress import abstract_model, greedy_drop
from reprel.largo.deterministic import DeterministicSettings, no_counterexample_left, refine_target
from reprel.largo.graph import LiftedGraph
from reprel.largo.render import save
from reprel.largo.scope import join_columns
from reprel.largo.table import PooledTable, RowHook, scope_columns
from reprel.llm_start.pddl_start import pddl_starts
from reprel.problems import Problem, make_problem

PDDL_PRIOR = 0.9


def collect(
    problem: Problem,
    rows: int,
    seed: int,
    max_episodes: int = 50_000,
    op_steps: int = 50,
    kept: dict[str, frozenset[str]] | None = None,
    cap: bool = False,
    plain: bool = False,
) -> dict[str, PooledTable]:
    """Pooled tables of every operator from planner episodes.

    Without ``kept``: random actions. With ``kept`` (operator -> node names): inside each
    subtask the least-tried action of the current kept abstract state (``CountAgent``), so
    the drop test's value computation sees every action of every reached state.
    """
    specs = problem.planner.operator_specs
    nodes = build_node_sets(problem.domain, specs)
    hook = RowHook(
        problem.domain,
        specs,
        nodes,
        problem.executor.semantics,
        # plain: lifted TRIM without relational nodes (no joins, no other-object columns).
        columns=(lambda ns: scope_columns(ns, others=False)) if plain
        else (lambda ns: scope_columns(ns) + join_columns(ns)),
        cap=rows if cap else None,
    )
    n = problem.domain.n_actions
    if kept is None:
        abstraction, pool = NoAbstraction(), AgentPool(lambda: RandomAgent(n))
    else:
        abstraction = NodeAbstraction(kept, nodes, other_names="erased")
        pool = AgentPool(lambda: CountAgent(n))
    executor = RePReLExecutor(
        problem.domain,
        problem.planner,
        abstraction,
        pool,
        ExecutorConfig(max_operator_steps=op_steps, max_replans=20),
    )
    rng = np.random.default_rng(seed)
    for _ in range(max_episodes):
        executor.run_episode(rng, epsilon=1.0, learn=False, logger=hook)
        if min(t.n_in_scope for t in hook.tables.values()) >= rows:
            break
    return hook.tables


def start_graph(problem: Problem, operator: str, kind: str, table: PooledTable) -> LiftedGraph:
    """The empty start, or the operator's PDDL start restricted to the table's columns."""
    spec = next(s for s in problem.planner.operator_specs if s.name == operator)
    roles = [v for v, _ in spec.params]
    atoms = [lit.atom for lit in spec.preconditions] + list(spec.add) + list(spec.delete)
    definition = [
        (a.pred, tuple(x if x in roles or not x[:1].isupper() else None for x in a.args))
        for a in atoms
    ]
    if kind == "empty":
        return LiftedGraph.from_edges([], default_prior=0.5, roles=roles, definition=definition)
    dbn = pddl_starts(problem.domain, problem.planner)[operator].dbn
    names, targets = set(table.column_names()), set(table.target_names())
    edges = [(a, b) for a, b in dbn.edges() if a in names and b in targets and a != ACTION]
    return LiftedGraph.from_edges(
        edges, priors={e: PDDL_PRIOR for e in edges}, default_prior=0.5, roles=roles,
        definition=definition,
    )


COVER_SCORE = "definition"  # set by --cover-score


def refine(table: PooledTable, graph: LiftedGraph, rounds: int = 6) -> int:
    statics = [c.name for c in table.columns if c.static]
    settings = DeterministicSettings(cover_score=COVER_SCORE)
    for r in range(rounds):
        before = graph.edges()
        for target in graph.targets(statics, table.derived()):
            refine_target(table, graph, target, settings)
        if graph.edges() == before:
            return r + 1
    return rounds


def _short(name: str) -> str:
    return name.replace("exists ", "∃").replace(" & ", "∧")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--domain", default="taxi")
    parser.add_argument("--passengers", type=int, default=3)
    parser.add_argument("--rows", type=int, default=15_000, help="in-scope rows per operator")
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--starts", default="empty,pddl")
    parser.add_argument("--variant", default="", help="refine on this variant (make_problem)")
    parser.add_argument(
        "--cover-score", default="definition", choices=("definition", "entropy", "mdl")
    )
    parser.add_argument("--cap", action="store_true",
                        help="cut every table at --rows in-scope rows (operators reached often)")
    parser.add_argument("--plain", action="store_true",
                        help="baseline: scope atoms only (no join or other-object columns)")
    parser.add_argument("--out", default="results/largo/run")
    args = parser.parse_args(argv)
    global COVER_SCORE
    COVER_SCORE = args.cover_score
    problem = make_problem(args.domain, passengers=args.passengers, variant=args.variant)
    out = Path(args.out)
    lines = [
        f"# LARGO on {args.domain}"
        + (f", {args.passengers} passengers" if args.domain == "taxi" else "")
        + f", {args.rows} in-scope rows per operator, planner episodes with random actions\n",
        "| operator | seed | start | R / β parents | kept (model-irrelevant) | no cex left "
        "| (s,a) coverage | a*-drop (only where coverage holds) | rows | s |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    record: list[dict] = []
    for seed in map(int, args.seeds.split(",")):
        tables = collect(problem, args.rows, seed, cap=args.cap, plain=args.plain)
        for op, table in tables.items():
            statics = [c.name for c in table.columns if c.static]
            derived = table.derived()
            for start in args.starts.split(","):
                t0 = time.time()
                g = start_graph(problem, op, start, table)
                stem = out / f"{op}__seed{seed}__{start}"
                save(g, table.columns, f"{op} start: {start}", f"{stem}__start")
                refine(table, g)
                done = no_counterexample_left(table, g)
                kept = sorted(g.kept(statics, derived))
                dyn_kept = [k for k in kept if k not in statics]
                model = abstract_model(table, dyn_kept) if dyn_kept else None
                coverage = (
                    len(model.step) / (len(model.key) * problem.domain.n_actions) if model else 1.0
                )
                dyn, _ = greedy_drop(table, dyn_kept, problem.gamma) if dyn_kept else ([], [])
                final = sorted([*dyn, *(k for k in kept if k in statics)])
                save(g, table.columns, f"{op}, {start}, seed {seed}, {table.n} rows", stem)
                beta = sorted(g.pa("terminated") | g.pa("reward"))
                lines.append(
                    f"| {op} | {seed} | {start} | {', '.join(map(_short, beta)) or 'none'} | "
                    f"{', '.join(map(_short, kept))} | {'yes' if done else 'no'} | "
                    f"{coverage:.0%} | "
                    f"{', '.join(map(_short, final)) or 'none'} | {table.n_in_scope} | "
                    f"{time.time() - t0:.0f} |"
                )
                print(lines[-1], flush=True)
                record.append(
                    {"operator": op, "seed": seed, "start": start, "kept": kept,
                     "final": final, "no_counterexample_left": done, "rows": table.n_in_scope,
                     "coverage": coverage, "edges": [list(e) for e in sorted(g.edges())]}
                )
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    (out / "kept.json").write_text(json.dumps(record, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
