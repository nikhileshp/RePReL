"""The Taxi pickup(P) check: rows of random play, every method, start and feature set.

For each configuration, writes the starting and the final lifted graph (PNG + JSON) and a
line of ``summary.md``:

- features: ``raw`` (scope atoms only) or ``others_joins`` (plus name-free other-passenger
  columns, rank(P) and the join nodes enumerated from the signature);
- start: ``empty`` or ``pddl`` (the PDDL start of ``reprel.llm_start.pddl_start``, edges
  restricted to the columns, priors 0.9 on its edges);
- method: ``cmi`` (BIC grow-shrink), ``single`` (singleton counterexamples and join ties),
  ``single+fb`` (plus 2N CMI when a conflict has no singleton), ``cover`` (plus, with no
  singleton, the conflict member leaving the least mixing, fewest values on ties) and
  ``scope``/``scope+fb`` (proof pairs compare scope columns only).

Usage:
    uv run python -m reprel.scripts.largo_taxi_pickup --rows 15000 --out results/largo/taxi_pickup
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from reprel.abstraction.nodes import ACTION, build_node_sets
from reprel.largo.cmi import CISettings, grow_shrink
from reprel.largo.deterministic import DeterministicSettings, no_counterexample_left, refine_target
from reprel.largo.graph import LiftedGraph
from reprel.largo.render import contact_sheet, save
from reprel.largo.scope import join_columns
from reprel.largo.table import PooledTable, replay_step, scope_columns
from reprel.llm_start.pddl_start import pddl_starts
from reprel.problems import make_problem

PDDL_PRIOR = 0.9
METHODS = ("cmi", "single", "single+fb", "cover", "scope", "scope+fb")


def collect(rows: int, features: str, passengers: int = 3, seed: int = 0) -> PooledTable:
    """Random play: each episode runs pickup(p) for every passenger from the same start."""
    p = make_problem("taxi", passengers=passengers)
    nodes = build_node_sets(p.domain, p.planner.operator_specs)["pickup"]
    cols = scope_columns(nodes, others=features != "raw")
    if features != "raw":
        cols += join_columns(nodes)
    table = PooledTable("pickup", cols, static_preds=p.domain.static_predicates)
    spec = {s.name: s for s in p.planner.operator_specs}["pickup"]
    rng = np.random.default_rng(seed)
    who = [f"p{i + 1}" for i in range(passengers)]
    while table.n < rows:
        start = p.domain.reset(rng)
        for name in who:
            op = spec.instantiate((name,))
            s = start
            for _ in range(60):
                a = p.domain.actions[rng.integers(p.domain.n_actions)]
                s = replay_step(table, p.domain, op, s, a, rng, p.executor.semantics)
                if not op.precondition_holds(s, signature=p.domain.predicates):
                    break
    return table


def start_graph(kind: str, table: PooledTable) -> LiftedGraph:
    """The empty start, or the PDDL start restricted to the table's columns."""
    if kind == "empty":
        return LiftedGraph.from_edges([], default_prior=0.5)
    p = make_problem("taxi", passengers=3)
    dbn = pddl_starts(p.domain, p.planner)["pickup"].dbn
    names = set(table.column_names())
    targets = set(table.target_names())
    edges = [(a, b) for a, b in dbn.edges() if a in names and b in targets and a != ACTION]
    return LiftedGraph.from_edges(edges, priors={e: PDDL_PRIOR for e in edges}, default_prior=0.5)


def refine(table: PooledTable, graph: LiftedGraph, method: str, rounds: int = 6) -> int:
    """Rounds until no edge changes; returns the number of rounds."""
    statics = [c.name for c in table.columns if c.static]
    for r in range(rounds):
        before = graph.edges()
        for target in graph.targets(statics, table.derived()):
            if method == "cmi":
                grow_shrink(table, graph, target, CISettings())
            else:
                settings = DeterministicSettings(
                    cmi_fallback=method.endswith("+fb"),
                    hold_others=not method.startswith("scope"),
                    cover=method.startswith("cover"),
                )
                refine_target(table, graph, target, settings)
        if graph.edges() == before:
            return r + 1
    return rounds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rows", type=int, default=15_000)
    parser.add_argument("--out", default="results/largo/taxi_pickup")
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--features", default="raw,others_joins")
    parser.add_argument("--starts", default="empty,pddl")
    args = parser.parse_args(argv)
    out = Path(args.out) / f"rows_{args.rows}"
    lines = [
        f"# Taxi pickup(P), {args.rows} rows of random play, 3 passengers\n",
        "| features | start | method | R / beta parents | kept | no counterexample left | s |",
        "|---|---|---|---|---|---|---|",
    ]
    for features in args.features.split(","):
        table = collect(args.rows, features)
        for start in args.starts.split(","):
            g0 = start_graph(start, table)
            sheet = [
                save(
                    g0,
                    table.columns,
                    f"start: {start} ({features})",
                    out / f"{features}__{start}__start",
                )
            ]
            for method in args.methods.split(","):
                g = g0.copy()
                t0 = time.time()
                rounds = refine(table, g, method)
                statics = [c.name for c in table.columns if c.static]
                title = (
                    f"final: {features}, start {start}, {method}, {table.n} rows, {rounds} rounds"
                )
                sheet.append(
                    save(g, table.columns, title, out / f"{features}__{start}__{method}__final")
                )
                beta = ", ".join(sorted(g.pa("terminated"))) or "none"
                done = no_counterexample_left(table, g)
                n_kept = len(g.kept(statics, table.derived()))
                lines.append(
                    f"| {features} | {start} | {method} | {beta} | {n_kept} | "
                    f"{'yes' if done else 'no'} | {time.time() - t0:.0f} |"
                )
                print(lines[-1], flush=True)
            contact_sheet(sheet, out / f"sheet__{features}__{start}.png")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
