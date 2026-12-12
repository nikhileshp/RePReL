"""Fixed-size state: replace the variable-size columns of the kept set by bounded features.

After refinement (deterministic rule, PDDL start), the kept set may hold columns whose
value grows with the number of objects (name-free sets over other objects, e.g.
``at(Q,Location)``). When the a*-drop cannot remove them, this script tries to replace them
by bounded candidates: the join nodes (``exists V. n1 & n2``, booleans) and ``any`` columns
(the set of bounded bindings of an other node, e.g. which directions hold another key),
plus every bounded scope column not yet kept. All candidates come from the signature; no
domain knowledge, no LLM (an LLM proposer can add candidates to the same list).

Writes ``features.json`` (operator -> list of column names: the learner's state) and
``summary.md``.

Usage:
    uv run python -m reprel.scripts.largo_substitute --domain boxworld --rows 15000 \
        --seeds 0 --out results/largo/substitute/boxworld
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from reprel.abstraction.nodes import build_node_sets
from reprel.largo.scope import conditioned_join_columns
from reprel.largo.substitute import any_columns, object_types, substitute, variable_size
from reprel.problems import make_problem
from reprel.scripts.largo_run import collect, refine, start_graph


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--domain", default="boxworld")
    parser.add_argument("--passengers", type=int, default=3)
    parser.add_argument("--rows", type=int, default=15_000)
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--start", default="pddl")
    parser.add_argument("--out", default="results/largo/substitute")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# Fixed-size substitution, {args.domain}, {args.rows} rows, {args.start} start\n",
        "| operator | seed | kept | variable-size | added | exact | a*-test (merged/disagree/"
        "untestable) | accepted | learner state |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    records = []
    for seed in map(int, args.seeds.split(",")):
        problem = make_problem(args.domain, passengers=args.passengers)
        nodes = build_node_sets(problem.domain, problem.planner.operator_specs)
        objects = object_types(nodes)
        tables = collect(problem, args.rows, seed)
        for op, table in tables.items():
            types = table.states[0].types()
            size = Counter(types.values())
            statics = [c.name for c in table.columns if c.static]
            g = start_graph(problem, op, args.start, table)
            refine(table, g)
            kept = sorted(g.kept(statics, table.derived()))
            var = variable_size(nodes[op], objects)
            for c in [*any_columns(nodes[op], objects, size),
                      *conditioned_join_columns(nodes[op])]:
                table.add_column(c)
            cands = [
                c.name for c in table.columns
                if c.name not in var and not c.static
            ]
            rep = substitute(table, g, kept, var, cands, problem.gamma)
            state = sorted((set(kept) - var) | set(rep.added)) if rep.accepted else kept
            a = rep.a_star
            ast = "-" if a is None else f"{a.merged}/{a.disagree}/{a.untestable}"
            lines.append(
                f"| {op} | {seed} | {', '.join(kept)} | {', '.join(rep.replaced) or '-'} | "
                f"{', '.join(rep.added) or '-'} | {'yes' if rep.exact else 'no'} | {ast} | "
                f"{'yes' if rep.accepted else 'no'} | {', '.join(state)} |"
            )
            print(lines[-1], flush=True)
            print("   residual", {k: round(v, 4) for k, v in rep.residual.items()}, flush=True)
            records.append(
                {"operator": op, "seed": seed, "kept": kept, "replaced": rep.replaced,
                 "added": rep.added, "exact": rep.exact, "accepted": rep.accepted,
                 "residual": rep.residual, "state": state,
                 "a_star": None if a is None else
                 {"merged": a.merged, "disagree": a.disagree, "untestable": a.untestable}}
            )
            (out / "features.json").write_text(json.dumps(records, indent=1))
            (out / "summary.md").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
