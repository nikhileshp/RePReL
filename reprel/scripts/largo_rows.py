"""Rows needed: refine on the first n in-scope rows of the same data, for growing n.

For every operator x start x seed: the kept set, whether the stop test passes and the time
of refinement alone (start graph + refine + stop test), at each n. "Rows needed" = the
smallest n from which the stop test passes and the kept set equals the one at the largest
n. Writes ``rows.md`` and ``rows.json``.

Usage:
    uv run python -m reprel.scripts.largo_rows --domain taxi --passengers 3 \
        --sizes 500,1000,2000,4000,8000,15000 --seeds 0,1,2,3,4 --out results/archive/largo/rows/taxi
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np

from reprel.largo.deterministic import no_counterexample_left
from reprel.largo.table import PooledTable
from reprel.problems import make_problem
from reprel.scripts.largo_run import collect, refine, start_graph


def head(table: PooledTable, n: int) -> PooledTable:
    """The table cut after its n-th in-scope row (same coders)."""
    idx = np.flatnonzero(np.asarray(table.in_scope))
    end = int(idx[n - 1]) + 1 if n <= len(idx) else table.n
    cut = {
        f.name: getattr(table, f.name)[:end]
        for f in dataclasses.fields(table)
        if isinstance(getattr(table, f.name), list) and f.name not in ("columns",)
    }
    cut["_others"], cut["_world"] = [], []
    new = dataclasses.replace(table, **cut, _now={}, _next={})
    new._now = {k: v[:end] for k, v in table._now.items()}
    new._next = {k: v[:end] for k, v in table._next.items()}
    new._coders = table._coders
    return new


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--domain", default="taxi")
    parser.add_argument("--passengers", type=int, default=3)
    parser.add_argument("--sizes", default="500,1000,2000,4000,8000,15000")
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--starts", default="empty,pddl")
    parser.add_argument("--out", default="results/archive/largo/rows")
    args = parser.parse_args(argv)
    sizes = [int(x) for x in args.sizes.split(",")]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for seed in map(int, args.seeds.split(",")):
        problem = make_problem(args.domain, passengers=args.passengers)
        tables = collect(problem, max(sizes), seed)
        for op, full in tables.items():
            statics = [c.name for c in full.columns if c.static]
            derived = full.derived()
            for start in args.starts.split(","):
                runs = []
                for n in sizes:
                    t = head(full, n)
                    t0 = time.time()
                    g = start_graph(problem, op, start, t)
                    refine(t, g)
                    ok = no_counterexample_left(t, g)
                    secs = time.time() - t0
                    runs.append({"n": n, "pass": ok, "kept": sorted(g.kept(statics, derived)),
                                 "s": round(secs, 1)})
                    print(op, start, seed, n, ok, f"{secs:.1f}s", flush=True)
                final = runs[-1]["kept"]
                need = None
                for r in reversed(runs):
                    if r["pass"] and r["kept"] == final:
                        need = r["n"]
                    else:
                        break
                records.append({"operator": op, "start": start, "seed": seed, "runs": runs,
                                "rows_needed": need})
                (out / "rows.json").write_text(json.dumps(records, indent=1))
    lines = [f"# Rows needed, {args.domain}\n",
             "| operator | start | rows needed (per seed) | refine s at " + str(max(sizes)) + " |",
             "|---|---|---|---|"]
    for op in dict.fromkeys(r["operator"] for r in records):
        for start in args.starts.split(","):
            rs = [r for r in records if r["operator"] == op and r["start"] == start]
            lines.append(f"| {op} | {start} | {', '.join(str(r['rows_needed']) for r in rs)} | "
                         f"{', '.join(str(r['runs'][-1]['s']) for r in rs)} |")
    (out / "rows.md").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
