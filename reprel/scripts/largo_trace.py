"""Round-by-round trace of TRIM's refinement (DBN edges and kept abstraction after each round).

Usage (repo root):
    uv run python -m reprel.scripts.largo_trace --domain taxi --operator pickup --plain \
        --out results/archive/largo/trace/taxi_pickup_plain.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from reprel.largo.deterministic import (
    DeterministicSettings,
    is_function,
    no_counterexample_left,
    refine_target,
)
from reprel.problems import make_problem
from reprel.scripts import largo_run
from reprel.scripts.largo_run import collect, start_graph


def _states(table, kept: list[str]) -> int:  # noqa: ANN001
    if not kept:
        return 1
    cols = np.stack([np.asarray(table.now(k)) for k in kept], axis=1)
    return len(np.unique(cols, axis=0))


def _snapshot(table, g) -> tuple[list[str], int, list[str]]:  # noqa: ANN001
    statics = [c.name for c in table.columns if c.static]
    derived = table.derived()
    kept = sorted(g.kept(statics, derived))
    dyn = [k for k in kept if k not in statics]
    bad = [t for t in g.targets(statics, derived) if not is_function(table, t, kept)]
    return kept, _states(table, dyn), bad


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="taxi")
    ap.add_argument("--passengers", type=int, default=3)
    ap.add_argument("--operator", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", default="empty")
    ap.add_argument("--rows", type=int, default=15_000)
    ap.add_argument("--plain", action="store_true")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    problem = make_problem(a.domain, passengers=a.passengers)
    table = collect(problem, a.rows, a.seed, plain=a.plain)[a.operator]
    g = start_graph(problem, a.operator, a.start, table)
    statics = [c.name for c in table.columns if c.static]
    settings = DeterministicSettings(cover_score=largo_run.COVER_SCORE)
    name = "plain lifted TRIM" if a.plain else "TRIM"
    cand = [c.name for c in table.columns]
    lines = [f"# {name}: {a.domain} {a.operator}, seed {a.seed}, start {a.start}, "
             f"{a.rows} rows\n", f"Candidate columns ({len(cand)}): {', '.join(cand)}\n"]
    kept, n, bad = _snapshot(table, g)
    lines.append(f"## Round 0 (start)\nedges: {len(g.edges())}; kept: {', '.join(kept) or '-'}; "
                 f"abstract states: {n}; targets with conflicts: {', '.join(bad) or 'none'}\n")
    for r in range(1, a.rounds + 1):
        before = g.edges()
        lines.append(f"## Round {r}")
        for t in g.targets(statics, table.derived()):
            rep = refine_target(table, g, t, settings)
            if rep.added or rep.removed:
                add = "; ".join(f"+{p} ({why})" for p, why in rep.added)
                rem = "; ".join(f"-{p}" for p in rep.removed)
                lines.append(f"- target `{t}`: {' '.join(x for x in (add, rem) if x)}")
        kept, n, bad = _snapshot(table, g)
        lines.append(f"\nedges: {len(g.edges())}; kept: {', '.join(kept) or '-'}; abstract states:"
                     f" {n}; targets with conflicts: {', '.join(bad) or 'none'}\n")
        if g.edges() == before:
            break
    lines.append(f"no counterexample left: {no_counterexample_left(table, g)}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
