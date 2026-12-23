"""Grounded TRIM baseline: the same deterministic refinement on ground atoms.

One table and one graph per GROUND operator (``pickup(p1)``, ``pickup(p2)``, ...), with one
column per (non-static predicate, object in its first argument), e.g. ``at(p2,X)``: the
other arguments of that object's atoms. Static predicates are one constant column each.
No lifting, no pooling across groundings, no join nodes, no other-object set columns.

Data: the same planner episodes with random actions as ``largo_run``. Output: kept columns,
rows, abstract-state count per ground operator (``summary.md``, ``kept.json``). The learner
condition ``grounded`` in ``largo_learn`` keys each ground operator's Q-values on its kept
columns; a ground operator never seen in refinement (a new object) gets no columns.

Usage:
    uv run python -m reprel.scripts.largo_ground --domain taxi --passengers 3 --rows 15000 \
        --seeds 0 --out results/archive/largo/ground/taxi
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from collections.abc import Hashable, Mapping
from pathlib import Path

import numpy as np

from reprel.abstraction.abstraction import Abstraction
from reprel.abstraction.nodes import ACTION
from reprel.abstraction.none import NoAbstraction
from reprel.agents.agent_pool import AgentPool
from reprel.agents.q_learning import RandomAgent
from reprel.core.state import State
from reprel.execution.executor import ExecutorConfig, RePReLExecutor
from reprel.largo.deterministic import no_counterexample_left
from reprel.largo.graph import LiftedGraph
from reprel.largo.table import Column, PooledTable, outcome_of
from reprel.llm_start.pddl_start import pddl_starts
from reprel.planning.operators import OperatorInstance
from reprel.problems import Problem, make_problem
from reprel.scripts.largo_run import PDDL_PRIOR, refine

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_\-]*")


def _ground_fn(pred: str, obj: str):  # noqa: ANN202
    def value(state: State, binding: Mapping[str, str]) -> Hashable:
        return tuple(sorted(a.args[1:] for a in state.atoms_with(pred) if a.args[:1] == (obj,)))

    return value


def _static_fn(pred: str):  # noqa: ANN202
    def value(state: State, binding: Mapping[str, str]) -> Hashable:
        return tuple(sorted(a.args for a in state.atoms_with(pred)))

    return value


def ground_name(pred: str, obj: str, arity: int) -> str:
    rest = [f"X{i}" for i in range(1, arity)]
    return f"{pred}({','.join([obj, *rest])})"


def ground_columns(domain, states: list[State]) -> list[Column]:  # noqa: ANN001
    """One column per (non-static predicate, first-argument object) seen in ``states`` or
    of the predicate's first-argument type; one constant column per static predicate."""
    sig = domain.predicates
    static = domain.static_predicates
    seen: set[tuple[str, str]] = set()
    types: dict[str, str] = {}
    for s in states[:: max(1, len(states) // 2000)]:
        types.update(s.types())
        for a in s.atoms:
            if a.pred not in static and a.args:
                seen.add((a.pred, a.args[0]))
    for pred, argtypes in sig.items():
        if pred in static or not argtypes:
            continue
        for obj, t in types.items():
            if t == argtypes[0]:
                seen.add((pred, obj))
    cols = [
        Column(ground_name(p, o, len(sig.get(p, (0,)))), _ground_fn(p, o)) for p, o in sorted(seen)
    ]
    for pred, argtypes in sorted(sig.items()):
        if pred in static:
            cols.append(Column(f"{pred}(*)", _static_fn(pred), static=True))
        elif not argtypes:
            cols.append(
                Column(f"{pred}()", lambda s, b, p=pred: any(True for _ in s.atoms_with(p)))
            )
    return cols


class _Recorder:
    def __init__(self, cap: int) -> None:
        self.records: dict[str, list] = defaultdict(list)
        self.in_scope: dict[str, int] = defaultdict(int)
        self.cap = cap

    def log(self, record) -> None:  # noqa: ANN001
        key = f"{record.operator}({','.join(record.args)})"
        if self.in_scope[key] >= self.cap:
            return
        self.records[key].append(record)
        self.in_scope[key] += 1  # refined below on in-scope rows only; cap is approximate


def collect_ground(problem: Problem, rows: int, seed: int, max_episodes: int = 50_000):  # noqa: ANN201
    rec = _Recorder(cap=rows)
    n = problem.domain.n_actions
    ex = RePReLExecutor(
        problem.domain,
        problem.planner,
        NoAbstraction(),
        AgentPool(lambda: RandomAgent(n)),
        ExecutorConfig(max_operator_steps=50, max_replans=20),
    )
    rng = np.random.default_rng(seed)
    for _ in range(max_episodes):
        ex.run_episode(rng, epsilon=1.0, learn=False, logger=rec)
        if rec.in_scope and min(rec.in_scope.values()) >= rows:
            break
    return rec.records


def build_tables(
    problem: Problem, records: dict[str, list]
) -> dict[str, tuple[PooledTable, OperatorInstance]]:
    specs = {s.name: s for s in problem.planner.operator_specs}
    sem = problem.executor.semantics
    sig = problem.domain.predicates
    states = [r.state for rs in records.values() for r in rs]
    cols = ground_columns(problem.domain, states)
    out = {}
    for key, rs in records.items():
        op = specs[rs[0].operator].instantiate(rs[0].args)
        table = PooledTable(key, list(cols), static_preds=problem.domain.static_predicates)
        for r in rs:
            terminated = op.is_terminated(r.next_state, signature=sig)
            failed = (
                sem.fail_on_precondition_break and not terminated
                and not op.precondition_holds(r.next_state, signature=sig)
            )  # fmt: skip
            base = r.reward if sem.reward == "env" else sem.step_cost
            reward = base + (op.spec.terminal_reward if terminated else 0.0)
            if failed:
                reward += (
                    -op.spec.terminal_reward if sem.failure_reward is None else sem.failure_reward
                )
            table.add(
                r.state,
                op.binding,
                r.action,
                reward,
                outcome_of(terminated, failed),
                r.next_state,
                in_scope=op.precondition_holds(r.state, signature=sig),
                episode=r.episode,
            )
        out[key] = (table, op)
    return out


def _to_ground(node: str, binding: Mapping[str, str], names: set[str]) -> str | None:
    """Lifted node name -> ground column name, when its first argument is a role or a constant."""
    if "(" not in node or node.startswith("exists"):
        return None
    pred, rest = node.split("(", 1)
    args = [a.strip() for a in rest.rstrip(")").split(",")]
    first = binding.get(args[0], args[0])
    if first[:1].isupper():
        return None
    for name in names:
        if name.startswith(f"{pred}({first},") or name == f"{pred}({first})":
            return name
    return None


def ground_start(
    problem: Problem, op: OperatorInstance, kind: str, table: PooledTable
) -> LiftedGraph:
    spec = op.spec
    b = op.binding
    atoms = [lit.atom for lit in spec.preconditions] + list(spec.add) + list(spec.delete)
    definition = [
        (a.pred, tuple(b.get(x, x) if (x in b or not x[:1].isupper()) else None for x in a.args))
        for a in atoms
    ]
    if kind == "empty":
        return LiftedGraph.from_edges([], default_prior=0.5, definition=definition)
    dbn = pddl_starts(problem.domain, problem.planner)[spec.name].dbn
    names, targets = set(table.column_names()), set(table.target_names())
    edges = set()
    for a, t in dbn.edges():
        if a == ACTION:
            continue
        ga = _to_ground(a, b, names)
        gt = t if t in ("reward", "terminated") else _to_ground(t, b, names)
        if ga and gt and gt in targets and ga != gt or (ga and gt == ga and gt in targets):
            edges.add((ga, gt))
    edges = sorted(edges)
    return LiftedGraph.from_edges(
        edges, priors={e: PDDL_PRIOR for e in edges}, default_prior=0.5, definition=definition
    )


class GroundedAbstraction(Abstraction):
    """Key = ground operator + values of its kept ground columns."""

    def __init__(self, kept: dict[str, list[str]], problem: Problem) -> None:
        states = [problem.domain.reset(np.random.default_rng(i)) for i in range(50)]
        cols = {c.name: c for c in ground_columns(problem.domain, states)}
        self.cols = {op: [cols[n] for n in names if n in cols] for op, names in kept.items()}

    def abstract(self, state: State, op: OperatorInstance) -> Hashable:
        key = str(op)
        return (key, *(c.fn(state, op.binding) for c in self.cols.get(key, ())))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--domain", default="taxi")
    parser.add_argument("--passengers", type=int, default=3)
    parser.add_argument("--rows", type=int, default=15_000, help="rows per ground operator")
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--starts", default="empty,pddl")
    parser.add_argument("--variant", default="")
    parser.add_argument("--out", default="results/archive/largo/ground/run")
    args = parser.parse_args(argv)
    problem = make_problem(args.domain, passengers=args.passengers, variant=args.variant)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# Grounded TRIM on {args.domain}, {args.rows} rows per ground operator\n",
        "| ground operator | seed | start | kept | abstract states | no cex left | rows | s |",
        "|---|---|---|---|---|---|---|---|",
    ]
    record = []
    for seed in map(int, args.seeds.split(",")):
        tables = build_tables(problem, collect_ground(problem, args.rows, seed))
        for key, (table, op) in sorted(tables.items()):
            statics = [c.name for c in table.columns if c.static]
            for start in args.starts.split(","):
                t0 = time.time()
                g = ground_start(problem, op, start, table)
                refine(table, g)
                done = no_counterexample_left(table, g)
                kept = sorted(k for k in g.kept(statics, {}) if k not in statics)
                if kept:
                    codes = np.stack([table.now(k) for k in kept], 1)
                    n_states = int(np.unique(codes, axis=0).shape[0])
                else:
                    n_states = 1
                lines.append(
                    f"| {key} | {seed} | {start} | {', '.join(kept) or 'none'} | {n_states} | "
                    f"{'yes' if done else 'no'} | {table.n_in_scope} | {time.time() - t0:.0f} |"
                )
                print(lines[-1], flush=True)
                record.append(
                    {
                        "operator": key,
                        "seed": seed,
                        "start": start,
                        "kept": kept,
                        "abstract_states": n_states,
                        "no_counterexample_left": done,
                        "rows": table.n_in_scope,
                    }
                )
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    (out / "kept.json").write_text(json.dumps(record, indent=1))
    # Learner input (largo_learn --conditions grounded --features ...): per start, the most
    # common kept set over seeds for every ground operator.
    from collections import Counter

    for start in args.starts.split(","):
        feats = {}
        for key in sorted({r["operator"] for r in record}):
            sets = [
                tuple(r["kept"]) for r in record if r["operator"] == key and r["start"] == start
            ]
            feats[key] = list(Counter(sets).most_common(1)[0][0])
        (out / f"features_{start}.json").write_text(json.dumps(feats, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
