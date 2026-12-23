"""Exact a*-irrelevance check of a fixed-size state on Box World (no coverage problem).

For every layout in which the operator was started in planner episodes (objects as they
were, agent removed), every cell the agent can stand on gives a ground state; the subtask
MDP reachable from those states is built with the real simulator (``subtask_step``) and
solved by value iteration (true Q*, the learner's own reward, termination and gamma).

An abstraction phi is then checked exactly on all those states: states with the same
phi(s) must share an optimal action (a*-irrelevance). Reported per abstraction: abstract
states, those with no common optimal action, the ground states in them, and the value lost
by the best common action (max over members of V*(s) - Q*(s, a)).

Usage:
    uv run python -m reprel.scripts.largo_exact_astar --operator pick_key --rows 15000 \
        --out results/archive/largo/exact_astar
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from reprel.abstraction import make_abstraction
from reprel.abstraction.nodes import build_node_sets
from reprel.domains.boxworld import AGENT, DYNAMIC_PREDS
from reprel.execution.subtask import subtask_step
from reprel.largo.table import scope_columns
from reprel.problems import make_problem
from reprel.scripts.largo_run import collect

FIXED = {
    "pick_key": ["at(K,Location)", "at(agent,Location)", "neighbor(Dir,Sensed)"],
    "unlock": ["at(L,Location)", "at(agent,Location)", "neighbor(Dir,Sensed)"],
}
MODEL_IRR = {
    "pick_key": ["at(K,Location)", "at(Q,Location)", "at(agent,Location)", "neighbor(Dir,K)",
                 "neighbor(Dir,Sensed)"],
    "unlock": ["at(Key,Location)", "at(agent,Location)", "neighbor(Dir,L)"],
}


def layout(state):  # noqa: ANN001, ANN201
    return frozenset(a for a in state.atoms
                     if a.pred not in DYNAMIC_PREDS and not (a.pred == "at" and a.args[0] == AGENT))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--operator", default="pick_key")
    parser.add_argument("--rows", type=int, default=15000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-layouts", type=int, default=2000)
    parser.add_argument("--boxes", type=int, default=2)
    parser.add_argument("--out", default="results/archive/largo/exact_astar")
    args = parser.parse_args(argv)
    from reprel.problems import GridSetup, boxworld_problem

    problem = boxworld_problem(GridSetup(box_goal_length=args.boxes))
    base_reset = problem.domain.reset

    def reset(rng):  # noqa: ANN001, ANN202
        # More boxes on the same grid: redraw a layout that does not fit.
        for _ in range(100):
            try:
                return base_reset(rng)
            except RuntimeError:
                continue
        raise RuntimeError("no layout fits")

    problem.domain.reset = reset  # type: ignore[method-assign]
    train = make_problem("boxworld")
    dom, sem, gamma = problem.domain, problem.executor.semantics, problem.gamma
    spec = {s.name: s for s in problem.planner.operator_specs}[args.operator]
    table = collect(problem, args.rows, args.seed)[args.operator]
    seen_table = (collect(train, args.rows, args.seed)[args.operator]
                  if args.boxes != 2 else table)

    # Start configurations: one per (layout, binding), from the recorded in-scope rows.
    starts = {}
    for s, b, ok in zip(table.states, table.bindings, table.in_scope, strict=True):
        if ok:
            key = (layout(s), tuple(sorted(b.items())))
            starts.setdefault(key, (s, b))
        if len(starts) >= args.max_layouts:
            break
    print(len(starts), "layouts", flush=True)

    rng = np.random.default_rng(0)
    actions = list(dom.actions)
    states: dict = {}  # (atoms, binding) -> idx
    info: list = []  # (state, binding, op)
    trans: list = []  # per state: list over actions of (reward, done, next idx or -1)

    def index(s, b, op):  # noqa: ANN001, ANN202
        k = (s.atoms, tuple(sorted(b.items())))
        if k not in states:
            states[k] = len(info)
            info.append((s, b, op))
            trans.append(None)
        return states[k]

    roots = []
    for (lay, _), (s0, b) in starts.items():
        op = spec.instantiate(tuple(b[r] for r, _ in spec.params))
        occupied = {a.args[1] for a in lay if a.pred == "at"}
        cells = sorted({o.name for o in s0.objects if o.type == "location"} - occupied)
        for c in cells:
            s = dom.with_agent_at(s0, c)
            if op.precondition_holds(s, signature=dom.predicates):
                roots.append(index(s, b, op))
    # Build the reachable subtask MDP.
    frontier = list(roots)
    while frontier:
        i = frontier.pop()
        if trans[i] is not None:
            continue
        s, b, op = info[i]
        row = []
        for a in actions:
            out = subtask_step(dom, op, s, a, rng, sem)
            done = out.terminated or out.failed
            j = -1 if done else index(out.next_state, b, op)
            if j >= 0 and trans[j] is None:
                frontier.append(j)
            row.append((out.reward, done, j))
        trans[i] = row
    n = len(info)
    print(n, "ground states", flush=True)
    R = np.array([[r for r, _, _ in row] for row in trans])
    D = np.array([[d for _, d, _ in row] for row in trans])
    J = np.array([[j for _, _, j in row] for row in trans])
    V = np.zeros(n)
    for _ in range(5000):
        Q = R + gamma * np.where(D, 0.0, V[np.maximum(J, 0)])
        V2 = Q.max(1)
        if np.max(np.abs(V2 - V)) < 1e-10:
            break
        V = V2
    Q = R + gamma * np.where(D, 0.0, V[np.maximum(J, 0)])
    V = Q.max(1)

    nodes = build_node_sets(dom, problem.planner.operator_specs)[args.operator]
    cols = {c.name: c for c in scope_columns(nodes)}
    dfoci = make_abstraction("dfoci", signature=dom.predicates, spec=problem.name)

    def phi_cols(names):  # noqa: ANN001, ANN202
        return lambda s, b, op: tuple(cols[x].fn(s, b) for x in names)

    abstractions = {
        "fixed-size (ours)": phi_cols(FIXED[args.operator]),
        "model-irrelevant set (ours)": phi_cols(MODEL_IRR[args.operator]),
        "hand D-FOCI": lambda s, b, op: dfoci.abstract(s, op),
    }
    report = {"operator": args.operator, "layouts": len(starts), "ground_states": n,
              "abstractions": {}}
    lines = [f"# Exact a*-check, Box World {args.operator}, {args.boxes} boxes\n",
             f"{len(starts)} start layouts from planner episodes (seed {args.seed}), "
             f"{n} reachable ground states, true Q* by value iteration (gamma {gamma}).\n",
             "| abstraction | abstract states | with no common optimal action | ground states "
             "in them | max value lost | mean value lost over ground states | "
             "abstract states whose members differ in Q* | ground states whose abstract "
             "state never occurs in 2-box data |",
             "|---|---|---|---|---|---|---|---|"]
    tol = 1e-6
    for name, phi in abstractions.items():
        groups = defaultdict(list)
        for i, (s, b, op) in enumerate(info):
            groups[phi(s, b, op)].append(i)
        seen = set()
        for s, b, ok in zip(seen_table.states, seen_table.bindings, seen_table.in_scope,
                            strict=True):
            if ok:
                seen.add(phi(s, b, spec.instantiate(tuple(b[r] for r, _ in spec.params))))
        unseen = sum(len(v) for k, v in groups.items() if k not in seen)
        bad = bad_states = qbad = 0
        max_loss = 0.0
        loss_sum = 0.0
        for members in groups.values():
            m = np.array(members)
            # Best common action: minimise the worst loss over members.
            losses = (V[m][:, None] - Q[m]).max(0)
            a = int(losses.argmin())
            if losses[a] > tol:
                bad += 1
                bad_states += len(m)
                max_loss = max(max_loss, float(losses[a]))
            loss_sum += float((V[m] - Q[m, a]).sum())
            if np.ptp(Q[m], axis=0).max() > tol:
                qbad += 1
        mean_loss = loss_sum / n
        report["abstractions"][name] = {"abstract": len(groups), "bad": bad,
                                        "bad_ground": bad_states, "max_loss": max_loss,
                                        "mean_loss": mean_loss, "q_star_bad": qbad,
                                        "unseen_in_2box_data": unseen}
        lines.append(f"| {name} | {len(groups)} | {bad} | {bad_states} ({bad_states / n:.1%}) | "
                     f"{max_loss:.3f} | {mean_loss:.4f} | {qbad} | {unseen / n:.1%} |")
        print(lines[-1], flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.operator}" + (f"_{args.boxes}boxes" if args.boxes != 2 else "")
    (out / f"{tag}.json").write_text(json.dumps(report, indent=1))
    (out / f"{tag}.md").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
