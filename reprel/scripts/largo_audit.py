"""Exact Q* audit of abstractions on any domain (generalises largo_exact_astar).

Roots: distinct in-scope start states of the operator from planner episodes with random
actions (``--roots`` of them). The subtask MDP reachable from the roots is built with the
real simulator (``subtask_step``, the learner's own reward, termination and gamma) and
solved exactly by value iteration. Each abstraction phi is then checked on every reachable
state: states with the same phi(s) must share an optimal action (a*-irrelevance). Reported:
abstract states, those with no common optimal action, the ground states in them, and the
value lost by the best common action (max over members of V*(s) - Q*(s, a)).

Abstractions: D-FOCI (always); TRIM fixed-size (``--features``), TRIM model-irrelevant set
(``--kept``), lifted TRIM without relational nodes (``--plain``), grounded TRIM
(``--ground``), TRIM refined from D-FOCI (``--kept-dfoci``).

Usage:
    uv run python -m reprel.scripts.largo_audit --domain taxi --operator pickup \
        --features results/archive/largo/substitute/taxi/state.json --out results/archive/largo/audit
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from reprel.execution.subtask import subtask_step
from reprel.problems import make_problem
from reprel.scripts.largo_learn import abstraction_for, make_instance, pick_kept
from reprel.scripts.largo_run import collect


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--domain", default="taxi")
    parser.add_argument(
        "--passengers", type=int, default=3, help="Taxi passengers / Box World boxes"
    )
    parser.add_argument("--variant", default="")
    parser.add_argument("--operator", required=True)
    parser.add_argument("--rows", type=int, default=5000)
    parser.add_argument("--roots", type=int, default=2000)
    parser.add_argument("--max-states", type=int, default=400_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--features", default="")
    parser.add_argument("--kept", default="")
    parser.add_argument("--kept-dfoci", default="")
    parser.add_argument("--plain", default="")
    parser.add_argument("--ground", default="")
    parser.add_argument("--out", default="results/archive/largo/audit")
    args = parser.parse_args(argv)

    if args.domain == "boxworld":
        problem = make_instance("boxworld", args.passengers, args.variant)
    else:
        problem = make_problem(args.domain, passengers=args.passengers, variant=args.variant)
    dom, sem, gamma = problem.domain, problem.executor.semantics, problem.gamma
    spec = {s.name: s for s in problem.planner.operator_specs}[args.operator]
    table = collect(problem, args.rows, args.seed, cap=True)[args.operator]

    roots_seen: dict = {}
    for s, b, ok in zip(table.states, table.bindings, table.in_scope, strict=True):
        if ok:
            roots_seen.setdefault((s.atoms, tuple(sorted(b.items()))), (s, b))
        if len(roots_seen) >= args.roots:
            break

    rng = np.random.default_rng(0)
    actions = list(dom.actions)
    index_of: dict = {}
    info: list = []
    trans: list = []

    def index(s, b, op):  # noqa: ANN001, ANN202
        k = (s.atoms, tuple(sorted(b.items())))
        if k not in index_of:
            index_of[k] = len(info)
            info.append((s, b, op))
            trans.append(None)
        return index_of[k]

    frontier = []
    for s, b in roots_seen.values():
        op = spec.instantiate(tuple(b[r] for r, _ in spec.params))
        frontier.append(index(s, b, op))
    truncated = False
    while frontier:
        i = frontier.pop()
        if trans[i] is not None:
            continue
        if len(info) > args.max_states:
            truncated = True
            break
        s, b, op = info[i]
        row = []
        for a in actions:
            out = subtask_step(dom, op, s, a, rng, sem)
            done = out.terminated or out.failed or out.done
            j = -1 if done else index(out.next_state, b, op)
            if j >= 0 and trans[j] is None:
                frontier.append(j)
            row.append((out.reward, done, j))
        trans[i] = row
    # States never expanded (only when truncated) are dropped from the audit and treated
    # as absorbing with value 0 by the states that reach them.
    expanded = [i for i, t in enumerate(trans) if t is not None]
    n = len(info)
    R = np.zeros((n, len(actions)))
    D = np.ones((n, len(actions)), dtype=bool)
    J = np.zeros((n, len(actions)), dtype=np.int64)
    for i in expanded:
        for k, (r, d, j) in enumerate(trans[i]):
            R[i, k], D[i, k], J[i, k] = r, d or j < 0 or trans[j] is None, max(j, 0)
    V = np.zeros(n)
    for _ in range(10_000):
        Q = R + gamma * np.where(D, 0.0, V[J])
        V2 = Q.max(1)
        if np.max(np.abs(V2 - V)) < 1e-10:
            V = V2
            break
        V = V2
    Q = R + gamma * np.where(D, 0.0, V[J])
    V = Q.max(1)
    audit = np.array(expanded)
    print(len(roots_seen), "roots,", n, "states,", len(audit), "audited", flush=True)

    def load(path):  # noqa: ANN001, ANN202
        return json.loads(Path(path).read_text())

    abstractions = {"D-FOCI (expert)": abstraction_for("reprel_dfoci", problem, None)}
    if args.features:
        abstractions["TRIM fixed-size"] = abstraction_for(
            "largo_fixed", problem, None, load(args.features)
        )
    if args.kept:
        abstractions["TRIM model-irrelevant"] = abstraction_for(
            "largo", problem, pick_kept(args.kept, "pddl")
        )
    if args.kept_dfoci:
        abstractions["TRIM from D-FOCI"] = abstraction_for(
            "largo", problem, pick_kept(args.kept_dfoci, "dfoci")
        )
    if args.plain:
        abstractions["lifted, no relational nodes"] = abstraction_for(
            "largo", problem, pick_kept(args.plain, "pddl")
        )
    if args.ground:
        abstractions["grounded"] = abstraction_for("grounded", problem, None, load(args.ground))

    report = {
        "domain": args.domain,
        "operator": args.operator,
        "roots": len(roots_seen),
        "states": n,
        "audited": int(len(audit)),
        "truncated": truncated,
        "abstractions": {},
    }
    lines = [
        f"# Exact Q* audit, {args.domain} {args.operator}\n",
        f"{len(roots_seen)} start states from planner episodes (seed {args.seed}), "
        f"{len(audit)} reachable ground states audited"
        + (" (truncated)" if truncated else "")
        + f", Q* by value iteration (gamma {gamma}).\n",
        "| abstraction | abstract states | with no common optimal action | ground states in "
        "them | max value lost | mean value lost | ground states in abstract states whose "
        "members differ in Q* | max Q* gap | mean Q* deviation | max Q* gap / reward range | "
        "policy value loss max | policy value loss mean |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    tol = 1e-6
    r_range = float(R[audit].max() - R[audit].min()) or 1.0  # for epsilon with rewards in [0,1]
    for name, phi in abstractions.items():
        groups = defaultdict(list)
        for i in audit:
            s, b, op = info[i]
            groups[phi.abstract(s, op)].append(i)
        bad = bad_states = qbad = qbad_states = 0
        qgap = 0.0
        gap_sum = 0.0  # sum over ground states of max_a |Q*(s,a) - mean of its abstract state|
        max_loss = loss_sum = 0.0
        pi = Q.argmax(1)  # states outside the audit keep their optimal action
        for members in groups.values():
            m = np.array(members)
            losses = (V[m][:, None] - Q[m]).max(0)
            a = int(losses.argmin())
            pi[m] = a  # abstract policy: one action per abstract state (least worst-case loss)
            if losses[a] > tol:
                bad += 1
                bad_states += len(m)
                max_loss = max(max_loss, float(losses[a]))
            loss_sum += float((V[m] - Q[m, a]).sum())
            gap = float(np.ptp(Q[m], axis=0).max()) if len(m) > 1 else 0.0
            gap_sum += float(np.abs(Q[m] - Q[m].mean(0)).max(1).sum())
            if gap > tol:  # members differ in Q*: not Q*-irrelevant (weaker than a* loss)
                qbad += 1
                qbad_states += len(m)
                qgap = max(qgap, gap)
        mean_loss = loss_sum / max(len(audit), 1)
        # Exact value of the abstract policy (policy evaluation on the ground model).
        idx = np.arange(n)
        Rp, Dp, Jp = R[idx, pi], D[idx, pi], J[idx, pi]
        Vp = np.zeros(n)
        for _ in range(100_000):
            V2 = Rp + gamma * np.where(Dp, 0.0, Vp[Jp])
            if np.max(np.abs(V2 - Vp)) < 1e-10:
                Vp = V2
                break
            Vp = V2
        pl = (V - Vp)[audit]
        report["abstractions"][name] = {
            "abstract": len(groups),
            "bad": bad,
            "bad_ground": bad_states,
            "bad_share": bad_states / max(len(audit), 1),
            "max_loss": max_loss,
            "mean_loss": mean_loss,
            "q_differ": qbad,
            "q_differ_ground": qbad_states,
            "q_differ_share": qbad_states / max(len(audit), 1),
            "max_q_gap": qgap,
            "max_q_gap_scaled": qgap / r_range,
            "policy_value_loss_max": float(pl.max()),
            "policy_value_loss_mean": float(pl.mean()),
            "reward_range": r_range,
            "mean_q_dev": gap_sum / max(len(audit), 1),
        }
        lines.append(
            f"| {name} | {len(groups)} | {bad} | {bad_states} "
            f"({bad_states / max(len(audit), 1):.1%}) | {max_loss:.3f} | {mean_loss:.4f} | "
            f"{qbad_states / max(len(audit), 1):.1%} | {qgap:.3f} | {gap_sum / max(len(audit), 1):.4f} | "
            f"{qgap / r_range:.3f} | {pl.max():.3f} | {pl.mean():.4f} |"
        )
        print(lines[-1], flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.domain}{args.variant and '_' + args.variant}_{args.operator}"
    (out / f"{tag}.json").write_text(json.dumps(report, indent=1))
    (out / f"{tag}.md").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
