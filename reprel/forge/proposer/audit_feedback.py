"""Exact audit of a proposed state (spec) with examples for the proposer's feedback.

Enumerates reachable ground states of one operator with the simulator (as largo_audit.py),
computes Q* by value iteration, groups states by the proposed abstraction and, for each
abstract state with no common optimal action, writes an example: the task, two ground
states it merges (object cells), the proposed variables' values, the optimal actions in
each, and the action the abstract state chooses (least worst-case loss) with its loss.

  uv run python reprel/forge/proposer/audit_feedback.py --operator pick_key \
      --spec SPEC.json --passengers 2 --out OUT.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from propose import patch_learner  # noqa: E402


def main(argv=None) -> int:  # noqa: ANN001
    p = argparse.ArgumentParser()
    p.add_argument("--domain", default="boxworld")
    p.add_argument("--operator", required=True)
    p.add_argument("--spec", required=True)
    p.add_argument("--passengers", type=int, default=2)
    p.add_argument("--rows", type=int, default=5000)
    p.add_argument("--roots", type=int, default=2000)
    p.add_argument("--max-states", type=int, default=400_000)
    p.add_argument("--examples", type=int, default=5)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)

    patch_learner()
    from reprel.execution.subtask import subtask_step
    from reprel.largo.substitute import FeatureAbstraction  # noqa: F401
    from reprel.scripts.largo_learn import abstraction_for, make_instance
    from reprel.scripts.largo_run import collect

    problem = make_instance(a.domain, a.passengers)
    dom, sem, gamma = problem.domain, problem.executor.semantics, problem.gamma
    spec = {s.name: s for s in problem.planner.operator_specs}[a.operator]
    table = collect(problem, a.rows, 0, cap=True)[a.operator]
    roots = {}
    for s, b, ok in zip(table.states, table.bindings, table.in_scope, strict=True):
        if ok:
            roots.setdefault((s.atoms, tuple(sorted(b.items()))), (s, b))
        if len(roots) >= a.roots:
            break
    rng = np.random.default_rng(0)
    actions = list(dom.actions)
    index_of, info, trans = {}, [], []

    def index(s, b, op):  # noqa: ANN001, ANN202
        k = (s.atoms, tuple(sorted(b.items())))
        if k not in index_of:
            index_of[k] = len(info)
            info.append((s, b, op))
            trans.append(None)
        return index_of[k]

    frontier = [index(s, b, spec.instantiate(tuple(b[r] for r, _ in spec.params)))
                for s, b in roots.values()]
    while frontier and len(info) <= a.max_states:
        i = frontier.pop()
        if trans[i] is not None:
            continue
        s, b, op = info[i]
        row = []
        for act in actions:
            out = subtask_step(dom, op, s, act, rng, sem)
            done = out.terminated or out.failed or out.done
            j = -1 if done else index(out.next_state, b, op)
            if j >= 0 and trans[j] is None:
                frontier.append(j)
            row.append((out.reward, done, j))
        trans[i] = row
    exp = [i for i, t in enumerate(trans) if t is not None]
    n = len(info)
    R = np.zeros((n, len(actions)))
    D = np.ones((n, len(actions)), dtype=bool)
    J = np.zeros((n, len(actions)), dtype=np.int64)
    for i in exp:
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

    feats = json.loads(Path(a.spec).read_text())
    phi = abstraction_for("largo_fixed", problem, None, {a.operator: feats[a.operator]})
    cols = phi.columns[a.operator]
    groups = defaultdict(list)
    errors = defaultdict(int)
    for i in exp:
        s, b, op = info[i]
        vals = []
        for c in cols:
            try:
                vals.append(c.fn(s, b))
            except Exception as e:  # noqa: BLE001
                errors[f"{c.name}: {type(e).__name__}: {e}"] += 1
                vals.append("<error>")
        groups[tuple(vals)].append(i)

    def describe(i):  # noqa: ANN001, ANN202
        s, b, _ = info[i]
        cells = sorted(f"{x.args[0]} at {x.args[1]}" for x in s.atoms_with("at"))
        other = sorted(str(x) for x in s.atoms if getattr(x, "pred", "") in ("own", "open", "locked"))
        best = [actions[k] for k in np.flatnonzero(Q[i] >= V[i] - 1e-6)]
        return {"binding": dict(b), "objects": cells, "facts": other,
                "optimal actions": best}

    tol = 1e-6
    bad, bad_states, examples = 0, 0, []
    dev = 0.0  # sum over states of max_a |Q*(s,a) - mean Q*(., a) of its abstract state|
    eps = 0.0  # largest Q* gap between merged states (Abel, Hershkowitz & Littman 2016)
    for key, members in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        m = np.array(members)
        if len(m) > 1:
            eps = max(eps, float(np.ptp(Q[m], axis=0).max()))
            dev += float(np.abs(Q[m] - Q[m].mean(0)).max(1).sum())
        losses = (V[m][:, None] - Q[m]).max(0)
        k = int(losses.argmin())
        if losses[k] <= tol:
            continue
        bad += 1
        bad_states += len(m)
        if len(examples) < a.examples:
            worst = m[int(np.argmax(V[m] - Q[m, k]))]
            other = m[int(np.argmin(V[m] - Q[m, k]))]
            examples.append({
                "task": f"{a.operator}({', '.join(info[worst][1][r] for r, _ in spec.params)})",
                "your variables (same in both states)": dict(zip([c.name for c in cols], key)),
                "state A": describe(other), "state B": describe(worst),
                "action your state chooses": actions[k],
                "value lost in state B": round(float(V[worst] - Q[worst, k]), 3)})
    out = {"operator": a.operator, "audited ground states": len(exp),
           "abstract states": len(groups), "abstract states losing the optimal action": bad,
           "ground states in them": bad_states,
           "share": round(bad_states / max(len(exp), 1), 4),
           "max Q* gap": round(eps, 3),
           "mean Q* deviation": round(dev / max(len(exp), 1), 4),
           "code errors": dict(errors), "examples": examples}
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: v for k, v in out.items() if k != "examples"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
