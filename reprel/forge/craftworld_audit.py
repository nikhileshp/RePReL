"""Exact Q* audit on sampled states, for domains whose reachable state space is too large to
enumerate (CraftWorld).

``largo_audit`` builds every ground state reachable from the start states and solves that MDP
by value iteration. In CraftWorld 20 start states already reach more than 300k states (the
agent can carry the axe or sticks anywhere and drop them), so that audit is cut short and its
values are wrong near the cut. This audit computes Q* exactly at a sample of states instead.

Why shortest paths give Q* exactly here. The domain is deterministic and, under the
intrinsic subtask reward, every step that does not end the subtask pays exactly ``step_cost``
(-0.1), bumps included. A subtask ends in one of three ways, each with a fixed reward r:
completed (step_cost + terminal reward), failed (step_cost - terminal reward) or the episode
ended without completing (step_cost; e.g. a house built from other sticks). The return of a
path that takes k non-ending steps and then ends with reward r is
    G(k, r) = step_cost * (1 - gamma^k) / (1 - gamma) + gamma^k * r,
and never ending is worth step_cost / (1 - gamma). G(k, r) falls with k for every r above
that floor, and failing is below it, so
    V*(x) = max(step_cost / (1 - gamma), G(k_c, r_c), G(k_e, r_e)),
with k_c, k_e the fewest non-ending steps from x before a completing / episode-ending step,
found by breadth-first search. The search stops once k_c is found (nothing later is better);
if it exceeds --max-ball states first, the state is exact only when the best value it could
still reach is below what was found, else it is left out and counted as unresolved.
Q*(s, a) = r(s, a) if a ends the subtask, else step_cost + gamma * V*(s').

Samples: distinct in-scope (state, binding) pairs of the operator from planner episodes with
random actions (the refinement data distribution), seed --seed, the first --samples of them
in a random order. For each abstraction, states with the same abstract value are merged and
we report the share of sampled states whose merged group has no common optimal action and
epsilon = max over groups and actions of the Q* spread (Abel, Hershkowitz & Littman 2016),
both over the sample (epsilon is therefore a lower bound on the epsilon over all states).

Value check (--value-tol T > 0): a merged group that keeps a common optimal action a* still
fails when its states' V* differ by more than T (approximate a*-irrelevance; Li, Walsh &
Littman 2006 need equal Q*(s, a*) for Q-learning to stay optimal). The step cost is -0.1, so
T = 0.15 allows merged states one step apart and rejects two. Such groups are counted in the
table and, with --feedback, written as proposer feedback next to the lost-action examples.

Held-out sample: run with another --seed and its own --cache (e.g. --seed 1 --cache
qstar_<op>_heldout.pkl) for states the proposer's feedback sample does not contain.

Abstractions: --expert (Expert-written, reprel/dfoci/<domain>.yaml), --kept KEPT.json
(largo_run kept set: Refine only), --spec SPEC.json (fixed-size spec, any number, as
name=path), --ground KEPT.json (largo_ground kept columns).

Usage (repo root):
  uv run python reprel/forge/craftworld_audit.py --operator pick --samples 1500 \
      --kept results/archive/forge_dec14/craftworld/refine50k/s0/kept.json \
      --spec "Refine+Drop=results/archive/forge_dec14/craftworld/refine_drop_spec.json" --out OUT_DIR
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "proposer"))


def main(argv: list[str] | None = None) -> int:  # noqa: C901, PLR0915
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--domain", default="craftworld")
    p.add_argument("--variant", default="")
    p.add_argument("--operator", required=True)
    p.add_argument("--rows", type=int, default=5000, help="in-scope rows to sample from")
    p.add_argument("--samples", type=int, default=1500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-ball", type=int, default=200_000)
    p.add_argument("--expert", action="store_true")
    p.add_argument("--kept", default="", help="largo_run kept.json (Refine only)")
    p.add_argument("--start", default="pddl")
    p.add_argument("--spec", action="append", default=[], help="NAME=SPEC.json")
    p.add_argument("--ground", default="", help="largo_ground kept.json")
    p.add_argument("--examples", type=int, default=3)
    p.add_argument("--cache", default="", help="pickle of the sampled states and their Q*: "
                   "read if it exists, else written")
    p.add_argument("--value-tol", type=float, default=0.0,
                   help="also flag merged groups with a common optimal action whose V* differ "
                        "by more than this (0 = off)")
    p.add_argument("--feedback", default="", help="NAME of a --spec abstraction: also write "
                   "its proposer feedback (audit_feedback.py format) to --feedback-out")
    p.add_argument("--feedback-out", default="")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)

    from propose import patch_learner

    patch_learner()
    from reprel.problems import make_problem

    problem = make_problem(a.domain, variant=a.variant)
    dom, sem, gamma = problem.domain, problem.executor.semantics, problem.gamma
    assert sem.reward == "intrinsic", "the shortest-path argument needs a constant step cost"
    cost = sem.step_cost
    spec = {s.name: s for s in problem.planner.operator_specs}[a.operator]
    actions = list(dom.actions)
    floor = cost / (1 - gamma)

    def G(k: int, r: float) -> float:  # noqa: N802
        return cost * (1 - gamma**k) / (1 - gamma) + gamma**k * r

    import pickle

    if a.cache and Path(a.cache).exists():
        states, Q, n_sample, unresolved = pickle.loads(Path(a.cache).read_bytes())
    else:
        states, Q, n_sample, unresolved = exact_q(a, problem, spec, actions, G, floor, cost)
        if a.cache:
            Path(a.cache).parent.mkdir(parents=True, exist_ok=True)
            Path(a.cache).write_bytes(pickle.dumps((states, Q, n_sample, unresolved)))
    V = Q.max(1)
    sample = range(n_sample)
    print(f"{len(states)} states with exact Q*, {unresolved} unresolved", flush=True)
    return report_all(a, problem, spec, actions, gamma, states, Q, V, sample, unresolved)


def exact_q(a, problem, spec, actions, G, floor, cost):  # noqa: ANN001, ANN201, C901, N803
    from reprel.execution.subtask import subtask_step
    from reprel.scripts.largo_run import collect

    dom, sem, gamma = problem.domain, problem.executor.semantics, problem.gamma
    table = collect(problem, a.rows, a.seed, cap=True, plain=True)[a.operator]
    pool = {}
    for s, b, ok in zip(table.states, table.bindings, table.in_scope, strict=True):
        if ok:
            pool.setdefault((s.atoms, tuple(sorted(b.items()))), (s, b))
    keys = list(pool)
    order = np.random.default_rng(a.seed).permutation(len(keys))[: a.samples]
    sample = [pool[keys[i]] for i in order]
    rng = np.random.default_rng(0)
    vmemo: dict = {}

    def kind(out) -> str | None:  # noqa: ANN001
        if out.terminated:
            return "c"
        if out.failed:
            return "f"
        if out.done:
            return "e"
        return None

    def value(s, b, op) -> float | None:  # noqa: ANN001
        key = (s.atoms, tuple(sorted(b.items())))
        if key in vmemo:
            return vmemo[key]
        seen = {s.atoms}
        layer, k = [s], 0
        best = {"c": None, "e": None}
        complete = True
        while layer:
            nxt = []
            for x in layer:
                for act in actions:
                    out = subtask_step(dom, op, x, act, rng, sem)
                    t = kind(out)
                    if t is None:
                        if out.next_state.atoms not in seen:
                            seen.add(out.next_state.atoms)
                            nxt.append(out.next_state)
                    elif t in best and best[t] is None:
                        best[t] = (k, out.reward)
            if best["c"] is not None:
                break
            if len(seen) > a.max_ball:
                complete = False
                break
            layer, k = nxt, k + 1
        found = [floor] + [G(*v) for v in best.values() if v is not None]
        v = max(found)
        if not complete and best["c"] is None and G(k + 1, cost + spec.terminal_reward) > v:
            v = None  # completing later might still beat what was found
        vmemo[key] = v
        return v

    t0 = time.time()
    Q, kept_idx, unresolved = [], [], 0
    for n, (s, b) in enumerate(sample):
        op = spec.instantiate(tuple(b[r] for r, _ in spec.params))
        q = []
        for act in actions:
            out = subtask_step(dom, op, s, act, rng, sem)
            if kind(out) is not None:
                q.append(out.reward)
                continue
            v = value(out.next_state, b, op)
            if v is None:
                break
            q.append(cost + gamma * v)
        if len(q) < len(actions):
            unresolved += 1
            continue
        Q.append(q)
        kept_idx.append(n)
        if (n + 1) % 100 == 0:
            print(f"{n + 1}/{len(sample)} states, {time.time() - t0:.0f}s, "
                  f"{len(vmemo)} values", flush=True)
    return [sample[i] for i in kept_idx], np.array(Q), len(sample), unresolved


def report_all(a, problem, spec, actions, gamma, states, Q, V, sample, unresolved):  # noqa: ANN001, ANN201, C901, N803
    from reprel.scripts.largo_learn import abstraction_for, pick_kept

    def load(path: str):  # noqa: ANN202
        return json.loads(Path(path).read_text())

    abstractions = {}
    if a.ground:
        from reprel.scripts.largo_ground import GroundedAbstraction

        rec = load(a.ground)
        kept = {r["ground_operator"] if "ground_operator" in r else r["operator"]: r["kept"]
                for r in rec if r.get("start", a.start) == a.start}
        abstractions["Grounded"] = GroundedAbstraction(kept, problem)
    if a.expert:
        abstractions["Expert-written"] = abstraction_for("reprel_dfoci", problem, None)
    if a.kept:
        abstractions["Refine only"] = abstraction_for("largo", problem, pick_kept(a.kept, a.start))
    for item in a.spec:
        name, path = item.split("=", 1)
        abstractions[name] = abstraction_for("largo_fixed", problem, None, load(path))

    tol = 1e-6
    report = {"domain": a.domain, "variant": a.variant, "operator": a.operator,
              "sampled states": len(sample), "exact": len(states), "unresolved": unresolved,
              "gamma": gamma, "abstractions": {}}
    lines = [f"# Exact Q* audit on sampled states, {a.domain} {a.operator}\n",
             f"{len(states)} sampled in-scope states with exact Q* ({unresolved} unresolved), "
             f"seed {a.seed}, gamma {gamma}.\n",
             "| abstraction | abstract states (in sample) | states losing the optimal action "
             "| max value lost | states whose group differs in Q* | epsilon | mean Q* deviation "
             f"| groups with a V* gap > {a.value_tol} (common optimal action) |",
             "|---|---|---|---|---|---|---|---|"]
    for name, phi in abstractions.items():
        groups = defaultdict(list)
        for i, (s, b) in enumerate(states):
            op = spec.instantiate(tuple(b[r] for r, _ in spec.params))
            groups[phi.abstract(s, op)].append(i)
        bad = qd = 0
        eps = max_loss = dev = 0.0
        vgap = value_gaps(groups, Q, V, tol, a.value_tol)
        examples = []
        for members in groups.values():
            m = np.array(members)
            loss = (V[m][:, None] - Q[m]).max(0)
            k = int(loss.argmin())
            if loss[k] > tol:
                bad += len(m)
                max_loss = max(max_loss, float(loss[k]))
                if len(examples) < a.examples:
                    w = m[int(np.argmax(V[m] - Q[m, k]))]
                    examples.append({"members": len(m), "action chosen": actions[k],
                                     "loss": round(float(loss[k]), 3),
                                     "state": sorted(str(x) for x in states[w][0].atoms
                                                     if x.pred in ("at", "holding"))})
            # mean Q* deviation (as largo_audit): max_a |Q*(s,a) - mean over its group|
            dev += float(np.abs(Q[m] - Q[m].mean(0)).max(1).sum())
            if len(m) > 1:
                gap = float(np.ptp(Q[m], axis=0).max())
                if gap > tol:
                    qd += len(m)
                    eps = max(eps, gap)
        n = max(len(states), 1)
        if name == a.feedback:
            write_feedback(a, spec, actions, phi, groups, states, Q, V, tol)
        report["abstractions"][name] = {"abstract": len(groups), "bad": bad,
                                        "bad_share": bad / n, "max_loss": max_loss,
                                        "q_differ_share": qd / n, "epsilon": eps,
                                        "mean_q_dev": dev / n,
                                        "value_gap_groups": len(vgap),
                                        "value_gap_states": sum(len(m) for m, _, _ in vgap),
                                        "keys_per_state": len(groups) / n,
                                        "examples": examples}
        lines.append(f"| {name} | {len(groups)} | {bad} ({bad / n:.1%}) | {max_loss:.3f} | "
                     f"{qd / n:.1%} | {eps:.3f} | {dev / n:.4f} | "
                     f"{len(vgap) if a.value_tol > 0 else '-'} |")
        print(lines[-1], flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.domain}{a.variant and '_' + a.variant}_{a.operator}"
    (out / f"{tag}.json").write_text(json.dumps(report, indent=1, default=str))
    (out / f"{tag}.md").write_text("\n".join(lines) + "\n")
    return 0


def value_gaps(groups, Q, V, tol, value_tol):  # noqa: ANN001, ANN201, N803
    """Merged groups that keep a common optimal action but whose V* spread exceeds value_tol:
    [(members, shared action index, spread)], largest spread first. Empty when value_tol <= 0."""
    if value_tol <= 0:
        return []
    out = []
    for members in groups.values():
        if len(members) < 2:
            continue
        m = np.array(members)
        loss = (V[m][:, None] - Q[m]).max(0)
        k = int(loss.argmin())
        if loss[k] > tol:
            continue  # loses the optimal action: reported as such, not as a value gap
        spread = float(np.ptp(V[m]))
        if spread > value_tol:
            out.append((m, k, spread))
    return sorted(out, key=lambda t: -t[2])


def write_feedback(a, spec, actions, phi, groups, states, Q, V, tol):  # noqa: ANN001, ANN201, N803
    """Proposer feedback in audit_feedback.py's format: merged states that lose the optimal
    action, with the proposed variables' values and the optimal actions in each."""
    cols = phi.columns[a.operator]
    errors: dict = defaultdict(int)

    def values(s, b):  # noqa: ANN001, ANN202
        out = {}
        for c in cols:
            try:
                out[c.name] = c.fn(s, b)
            except Exception as e:  # noqa: BLE001
                errors[f"{c.name}: {type(e).__name__}: {e}"] += 1
                out[c.name] = "<error>"
        return out

    def describe(i):  # noqa: ANN001, ANN202
        s, b = states[i]
        best = [actions[k] for k in np.flatnonzero(Q[i] >= V[i] - 1e-6)]
        return {"binding": dict(b),
                "objects": sorted(f"{x.args[0]} at {x.args[1]}" for x in s.atoms_with("at")),
                "facts": sorted(str(x) for x in s.atoms
                                if x.pred in ("holding", "chopped", "built", "baked")),
                "optimal actions": best}

    for s, b in states:
        values(s, b)
    bad = bad_states = 0
    examples = []
    for _key, members in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        m = np.array(members)
        loss = (V[m][:, None] - Q[m]).max(0)
        k = int(loss.argmin())
        if loss[k] <= tol:
            continue
        bad += 1
        bad_states += len(m)
        if len(examples) < 5:
            worst = int(m[int(np.argmax(V[m] - Q[m, k]))])
            other = int(m[int(np.argmin(V[m] - Q[m, k]))])
            s, b = states[worst]
            examples.append({
                "task": f"{a.operator}({', '.join(b[r] for r, _ in spec.params)})",
                "your variables (same in both states)": values(s, b),
                "state A": describe(other), "state B": describe(worst),
                "action your state chooses": actions[k],
                "value lost in state B": round(float(V[worst] - Q[worst, k]), 3)})
    vgap = value_gaps(groups, Q, V, tol, a.value_tol)
    vexamples = []
    for m, k, spread in vgap[:5]:
        hi, lo = int(m[int(np.argmax(V[m]))]), int(m[int(np.argmin(V[m]))])
        s, b = states[lo]
        vexamples.append({
            "task": f"{a.operator}({', '.join(b[r] for r, _ in spec.params)})",
            "your variables (same in both states)": values(s, b),
            "state A": describe(hi) | {"V*": round(float(V[hi]), 3)},
            "state B": describe(lo) | {"V*": round(float(V[lo]), 3)},
            "common optimal action": actions[k],
            "value gap": round(spread, 3)})
    eps = max((float(np.ptp(Q[np.array(m)], axis=0).max()) for m in groups.values()
               if len(m) > 1), default=0.0)
    dev = sum(float(np.abs(Q[np.array(m)] - Q[np.array(m)].mean(0)).max(1).sum())
              for m in groups.values()) / max(len(states), 1)
    out = {"operator": a.operator, "audited ground states": len(states),
           "abstract states": len(groups), "max Q* gap": round(eps, 4),
           "mean Q* deviation": round(dev, 5),
           "abstract states losing the optimal action": bad, "ground states in them": bad_states,
           "share": round(bad_states / max(len(states), 1), 4),
           "keys per state": round(len(groups) / max(len(states), 1), 4),
           "value tolerance": a.value_tol,
           "abstract states with a value gap": len(vgap),
           "ground states in value-gap groups": sum(len(m) for m, _, _ in vgap),
           "code errors": dict(errors), "examples": examples,
           "value gap examples": vexamples}
    Path(a.feedback_out).write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    raise SystemExit(main())
