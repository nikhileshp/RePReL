"""Success on the whole Taxi task (every passenger delivered), with and without operators; the
protocol of bw_overall.

With operators: the plan's next operator in the current state (taxi_planning.m_achieve, replanned
at every state) picks the abstraction and the Q-table; each operator learns from its own terminal
reward on its kept actions, as in taxi_fewshot. Without: the operator ``task`` of taxi_exact, one
policy over every action. Both: episodes from the start states (every passenger waiting), 100
steps per passenger, 5 seeds. Strict zero-shot as taxi_zeroshot_ties, an unseen abstract state ends
the episode as a failure. Few-shot: 50,000 environment steps in all, from training values.

    uv run python -m reprel.rddl.taxi_overall --set five_2p --jobs 3   # -> overall/five_2p.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random

import numpy as np

from reprel.core.state import State
from reprel.domains.taxi import passenger_order

from . import taxi_cells as tc
from . import taxi_exact as tx
from . import taxi_fewshot as tf
from .taxi_d2l_select import OUT as SELECTIONS
from .taxi_zeroshot_ties import choices
from .zeroshot_ties import tie_success

OUT = tx.OUT / "runs/whole_task/overall"
SEEDS = (0, 1, 2, 3, 4)
STEPS = tf.CHECKPOINTS
WITH = ("ours", "ours_safe", "ours_heldout", "dfoci", "refined", "none", "pddl", "maxsat_qual",
        "maxsat_chg_k9", "maxsat_chg_k5")
WITHOUT = ("none", "maxsat_chg_k12", "maxsat_chg_k9", "maxsat_chg_k5")
RUNS: dict = {}  # name -> Run; filled before the fork


def next_operator(state: State) -> str:
    """The first primitive of taxi_planning.m_achieve: drop whoever is aboard, else pick up the
    first passenger still waiting."""
    aboard = [a.args[0] for a in state.atoms_with("in")]
    if aboard:
        return f"drop({aboard[0]})"
    done = {a.args[0] for a in state.atoms_with("delivered")}
    return f"pickup({min(set(state.objects_of_type('passenger')) - done, key=passenger_order)})"


class Run:
    """One method on one test set. env[i]: operator, abstract state, and per abstract action (in
    sorted order) its ground transitions (next state, reward, terminal)."""

    def __init__(self, ops: tuple[str, ...], method: str, s: str, model) -> None:  # noqa: ANN001
        whole = tx.WholeTask()
        live = [i for i, x in enumerate(model.states) if not whole.is_terminated(x)]
        key = {i: tx.TASK if ops == ("task",) else next_operator(model.states[i]) for i in live}
        self.goal = {i for i, x in enumerate(model.states) if whole.is_terminated(x)}
        self.starts = [i for i in live if tf.is_start(model.states[i])]
        self.horizon = tf.task_horizon(model)
        self.init, self.q0, self.env, self.choice, self.size = {}, {}, {}, {}, {}
        self.key, self.mdp = key, {}
        for op in ops:
            mdp, init = tc.build(op, method, s)
            self.mdp[op] = mdp
            self.init[op], self.q0[op] = init, float(np.mean(list(init.values())))
            self.size[op] = len({x for x, _b in init})
            choice = choices(mdp, init)[0]
            for i, k in key.items():
                if not k.startswith(op + "("):
                    continue
                acts = mdp.acts[(k, i)]
                self.env[i] = (op, mdp.x[(k, i)], [(b, [(j, r, t) for _a, (_k, j), r, t in
                                                       sorted(acts[b])]) for b in sorted(acts)])
                self.choice[i] = [(j, j in self.goal, j in self.goal)
                                  for (_k, j), _t, _ok in choice.get((k, i), [])]

    def zero_shot(self) -> dict:
        res = tie_success(self.choice, self.starts, self.horizon)
        res["coverage"] = sum(bool(v) for v in self.choice.values()) / len(self.env)
        del res["states_with_ties"]
        return res


def best(q: dict, q0: float, x, acts: list) -> tuple:  # noqa: ANN001
    """TestMDP.greedy: the highest value, ties by the first abstract action."""
    return max(acts, key=lambda b: q.get((x, b[0]), q0))


def success(run: Run, Q: dict) -> float:
    nxt = {}
    ok = 0
    for i in run.starts:
        for _ in range(run.horizon):
            if i not in nxt:
                op, x, acts = run.env[i]
                nxt[i] = best(Q[op], run.q0[op], x, acts)[1][0][0]
            i = nxt[i]
            if i in run.goal:
                ok += 1
                break
    return ok / len(run.starts)


def fewshot(run: Run, seed: int, learned: dict | None = None) -> list[float]:
    """taxi_fewshot's learner on whole-task episodes; one Q-table per operator, put in
    ``learned``."""
    rng = random.Random(seed)
    Q = {op: dict(q) for op, q in run.init.items()}
    curve, steps = [], 0
    for cp in STEPS:
        while steps < cp:
            i = rng.choice(run.starts)
            for _ in range(run.horizon):
                op, x, acts = run.env[i]
                q, q0 = Q[op], run.q0[op]
                b, ground = rng.choice(acts) if rng.random() < tf.EPSILON else best(q, q0, x, acts)
                j, r, term = rng.choice(ground)
                target = r
                if not term:
                    _op, x2, acts2 = run.env[j]
                    target += tx.GAMMA * max(q.get((x2, b2), q0) for b2, _g in acts2)
                old = q.get((x, b), q0)
                q[(x, b)] = old + tf.ALPHA * (target - old)
                steps += 1
                if j in run.goal or steps >= cp:
                    break
                i = j
        curve.append(success(run, Q))
    if learned is not None:
        learned.update(Q)
    return curve


def _one(job: tuple) -> tuple:
    return job, fewshot(RUNS[job[0]], job[1])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", required=True, choices=list(tc.ALL_SETS))
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--part", choices=["with", "without"], required=True)
    ap.add_argument("--methods", nargs="+", default=None)
    a = ap.parse_args(argv)
    model = tc.test_rows("task", a.set)[1]["model"]
    ops = ("pickup", "drop") if a.part == "with" else ("task",)
    res: dict = {"set": a.set, "checkpoints": list(STEPS), "seeds": list(SEEDS), "methods": {}}
    for m in a.methods or (WITH if a.part == "with" else WITHOUT):
        if a.part == "without" and m.startswith("maxsat") and not (
                SELECTIONS / "task" / f"maxsat_{m[11:]}.txt").exists():
            print(a.set, m, "no solution", flush=True)
            continue
        n = f"{m} / {'operators' if a.part == 'with' else 'no operators'}"
        r = RUNS[n] = Run(ops, m, a.set, model)
        z = r.zero_shot()
        res["methods"][n] = {"abstract_states": r.size, "zero_shot": z}
        res.update(horizon=r.horizon, starts=len(r.starts), states=len(r.env))
        print(a.set, n, r.size, "zero-shot", round(z["success_random"], 3), "coverage",
              round(z["coverage"], 3), flush=True)
    with mp.get_context("fork").Pool(a.jobs) as pool:
        got = dict(pool.imap_unordered(_one, [(n, sd) for n in RUNS for sd in SEEDS], chunksize=1))
    for n in RUNS:
        c = res["methods"][n]["success"] = [got[(n, sd)] for sd in SEEDS]
        print(a.set, n, np.round(np.mean(c, 0)[[0, 2, 10, 25, 50]], 3).tolist(), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.set}_{a.part}.json").write_text(json.dumps(res))
    print("DONE", a.set, a.part, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
