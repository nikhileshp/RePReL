"""Success on the whole Box World task (own the gem), with and without operators.

With operators: the plan's next operator in the current state (the box-chain methods of
boxworld_planning, replanned at every state) picks the abstraction and the policy or Q-table;
each operator learns from its own terminal reward, as in bw_eval. Without: the operator ``task``
of bw_exact, one policy for the whole goal. Both: episodes from the task's start states (agent and
free key anywhere, every box closed), 100 steps per box as the domain's default, 5 seeds.

Strict zero-shot: bw_zeroshot_ties.available_choice in every state, an unseen abstract state ends
the episode as a failure. Few-shot: bw_eval.fewshot's learner on 50,000 environment steps of
whole-task episodes, warm and cold.

    uv run python -m reprel.rddl.bw_overall --set new6 --jobs 3   # -> overall/new6.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp

import numpy as np

from reprel.core.atoms import Atom
from reprel.core.state import State
from reprel.domains.boxworld import GEM
from reprel.domains.boxworld_planning import _key_for, _lock_holding

from . import bw_eval as be

OUT = be.OUT / "runs/whole_task/overall"
SEEDS = (0, 1, 2, 3, 4)
STEPS = list(range(0, 50_001, 1_000))
RUNS: dict = {}  # name -> Run; filled before the fork


def next_operator(state: State) -> str:
    """The first primitive of the box-chain plan (boxworld_planning.m_obtain) for the gem."""
    obj = GEM
    while state.holds(Atom("locked", (obj,))):
        lock = _lock_holding(state, obj)
        key = _key_for(state, lock)
        if state.holds(Atom("own", (key,))):
            return f"unlock({lock})"
        obj = key
    return f"pick_key({obj})"


def is_start(state: State) -> bool:
    """Free key on the grid, every box closed; of the two copies of a start position in the model
    only the one the simulator returns (with its dir objects), so none counts twice."""
    return (any(a.args[0] == "k1" for a in state.atoms_with("at"))
            and not state.atoms_with("open") and bool(state.objects_of_type("dir")))


def task_horizon(model) -> int:  # noqa: ANN001
    return 100 * len(model.states[0].objects_of_type("lock"))


class Run:
    """One method on one test set: which Q-table and grounding each state uses, the ground
    transitions, the training values and the strict zero-shot moves."""

    def __init__(self, ms: dict[str, be.Method], train: be.Data, test: be.Data) -> None:
        from .bw_zeroshot_ties import available_choice

        model = test.model
        self.goal = test.beta[f"task({GEM})"]
        self.key = {i: (f"task({GEM})" if "task" in ms else next_operator(model.states[i]))
                    for i in test.q[f"task({GEM})"].states}
        self.starts = [i for i in self.key if is_start(model.states[i])]
        self.horizon = task_horizon(model)
        self.init, self.q0, self.env, self.choice, self.info = {}, {}, {}, {}, {}
        for op, m in ms.items():
            _t, self.info[op] = be.train(m, train, op)
            q = be.q_init(m, train, op)
            self.init[op], self.q0[op] = q, float(np.mean(list(q.values())))
            env = be.env_of(m, test, op)
            choice = available_choice(m, q, test, op)[0]
            for i, key in self.key.items():
                if key.startswith(op + "("):
                    self.env[i] = (op, *env[(key, i)])
                    self.choice[i] = [(j, bool(self.goal[j]), bool(self.goal[j]))
                                      for (_k, j), _t2, _ok in choice.get((key, i), [])]

    def zero_shot(self) -> dict:
        from .zeroshot_ties import tie_success

        res = tie_success(self.choice, self.starts, self.horizon)
        res["coverage"] = sum(bool(v) for v in self.choice.values()) / len(self.key)
        del res["states_with_ties"]
        return res


def fewshot(run: Run, warm: bool, seed: int, learned: dict | None = None) -> list[float]:
    """bw_eval.fewshot on whole-task episodes; one Q-table per operator, put in ``learned``."""
    rng = np.random.default_rng(seed)
    n = min(be.EVAL_STATES, len(run.starts))
    tests = [run.starts[k] for k in rng.choice(len(run.starts), n, replace=False)]
    Q = {op: dict(q) if warm else {} for op, q in run.init.items()}
    curve, steps = [], 0
    for cp in STEPS:
        while steps < cp:
            i = run.starts[rng.integers(len(run.starts))]
            for _ in range(run.horizon):
                op, s, acts = run.env[i]
                q, q0 = Q[op], run.q0[op]
                if rng.random() < be.EPS:
                    b, j, r, term = acts[rng.integers(len(acts))]
                else:
                    b, j, r, term = be._greedy(q, q0, s, acts, rng)
                target = r
                if not term:
                    _op, s2, acts2 = run.env[j]
                    target += be.GAMMA * max(q.get((s2, b2), q0) for b2, *_ in acts2)
                old = q.get((s, b), q0)
                q[(s, b)] = old + be.ALPHA * (target - old)
                steps += 1
                if run.goal[j] or steps >= cp:
                    break
                i = j
        curve.append(success(run, Q, tests))
    if learned is not None:
        learned.update(Q)
    return curve


def success(run: Run, Q: dict, tests: list[int]) -> float:
    ok = 0
    for i in tests:
        for _ in range(run.horizon):
            op, s, acts = run.env[i]
            i = be._greedy(Q[op], run.q0[op], s, acts)[1]
            if run.goal[i]:
                ok += 1
                break
    return ok / len(tests)


def _one(job: tuple) -> tuple:
    n, mode, seed = job
    return job, fewshot(RUNS[n], mode == "warm", seed)


def methods(s: str) -> dict[str, dict[str, be.Method]]:
    from . import bw_d2l_select as bs
    from . import bw_larger as bl

    per_op = {op: bl.methods(op, s) for op in be.OPS}
    out = {f"{n} / operators": {op: per_op[op][n] for op in be.OPS} for n in per_op[be.OPS[0]]}
    out["none / no operators"] = {"task": be.builtin("none", "task")}
    root = bl.GHN_BW
    if (root / f"test_{s}" / "task" / "grl_features.txt").exists():
        for k in (5, 9):
            for n, m in bl.d2l("task", k, s).items():
                out[f"{n} / no operators"] = {"task": m}
    chg = {op: bs.methods(op) for op in (*be.OPS, "task")}  # D2L's encoding, k = 9 and 5
    for n in chg["task"]:
        out[f"{n} / no operators"] = {"task": chg["task"][n]}
    for n in chg[be.OPS[0]]:
        if all(n in chg[op] for op in be.OPS):
            out[f"{n} / operators"] = {op: chg[op][n] for op in be.OPS}
    return out


def proposal_runs() -> dict[str, dict[str, be.Method]]:
    """The picks of the five proposal runs."""
    from .bw_eval_ours import ours
    from .proposal_picks import ROUNDS, RUNS, picks

    return {f"haiku_{n} / operators": {op: ours(op, picks("boxworld")[ROUNDS][op][n])
                                       for op in be.OPS} for n in RUNS}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", required=True)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--add", action="store_true", help="only the methods not in the saved file")
    a = ap.parse_args(argv)
    be.TESTS = [a.set]
    train, test = be.load(be.TRAIN), be.load(a.set)
    f = OUT / f"{a.set}.json"
    res: dict = (json.loads(f.read_text()) if a.add else
                 {"set": a.set, "checkpoints": STEPS, "seeds": list(SEEDS), "methods": {}})
    for n, ms in methods(a.set).items():
        if n in res["methods"]:
            continue
        r = RUNS[n] = Run(ms, train, test)
        z = r.zero_shot()
        res["methods"][n] = {"training": r.info, "zero_shot": z}
        res.update(horizon=r.horizon, starts=len(r.starts), states=len(r.key))
        print(a.set, n, r.info, "zero-shot", round(z["success_random"], 3), "coverage",
              round(z["coverage"], 3), flush=True)
    jobs = [(n, m, sd) for n in RUNS for m in ("warm", "cold") for sd in SEEDS]
    with mp.get_context("fork").Pool(a.jobs) as pool:
        got = dict(pool.imap_unordered(_one, jobs, chunksize=1))
    for n in RUNS:
        c = res["methods"][n]["success"] = {m: [got[(n, m, sd)] for sd in SEEDS]
                                            for m in ("warm", "cold")}
        print(a.set, n, "warm", np.round(np.mean(c["warm"], 0)[[0, 2, 10, 25, 50]], 3).tolist(),
              "cold", np.round(np.mean(c["cold"], 0)[[0, 2, 10, 25, 50]], 3).tolist(), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(res))
    print("DONE", a.set, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
