"""Zero-shot vs few-shot on unseen maps: tabular Q-learning in each abstraction's abstract space.

For each abstraction (phi, psi), operator and test set:
  - transfer: Q(x, b) starts at the training value, the mean exact Q* of the training rows in
    (x, b); an (x, b) never seen in training starts at the mean of all training values (neutral:
    a 0 start would drag seen values down through bootstrapping, see the aborted zero-init run).
    At 0 episodes this is the zero-shot policy.
  - scratch: every Q(x, b) starts at that same constant (the mean training value).
Then epsilon-greedy Q-learning on the test map (exact transitions of the operator, actions kept
after pruning, the HTN wrapper's terminal reward), episodes from a uniform start state of a
uniform grounding. After each checkpoint (environment steps on the test map) the greedy policy is scored on every test state:
optimal share = states whose chosen abstract action has all its ground actions optimal (exact
Q*), as in taxi_generalize.transfer. Ties in Q break by sorted abstract action.

    uv run python -m reprel.rddl.taxi_fewshot --sets walls_new_2p five_2p --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import taxi_exact as tx
from .taxi_generalize import TEST_SETS, candidates, keys_of, test_rows
from .taxi_propose import load_rows

# environment steps on the test map (Nick, Dec 21: x-axis = training steps, not episodes)
CHECKPOINTS = tuple(range(0, 50_001, 1_000))  # regular intervals (Nick, Dec 21)
ALPHA, EPSILON, MAX_STEPS = 0.1, 0.1, 50
LONG = 900  # step limit on 20 x 20 with 4 passengers
TOL = 1e-6


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def train_values(cand: dict, rows: list[tuple], data: dict) -> dict[tuple, float]:
    xs, bs = keys_of(cand, rows, data["model"])
    acc: dict[tuple, list[float]] = defaultdict(list)
    for k, (i, _p, a, key) in enumerate(rows):
        acc[(xs[k], bs[k])].append(data["q"][key].q[i][a])
    return {xb: sum(v) / len(v) for xb, v in acc.items()}


def is_start(state) -> bool:  # noqa: ANN001
    return not state.atoms_with("delivered") and not state.atoms_with("in")


def task_horizon(model) -> int:  # noqa: ANN001
    """Step limit of the whole task, at least twice the longest plan (121 steps on 12 x 12)."""
    if len(model.states[0].objects_of_type("passenger")) > 3:
        return LONG
    if len(model.states[0].objects_of_type("location")) > 36:
        return 300
    return 2 * MAX_STEPS * len(model.states[0].objects_of_type("passenger"))


class TestMDP:
    """Abstract keys and exact transitions of one operator's kept actions on a test set."""

    def __init__(self, cand: dict, rows: list[tuple], data: dict) -> None:
        model, qs = data["model"], data["q"]
        xs, bs = keys_of(cand, rows, model)
        ops = {str(o): o for o in tx.operator_instances(model)}
        trans = {key: dict(((i, a), (j, r, t)) for i, moves in
                           tx.operator_transitions(model, ops[key])[1].items()
                           for a, j, r, t in moves) for key in {r[3] for r in rows}}
        # per ground state (key, i): abstract state and {b: [(a, j, r, terminal), ...]}
        self.x: dict[tuple, tuple] = {}
        self.acts: dict[tuple, dict[tuple, list]] = defaultdict(lambda: defaultdict(list))
        for k, (i, _p, a, key) in enumerate(rows):
            self.x[(key, i)] = xs[k]
            j, r, t = trans[key][(i, a)]
            self.acts[(key, i)][bs[k]].append((a, (key, j), r, t))
        self.states = self.starts = sorted(self.x)
        self.horizon = MAX_STEPS
        if {r[3] for r in rows} == {tx.TASK}:  # episodes of the whole task
            self.starts = [s for s in self.states if is_start(model.states[s[1]])]
            self.horizon = task_horizon(model)
        self.qs = qs

    default = 0.0  # value of an (x, b) not in Q

    def greedy(self, Q: dict, s: tuple) -> tuple:
        x = self.x[s]
        return max(sorted(self.acts[s]), key=lambda b: Q.get((x, b), self.default))

    def optimal_share(self, Q: dict) -> float:
        ok = 0
        for s in self.states:
            key, i = s
            q = self.qs[key].q[i]
            best = max(q.values())
            ok += all(best - q[a] <= TOL for a, *_ in self.acts[s][self.greedy(Q, s)])
        return ok / len(self.states)

    def success(self, Q: dict, starts: list | None = None) -> float:
        """Share of test states from which the greedy policy completes the operator (reaches
        beta_o: a terminal step with the wrapper's positive terminal reward) within MAX_STEPS.
        Within a chosen abstract action the first ground action (sorted) is taken."""
        nxt = {}
        for s in self.states:
            a, s2, r, term = sorted(self.acts[s][self.greedy(Q, s)])[0]
            nxt[s] = (s2, r, term)
        ok, starts = 0, self.starts if starts is None else starts
        for s in starts:
            cur = s
            for _ in range(self.horizon):
                s2, r, term = nxt[cur]
                if term or s2 not in nxt:
                    ok += term and r > 0
                    break
                cur = s2
        return ok / len(starts)

    def steps(self, Q: dict, gamma: float = tx.GAMMA):  # noqa: ANN201
        """Endless Q-learning; yields after every environment step. Episodes start at a uniform
        state and end on termination or after MAX_STEPS steps."""
        while True:
            yield from self._episode(Q, gamma)

    def _episode(self, Q: dict, gamma: float):  # noqa: ANN202
        s = random.choice(self.starts)
        for _ in range(self.horizon):
            x = self.x[s]
            b = random.choice(sorted(self.acts[s])) if random.random() < EPSILON else self.greedy(Q, s)
            a, s2, r, term = random.choice(self.acts[s][b])
            target = r
            if not term and s2 in self.x:
                x2 = self.x[s2]
                target += gamma * max(Q.get((x2, b2), self.default) for b2 in self.acts[s2])
            q = Q.get((x, b), self.default)
            Q[(x, b)] = q + ALPHA * (target - q)
            yield
            if term or s2 not in self.x:
                return
            s = s2


def episode_starts(op: str, rows: list[tuple], model) -> list[tuple]:  # noqa: ANN001
    """The operator's (grounding, state) pairs a real episode can begin in, with act and reset only:
    pickup(P): a normal reset, every passenger at a depot that is not its destination; drop(P):
    where pickup(P) hands over in the plan, the taxi on P's depot with P aboard and the others
    still waiting (the successors of pickup(P) from the resets)."""
    keys = {(key, p) for _i, p, _a, key in rows}
    resets = [i for i, x in enumerate(model.states) if is_start(x)]
    if op == "pickup":
        return sorted((key, i) for key, _p in keys for i in resets)
    out = set()
    for key, p in keys:
        for i in resets:
            out |= {(key, j) for a, j, _r, _d in model.moves[i] if a == f"pickup({p})" and j != i}
    return sorted(out)


def run(cand: dict, init: dict, mdp: TestMDP, seed: int,
        succ: list | None = None, succ_all: list | None = None) -> list[float]:
    """Optimal-action share at each checkpoint; appends the success rate from the episode starts
    to ``succ`` and from every state of the operator to ``succ_all``."""
    set_seed(seed)
    Q = dict(init)
    curve, done = [], 0
    learner = mdp.steps(Q)
    for c in CHECKPOINTS:
        while done < c:
            next(learner)
            done += 1
        curve.append(mdp.optimal_share(Q))
        if succ is not None:
            succ.append(mdp.success(Q))
        if succ_all is not None:
            succ_all.append(mdp.success(Q, mdp.states))
    return curve


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sets", nargs="+", default=["walls_new_2p", "five_2p"], choices=list(TEST_SETS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--extra", default=None, help="JSON {op: {name: cand}} of more abstractions")
    ap.add_argument("--out", default=str(tx.OUT / "runs/few_shot/fewshot_steps"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    extra = json.loads(Path(a.extra).read_text()) if a.extra else {}
    for op in ("pickup", "drop"):
        rows, data = load_rows(op)
        cands = {**candidates(op), **extra.get(op, {})}
        report: dict = {"checkpoints": list(CHECKPOINTS), "x": "environment steps", "alpha": ALPHA, "epsilon": EPSILON,
                        "max_steps": MAX_STEPS, "seeds": a.seeds, "runs": {}}
        for s in a.sets:
            trows, tdata = test_rows(op, s)
            for name, cand in cands.items():
                mdp = TestMDP(cand, trows, tdata)
                init = train_values(cand, rows, data)
                mdp.default = float(np.mean(list(init.values())))
                res = {}
                for mode, q0 in (("transfer", init), ("scratch", {})):
                    succs = [[] for _ in a.seeds]
                    curves = [run(cand, q0, mdp, sd, sc) for sd, sc in zip(a.seeds, succs)]
                    res[mode] = {"mean": np.mean(curves, axis=0).round(4).tolist(),
                                 "per_seed": curves,
                                 "success_mean": np.mean(succs, axis=0).round(4).tolist(),
                                 "success_per_seed": succs}
                    print(op, s, name, mode, "opt", res[mode]["mean"], "succ",
                          res[mode]["success_mean"], flush=True)
                report["runs"].setdefault(s, {})[name] = res
        (out / f"fewshot_{op}.json").write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
