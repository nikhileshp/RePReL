"""Zero-shot vs few-shot on unseen maps: tabular Q-learning in each abstraction's abstract space.

For each abstraction (phi, psi), operator and test set:
  - transfer: Q(x, b) starts at the training value, the mean exact Q* of the training rows in
    (x, b); an (x, b) never seen in training starts at the mean of all training values (neutral:
    a 0 start would drag seen values down through bootstrapping, see the aborted zero-init run).
    At 0 episodes this is the zero-shot policy.
  - scratch: every Q(x, b) starts at that same constant (the mean training value).
Then epsilon-greedy Q-learning on the test map (exact transitions of the operator, actions kept
after pruning, the HTN wrapper's terminal reward), episodes from a uniform start state of a
uniform grounding. After each checkpoint the greedy policy is scored on every test state:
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

CHECKPOINTS = (0, 10, 25, 50, 100, 250, 500, 1000)
ALPHA, EPSILON, MAX_STEPS = 0.1, 0.1, 50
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
        self.states = sorted(self.x)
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

    def episode(self, Q: dict, gamma: float = tx.GAMMA) -> None:
        s = random.choice(self.states)
        for _ in range(MAX_STEPS):
            x = self.x[s]
            b = random.choice(sorted(self.acts[s])) if random.random() < EPSILON else self.greedy(Q, s)
            a, s2, r, term = random.choice(self.acts[s][b])
            target = r
            if not term and s2 in self.x:
                x2 = self.x[s2]
                target += gamma * max(Q.get((x2, b2), self.default) for b2 in self.acts[s2])
            q = Q.get((x, b), self.default)
            Q[(x, b)] = q + ALPHA * (target - q)
            if term or s2 not in self.x:
                return
            s = s2


def run(cand: dict, init: dict, mdp: TestMDP, seed: int) -> list[float]:
    set_seed(seed)
    Q = dict(init)
    curve, done = [], 0
    for c in CHECKPOINTS:
        while done < c:
            mdp.episode(Q)
            done += 1
        curve.append(mdp.optimal_share(Q))
    return curve


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sets", nargs="+", default=["walls_new_2p", "five_2p"], choices=list(TEST_SETS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--extra", default=None, help="JSON {op: {name: cand}} of more abstractions")
    ap.add_argument("--out", default=str(tx.OUT / "fewshot"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    extra = json.loads(Path(a.extra).read_text()) if a.extra else {}
    for op in ("pickup", "drop"):
        rows, data = load_rows(op)
        cands = {**candidates(op), **extra.get(op, {})}
        report: dict = {"checkpoints": list(CHECKPOINTS), "alpha": ALPHA, "epsilon": EPSILON,
                        "max_steps": MAX_STEPS, "seeds": a.seeds, "runs": {}}
        for s in a.sets:
            trows, tdata = test_rows(op, s)
            for name, cand in cands.items():
                mdp = TestMDP(cand, trows, tdata)
                init = train_values(cand, rows, data)
                mdp.default = float(np.mean(list(init.values())))
                res = {}
                for mode, q0 in (("transfer", init), ("scratch", {})):
                    curves = [run(cand, q0, mdp, sd) for sd in a.seeds]
                    res[mode] = {"mean": np.mean(curves, axis=0).round(4).tolist(),
                                 "per_seed": curves}
                    print(op, s, name, mode, res[mode]["mean"], flush=True)
                report["runs"].setdefault(s, {})[name] = res
        (out / f"fewshot_{op}.json").write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
