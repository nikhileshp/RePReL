"""Few-shot transfer of Taxi operator abstractions: tabular Q-learning on a held-out map.

Each method learns Q(x, b) over its own abstract states and actions on the test map, either
  warm: Q initialised from the training maps (mean exact Q* of the ground (s, a) in (x, b),
        the value a learner converged on the training maps would hold), or
  cold: no initial entries.
Pairs without an entry are worth the mean training value in both cases (neutral).
After 0, 250, 500, 1k, 2k, 4k, 8k environment steps the greedy policy is rolled out from EVAL_STATES
sampled states of op(P) (exact model of the test map), and the share reaching beta_o within
MAX_STEPS is reported, mean over seeds. Episodes start in a random state of op(P); reward as
in the HTN wrapper (env reward + 11 on beta_o, -11 when pre_o breaks); gamma 0.99,
alpha 0.1, epsilon 0.1. Evaluation breaks Q ties by action order.

    uv run python -m reprel.rddl.taxi_v1_fewshot --methods dfoci,refined,none \
        --candidate haiku=/path/{op}.json --tests five_2p,six_walls_2p
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .taxi_exact import GAMMA, OUT, TERMINAL_REWARD
from .taxi_v1_generalize import MAX_STEPS, TRAIN, builtin, from_candidate, load, rows_of

CHECKPOINTS = [0, 250, 500, 1000, 2000, 4000, 8000]  # environment steps on the test map
EVAL_STATES = 400
ALPHA, EPS = 0.1, 0.1


def q_init(m, data, op: str) -> dict:  # noqa: ANN001
    acc: dict[tuple, list] = defaultdict(list)
    for key, p, i, a, j in rows_of(data, op):
        acc[(m.phi(data, i, p), m.psi(data, i, p, a, j))].append(data.q[key].q[i][a])
    return {k: float(np.mean(v)) for k, v in acc.items()}


def env_of(m, data, op: str) -> dict:  # noqa: ANN001
    """(key, i) -> (x, [(b, j, reward, terminal)])."""
    rows = rows_of(data, op)
    dom = {(key, i) for key, _p, i, _a, _j in rows}
    out: dict[tuple, tuple] = {}
    for key, p, i, a, j in rows:
        if (key, i) not in out:
            out[(key, i)] = (m.phi(data, i, p), [])
        r = next(r for a2, j2, r, _d in data.model.moves[i] if a2 == a and j2 == j)
        beta = bool(data.beta[key][j])
        broken = not beta and (key, j) not in dom
        rew = r + (TERMINAL_REWARD if beta else 0.0) - (TERMINAL_REWARD if broken else 0.0)
        out[(key, i)][1].append((m.psi(data, i, p, a, j), j, rew, beta or broken))
    return out


Q0 = 0.0  # value of (x, b) pairs with no entry; set per run (see run)


def greedy(Q: dict, x, acts: list, rng=None) -> tuple:  # noqa: ANN001
    """argmax_b Q(x, b); ties broken at random while learning, by order when evaluating (so
    an untrained abstract state does not reach the goal by a lucky random walk)."""
    vals = [Q.get((x, b), Q0) for b, *_ in acts]
    best = max(vals)
    pick = [k for k, v in enumerate(vals) if v >= best - 1e-9]
    return acts[pick[0] if rng is None else pick[rng.integers(len(pick))]]


def success(Q: dict, env: dict, starts: list, rng) -> float:  # noqa: ANN001
    """Share of start states from which the greedy policy reaches beta_o (reward > 0 on the
    last step: +11 minus the step cost) within MAX_STEPS."""
    ok = 0
    for key, i in starts:
        cur = (key, i)
        for _ in range(MAX_STEPS):
            x, acts = env[cur]
            _b, j, r, term = greedy(Q, x, acts)
            if term:
                ok += r > 0
                break
            cur = (key, j)
    return ok / len(starts)


def run(m, init: dict, env: dict, seed: int, q0: float = 0.0) -> list[float]:  # noqa: ANN001
    """q0: value of pairs without an entry. Warm and cold both use the mean training value,
    so unseen pairs are neutral (with 0, bootstrapping from unseen pairs drags transferred
    values down) and the two starts differ only in what was learned on the training maps."""
    global Q0
    Q0 = q0
    rng = np.random.default_rng(seed)
    states = list(env)
    starts = [states[k] for k in rng.choice(len(states), min(EVAL_STATES, len(states)),
                                            replace=False)]
    Q = dict(init)
    curve, steps = [], 0
    for cp in CHECKPOINTS:
        while steps < cp:  # episodes run to the end; a checkpoint is read once it is passed
            key, i = states[rng.integers(len(states))]
            cur = (key, i)
            for _ in range(MAX_STEPS):
                x, acts = env[cur]
                if rng.random() < EPS:
                    b, j, r, term = acts[rng.integers(len(acts))]
                else:
                    b, j, r, term = greedy(Q, x, acts, rng)
                target = r
                if not term:
                    x2, acts2 = env[(key, j)]
                    target += GAMMA * max(Q.get((x2, b2), Q0) for b2, *_ in acts2)
                q = Q.get((x, b), Q0)
                Q[(x, b)] = q + ALPHA * (target - q)
                steps += 1
                if term or steps >= cp:
                    break
                cur = (key, j)
        curve.append(success(Q, env, starts, rng))
    return curve


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--methods", default="none,dfoci,refined")
    ap.add_argument("--candidate", action="append", default=[])
    ap.add_argument("--tests", default="four_new_2p,five_2p,six_open_2p,six_walls_2p")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=str(OUT / "runs/few_shot/fewshot"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tr = load(TRAIN)
    tests = {n: load(n) for n in a.tests.split(",")}
    cands = dict(c.split("=", 1) for c in a.candidate)
    res: dict = {"train": TRAIN, "checkpoints": CHECKPOINTS, "seeds": a.seeds, "results": {}}
    for name in [x for x in a.methods.split(",") if x] + list(cands):
        for op in ("pickup", "drop"):
            if name in cands:
                path = Path(cands[name].format(op=op))
                if not path.exists():
                    continue
                cand = json.loads(path.read_text())
                m = from_candidate(name, cand.get(op, cand.get("cand", cand)))
            elif name in ("d2l", "d2l_tc", "d2l_k5", "d2l_ms", "d2l_k5_ms"):
                from .taxi_v1_d2l import d2l_method
                m = d2l_method(tr, list(tests.values()), op, OUT / "runs/zero_shot/generalize" / "d2l",
                               tc=name == "d2l_tc",
                               k=5 if name.startswith("d2l_k5") else 9,
                               maxsat=name.endswith("_ms"))
            else:
                m = builtin(name, op)
            init = q_init(m, tr, op)
            for tn, td in tests.items():
                env = env_of(m, td, op)
                for mode, q0 in (("warm", init), ("cold", {})):
                    c0 = float(np.mean(list(init.values())))
                    curves = [run(m, q0, env, s, c0) for s in range(a.seeds)]
                    mean = np.mean(curves, axis=0).round(3).tolist()
                    res["results"].setdefault(name, {}).setdefault(op, {}).setdefault(
                        tn, {})[mode] = {"mean": mean, "curves": curves}
                    print(name, op, tn, mode, mean, flush=True)
                (out / "results.json").write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    from reprel.rddl import taxi_v1_fewshot as _module

    raise SystemExit(_module.main())
