"""GRL (Karia & Srivastava, IJCAI 2022) on the operators of Blocksworld, Hanoi and Logistics, as
the Taxi and Box World GRL rows: a network Q(s, a) over description-logic features, trained on the
small instances and applied to the larger ones.

    python -m reprel.rddl.planning_grl blocksworld put_on [jobs]     # DLPlan: see planning_d2l

Inputs: the DLPlan features of complexity up to 9 of the state (an infinite distance is 0), divided
by their training maximum; the action name one-hot; and per action argument its membership in every
feature's concept. Inputs that are constant or repeated on the training rows are left out.
Network and learner as in ``taxi_grl``: 64-64-64 LeakyReLU, Adam 1e-3, a Q-table over ground (state,
action) whose missing entries read the network, TD(0) with alpha 0.1, refit every 2,500 steps on the
last 20,000 table entries (25 epochs, batch 32). 50,000 training steps, then zero-shot (the trained
network, empty table) and few-shot learning on the larger instance (warm: from the trained network,
cold: from a new one). Episodes start, on the training instances too, where the operator starts in
the plan of a freshly reset problem (``planning_starts``); scores are from those starts, as in
``planning_practice``. The network always answers, so there are no unseen states.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import random
import sys
import time

import numpy as np

from . import planning_d2l as d2
from . import planning_features as pf
from . import planning_starts as ps
from .paths import FEW_SHOT, place
from .planning_practice import ALPHA, EPSILON, EVERY, SEEDS, SETS, STEPS, sample
from .taxi_exact import GAMMA, TERMINAL_REWARD

GRL = f"{FEW_SHOT}/grl"
K = 9
REFIT, REPLAY, EPOCHS, BATCH, LR = 2_500, 20_000, 25, 32, 1e-3
METRICS = ("success", "twice", "optimal")


# ------------------------------------------------------------------ inputs
def state_inputs(data: pf.Data, feats: list) -> np.ndarray:
    enc = d2.encoder(data.dom.name, data.members[0][0].spec.name)
    cache = enc.dc.DenotationsCaches()
    out = np.zeros((data.n, len(feats)), np.float32)
    for m, (op, inst, i) in enumerate(data.members):
        s = d2.dl_states(enc.dom.name, enc.spec.name, inst, op.args)[0][i]
        out[m] = [int(f.evaluate(s, cache)) for f in feats]
    out[out >= d2.INF - 1000] = 0
    return out


class Inputs:
    def __init__(self, train: pf.Data) -> None:
        feats = d2.generate(train, K)
        x = state_inputs(train, feats)
        cols = d2.distinct(x)
        self.feats = [feats[c] for c in cols]
        self.scale = np.maximum(x[:, cols].max(0), 1.0)
        enc = d2.encoder(train.dom.name, train.members[0][0].spec.name)
        names = list(dict.fromkeys(c for f in feats if (c := d2.concept_of(str(f)))))
        concepts = [enc.factory.parse_concept(c) for c in names]
        mem = d2.arg_inputs(train, concepts)
        slots = [d2.distinct(mem[:, s]) for s in range(2)]
        self.used = sorted({*slots[0], *slots[1]})
        self.concepts = [concepts[c] for c in self.used]
        self.slots = [np.searchsorted(self.used, s) for s in slots]
        self.n_names = len(train.names)
        self.train = self._join(train, x[:, cols], mem[:, :, self.used])

    def _join(self, data: pf.Data, x: np.ndarray, mem: np.ndarray) -> np.ndarray:
        return np.concatenate([(x / self.scale)[data.row_m], np.eye(self.n_names)[data.row_name],
                               mem[:, 0][:, self.slots[0]], mem[:, 1][:, self.slots[1]]],
                              axis=1, dtype=np.float32)

    def of(self, data: pf.Data) -> np.ndarray:
        return self._join(data, state_inputs(data, self.feats), d2.arg_inputs(data, self.concepts))


# ------------------------------------------------------------------ network and learner
class MLP:
    def __init__(self, n_in: int, rng: np.random.Generator) -> None:
        sizes = [n_in, 64, 64, 64, 1]
        self.p = [rng.normal(0, np.sqrt(2 / a), (a, b)).astype(np.float32)
                  for a, b in zip(sizes, sizes[1:], strict=False)]
        self.p += [np.zeros(b, np.float32) for b in sizes[1:]]
        self.m, self.v = ([np.zeros_like(p) for p in self.p] for _ in range(2))
        self.t = 0

    def copy(self) -> MLP:
        new = MLP.__new__(MLP)
        new.p = [p.copy() for p in self.p]
        new.m, new.v = ([np.zeros_like(p) for p in self.p] for _ in range(2))
        new.t = 0
        return new

    def forward(self, x: np.ndarray) -> list[np.ndarray]:
        hs = [x]
        for k in range(4):
            z = hs[-1] @ self.p[k] + self.p[4 + k]
            hs.append(z if k == 3 else np.where(z > 0, z, np.float32(0.01) * z))
        return hs

    def predict(self, x: np.ndarray, chunk: int = 16_384) -> np.ndarray:
        return np.concatenate([self.forward(x[i:i + chunk])[-1][:, 0]
                               for i in range(0, len(x), chunk)]).astype(np.float64)

    def step(self, x: np.ndarray, y: np.ndarray) -> None:
        hs = self.forward(x)
        g = (2 * (hs[-1][:, 0] - y) / len(y))[:, None]
        grads: list = [None] * 8
        for k in reversed(range(4)):
            grads[k], grads[4 + k] = hs[k].T @ g, g.sum(0)
            if k:
                g = (g @ self.p[k].T) * np.where(hs[k] > 0, np.float32(1), np.float32(0.01))
        self.t += 1
        lr = np.float32(LR * np.sqrt(1 - 0.999 ** self.t) / (1 - 0.9 ** self.t))
        for p, gr, m, v in zip(self.p, grads, self.m, self.v, strict=True):
            m += np.float32(0.1) * (gr - m)
            v += np.float32(0.001) * (gr * gr - v)
            p -= lr * m / (np.sqrt(v) + np.float32(1e-8))

    def fit(self, x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> None:
        y = y.astype(np.float32)
        for _ in range(EPOCHS):
            idx = rng.permutation(len(y))
            for i in range(0, len(y), BATCH):
                self.step(x[idx[i:i + BATCH]], y[idx[i:i + BATCH]])


def learn(data: pf.Data, x: np.ndarray, begin: np.ndarray, net: MLP, seed: int,
          learned: list | None = None) -> list[list[float]]:
    """GRL's abstract TD on ``data``, episodes from ``begin``; the greedy policy's scores every
    EVERY steps. The final value of every row is put in ``learned``."""
    rng, nrng = random.Random(seed), np.random.default_rng(seed)
    starts, begin = sample(begin, seed), begin.tolist()
    first = np.searchsorted(data.row_m, np.arange(data.n + 1)).tolist()
    nxt, limit = data.row_next.tolist(), pf.MAX_STEPS[data.dom.name]
    table: dict[int, float] = {}  # row -> value; the order of the keys is the order of updates
    q = net.predict(x).tolist()

    def scores() -> list[float]:
        r = pf.rollouts(data, np.round(np.array(q), 9), 1, starts)
        return [round(float(r[k].mean()), 4) for k in METRICS]

    out, s, left = [scores()], rng.choice(begin), limit
    for step in range(1, STEPS + 1):
        lo, hi = first[s], first[s + 1]
        r = rng.randrange(lo, hi) if rng.random() < EPSILON else max(range(lo, hi),
                                                                     key=q.__getitem__)
        j = nxt[r]
        target = -0.1 + (TERMINAL_REWARD if j == -1 else -TERMINAL_REWARD if j == -2 else
                         GAMMA * max(q[first[j]:first[j + 1]]))
        q[r] += ALPHA * (target - q[r])
        table.pop(r, None)
        table[r] = q[r]
        left -= 1
        s, left = (j, left) if j >= 0 and left else (rng.choice(begin), limit)
        if step % REFIT == 0:
            rows = np.array(list(table)[-REPLAY:])
            net.fit(x[rows], np.array(q)[rows], nrng)
            q = net.predict(x).tolist()
            for k, v in table.items():
                q[k] = v
        if step % EVERY == 0:
            out.append(scores())
    if learned is not None:
        learned[:] = q
    return out


DATA: dict  # set before the fork: "train" and test set name -> (Data, inputs, starts)


def one(seed: int) -> tuple[int, dict]:
    train, x, begin = DATA["train"]
    net = MLP(x.shape[1], np.random.default_rng(seed))
    res: dict = {"train": learn(train, x, begin, net, seed)}
    for t, (data, xt, at) in DATA.items():
        if t == "train":
            continue
        zero = pf.rollouts(data, np.round(net.predict(xt), 9), 1)
        res[t] = {"zero_shot": {k: round(float(zero[k].mean()), 4) for k in METRICS},
                  "zero_shot_starts": {k: round(float(zero[k][sample(at)].mean()), 4)
                                       for k in METRICS},
                  "warm": learn(data, xt, at, net.copy(), seed),
                  "cold": learn(data, xt, at, MLP(x.shape[1], np.random.default_rng(1000 + seed)),
                                seed)}
        print(seed, t, res[t]["zero_shot"], res[t]["warm"][::10], res[t]["cold"][::10], flush=True)
    return seed, res


def run(dom_name: str, op_name: str, jobs: int) -> None:
    global DATA
    t0 = time.time()
    train, tests = d2.load(dom_name, op_name)
    inp = Inputs(train)
    DATA = {"train": (train, inp.train, ps.starts(train))}
    for t in SETS[dom_name]:
        DATA[t] = (tests[t], inp.of(tests[t]), ps.starts(tests[t]))
        print(f"[{time.time() - t0:.0f}s] {t}: rows x inputs {DATA[t][1].shape}", flush=True)
    out = {"domain": dom_name, "operator": op_name, "k": K, "features": len(inp.feats),
           "inputs": int(inp.train.shape[1]), "metrics": METRICS,
           "steps": list(range(0, STEPS + 1, EVERY)), "seeds": {}}
    with mp.get_context("fork").Pool(jobs) as pool:
        for seed, res in pool.imap_unordered(one, SEEDS):
            out["seeds"][seed] = res
            print(f"[{time.time() - t0:.0f}s] seed {seed} done; train {res['train'][-1]}",
                  flush=True)
            place(dom_name, GRL, f"{dom_name}_{op_name}.json").write_text(json.dumps(out))


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4)
