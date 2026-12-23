"""GRL-style learner (Karia & Srivastava, IJCAI 2022) for the Taxi operators, reimplemented.

GRL feeds description-logic features (D2L grammar, complexity k = 9) to a Q-network that is
trained by TD on small problems and applied to larger ones. Here:
  features  the D2L k=9 pool of taxi_v1_d2l (no distance / transitive closure), columns that are
            identical on the training rows removed; value v enters as [v > 0, min(v, 4) / 4]
  Q(s, a)   MLP([g(s), g(s') - g(s), is_op]) with s' the successor under a (deterministic Taxi),
            2 hidden layers of 64, ReLU, Huber loss, Adam, replay, target network
  training  TRAIN_STEPS steps of epsilon-greedy TD on the 4 training maps
  few-shot  the same TD on a held-out map for 0 .. 8k steps, from the trained network
            (transfer) or a fresh one (scratch); success as in taxi_v1_fewshot.

    uv run python -m reprel.rddl.taxi_v1_grl --op pickup --seeds 3
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .taxi_v1_d2l import Encoder, GEN_STATES, generate, valuate
from .taxi_exact import GAMMA, OUT, TERMINAL_REWARD
from .taxi_v1_fewshot import CHECKPOINTS, EVAL_STATES
from .taxi_v1_generalize import MAX_STEPS, TRAIN, load, rows_of

TRAIN_STEPS = 50_000
EPS, LR, BATCH, HIDDEN, TARGET_EVERY, BUFFER = 0.1, 1e-3, 32, 64, 500, 20_000


class MLP:
    def __init__(self, d: int, rng) -> None:  # noqa: ANN001
        s = lambda a, b: rng.normal(0, np.sqrt(2 / a), (a, b))  # noqa: E731
        self.p = [s(d, HIDDEN), np.zeros(HIDDEN), s(HIDDEN, HIDDEN), np.zeros(HIDDEN),
                  s(HIDDEN, 1) * 0.1, np.zeros(1)]
        self.m = [np.zeros_like(x) for x in self.p]
        self.v = [np.zeros_like(x) for x in self.p]
        self.t = 0

    def copy(self) -> "MLP":
        o = MLP.__new__(MLP)
        o.p = [x.copy() for x in self.p]
        o.m = [x.copy() for x in self.m]
        o.v = [x.copy() for x in self.v]
        o.t = self.t
        return o

    def __call__(self, X: np.ndarray) -> np.ndarray:
        W1, b1, W2, b2, W3, b3 = self.p
        h1 = np.maximum(X @ W1 + b1, 0)
        h2 = np.maximum(h1 @ W2 + b2, 0)
        return (h2 @ W3 + b3)[:, 0]

    def update(self, X: np.ndarray, y: np.ndarray) -> None:
        W1, b1, W2, b2, W3, b3 = self.p
        h1 = np.maximum(X @ W1 + b1, 0)
        h2 = np.maximum(h1 @ W2 + b2, 0)
        q = (h2 @ W3 + b3)[:, 0]
        d = np.clip(q - y, -1, 1)[:, None] / len(y)  # Huber gradient
        gW3, gb3 = h2.T @ d, d.sum(0)
        d2 = (d @ W3.T) * (h2 > 0)
        gW2, gb2 = h1.T @ d2, d2.sum(0)
        d1 = (d2 @ W2.T) * (h1 > 0)
        gW1, gb1 = X.T @ d1, d1.sum(0)
        self.t += 1
        for k, g in enumerate((gW1, gb1, gW2, gb2, gW3, gb3)):
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.v[k] = 0.999 * self.v[k] + 0.001 * g * g
            mh = self.m[k] / (1 - 0.9 ** self.t)
            vh = self.v[k] / (1 - 0.999 ** self.t)
            self.p[k] -= LR * mh / (np.sqrt(vh) + 1e-8)


class World:
    """One dataset (train or a test map) for one operator: feature rows and transitions."""

    def __init__(self, data, op: str, enc: Encoder, feats: list, keep: np.ndarray) -> None:  # noqa: ANN001
        rows = rows_of(data, op)
        dom = {(k, i) for k, _p, i, _a, _j in rows}
        pairs = sorted({(i, p) for _k, p, i, _a, _j in rows} | {(j, p) for _k, p, _i, _a, j in rows})
        raw = valuate(feats, [enc.state(data, i, p) for i, p in pairs])[:, keep].astype(np.float32)
        G = np.concatenate([raw > 0, np.minimum(raw, 4) / 4], axis=1).astype(np.float32)
        self.row = {pr: n for n, pr in enumerate(pairs)}
        self.G = G
        self.acts: dict[tuple, list] = {}
        for key, p, i, a, j in rows:
            r = next(r for a2, j2, r, _d in data.model.moves[i] if a2 == a and j2 == j)
            beta = bool(data.beta[key][j])
            broken = not beta and (key, j) not in dom
            rew = r + (TERMINAL_REWARD if beta else 0.0) - (TERMINAL_REWARD if broken else 0.0)
            # stored as row indices; the input vector is built on demand (see xs) to save memory
            x = (G, self.row[(i, p)], self.row[(j, p)], 0.0 if a.startswith("move") else 1.0)
            self.acts.setdefault((key, i), []).append((x, (key, j), rew, beta or broken))
        self.states = list(self.acts)


def xs(items: list) -> np.ndarray:
    """Input rows [g(s), g(s') - g(s), is_op] for stored (G, row(s), row(s'), is_op) tuples."""
    out = []
    for G, i, j, f in items:
        out.append(np.concatenate([G[i], G[j] - G[i], np.float32([f])]))
    return np.stack(out).astype(np.float32)


def greedy(net: MLP, acts: list) -> tuple:
    q = net(xs([x for x, *_ in acts]))
    return acts[int(np.argmax(q))]


def success(net: MLP, w: World, starts: list) -> float:
    ok = 0
    for s in starts:
        cur = s
        for _ in range(MAX_STEPS):
            _x, nxt, r, term = greedy(net, w.acts[cur])
            if term:
                ok += r > 0
                break
            cur = nxt
    return ok / len(starts)


def td(net: MLP, w: World, steps: int, rng, buf: list, target: MLP | None = None,  # noqa: ANN001
       checkpoints: list[int] | None = None, starts: list | None = None) -> tuple[MLP, list]:
    target = target or net.copy()
    curve, done, cur = [], 0, None
    cps = list(checkpoints or [])
    if cps and cps[0] == 0:
        curve.append(success(net, w, starts))
        cps.pop(0)
    while done < steps:
        if cur is None:
            cur = w.states[rng.integers(len(w.states))]
        acts = w.acts[cur]
        x, nxt, r, term = acts[rng.integers(len(acts))] if rng.random() < EPS else greedy(net, acts)
        buf.append((x, r, term, None if term else nxt, w))
        if len(buf) > BUFFER:
            buf.pop(0)
        done += 1
        cur = None if term else nxt
        if len(buf) >= BATCH:
            idx = rng.integers(len(buf), size=BATCH)
            X = xs([buf[k][0] for k in idx])
            y = np.array([buf[k][1] for k in idx], dtype=np.float32)
            for n, k in enumerate(idx):
                if not buf[k][2]:
                    nx = buf[k][4].acts[buf[k][3]]
                    y[n] += GAMMA * float(target(xs([a[0] for a in nx])).max())
            net.update(X, y)
        if done % TARGET_EVERY == 0:
            target = net.copy()
        if cps and done >= cps[0]:
            curve.append(success(net, w, starts))
            cps.pop(0)
    return net, curve


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--op", default="pickup")
    ap.add_argument("--tests", default="four_new_2p,five_2p,six_open_2p,six_walls_2p")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default=str(OUT / "runs/few_shot/fewshot_grl"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tr = load(TRAIN)
    enc = Encoder()
    rows = rows_of(tr, a.op)
    pairs = sorted({(i, p) for _k, p, i, _a, _j in rows})
    rng = np.random.default_rng(0)
    sample = [enc.state(tr, *pairs[k]) for k in rng.choice(len(pairs), GEN_STATES, replace=False)]
    feats = generate(enc, sample)
    raw = valuate(feats, sample)
    _, keep = np.unique(raw.T, axis=0, return_index=True)
    keep = np.sort(keep)
    print(f"GRL {a.op}: {len(feats)} k=9 features, {len(keep)} distinct, {time.time() - t0:.0f}s",
          flush=True)
    W = World(tr, a.op, enc, feats, keep)
    tests = {n: World(load(n), a.op, enc, feats, keep) for n in a.tests.split(",")}
    print(f"GRL {a.op}: worlds built, {time.time() - t0:.0f}s", flush=True)
    res = {"op": a.op, "features": len(keep), "train_steps": TRAIN_STEPS,
           "checkpoints": CHECKPOINTS, "seeds": a.seeds, "results": {}}
    for seed in range(a.seeds):
        srng = np.random.default_rng(seed)
        d = 2 * W.G.shape[1] + 1
        net, _ = td(MLP(d, srng), W, TRAIN_STEPS, srng, [])
        st = [W.states[k] for k in srng.choice(len(W.states), EVAL_STATES, replace=False)]
        res.setdefault("train_success", []).append(success(net, W, st))
        print(f"GRL {a.op} seed {seed}: trained, train success {res['train_success'][-1]:.2f}, "
              f"{time.time() - t0:.0f}s", flush=True)
        for tn, w in tests.items():
            starts = [w.states[k] for k in srng.choice(len(w.states), EVAL_STATES, replace=False)]
            for mode in ("warm", "cold"):
                n0 = net.copy() if mode == "warm" else MLP(d, srng)
                _, curve = td(n0, w, CHECKPOINTS[-1], srng, [], checkpoints=CHECKPOINTS,
                              starts=starts)
                res["results"].setdefault(tn, {}).setdefault(mode, []).append(curve)
                print(f"GRL {a.op} {tn} {mode} seed {seed}: {np.round(curve, 3).tolist()} "
                      f"{time.time() - t0:.0f}s", flush=True)
            (out / f"results_{a.op}.json").write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    from reprel.rddl import taxi_v1_grl as _module

    raise SystemExit(_module.main())
