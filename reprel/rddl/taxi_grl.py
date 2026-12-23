"""GRL (Karia & Srivastava, IJCAI-22) on the RDDL Taxi operators: zero-shot and few-shot.

Reimplemented from GHN (third_party/GHN: qlearning/abstract_td.py, abstraction/
description_logic.py DescriptionLogicMLP, neural_net/torch.py TorchGenericQ), in numpy:
  - inputs: the D2L k=9 feature vector of the state (features.io, GRL's list; infinite distance
    = 0), the action name one-hot (move, pickup, dropoff), and for each of the 3 PDDL action
    parameters its membership bit in every feature's concept (taxi_d2l.GRLParams). Feature
    counts are scaled by the training maximum of each feature.
  - network: input -> 64 -> 64 -> 64 -> 1, LeakyReLU, He init, MSE, Adam (lr 1e-3).
  - abstract_td: a Q-table over ground (state, action); an entry not in the table reads the
    network's prediction; TD(0) updates on the table; every REFIT steps the network is refit
    to the last REPLAY table entries (EPOCHS epochs, batch BATCH).
The learner settings shared with taxi_fewshot (epsilon, alpha, gamma, steps per episode, step
checkpoints, the operator MDP, metrics) are taken from it, so the rows compare; GHN's own
yaml (alpha 0.8, gamma 1.0, TD(lambda)) is for its full-task setting.

Zero-shot = the trained network's greedy action on a test map (empty table). Few-shot =
abstract_td continued on the test map. Scratch = the same from an untrained network.

    uv run python -m reprel.rddl.taxi_grl --op drop --seed 0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import taxi_d2l as d2
from . import taxi_exact as tx
from . import taxi_fewshot as tf
from . import taxi_propose as tp
from .taxi_baselines import GROUND, MOVE_DIR
from .taxi_generalize import test_rows
from .zeroshot_ties import fewest_steps

TRAIN_STEPS = 50_000
REFIT, REPLAY, EPOCHS, BATCH, LR = 2_500, 20_000, 25, 32, 1e-3
NAMES = ("move", "pickup", "dropoff")
CAND = {"phi": [{"name": "ground", "code": GROUND}], "psi": [{"name": "m", "code": MOVE_DIR}]}


# the whole task: moves by target cell, pickup and drop by passenger (MOVE_DIR merges passengers)
GROUND_TASK = {"phi": CAND["phi"], "psi": [{"name": "ground", "code":
               "def g(s, P, a):\n    return (a.get('to'), a.get('passenger'))"}]}


class MLP:
    def __init__(self, n_in: int, rng: np.random.Generator) -> None:
        sizes = [n_in, 64, 64, 64, 1]
        self.W = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes, sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.m = [np.zeros_like(p) for p in self.W + self.b]
        self.v = [np.zeros_like(p) for p in self.W + self.b]
        self.t = 0

    def forward(self, X: np.ndarray) -> tuple[np.ndarray, list]:
        hs, h = [X], X
        for k, (W, b) in enumerate(zip(self.W, self.b)):
            z = h @ W + b
            h = z if k == len(self.W) - 1 else np.where(z > 0, z, 0.01 * z)
            hs.append(h)
        return h[:, 0], hs

    def predict(self, X: np.ndarray, chunk: int = 8192) -> np.ndarray:
        return np.concatenate([self.forward(X[i:i + chunk])[0] for i in range(0, len(X), chunk)])

    def step(self, X: np.ndarray, y: np.ndarray) -> None:
        out, hs = self.forward(X)
        g = (2 * (out - y) / len(y))[:, None]
        grads_W, grads_b = [], []
        for k in reversed(range(len(self.W))):
            grads_W.append(hs[k].T @ g)
            grads_b.append(g.sum(0))
            if k:
                g = (g @ self.W[k].T) * np.where(hs[k] > 0, 1.0, 0.01)
        grads = list(reversed(grads_W)) + list(reversed(grads_b))
        self.t += 1
        for p, gr, m, v in zip(self.W + self.b, grads, self.m, self.v):
            m *= 0.9
            m += 0.1 * gr
            v *= 0.999
            v += 0.001 * gr * gr
            p -= LR * (m / (1 - 0.9 ** self.t)) / (np.sqrt(v / (1 - 0.999 ** self.t)) + 1e-8)

    def fit(self, X: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> None:
        for _ in range(EPOCHS):
            idx = rng.permutation(len(y))
            for i in range(0, len(y), BATCH):
                self.step(X[idx[i:i + BATCH]], y[idx[i:i + BATCH]])


class Encoder:
    """GRL's input vector of every (state, action) of an operator MDP (TestMDP keys)."""

    def __init__(self, d: Path, values: np.ndarray, data: dict, n_feat: int,
                 scale: np.ndarray, keep: list[int]) -> None:
        """values: states x features.io columns; keep: the positions in use (state values and
        parameter memberships)."""
        self.table = d2.state_table(d, values[:, keep])
        self.grl = d2.GRLParams(d, data, n_feat)
        self.model, self.n_feat, self.scale, self.keep = data["model"], n_feat, scale, keep

    def encode(self, mdp: tf.TestMDP) -> tuple[list[tuple], np.ndarray]:
        keys, n = [], 0
        size = len(self.keep) * 4 + len(NAMES)
        X = np.empty((sum(len(mdp.acts[s]) for s in mdp.states), size), dtype=np.float32)
        for s in mdp.states:
            key, i = s
            v = tp.view(self.model.states[i])
            P = key[key.index("(") + 1:-1]
            oi, r = self.grl.index[(d2.view_key(v), P)]
            mem = np.unpackbits(self.grl.packed[r], axis=1, count=self.n_feat)[:, self.keep]
            st = self.table[s] / self.scale
            for b, ground in mdp.acts[s].items():
                a = tp.action_view(ground[0][0])
                name, params = d2.pddl_params(v, a)
                onehot = np.eye(len(NAMES))[NAMES.index(name)]
                row = np.concatenate([st, onehot, *(mem[oi[o]] for o in params)])
                X[n, :len(row)] = row
                n += 1
                keys.append((mdp.x[s], b))
        if len(row) != size:
            raise ValueError(f"row of {len(row)} inputs, expected {size}")
        return keys, X


class GRLQ(dict):
    """Q-table; an entry not in the table reads the network's (cached) prediction."""

    def __init__(self, net: MLP, keys: list[tuple], X: np.ndarray) -> None:
        super().__init__()
        self.net, self.keys, self.X = net, keys, X
        self.row = {k: n for n, k in enumerate(keys)}
        self.refresh()

    def refresh(self) -> None:
        self.cache = dict(zip(self.keys, self.net.predict(self.X)))

    def get(self, k, default=None):  # noqa: ANN001, ANN201
        return super().get(k, self.cache.get(k, default))


def learn(mdp: tf.TestMDP, Q: GRLQ, steps: int, rng: np.random.Generator,
          checkpoints: tuple[int, ...] = (), on_check=None) -> None:  # noqa: ANN001
    order: list[tuple] = []
    learner = mdp.steps(_Recorder(Q, order))
    done = 0
    marks = sorted(set(checkpoints) | {steps})
    for c in marks:
        while done < c:
            next(learner)
            done += 1
            if done % REFIT == 0:
                recent = list(dict.fromkeys(reversed(order)))[:REPLAY]
                X = Q.X[[Q.row[k] for k in recent]]
                Q.net.fit(X, np.array([dict.__getitem__(Q, k) for k in recent]), rng)
                Q.refresh()
        if on_check and c in checkpoints:
            on_check(c)


class _Recorder(dict):
    """Pass-through to Q that remembers the order of table writes (GHN's replay memory)."""

    def __init__(self, Q: GRLQ, order: list) -> None:
        super().__init__()
        self.Q, self.order = Q, order

    def get(self, k, default=None):  # noqa: ANN001, ANN201
        return self.Q.get(k, default)

    def __setitem__(self, k, v) -> None:  # noqa: ANN001
        dict.__setitem__(self.Q, k, v)
        self.order.append(k)


def twice(mdp: tf.TestMDP, Q: dict) -> float:
    """TestMDP.success within twice the fewest steps."""
    moves = {s: [(s2, t or s2 not in mdp.x, bool(t and r > 0)) for m in acts.values()
                 for _a, s2, r, t in m] for s, acts in mdp.acts.items()}
    best, ok = fewest_steps(moves), 0
    nxt = {s: sorted(mdp.acts[s][mdp.greedy(Q, s)])[0] for s in mdp.states}
    for s in mdp.states:
        cur = s
        for _ in range(2 * best[s]):
            _a, cur, r, term = nxt[cur]
            if term or cur not in nxt:
                ok += term and r > 0
                break
    return ok / len(mdp.states)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--op", required=True, choices=["pickup", "drop", "task"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sets", nargs="+", default=["walls_new_2p", "five_2p"])
    ap.add_argument("--dir", default=str(d2.GHN_TAXI / "rddl4x4_k9"))
    ap.add_argument("--out", default=None, help="default results/taxi/runs/few_shot/grl(_nobfs)")
    ap.add_argument("--no-bfs", action="store_true",
                    help="drop the Dist features over adj (BFS through the map)")
    ap.add_argument("--zero-shot-only", action="store_true")
    ap.add_argument("--train-steps", type=int, default=TRAIN_STEPS)
    ap.add_argument("--reset-starts", action="store_true",
                    help="test episodes start as real ones (taxi_fewshot.episode_starts)")
    ap.add_argument("--no-scratch", action="store_true", help="only from the trained network")
    a = ap.parse_args(argv)
    cand = GROUND_TASK if a.op == "task" else CAND
    modes = ("transfer",) if a.no_scratch else ("transfer", "scratch")
    d2.NO_BFS["on"] = a.no_bfs
    out = Path(a.out or tx.OUT / "runs/few_shot" / ("grl_nobfs" if a.no_bfs else "grl"))
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"grl_{a.op}_s{a.seed}.json"
    done = json.loads(f.read_text())["runs"] if f.exists() else {}  # runs of a stopped job
    if all(modes[-1] in done.get(s, {}) for s in a.sets):
        print(a.op, a.seed, "already finished, skipped", flush=True)
        return 0
    rng = np.random.default_rng(a.seed)
    tf.set_seed(a.seed)
    root = Path(a.dir)
    d = root / a.op
    names, _comp, mat = d2.read_matrix(d)
    gcols = d2.grl_features(d, names)
    keep = d2.kept_positions(names, gcols)
    print(a.op, f"features.io {len(gcols)}, in use {len(keep)} (no_bfs={a.no_bfs})", flush=True)
    vals = mat[:, gcols].astype(np.float64)
    scale = np.maximum(vals[:, keep].max(0), 1.0)
    rows, data = tp.load_rows(a.op)
    mdp = tf.TestMDP(cand, rows, data)
    keys, X = Encoder(d, vals, data, len(gcols), scale, keep).encode(mdp)
    net = MLP(X.shape[1], rng)
    init = tf.train_values(cand, rows, data)
    mdp.default = float(np.mean(list(init.values())))
    Q = GRLQ(net, keys, X)
    train_curve = []
    learn(mdp, Q, a.train_steps, rng, tuple(range(0, a.train_steps + 1, 1_000)),
          lambda c: train_curve.append((c, mdp.optimal_share(Q), mdp.success(Q))))
    print(a.op, "train", train_curve, flush=True)
    trained = {k: [w.copy() for w in getattr(net, k)] for k in ("W", "b")}
    report = {"op": a.op, "seed": a.seed, "input_size": int(X.shape[1]), "no_bfs": a.no_bfs,
              "features": len(keep), "features_io": len(gcols),
              "train_steps": a.train_steps, "train_curve": train_curve,
              "checkpoints": list(tf.CHECKPOINTS), "runs": done}
    for s in a.sets:
        if modes[-1] in done.get(s, {}) or "zero_shot_2x" in done.get(s, {}):
            continue
        trows, tdata = test_rows(a.op, s)
        tmdp = tf.TestMDP(cand, trows, tdata)
        tmdp.default = mdp.default
        if a.reset_starts:
            tmdp.starts = tf.episode_starts(a.op, trows, tdata["model"])
        td = root / f"test_{s}" / a.op
        tkeys, tX = Encoder(td, np.load(td / "grl_values.npy").astype(np.float64), tdata,
                            len(gcols), scale, keep).encode(tmdp)
        for mode in modes:
            if mode in done.get(s, {}):
                continue
            tnet = MLP(tX.shape[1], np.random.default_rng(a.seed + 1000))
            if mode == "transfer":
                tnet.W = [w.copy() for w in trained["W"]]
                tnet.b = [w.copy() for w in trained["b"]]
            tQ = GRLQ(tnet, tkeys, tX)
            opt, succ, every = [], [], []
            if a.zero_shot_only:
                report["runs"][s] = {"zero_shot": tmdp.success(tQ), "zero_shot_2x": twice(tmdp, tQ)}
                print(a.op, s, report["runs"][s], flush=True)
                f.write_text(json.dumps(report, indent=1))
                break
            learn(tmdp, tQ, tf.CHECKPOINTS[-1], rng, tf.CHECKPOINTS,
                  lambda c: (opt.append(tmdp.optimal_share(tQ)), succ.append(tmdp.success(tQ)),
                             every.append(tmdp.success(tQ, tmdp.states) if a.reset_starts
                                          else succ[-1])))
            report["runs"].setdefault(s, {})[mode] = {
                "optimal_share": opt, "success": succ,
                **({"success_all_states": every} if a.reset_starts else {})}
            print(a.op, s, mode, "opt", np.round(opt, 3).tolist(), "succ",
                  np.round(succ, 3).tolist(), flush=True)
            (out / f"grl_{a.op}_s{a.seed}.json").write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
