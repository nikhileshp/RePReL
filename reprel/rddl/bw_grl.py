"""GRL (Karia & Srivastava, IJCAI-22) on the RDDL Box World operators pick_key(K), unlock(L):
zero-shot and few-shot, the protocol of the Taxi GRL row (reprel-rddl taxi_grl.py).

The learner is taxi_grl's, copied (this branch's taxi_grl / taxi_fewshot are older versions, and
the Taxi MDP class is tied to Taxi's views):
  - inputs: the D2L k=9 feature vector of the state (training features.io without the BFS
    features Dist[C1;R;C2] with adj in R, evaluated by GHN's DL evaluator membership.py on
    train and test states; infinite distance = 0), scaled by each feature's training maximum;
    the action name one-hot (one PDDL action, move); and for each PDDL parameter (?from ?to)
    its membership bit in every feature's concept (0 for distance features).
  - network: input -> 64 -> 64 -> 64 -> 1, LeakyReLU, He init, MSE, Adam (lr 1e-3).
  - abstract_td: Q-table over ground (state, action); an entry not in the table reads the
    network; TD(0) on the table; every REFIT steps the network is refit to the last REPLAY
    table entries (EPOCHS epochs, batch BATCH).
  - MDP and metrics as taxi_fewshot: exact operator transitions (bw_exact.operator_transitions,
    HTN wrapper reward), epsilon 0.1, alpha 0.1, gamma 0.99, 50-step episodes from a uniform
    state of a uniform grounding, checkpoints every 1,000 environment steps to 50,000;
    optimal share = greedy action optimal under exact Q*; success = greedy rollout reaches
    beta_o within 50 steps. Box World has no pruned actions: every move is an action.

Zero-shot = trained network greedy on the test set (empty table, checkpoint 0). Few-shot =
abstract_td continued on the test set. Scratch = the same from an untrained network.

    uv run python -m reprel.rddl.bw_grl --op unlock --seed 0
    uv run python -m reprel.rddl.bw_grl --summary      # table over seeds -> summary.md/json
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import bw_exact as be
from .bw_d2l import GHN_BW, GRLInputs, feature_names, move_params
from .bw_overall import is_start, task_horizon
from .zeroshot_ties import fewest_steps

TRAIN_STEPS = 50_000
REFIT, REPLAY, EPOCHS, BATCH, LR = 2_500, 20_000, 25, 32, 1e-3
CHECKPOINTS = tuple(range(0, 50_001, 1_000))
ALPHA, EPSILON, MAX_STEPS, TOL = 0.1, 0.1, 50, 1e-6
NAMES = ("move",)
FEATURES = "features_nobfs.io"
ONE_COPY = {"on": False}  # start from one copy of each start position (bw_overall.is_start)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


# ------------------------------------------------------------------ network (taxi_grl.MLP)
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


# ------------------------------------------------------------------ operator MDP (taxi_fewshot.TestMDP)
class OpMDP:
    """Ground states (grounding, model index) of one operator on a set, its exact transitions,
    Q-learning steps and the two metrics of taxi_fewshot.TestMDP (x = s, b = ground action)."""

    default = 0.0

    def __init__(self, op: str, data: dict) -> None:
        model, qs = data["model"], data["q"]
        self.acts: dict[tuple, dict[str, list]] = defaultdict(dict)
        for opi in be.operator_instances(model):
            key = str(opi)
            if not key.startswith(op + "("):
                continue
            states, trans = be.operator_transitions(model, opi)
            if states != qs[key].states:
                raise ValueError(f"{key}: operator states differ from the saved Q*")
            for i in states:
                for a, j, r, t in trans[i]:
                    self.acts[(key, i)][a] = [(a, (key, j), r, t)]
        self.x = {s: s for s in self.acts}
        self.states = self.starts = sorted(self.acts)
        self.horizon = MAX_STEPS
        self.by_key: dict[str, list] = {}
        if op == "task":  # episodes of the whole task: from its start states, its own length
            self.starts = [s for s in self.states if is_start(model.states[s[1]])]
            self.horizon = task_horizon(model)
        elif ONE_COPY["on"]:
            self.starts = [s for s in self.states if model.states[s[1]].objects_of_type("dir")]
        self.qs, self.model = qs, model

    def greedy(self, Q: dict, s: tuple) -> str:
        return max(sorted(self.acts[s]), key=lambda b: Q.get((s, b), self.default))

    def optimal_share(self, Q: dict) -> float:
        ok = 0
        for s in self.states:
            key, i = s
            q = self.qs[key].q[i]
            ok += max(q.values()) - q[self.greedy(Q, s)] <= TOL
        return ok / len(self.states)

    def use_starts(self, starts: dict[str, list[int]]) -> None:
        """Episodes start as real ones (bw_reset.episode_starts): grounding uniform, then start."""
        self.by_key = {k: [(k, i) for i in v] for k, v in starts.items()}

    def success_by_key(self, Q: dict) -> dict[str, float]:
        return {k: self.success(Q, v) for k, v in self.by_key.items()}

    def success(self, Q: dict, starts: list | None = None) -> float:
        nxt = {}
        for s in self.states:
            _a, s2, r, term = self.acts[s][self.greedy(Q, s)][0]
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

    def twice(self, Q: dict) -> float:
        """Greedy success within twice the fewest steps, over the start states."""
        moves = {s: [(s2, t or s2 not in self.x, bool(t and r > 0)) for m in acts.values()
                     for _a, s2, r, t in m] for s, acts in self.acts.items()}
        best, ok = fewest_steps(moves), 0
        for s in self.starts:
            cur = s
            for _ in range(2 * best[s]):
                _a, cur, r, term = self.acts[cur][self.greedy(Q, cur)][0]
                if term or cur not in self.x:
                    ok += term and r > 0
                    break
        return ok / len(self.starts)

    def steps(self, Q: dict, gamma: float = be.GAMMA):  # noqa: ANN201
        while True:
            s = random.choice(self.by_key[random.choice(list(self.by_key))] if self.by_key
                              else self.starts)
            for _ in range(self.horizon):
                b = (random.choice(sorted(self.acts[s])) if random.random() < EPSILON
                     else self.greedy(Q, s))
                _a, s2, r, term = random.choice(self.acts[s][b])
                target = r
                if not term and s2 in self.x:
                    target += gamma * max(Q.get((s2, b2), self.default) for b2 in self.acts[s2])
                q = Q.get((s, b), self.default)
                Q[(s, b)] = q + ALPHA * (target - q)
                yield
                if term or s2 not in self.x:
                    break
                s = s2


def encode(mdp: OpMDP, inp: GRLInputs, scale: np.ndarray) -> tuple[list[tuple], np.ndarray]:
    keys, vecs = [], []
    onehot = np.eye(len(NAMES))[NAMES.index("move")]
    for s in mdp.states:
        key, i = s
        st = inp.state(key, i) / scale
        state = mdp.model.states[i]
        for b in sorted(mdp.acts[s]):
            mem = inp.members(key, i, move_params(state, b))
            vecs.append(np.concatenate([st, onehot, *mem]))
            keys.append((s, b))
    return keys, np.asarray(vecs, dtype=np.float32)


# ------------------------------------------------------------------ abstract_td (taxi_grl)
class GRLQ(dict):
    def __init__(self, net: MLP, keys: list[tuple], X: np.ndarray) -> None:
        super().__init__()
        self.net, self.keys, self.X = net, keys, X
        self.row = {k: n for n, k in enumerate(keys)}
        self.refresh()

    def refresh(self) -> None:
        self.cache = dict(zip(self.keys, self.net.predict(self.X)))

    def get(self, k, default=None):  # noqa: ANN001, ANN201
        return super().get(k, self.cache.get(k, default))


class _Recorder(dict):
    def __init__(self, Q: GRLQ, order: list) -> None:
        super().__init__()
        self.Q, self.order = Q, order

    def get(self, k, default=None):  # noqa: ANN001, ANN201
        return self.Q.get(k, default)

    def __setitem__(self, k, v) -> None:  # noqa: ANN001
        dict.__setitem__(self.Q, k, v)
        self.order.append(k)


def learn(mdp: OpMDP, Q: GRLQ, steps: int, rng: np.random.Generator,
          checkpoints: tuple[int, ...] = (), on_check=None) -> None:  # noqa: ANN001
    order: list[tuple] = []
    learner = mdp.steps(_Recorder(Q, order))
    done = 0
    for c in sorted(set(checkpoints) | {steps}):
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


def load(set_name: str) -> dict:
    with open(be.OUT / "models" / set_name / "model.pkl", "rb") as f:
        return pickle.load(f)


def summarize(out: Path, marks: tuple[int, ...] = (0, 5_000, 10_000, 25_000, 50_000)) -> dict:
    """Mean over seeds of success / optimal share at ``marks``, per op x test set x mode."""
    res: dict = {"marks": list(marks), "rows": {}}
    lines = ["| op | test set | states | mode | success " + " / ".join(f"{m // 1000}k" for m in marks)
             + " | optimal share " + " / ".join(f"{m // 1000}k" for m in marks) + " | seeds |",
             "|---|---|---|---|---|---|---|"]
    for op in ("pick_key", "unlock", "task"):
        reps = [json.loads(p.read_text()) for p in sorted(out.glob(f"grl_{op}_s*.json"))]
        if not reps:
            continue
        idx = [reps[0]["checkpoints"].index(m) for m in marks]
        for s in reps[0]["runs"]:
            for mode in ("transfer", "scratch"):
                runs = [r["runs"][s][mode] for r in reps if mode in r["runs"].get(s, {})]
                if not runs:
                    continue
                su = np.mean([[r["success"][k] for k in idx] for r in runs], axis=0)
                op_ = np.mean([[r["optimal_share"][k] for k in idx] for r in runs], axis=0)
                res["rows"][f"{op}/{s}/{mode}"] = {"success": su.round(4).tolist(),
                                                   "optimal_share": op_.round(4).tolist(),
                                                   "seeds": len(runs)}
                lines.append(f"| {op} | {s} | {reps[0]['runs'][s]['test_states']} | {mode} | "
                             + " / ".join(f"{x:.3f}" for x in su) + " | "
                             + " / ".join(f"{x:.3f}" for x in op_) + f" | {len(runs)} |")
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--summary", action="store_true", help="only tabulate OUT/grl_*.json")
    ap.add_argument("--op", choices=["pick_key", "unlock", "task"])
    ap.add_argument("--train-steps", type=int, default=TRAIN_STEPS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sets", nargs="+", default=["new6", "eight", "three"])
    ap.add_argument("--dir", default=str(GHN_BW))
    ap.add_argument("--out", default=str(be.OUT / "runs/few_shot/grl"))
    ap.add_argument("--one-copy", action="store_true")
    ap.add_argument("--zero-shot-only", action="store_true")
    ap.add_argument("--reset-starts", action="store_true",
                    help="test episodes start as real ones (bw_reset); no scratch runs")
    a = ap.parse_args(argv)
    ONE_COPY["on"] = a.one_copy
    out = Path(a.out)
    if a.summary:
        summarize(out)
        return 0
    if a.op is None:
        ap.error("--op is required")
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    set_seed(a.seed)
    root = Path(a.dir)
    d = root / a.op
    fpath = d / FEATURES
    names = feature_names(fpath)
    data = load("train")
    mdp = OpMDP(a.op, data)
    inp = GRLInputs(d, len(names))
    if (d / "grl_features.txt").read_text().strip() != fpath.as_posix():
        raise ValueError(f"{d} was not evaluated with {fpath}")
    scale = np.maximum(inp.vals.max(0), 1.0)
    keys, X = encode(mdp, inp, scale)
    net = MLP(X.shape[1], rng)
    mdp.default = float(np.mean([q for k, i in mdp.states for q in data["q"][k].q[i].values()]))
    Q = GRLQ(net, keys, X)
    train_curve: list = []
    learn(mdp, Q, a.train_steps, rng, tuple(range(0, a.train_steps + 1, 1_000)),
          lambda c: train_curve.append((c, mdp.optimal_share(Q), mdp.success(Q))))
    print(a.op, "train", train_curve[-1], flush=True)
    trained = {k: [w.copy() for w in getattr(net, k)] for k in ("W", "b")}
    report = {"op": a.op, "seed": a.seed, "features": len(names), "feature_file": str(fpath),
              "input_size": int(X.shape[1]), "train_states": len(mdp.states),
              "train_steps": a.train_steps, "train_curve": train_curve,
              "checkpoints": list(CHECKPOINTS), "runs": {}}
    del X, Q
    for s in a.sets:
        tdata = load(s)
        tmdp = OpMDP(a.op, tdata)
        tmdp.default = mdp.default
        td = root / f"test_{s}" / a.op
        if (td / "grl_features.txt").read_text().strip() != fpath.as_posix():
            raise ValueError(f"{td} was not evaluated with the training {fpath}")
        tkeys, tX = encode(tmdp, GRLInputs(td, len(names)), scale)
        report["runs"].setdefault(s, {})["test_states"] = len(tmdp.states)
        if a.reset_starts:
            from .bw_reset import episode_starts
            ops = {str(o): o for o in be.operator_instances(tdata["model"])}
            beta = {k: np.array([o.is_terminated(x, signature=be.SIG)
                                 for x in tdata["model"].states]) for k, o in ops.items()}
            tmdp.use_starts(episode_starts(tdata["model"], beta, a.op))
        for mode in ("transfer",) if a.reset_starts else ("transfer", "scratch"):
            tnet = MLP(tX.shape[1], np.random.default_rng(a.seed + 1000))
            if mode == "transfer":
                tnet.W = [w.copy() for w in trained["W"]]
                tnet.b = [w.copy() for w in trained["b"]]
            tQ = GRLQ(tnet, tkeys, tX)
            opt, succ, real = [], [], []
            if mode == "transfer":
                report["runs"][s]["zero_shot_2x"] = tmdp.twice(tQ)
                if a.zero_shot_only:
                    report["runs"][s]["zero_shot"] = tmdp.success(tQ)
                    print(a.op, s, report["runs"][s], flush=True)
                    f = out / f"grl_{a.op}_s{a.seed}.json"
                    f.write_text(json.dumps(report, indent=1))
                    break
            learn(tmdp, tQ, CHECKPOINTS[-1], rng, CHECKPOINTS,
                  lambda c: (opt.append(tmdp.optimal_share(tQ)), succ.append(tmdp.success(tQ)),
                             real.append(tmdp.success_by_key(tQ))))
            report["runs"][s][mode] = {"optimal_share": opt, "success": succ}
            if a.reset_starts:
                report["runs"][s][mode] = {
                    "optimal_share": opt, "success_all_states": succ,
                    "success": [float(np.mean(list(x.values()))) for x in real],
                    "by_grounding": {k: [x[k] for x in real] for k in tmdp.by_key}}
            print(a.op, s, mode, "opt", np.round(opt[::5], 3).tolist(), "succ",
                  np.round(succ[::5], 3).tolist(), flush=True)
            (out / f"grl_{a.op}_s{a.seed}.json").write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
