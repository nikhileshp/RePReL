"""GRL on the whole Taxi and Box World tasks: its policies and episodes.

    PYTHONHASHSEED=0 python -m reprel.viz.exact_grl taxi|boxworld [jobs]

GRL has no operators and no abstraction: a network gives the value of every ground action. This
repeats the runs of ``taxi_grl`` and ``bw_grl`` with ``--op task --train-steps 200000``, one random
generator across the test sets of a run as there, so Box World's runs from an untrained network,
which are not shown, are repeated too where another set follows them. Scores are taken only before
and after learning.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import random
import sys

import numpy as np

from reprel.rddl import bw_exact as bx
from reprel.rddl import bw_grl as bg
from reprel.rddl import taxi_d2l as d2
from reprel.rddl import taxi_grl as tg

from . import exact as ex
from . import record as rc

STEPS = 200_000
FOLDERS = {"taxi": {"grl_2p": ("walls_new_2p", "five_2p", "six_walls_2p", "six_open_2p"),
                    "grl_3p": ("four_open_3p",)},
           "boxworld": {"grl_new6": ("new6", "eight", "three"), "grl_four": ("four", "five"),
                        "grl_ten": ("ten",), "grl_twelve": ("twelve",)}}
OUT = {"taxi": ex.to.OUT, "boxworld": ex.bw.OUT}
SETS: dict[str, tuple] = {}  # test set -> MDP, keys, inputs; set before the fork
TRAIN: tuple
POLICY: dict[str, ex.Policy] = {}


class Inputs:
    """The matrix of ``taxi_grl.Encoder.encode``, its rows made when they are read (three
    passengers would need 16 GB)."""

    def __init__(self, enc: tg.Encoder, mdp: tg.tf.TestMDP) -> None:
        self.enc, self.size = enc, len(enc.keep) * 4 + len(tg.NAMES)
        self.states = np.empty((len(mdp.states), len(enc.keep)), dtype=np.float32)
        self.keys, at = [], []
        for n, s in enumerate(mdp.states):
            key, i = s
            v = tg.tp.view(enc.model.states[i])
            oi, r = enc.grl.index[(d2.view_key(v), key[key.index("(") + 1:-1])]
            self.states[n] = enc.table[s] / enc.scale
            for b, ground in mdp.acts[s].items():
                name, params = d2.pddl_params(v, tg.tp.action_view(ground[0][0]))
                objs = [oi[o] for o in params]
                at.append((n, r, tg.NAMES.index(name), *objs, *[-1] * (3 - len(objs))))
                self.keys.append((mdp.x[s], b))
        self.at = np.array(at)
        enc.table = enc.grl.index = None
        self.shape = len(at), self.size

    def __len__(self) -> int:
        return len(self.at)

    def __getitem__(self, rows: slice | list[int]) -> np.ndarray:
        n, r, name, *objs = self.at[rows].T
        k = len(self.enc.keep)
        X = np.zeros((len(n), self.size), dtype=np.float32)
        X[:, :k] = self.states[n]
        X[np.arange(len(n)), k + name] = 1
        for c, o in enumerate(objs):
            mem = np.unpackbits(self.enc.grl.packed[r, o], axis=1, count=self.enc.n_feat)
            X[:, k * (c + 1) + 3:k * (c + 2) + 3] = np.where(o[:, None] < 0, 0,
                                                            mem[:, self.enc.keep])
        return X


def prepare_taxi() -> None:
    global TRAIN
    d2.NO_BFS["on"] = True
    d = d2.GHN_TAXI / "rddl4x4_k9" / "task"
    names, _comp, mat = d2.read_matrix(d)
    gcols = d2.grl_features(d, names)
    keep = d2.kept_positions(names, gcols)
    vals = mat[:, gcols].astype(np.float64)
    scale = np.maximum(vals[:, keep].max(0), 1.0)
    rows, data = tg.tp.load_rows("task")
    mdp = tg.tf.TestMDP(tg.GROUND_TASK, rows, data)
    keys, X = tg.Encoder(d, vals, data, len(gcols), scale, keep).encode(mdp)
    init = tg.tf.train_values(tg.GROUND_TASK, rows, data)
    mdp.default = float(np.mean(list(init.values())))
    TRAIN = mdp, keys, X
    for s in (s for folder in FOLDERS["taxi"].values() for s in folder):
        trows, tdata = tg.test_rows("task", s)
        m = tg.tf.TestMDP(tg.GROUND_TASK, trows, tdata)
        m.default = mdp.default
        td = d2.GHN_TAXI / "rddl4x4_k9" / f"test_{s}" / "task"
        X = Inputs(tg.Encoder(td, np.load(td / "grl_values.npy").astype(np.float64), tdata,
                              len(gcols), scale, keep), m)
        SETS[s] = m, X.keys, X
        POLICY[s] = ex.taxi_policy(("task",), "none", s, tdata["model"])


def prepare_boxworld() -> None:
    global TRAIN
    d = bg.GHN_BW / "task"
    names = bg.feature_names(d / bg.FEATURES)
    data = bg.load("train")
    mdp, inp = bg.OpMDP("task", data), bg.GRLInputs(d, len(names))
    scale = np.maximum(inp.vals.max(0), 1.0)
    TRAIN = mdp, *bg.encode(mdp, inp, scale)
    mdp.default = float(np.mean([q for k, i in mdp.states for q in data["q"][k].q[i].values()]))
    for s in (s for folder in FOLDERS["boxworld"].values() for s in folder):
        m = bg.OpMDP("task", bg.load(s))
        m.default = mdp.default
        SETS[s] = m, *bg.encode(m, bg.GRLInputs(bg.GHN_BW / f"test_{s}" / "task", len(names)),
                                scale)
        POLICY[s] = next(p for n, _saved, p in ex.boxworld(s, ["none / no operators"]))


def network(g, weights: dict | None, size: int, seed: int):  # noqa: ANN001, ANN201
    net = g.MLP(size, np.random.default_rng(seed + 1000))
    if weights:
        net.W, net.b = ([w.copy() for w in weights[k]] for k in ("W", "b"))
    return net


def episodes(s: str, Q: dict, mode: str, seed: int) -> list[rc.Episode]:
    m, p, out = SETS[s][0], POLICY[s], []
    if sorted(i for _key, i in m.starts) != sorted(p.starts):
        raise ValueError(f"{s}: GRL starts elsewhere")
    at = {i: (key, i) for key, i in m.starts}
    fewest = ex.fewest(p.model, p.goal)
    for k in rc.picked(len(p.starts)):
        i, how, steps = p.starts[k], "slow", []
        cur = at[i]
        for _ in range(m.horizon):
            d, _rows = p.decision(cur[1])
            acts = sorted(m.acts[cur])
            row = {sorted(m.acts[cur][b])[0][0]: Q.get((m.x[cur], b), m.default) for b in acts}
            _a, nxt, r, term = sorted(m.acts[cur][m.greedy(Q, cur)])[0]
            names = [a[0] for a in d.actions]
            steps.append((rc.Decision(None, d.layout, d.atoms, None, True, tuple(
                (a, (a,), True) for a in names)), names.index(_a),
                [round(float(row[a]), 3) for a in names]))
            cur = nxt
            if term or cur not in m.x:
                how = "done" if term and r > 0 else "failed"
                break
        out.append(rc.Episode(mode, seed, k, fewest.get(i), steps, how,
                              tuple(sorted(map(str, p.model.states[cur[1]].atoms)))))
    return out


def job(j: tuple[str, int]) -> tuple:
    domain, seed = j
    g = tg if domain == "taxi" else bg
    rng = np.random.default_rng(seed)
    random.seed(seed)
    np.random.seed(seed)
    mdp, keys, X = TRAIN
    net = g.MLP(X.shape[1], rng)
    Q = g.GRLQ(net, keys, X)
    g.learn(mdp, Q, STEPS, rng)
    trained = {k: [w.copy() for w in getattr(net, k)] for k in ("W", "b")}
    state, last = (random.getstate(), rng.bit_generator.state), g_checkpoint(g)
    print(domain, "grl trained", seed, mdp.success(Q), flush=True)
    res = {}
    for folder in FOLDERS[domain].values():
        random.setstate(state[0])
        rng.bit_generator.state = state[1]
        for s in folder:
            m, tkeys, tX = SETS[s]
            tQ = g.GRLQ(network(g, trained, tX.shape[1], seed), tkeys, tX)
            zero, eps = m.success(tQ), episodes(s, tQ, "zero", seed)
            g.learn(m, tQ, last, rng)
            eps += episodes(s, tQ, "warm", seed)
            res[s] = zero, m.success(tQ), m.optimal_share(tQ), eps
            rc.save({"task": {"weights": (tQ.net.W, tQ.net.b), "trained on small maps": trained,
                              "q": dict(tQ)}}, "policies", domain,
                    rc.slug(s, "grl", f"s{seed}") + ".pkl.gz")
            print(domain, "grl", s, seed, zero, res[s][1], flush=True)
            if domain == "boxworld" and s != folder[-1]:
                g.learn(m, g.GRLQ(network(g, None, tX.shape[1], seed), tkeys, tX), last, rng)
    return seed, res


def g_checkpoint(g) -> int:  # noqa: ANN001
    return (tg.tf if g is tg else bg).CHECKPOINTS[-1]


def main(argv: list[str]) -> int:
    domain, jobs = argv[0], int(argv[1]) if len(argv) > 1 else 4
    {"taxi": prepare_taxi, "boxworld": prepare_boxworld}[domain]()
    print(domain, "grl inputs ready", flush=True)
    recs = {}
    for s, p in POLICY.items():
        r = recs[s] = rc.Recording(domain, s, "grl / no operators", {"task": {
            "phi": ["the network reads description-logic features of the state and the action, "
                    "no abstraction"], "psi": ["ground action"]}})
        for i in p.starts:
            n = ex.layout(p.model, i)
            if n not in r.maps:
                r.maps[n] = rc.layout_map([p.model.states[i]])
                if domain == "boxworld":
                    r.maps[n]["size"] = bx.LAYOUTS[n][1]
    folder = {s: f for f, ss in FOLDERS[domain].items() for s in ss}
    with mp.get_context("fork").Pool(jobs) as pool:
        for sd, res in pool.imap_unordered(job, [(domain, sd) for sd in range(5)], chunksize=1):
            for s, (zero, warm, share, eps) in res.items():
                old = json.loads((OUT[domain] / folder[s] / f"grl_task_s{sd}.json").read_text()
                                 )["runs"][s]["transfer"]
                r = recs[s]
                r.success.setdefault("zero", {})[sd] = zero
                r.success.setdefault("warm", {})[sd] = warm
                r.episodes += eps
                want = old["success"][0], old["success"][-1], old["optimal_share"][-1]
                if (zero, warm, share) != want:
                    r.note += f"seed {sd} differs from the saved numbers. "
                    print("DIFFERENT", s, sd, (zero, warm, share), want, flush=True)
    for r in recs.values():
        rc.save_recording(r)
        print(domain, "grl", r.set, r.note or "identical", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
