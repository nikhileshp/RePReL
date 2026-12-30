# ruff: noqa: B023, E402, E501, E701, E702
"""What limits GRL on its own training maps, per operator: the inputs, the network or the training.

PYTHONPATH=. python results/studies/grl_authors/diagnosis/why.py DOMAIN SECONDS (nets/ from PR 17)
Exact values are used here for scoring and for the fitted network only, never by GRL."""

import json
import random
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(1)
from reprel.rddl import grid_domains as gd
from reprel.rddl import grl_authors as g

LIMIT = 400000
name, fit_s = sys.argv[1], float(sys.argv[2])
src = g.source(name)
task = src.train("operators")
rng = random.Random(0)
fits, setups, tmp = {}, {}, []
for op in [sys.argv[3]] if len(sys.argv) > 3 else g.ops(name, "operators"):
    d = tempfile.mkdtemp()
    if True:
        st = g.Setup(name, op, "through", Path(d))
        base = st.starts[0][0]
        starts = list(dict.fromkeys(m for _, m in st.starts))
        # explore everything reachable from the starts (scoring only)
        stack, seen = list(starts), set(starts)
        while stack and len(seen) < LIMIT:
            for _, j, _ in base.rows(stack.pop()):
                if j >= 0 and j not in seen:
                    seen.add(j)
                    stack.append(j)
        full = not stack
        ids = [m for m in sorted(seen) if base.rows(m)]
        pos = {m: k for k, m in enumerate(ids)}
        src_ = np.array([k for k, m in enumerate(ids) for _ in base.rows(m)])
        J = [j for m in ids for _, j, _ in base.rows(m)]
        dst = np.array([pos.get(j, -1) if j >= 0 else -1 for j in J])
        rw = np.array(
            [
                gd.STEP_REWARD
                + (0 if j >= 0 else gd.TERMINAL_REWARD * (1 if j == gd.SUCCESS else -1))
                for j in J
            ]
        )
        v = np.zeros(len(ids)) - 11
        while True:
            q = rw + gd.GAMMA * np.where(dst >= 0, v[np.maximum(dst, 0)], 0)
            new = np.full(len(ids), -np.inf)
            np.maximum.at(new, src_, q)
            if np.abs(new - v).max() < 1e-9:
                break
            v = new
        first = np.r_[0, np.cumsum(np.bincount(src_))]
        Q = {m: q[first[k] : first[k + 1]] for k, m in enumerate(ids)}
        print(op, len(ids), full, round(time.process_time()), flush=True)
        P = g.Problem(st, base)
        ran = g.network(st, g.feature_file(name, op, "through"), 0)
        enc = ran.get_abstraction()
        net = ran.q_nn
        S = rng.sample(ids, min(len(ids), 1500))
        T = list(dict.fromkeys(S + rng.sample(ids, min(len(ids), 6000))))

        def rows(m):
            z = enc.create_abstract_state(P, P.state(m))
            out = []
            for a in P.rows(m):
                pk = enc.encode_nn_input(net.nn_input_call_set, abstract_state=z, action=a)
                out.append(
                    np.concatenate(
                        [np.asarray(pk.decode(n), float).ravel() for n in net._model_inputs]
                        if hasattr(net, "_model_inputs")
                        else [np.asarray(pk.decode(n), float).ravel() for n in NAMES]
                    )
                )
            return np.array(out, np.float32)

        NAMES = list(net.nn_inputs) if hasattr(net, "nn_inputs") else None
        if NAMES is None and not hasattr(net, "_model_inputs"):
            print([k for k in vars(net)])
            raise SystemExit
        X = {m: rows(m) for m in T}
        opt = {m: np.isclose(Q[m], max(Q[m]), atol=1e-6) for m in S}
        # best any function of the inputs can do: per (state input, set of action inputs)
        good, n = defaultdict(float), defaultdict(int)
        keys = {}
        for m in S:
            k = [r.tobytes() for r in X[m]]
            keys[m] = (tuple(sorted(set(k))), k)
            for a in set(k):
                idx = [i for i, x in enumerate(k) if x == a]
                good[keys[m][0], a] += opt[m][idx].mean()
                n[keys[m][0], a] += 1
        ceil = sum(max(good[s, a] for a in s) for s in {keys[m][0] for m in S}) / len(S)

        def share(model):
            o = []
            with torch.no_grad():
                for m in S:
                    q = model(torch.from_numpy(X[m]))["q_s_a"].numpy().ravel().round(6)
                    o.append(opt[m][q == q.max()].mean())
            return float(np.mean(o))

        out = dict(
            domain=name,
            op=op,
            states=len(ids),
            full=full,
            features=len(enc._features),
            random=float(np.mean([opt[m].mean() for m in S])),
            ceiling=float(ceil),
        )
        got = []
        for s in range(5):
            p = torch.load(f"results/studies/grl_authors/nets/through/{name}_operators_s{s}.pt")
            net._model.load_state_dict(p[op])
            got.append(round(share(net._model), 3))
        out["learned"] = got
        torch.manual_seed(0)
        model = type(net._model)(next(iter(X.values())).shape[1])
        x = torch.from_numpy(np.concatenate([X[m] for m in T]))
        y = torch.tensor(np.concatenate([Q[m] for m in T]), dtype=torch.float32)
        optim = torch.optim.Adam(model.parameters(), 1e-3)
        t0 = time.process_time()
        k = 0
        while time.process_time() - t0 < fit_s:
            i = torch.randint(len(x), (256,))
            loss = ((model(x[i])["q_s_a"].ravel() - y[i]) ** 2).mean()
            optim.zero_grad()
            loss.backward()
            optim.step()
            k += 1
            if k == 1 or k % 200 == 0:
                for z in optim.param_groups:
                    z["lr"] = 1e-3 * max(0.05, 1 - (time.process_time() - t0) / fit_s)
        with torch.no_grad():
            rm = float(((model(x)["q_s_a"].ravel() - y) ** 2).mean() ** 0.5)
        out.update(fitted=share(model), fit_rmse=rm, updates=k)
        gaps = [max(Q[m]) - max(np.array(Q[m])[~opt[m]]) for m in S if not opt[m].all()]
        out["gap"] = float(np.median(gaps))
        print(json.dumps(out), flush=True)
        fits[op], setups[op] = model.state_dict(), st
if len(sys.argv) < 4:
    task = src.train("operators")
    L = {}
    for o, st in setups.items():
        L[o] = g.Learner(
            st, g.network(st, g.feature_file(name, o, "through"), 0), task.envs[o], g.CONFIG
        )
        L[o].ran.q_nn._model.load_state_dict(fits[o])
    # score with the fitted network and an empty table
    print(
        "whole task, networks fitted to exact values: training",
        round(
            src.score(
                task, L, rng.sample(src.starts("train"), min(60, len(src.starts("train")))), 0
            )["done"],
            2,
        ),
        flush=True,
    )
    for t in src.sets:
        test, X0 = src.test("operators", t), src.starts(t)
        N = {o: x.copy(test.envs[o]) for o, x in L.items()}
        print(name, t, src.score(test, N, X0[:100], 0), flush=True)
