"""Same check on Taxi pickup(P). Run from the repo root."""
import json, multiprocessing as mp, random, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, '.')
from reprel.rddl.unsafe_states import taxi, TAXI_TESTS, layout
from reprel.rddl import locality
from reprel.rddl.policy_rule import STEP, WIN, ILLEGAL, GAMMA
TR = ["four_open","four_w0","four_w1","four_w2"]
def fewest(p):
    d = np.full(p.n+2, np.inf); d[p.n] = 0
    while True:
        t = np.where(p.lab >= 0, d[p.to], np.inf); new = d.copy(); new[:p.n] = np.minimum(d[:p.n], 1+t.min(1))
        if (new == d).all(): return d[:p.n]
        d = new
def shuf(x, v, rng):
    """The value labels, shuffled among the states of each abstract state: as many new states, no value information."""
    v = v.copy()
    for i in np.unique(x): m = np.nonzero(x == i)[0]; v[m] = v[rng.permutation(m)]
    return v
def key(P, how, rng):
    v = [np.round(np.nanmax(p.q, 1), 6) for p in P]
    s = {"none": [np.zeros(p.n) for p in P], "V": v, "P": [shuf(p.x, a, rng) for p, a in zip(P, v)]}[how]
    u, i = np.unique(np.concatenate([np.c_[p.x, a] for p, a in zip(P, s)]), axis=0, return_inverse=True); i = i.ravel()
    return i[:P[0].n], i[P[0].n:]
def curve(job):
    name, t, how, beh, alpha, seed = job; tr, te = D[name, t]
    xa, xb = key((tr, te), how, np.random.default_rng(seed)); nx = max(xa.max(), xb.max())+1; A = 5
    tot, cnt = np.zeros((nx, A)), np.zeros((nx, A))
    for a in range(A):
        m = tr.lab[:, a] >= 0; np.add.at(tot[:, a], xa[m], tr.q[m, a]); np.add.at(cnt[:, a], xa[m], 1)
    q = np.where(cnt > 0, tot/np.maximum(cnt, 1), 0); q[cnt == 0] = q[cnt > 0].mean()
    Q = q.tolist(); Q0 = [r[:] for r in Q]; N = np.zeros((nx, A), int).tolist()
    av = [np.nonzero(r >= 0)[0].tolist() for r in te.lab]; to = te.to.tolist(); X = xb.tolist(); n = te.n
    few = fewest(te); rng = random.Random(seed); g = np.random.default_rng(seed); st = g.choice(n, min(2000, n), replace=False)
    def ev():
        val = np.where(te.lab >= 0, np.round(np.array(Q)[xb], 9), -np.inf); best = val == val.max(1, keepdims=True)
        cur = st.copy(); at = np.full(len(st), np.inf)
        for k in range(1, 201):
            on = np.nonzero(cur < n)[0]
            if not len(on): break
            u = best[cur[on]]; act = (u*g.random(u.shape)).argmax(1); cur[on] = te.to[cur[on], act]; at[on[cur[on] == n]] = k
        return [float((at < np.inf).mean()), float((at <= 2*few[st]).mean())]
    out, s, left = [ev()], rng.randrange(n), 200
    for step in range(1, 50001):
        B = Q[X[s]] if beh == "greedy" else Q0[X[s]]
        if rng.random() < .1: a = rng.choice(av[s])
        else:
            top = max(B[a] for a in av[s]); a = rng.choice([a for a in av[s] if B[a] == top])
        j = to[s][a]
        tgt = STEP + (WIN if j == n else ((ILLEGAL if a == 4 else 0) + GAMMA*max(Q[X[j]][c] for c in av[j])))
        al = .1 if alpha == "const" else 1/(10+N[X[s]][a]); N[X[s]][a] += 1
        Q[X[s]][a] += al*(tgt-Q[X[s]][a]); left -= 1
        s, left = (j, left) if j < n and left else (rng.randrange(n), 200)
        if step % 1000 == 0: out.append(ev())
    return job, out
D = {}
def build():
    for name, (r, c) in {"21": (1,3), "25": (1,2), "119": (2,0)}.items():
        cand = json.loads(Path(f"results/rddl_taxi/proposer/pickup/r{r}/answer_pickup.json").read_text())["candidates"][c]
        for t, m in TAXI_TESTS.items():
            ids = {}; D[name, t] = (taxi(cand, TR, ids), taxi(cand, m, ids))
if __name__ == "__main__":
    build()
    V = [("none","greedy","const"),("none","greedy","decay"),("none","warm","const"),("V","greedy","const"),("P","greedy","const")]
    for (n, t), (tr, te) in D.items():
        for h in ("none", "V"):
            xa, xb = key((tr, te), h, np.random.default_rng(0)); v = np.round(np.nanmax(te.q, 1), 6)
            o = te.x; te.x = xb; b = te.unsafe(); te.x = o
            o = tr.x; tr.x = xa; b2 = tr.unsafe(); tr.x = o
            print(n, t, h, "test states", len(np.unique(xb)), "unsafe", len(np.unique(xb[b])), "many values", sum(len(np.unique(v[xb == i])) > 1 for i in np.unique(xb)), "| train", len(np.unique(xa)), "unsafe", len(np.unique(xa[b2])), flush=True)
    todo = [(*k, *v, s) for k in D for v in V for s in range(10)]; R = {}
    with mp.get_context("fork").Pool(4) as p:
        for job, o in p.imap_unordered(curve, todo): R["|".join(map(str, job))] = o
    json.dump(R, open(Path(__file__).with_name("taxi.json"), "w"))
    for k in D:
        for v in V:
            c = np.array([R["|".join(map(str, (*k, *v, s)))] for s in range(10)])
            print(f"{k[0]:4s}{k[1]:10s} {'/'.join(v):20s} start {c[:,0,0].mean():.2f} 50k {c[:,-1,0].mean():.2f} mean41-50k {c[:,-10:,0].mean():.2f} twice {c[:,-10:,1].mean():.2f}")
