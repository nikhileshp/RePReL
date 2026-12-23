"""Why does practice make some safe abstractions worse? python practice_check.py domain op runs outdir"""
import sys, json, random, multiprocessing as mp, numpy as np
sys.path.insert(0, '.')  # run from the root of branch claude/project-thread-1m95s9 (PR #6)
from reprel.rddl import planning_practice as pr, planning_features as pf, planning_haiku_table as ht, planning_propose as pp, planning_eval as pe
from reprel.rddl.planning_domains import DOMS
from reprel.rddl.taxi_exact import GAMMA, TERMINAL_REWARD
dom, op = sys.argv[1:3]
keep = pe.FIRST.get(dom, lambda o: True); sets = DOMS[dom].sets
T = pr.SETS[dom][0]
tr = pf.load(dom, op, sets["train"], keep); te = pf.load(dom, op, sets[T], keep)
def ids2(a, b):  # shared codes of row tuples
    u, i = np.unique(np.concatenate([a, b]), axis=0, return_inverse=True); i = i.ravel(); return i[:len(a)], i[len(a):]
def vstar(d):
    v = np.full(d.n, -np.inf); np.maximum.at(v, d.row_m, d.row_q); return np.round(v, 6)
C = {}
for kind, dirs in ht.runs(op).items():
    for i, d in enumerate(dirs):
        h = ht.allowed_first(d, op, set(ht.EXCLUDED))[1][0]; hide = kind == "disguised"
        a, b = pp.values(tr, h["cand"], hide)[:2]; x, y = pp.values(te, h["cand"], hide)[:2]
        C[f"{kind}{i}"] = (tuple(map(np.asarray, pp._code(a, x))), tuple(map(np.asarray, pp._code(b, y))))
def shuf(x, v, rng):
    """The value labels, shuffled among the states of each abstract state: as many new states, no value information."""
    v = v.copy()
    for i in np.unique(x): m = np.nonzero(x == i)[0]; v[m] = v[rng.permutation(m)]
    return v
def split(name, how, seed=0):
    (xa, xb), (ba, bb) = C[name]
    if how == "none": return (xa, xb), (ba, bb)
    va, vb = vstar(tr), vstar(te)
    va, vb = vstar(tr), vstar(te)
    if how == "P":
        r = np.random.default_rng(0); return ids2(np.c_[xa, r.integers(0, 5, tr.n)], np.c_[xb, r.integers(0, 5, te.n)]), (ba, bb)
    if how == "P": r = np.random.default_rng(seed); va, vb = shuf(xa, va, r), shuf(xb, vb, r)
    if how in "VP": return ids2(np.c_[xa, va], np.c_[xb, vb]), (ba, bb)
    qa, qb = np.round(tr.row_q, 6), np.round(te.row_q, 6)
    na, nb = ids2(np.c_[ba, qa], np.c_[bb, qb])
    def sig(d, b): 
        first = np.searchsorted(d.row_m, np.arange(d.n+1)); return [tuple(sorted(set(b[first[i]:first[i+1]].tolist()))) for i in range(d.n)]
    sa, sb = sig(tr, na), sig(te, nb); m = {s: i for i, s in enumerate(sorted(set(sa+sb)))}
    return ids2(np.c_[xa, [m[s] for s in sa]], np.c_[xb, [m[s] for s in sb]]), (na, nb)
def info(d, x, b):
    f = pf.failing(pf.ids([x], d.n), pf.pairs(d, pf.ids([b], len(d.row_m)))); v = vstar(d)
    vals = [len(np.unique(v[x == i])) for i in np.unique(x)]
    return dict(states=int(f[1]), unsafe=int(f[2]), many_values=int(sum(n > 1 for n in vals)), max_values=int(max(vals)))
def curve(job):
    name, how, beh, alpha, seed = job
    (xa, xb), (ba, bb) = split(name, how, seed)
    nb = int(max(ba.max(), bb.max())) + 1
    ka, kb = xa[tr.row_m]*nb+ba, xb[te.row_m]*nb+bb
    u, inv = np.unique(np.concatenate([ka, kb]), return_inverse=True)
    tot = np.bincount(inv[:len(ka)], weights=tr.row_q, minlength=len(u)); cnt = np.bincount(inv[:len(ka)], minlength=len(u))
    seen = cnt > 0; q = np.full(len(u), (tot[seen]/cnt[seen]).mean()); q[seen] = tot[seen]/cnt[seen]
    key = inv[len(ka):]; Q, K = q.tolist(), key.tolist(); Q0 = list(Q); N = [0]*len(Q)
    first = np.searchsorted(te.row_m, np.arange(te.n+1)).tolist(); nxt = te.row_next.tolist(); limit = pf.MAX_STEPS[dom]
    rng = random.Random(seed); starts = np.random.default_rng(seed).choice(te.n, min(2000, te.n), replace=False)
    def ev():
        r = pf.rollouts(te, np.round(np.array(Q)[key], 9), 1, starts); return [float(r["success"].mean()), float(r["twice"].mean())]
    out, s, left = [ev()], rng.randrange(te.n), limit
    for step in range(1, 50001):
        lo, hi = first[s], first[s+1]; keys = K[lo:hi]
        B = Q if beh == "greedy" else Q0
        if beh == "random" or rng.random() < .1: k = rng.choice(sorted(set(keys)))
        else:
            top = max(B[k] for k in keys); k = rng.choice([k for k in keys if B[k] == top])
        j = nxt[rng.choice([r for r in range(lo, hi) if K[r] == k])]
        tgt = -.1 + (TERMINAL_REWARD if j == -1 else -TERMINAL_REWARD if j == -2 else GAMMA*max(Q[c] for c in K[first[j]:first[j+1]]))
        a = .1 if alpha == "const" else 1/(10+N[k]); N[k] += 1
        Q[k] += a*(tgt-Q[k]); left -= 1
        s, left = (j, left) if j >= 0 and left else (rng.randrange(te.n), limit)
        if step % 1000 == 0: out.append(ev())
    return job, out
if __name__ == "__main__":
    names = [n for n in C if n in sys.argv[3].split(",")]
    res = {"info": {f"{n}|{h}": {"train": info(tr, split(n,h)[0][0], split(n,h)[1][0]), "test": info(te, split(n,h)[0][1], split(n,h)[1][1])} for n in names for h in ("none","V","P","Q")}, "curves": {}}
    for k, v in res["info"].items(): print(k, v, flush=True)
    V = [("none","greedy","const"),("none","greedy","decay"),("none","warm","const"),("none","warm","decay"),("none","random","decay"),("V","greedy","const"),("P","greedy","const"),("Q","greedy","const")]
    todo = [(n, *v, s) for n in names for v in V for s in range(10)]
    with mp.get_context("fork").Pool(4) as p:
        for job, o in p.imap_unordered(curve, todo): res["curves"]["|".join(map(str, job))] = o
    json.dump(res, open(f"{sys.argv[4]}/{dom}_{op}.json", "w"))
    for n in names:
        for v in V:
            c = np.array([res["curves"]["|".join(map(str, (n, *v, s)))] for s in range(10)])[:, :, 1]
            print(f"{n:9s} {'/'.join(v):22s} start {c[:,0].mean():.2f} last {c[:,-1].mean():.2f} mean41-50k {c[:,-10:].mean():.2f} min-seed {c[:,-10:].mean(1).min():.2f} dips<.99 {(c[:,1:]<.99).mean():.2f}")
