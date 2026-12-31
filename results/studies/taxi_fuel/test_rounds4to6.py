"""The whole task with drop picked from rounds 1 to 6 (pickup: rounds 1 to 3). $1: map set, $2: processes."""
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "results/studies/taxi_fuel")
import test_ours as t3  # noqa: E402
import validate_rounds4to6 as v6  # noqa: E402

nf, sv, gr, gt, D = t3.nf, t3.sv, t3.gr, t3.gt, "taxifuel"

if __name__ == "__main__":
    t = sys.argv[1]
    name = t.removesuffix(" fresh").replace(" ", "_")
    nf.sr.use("through")
    P = {n: {op: t3.pick(op, n) for op in ("pickup", "drop")} for n in range(5)}
    t3.val.update(sv.read(v6.F))
    three, t3.hist = t3.hist, lambda op, n: v6.hist(n)
    new = {n: t3.pick("drop", n) for n in range(5)}
    old = sv.read(Path(f"results/studies/taxi_fuel/ours/test_{name}.json"))
    f = Path(f"results/studies/taxi_fuel/ours/test_{name}_rounds4to6.json")
    res = sv.read(f)
    same = [n for n in P if sv.cid(P[n]["drop"]) == sv.cid(new[n])]
    res.update({k: v for k, v in old.items() if int(k[1]) in same})
    print({n: (sv.cid(h), h["result"]["unsafe"]) for n, h in new.items()}, "same", same)
    gt.STARTS, gt.VALUES = {t: gt.saved_starts(D, t)}, {}
    for op in ("pickup", "drop"):
        T = gr.training(D, op)
        for n in P:
            h = new[n] if op == "drop" else P[n][op]
            gt.VALUES[f"r{n}", op] = gr.Values(T, sv.sp.gp.candidate_code(h["cand"]))
    todo = [(f"r{n}", D, t, "zero", s) for s in gr.SEEDS for n in P if f"r{n}|{s}" not in res]
    with mp.get_context("fork").Pool(int(sys.argv[2])) as p:
        for (m, _, _, _, s), r in p.imap_unordered(nf._per_map, todo):  # noqa: SLF001
            res[f"{m}|{s}"] = r
            sv.write(f, res)
    for k, what in enumerate(("limit", "twice")):
        runs = [float(np.mean([res[f"r{n}|{s}"][k] for s in gr.SEEDS])) for n in P]
        print(t, what, [round(x, 2) for x in runs], round(float(np.mean(runs)), 3))
