"""As test_rounds4to6.py with the picks of pick_no_loops.py; a run without a pick counts as 0. $1: map set, $2: processes.
SET=no_loop_rounds: the runs with loops as the feedback."""
import multiprocessing as mp
import os
import sys

import numpy as np

sys.path.insert(0, "results/studies/taxi_fuel")
import pick_no_loops as pk  # noqa: E402
import test_ours as t3  # noqa: E402

nf, sv, gr, gt, D = t3.nf, t3.sv, t3.gr, t3.gt, "taxifuel"
SET = os.environ.get("SET", "rounds4to6")

if __name__ == "__main__":
    t = sys.argv[1]
    name = t.removesuffix(" fresh").replace(" ", "_")
    nf.sr.use("through")
    got, v = sv.read(pk.HOME / "no_loops.json"), pk.val(SET)
    P = {}
    for n in range(5):
        P[n] = {}
        for op in ("pickup", "drop"):
            res = lambda h: got[f"{SET}|{n}|{op}|{sv.cid(h)}"]  # noqa: B023,E731
            ok = [h for h in pk.runs(SET, op, n) if res(h)["starts"] == 0]
            if ok:
                P[n][op] = min(ok, key=lambda h: (-round(v[f"{n}|{op}|{sv.cid(h)}"]["done"], 2),  # noqa: B023
                                                  res(h)["states"], h["round"], h["index"]))  # noqa: B023
    P = {n: p for n, p in P.items() if len(p) == 2}
    print({n: {o: sv.cid(h) for o, h in p.items()} for n, p in P.items()})
    f = pk.HOME / (f"ours/test_{name}_rounds4to6_no_loops.json" if SET == "rounds4to6"
                   else f"fixed_prompt_scores/test_{name}_{SET}.json")
    res = sv.read(f)
    gt.STARTS, gt.VALUES = {t: gt.saved_starts(D, t)}, {}
    for op in ("pickup", "drop"):
        T = gr.training(D, op)
        for n in P:
            gt.VALUES[f"r{n}", op] = gr.Values(T, sv.sp.gp.candidate_code(P[n][op]["cand"]))
    todo = [(f"r{n}", D, t, "zero", s) for s in gr.SEEDS for n in P if f"r{n}|{s}" not in res]
    with mp.get_context("fork").Pool(int(sys.argv[2])) as p:
        for (m, _, _, _, s), r in p.imap_unordered(nf._per_map, todo):  # noqa: SLF001
            res[f"{m}|{s}"] = r
            sv.write(f, res)
    for k, what in enumerate(("limit", "twice")):
        runs = [float(np.mean([res[f"r{n}|{s}"][k] for s in gr.SEEDS])) for n in P]
        print(t, what, [round(x, 2) for x in runs], round(sum(runs) / 5, 3))
