"""Loop feedback against the saved runs (results/studies/loop_feedback/PLAN.md). No LLM call.

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 SAME_PROPOSALS=proposals_v2 OMP_NUM_THREADS=1
    python -m reprel.rddl.same_loop_compare validate DOMAIN [jobs]   # the new candidates
    python -m reprel.rddl.same_loop_compare test DOMAIN [jobs]       # whole task, both sides
    python -m reprel.rddl.same_loop_compare table
"""

from __future__ import annotations

import multiprocessing as mp
import sys

import numpy as np

from . import grid_run as gr
from . import grid_task as gt
from . import prompt_ablation as pa
from . import prompt_larger as pl
from . import same_loop_feedback as lf
from . import same_run as sr
from . import same_validate as sv

SIDES = {"saved": lf.SAVED, "loop": lf.OUT}
RULES = ("held", "now")


def history(side: str, name: str, op: str, n: int) -> list[dict]:
    return pa.history(SIDES[side], name, op, lf.VERSION, n)


def shares(side: str, name: str) -> dict:
    """run|operator|candidate -> its result on the validation maps (round 1 is the saved one)."""
    out = sv.read(sv.HOME / "validation" / f"{name}.json")
    if side == "saved":
        return out
    first = {k: v for k, v in out.items() if k.split("|")[2].startswith("r1")}
    return first | sv.read(lf.HOME / "validation" / f"{name}.json")


def works(h: dict) -> bool:
    return "error" not in h["result"]


def validate(name: str, jobs: int) -> None:
    sr.use(lf.VERSION)
    f = lf.HOME / "validation" / f"{name}.json"
    res = sv.read(f)
    todo = []
    for op in gt.OPS[name]:
        sv.TRAIN[op] = gr.training(name, op)
        env = gr.test_env(name, op, sv.VALIDATION[name])
        sv.ENVS[op] = env, gr.test_starts(env, sv.HOME / "validation" / f"starts_{name}_{op}.json")
        todo += [(n, op, h) for n in range(5) for h in history("loop", name, op, n)
                 if h["round"] > 1 and works(h) and f"{n}|{op}|{sv.cid(h)}" not in res]
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=4) as pool:
        for n, op, c, r in pool.imap_unordered(sv._validate, todo):  # noqa: SLF001
            res[f"{n}|{op}|{c}"] = r
            sv.write(f, res)
    print(name, len(res), "new candidates", flush=True)


def picks(side: str, name: str) -> dict[str, dict[str, dict]]:
    val, out = shares(side, name), {}
    for n in range(5):
        for op in gt.OPS[name]:
            hs = [h for h in history(side, name, op, n) if works(h)]

            def held(h: dict) -> tuple:
                r = val[f"{n}|{op}|{sv.cid(h)}"]  # noqa: B023
                return -round(r["twice"], 2), round(r["unseen"], 2), *pl.RULES[""](h["result"])
            safe = [h for h in hs if h["result"]["unsafe"] == 0]
            out.setdefault(f"held_{n}", {})[op] = min(safe or hs, key=held)
            out.setdefault(f"now_{n}", {})[op] = min(hs, key=lambda h: pl.RULES[""](h["result"]))
    return out


def test(name: str, jobs: int) -> None:
    """As ``same_validate test DOMAIN zero``, for the picks of both sides."""
    sr.use(lf.VERSION)
    f = lf.HOME / "test" / f"{name}.json"
    res = sv.read(f)
    gt.STARTS = {t: gt.saved_starts(name, t) for t in sv.TESTS[name]}
    gt.VALUES = {}
    sv.TRAIN.update({op: gr.training(name, op) for op in gt.OPS[name]})
    names, new = {}, {}
    for side in SIDES:
        for k, p in picks(side, name).items():
            names[f"{side}_{k}"] = m = f"{side}{k[-1]}:" + ",".join(
                sv.cid(p[op]) for op in gt.OPS[name])
            new.update({(m, op): h["cand"] for op, h in p.items()})
    with mp.get_context("fork").Pool(jobs) as pool:
        for m, op, cand, x in pool.imap_unordered(sv._values,  # noqa: SLF001
                                                  [(*k, c) for k, c in new.items()]):
            gt.VALUES[m, op] = v = gr.Values.__new__(gr.Values)
            vars(v).update(x, code=sv.sp.gp.candidate_code(cand))
    sv.write(lf.HOME / "test" / f"{name}_picks.json", names)
    todo = [(m, name, t, "zero", s) for s in gr.SEEDS for t in sv.TESTS[name]
            for m in sorted(set(names.values())) if f"{m}|{t}|{s}" not in res]
    print(len(todo), "jobs", flush=True)
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for (m, _, t, _, s), r in pool.imap_unordered(gt._job, todo):  # noqa: SLF001
            res[f"{m}|{t}|{s}"] = r
            sv.write(f, res)


def table() -> None:
    pairs = []
    for name in lf.DOMAINS:
        val = {side: shares(side, name) for side in SIDES}
        for op in gt.OPS[name]:
            per: dict = {}
            for side in SIDES:
                per[side] = [np.mean([val[side][f"{n}|{op}|{sv.cid(h)}"]["twice"] if works(h) else 0
                                      for h in history(side, name, op, n) if h["round"] > 1])
                             for n in range(5)]
            pairs.append((per["loop"], per["saved"]))
            print(f"{name:10} {op:7} validation, rounds 2-3: saved {np.mean(per['saved']):.3f} "
                  f"loop {np.mean(per['loop']):.3f}", np.round(per["saved"], 2),
                  np.round(per["loop"], 2))
            for side in SIDES:
                hs = [h for n in range(5) for h in history(side, name, op, n) if h["round"] > 1]
                ok = [h["result"] for h in hs if works(h)]
                print(f"    {side:5} errors {len(hs) - len(ok)}, states (median) "
                      f"{np.median([r['abstract_states'] for r in ok]):.0f}, without a shared "
                      f"optimal action {np.mean([r['uncovered_share'] for r in ok]):.3f}")
        f = lf.HOME / "test" / f"{name}.json"
        if f.exists():
            res, names = sv.read(f), sv.read(f.with_name(f"{name}_picks.json"))
            for rule in RULES:
                x = {side: [np.mean([res[f"{names[f'{side}_{rule}_{n}']}|{t}|{s}"]["done"]
                                     for t in sv.TESTS[name] for s in gr.SEEDS])
                            for n in range(5)] for side in SIDES}
                print(f"{name:10} whole task, pick {rule}:",
                      {k: (round(float(np.mean(v)), 3), np.round(v, 2).tolist())
                       for k, v in x.items()})
    print("main measure, loop minus saved [95% interval]:", np.round(pa.interval(pairs, 95), 3))


def main(argv: list[str]) -> int:
    jobs = int(argv[2]) if len(argv) > 2 else 4
    if argv[0] == "table":
        table()
    elif argv[0] == "validate":
        validate(argv[1], jobs)
    else:
        test(argv[1], jobs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
