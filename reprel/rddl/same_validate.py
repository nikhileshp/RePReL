"""Pick the LLM's candidate by its zero-shot success on a few held-out maps, then test the picks on
larger maps (results/studies/validation/PLAN.md). No LLM call.

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 SAME_PROPOSALS=proposals_v2
    python -m reprel.rddl.same_validate starts DOMAIN SET               # builds one set of maps
    python -m reprel.rddl.same_validate validate DOMAIN [jobs]          # every candidate
    python -m reprel.rddl.same_validate test DOMAIN zero|warm [jobs] [seeds]  # the picks, whole task
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

from . import grid_run as gr
from . import grid_task as gt
from . import prompt_larger as pl
from . import same_prompt as sp
from . import same_run as sr

HOME = Path("results/studies/validation")
VERSION = "through"
VALIDATION = {"goldminer": "6x6 few", "craftworld": "8x8", "minigrid": "10x10 few",
              "dungeon": "large room", "office": "12x9", "taxifuel": "8x8"}
if os.environ.get("GOLDMINER_40"):  # 40 validation maps instead of 4
    HOME, VALIDATION["goldminer"] = HOME / "goldminer_40", "6x6 40"
PROPOSALS = {"dungeon": "proposals_v3"}  # with the door among the neighbors; else proposals_v2
TESTS = {"goldminer": ("8x8 new", "10x10 new", "12x12 new"),
         "craftworld": ("10x10 new", "12x12 new", "14x14 new"),
         "minigrid": ("12x12 new", "16x16 new", "20x20 new"),
         "dungeon": ("large room new", "3 enemies new"),
         "office": ("15x12 new", "18x15 new", "21x18 new"),
         "taxifuel": ("10x10 new", "12x12 new", "10x10 8 places new", "20x20 4 passengers new")}
TRAIN: dict = {}
ENVS: dict = {}


def write(f: Path, x: object) -> None:
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(x, indent=0))


def read(f: Path) -> dict:
    return json.loads(f.read_text()) if f.exists() else {}


def candidates(name: str) -> dict[int, dict[str, list]]:
    """Run -> operator -> its working candidates of all three rounds."""
    return sr.llm_runs(name, gt.OPS[name], VERSION, {})


def cid(h: dict) -> str:
    return f"r{h['round']}c{h['index']}"


def _validate(j: tuple) -> tuple:
    n, op, h = j
    v = gr.Values(TRAIN[op], sp.gp.candidate_code(h["cand"]))
    return n, op, cid(h), gr.zero_shot(v, *ENVS[op])


def validate(name: str, jobs: int) -> None:
    sr.use(VERSION)
    f = HOME / "validation" / f"{name}.json"
    res = read(f)
    for op in gt.OPS[name]:
        TRAIN[op] = gr.training(name, op)
        env = gr.test_env(name, op, VALIDATION[name])
        ENVS[op] = env, gr.test_starts(env, HOME / "validation" / f"starts_{name}_{op}.json")
        print(op, len(ENVS[op][1]), "starts", flush=True)
    todo = [(n, op, h) for n, ops in candidates(name).items() for op, hs in ops.items()
            for h in hs if f"{n}|{op}|{cid(h)}" not in res]
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=4) as pool:
        for n, op, c, r in pool.imap_unordered(_validate, todo):
            res[f"{n}|{op}|{c}"] = r
            write(f, res)
    print(name, len(res), "candidates", flush=True)


def picks(name: str) -> dict[str, dict[str, dict]]:
    """"rule_run" -> operator -> the picked candidate."""
    val = read(HOME / "validation" / f"{name}.json")
    out: dict = {}
    for n, ops in candidates(name).items():
        for op, hs in ops.items():
            for h in hs:
                h["result"]["growth"] = {"new": h["result"].get("new", 0)}
            for rule, key in pl.RULES.items():
                out.setdefault(f"now{rule}_{n}", {})[op] = min(hs, key=lambda h: key(h["result"]))

            def held(h: dict) -> tuple:
                r = val[f"{n}|{op}|{cid(h)}"]  # noqa: B023
                return -round(r["twice"], 2), round(r["unseen"], 2), *pl.RULES[""](h["result"])
            for last in (1, 2, 3):
                some = [h for h in hs if h["round"] <= last]
                if some:
                    out.setdefault(f"held{last}_{n}", {})[op] = min(some, key=held)
    return {k: v for k, v in out.items() if len(v) == len(gt.OPS[name])}


def _values(j: tuple) -> tuple:
    m, op, cand = j
    v = gr.Values(TRAIN[op], sp.gp.candidate_code(cand))
    return m, op, cand, {k: x for k, x in vars(v).items() if k != "code"}


def test(name: str, mode: str, jobs: int, seeds: int = 5) -> None:
    """Runs whose picks are the same share their scores."""
    sr.use(VERSION)
    f = HOME / "test" / f"{name}_{mode}.json"
    res = read(f)
    gt.STARTS = {t: gt.saved_starts(name, t) for t in TESTS[name]}
    gt.VALUES = {}
    TRAIN.update({op: gr.training(name, op) for op in gt.OPS[name]})
    names, new = {}, {}
    for k, p in picks(name).items():
        if mode == "warm" and k.partition("_")[0] not in ("now", "now-fewest", "held3"):
            continue
        run = k.rpartition("_")[2]
        names[k] = m = f"{run}:" + ",".join(cid(p[op]) for op in gt.OPS[name])
        for op, h in p.items():
            new[m, op] = h["cand"]
    with mp.get_context("fork").Pool(jobs) as pool:
        for m, op, cand, x in pool.imap_unordered(_values, [(*k, c) for k, c in new.items()]):
            gt.VALUES[m, op] = v = gr.Values.__new__(gr.Values)
            vars(v).update(x, code=sp.gp.candidate_code(cand))
    write(HOME / "test" / f"{name}_{mode}_picks.json", names)
    todo = [(m, name, t, mode, s) for s in gr.SEEDS[:seeds] for t in TESTS[name]
            for m in sorted(set(names.values())) if f"{m}|{t}|{s}" not in res]
    print(len(todo), "jobs", flush=True)
    t0 = time.time()
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for k, ((m, _, t, _, s), r) in enumerate(pool.imap_unordered(gt._job, todo), 1):  # noqa: SLF001
            res[f"{m}|{t}|{s}"] = r
            write(f, res)
            print(f"[{time.time() - t0:.0f}s] {k}/{len(todo)}", m, t, s,
                  r["done"] if mode == "zero" else r[-1], flush=True)


def starts(name: str, t: str) -> None:
    sr.use(VERSION)
    t0 = time.time()
    x = gt.saved_starts(name, t)
    print(name, t, len(x), "starts, plan steps", np.mean([n for *_, n in x]).round(1),
          f"{time.time() - t0:.0f}s", flush=True)


def main(argv: list[str]) -> int:
    cmd, name, *a = argv
    want = PROPOSALS.get(name, "proposals_v2")
    if not gr.SAMPLED or sr.PROPOSALS != want:
        raise SystemExit(f"set GRID_SAMPLED=1 and SAME_PROPOSALS={want}")
    if cmd == "starts":
        starts(name, a[0])
    elif cmd == "validate":
        validate(name, int(a[0]) if a else 4)
    elif cmd == "test":
        test(name, a[0], int(a[1]) if len(a) > 1 else 4, int(a[2]) if len(a) > 2 else 5)
    else:
        raise SystemExit(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
