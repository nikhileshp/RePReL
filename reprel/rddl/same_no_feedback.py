"""Does the feedback help? Rounds 2 and 3 of the saved LLM runs again with the prompt of round 1, so
without earlier candidates, scores or counterexamples (results/studies/no_feedback/PLAN.md).

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 BOXWORLD_NEW=1 OMP_NUM_THREADS=1
    python -m reprel.rddl.same_no_feedback run [jobs]              # at most 160 Haiku calls
    python -m reprel.rddl.same_no_feedback validate DOMAIN [jobs]  # the new candidates
    python -m reprel.rddl.same_no_feedback test DOMAIN [jobs]      # whole task, both sides
    python -m reprel.rddl.same_no_feedback table
"""

from __future__ import annotations

import json
import multiprocessing as mp
import random
import shutil
import sys
from pathlib import Path

import numpy as np

from . import grid_run as gr
from . import grid_task as gt
from . import prompt_ablation as pa
from . import prompt_larger as pl
from . import same_exact as se
from . import same_planar as sl
from . import same_prompt as sp
from . import same_run as sr
from . import same_validate as sv
from . import same_validate_exact as sx
from . import taxi_new_maps as tn

HOME = Path("results/studies/no_feedback")
OUT = HOME / "proposals"
VERSION, MOST = "through", 160
SIDES = ("feedback", "none")
OPS = {**{d: list(gt.OPS[d]) for d in sv.TESTS}, **{d: list(x) for d, x in se.OPS.items()}}
TESTS = {**{d: [t.replace("new", "fresh") if not t.startswith("new places") else
                "new places fresh" for t in ts] for d, ts in sv.TESTS.items()},
         "taxi": [m for m in tn.MAPS if m.startswith("six")],
         "boxworld": ["three fresh", "four fresh", "ten fresh"]}


def home(side: str, dom: str) -> Path:
    return OUT if side == "none" else sr.HOME / sv.PROPOSALS.get(dom, "proposals_v2")


def history(side: str, dom: str, op: str, n: int) -> list[dict]:
    hs = sp.scored(home(side, dom), dom, op, VERSION, n)
    if not hs:
        raise SystemExit(f"{side} {dom} {op} run {n} is not complete")
    return hs


def works(h: dict) -> bool:
    return "error" not in h["result"]


# ------------------------------------------------------------------ the calls
def calls() -> int:
    return len(list(OUT.glob("*/*/*/run*/r[23]/reply_*.json")))


def ready(dom: str, op: str) -> None:
    sl.data(dom, op) if dom in se.OPS else sp.train_of(dom, op)


def score(dom: str, op: str, cand: dict) -> dict:
    return sl.score(dom, op, cand) if dom in se.OPS else sp.score(dom, op, cand)


def chain(job: tuple) -> str:
    dom, op, n = job
    sp.use(VERSION)
    run, name = OUT / dom / op / VERSION / f"run{n}", pa.tag(dom, op)
    try:
        if not (run / "r1").exists():
            shutil.copytree(home("feedback", dom) / dom / op / VERSION / f"run{n}" / "r1",
                            run / "r1")
        text = (run / "r1" / f"prompt_{name}.txt").read_text()
        for r in (2, 3):
            rd = run / f"r{r}"
            f = rd / f"answer_{name}.json"
            if not f.exists():
                if calls() >= MOST:
                    raise RuntimeError(f"{MOST} calls are used")
                rd.mkdir(parents=True, exist_ok=True)
                (rd / f"prompt_{name}.txt").write_text(text)
                f.write_text(json.dumps(pa.ask(text, rd, name), indent=1))
            res = [score(dom, op, c) for c in json.loads(f.read_text())["candidates"]]
            (rd / f"scores_{name}.json").write_text(json.dumps(res, indent=1, default=list))
    except Exception as e:  # noqa: BLE001 - the other runs go on
        return f"{run} FAILED: {type(e).__name__}: {str(e)[:300]}"
    return f"{run} ok"


def run(jobs: int) -> None:
    ops = [(d, o) for d in OPS for o in OPS[d]]
    for d, o in ops:
        ready(d, o)  # before the fork
    todo = [(d, o, n) for n in range(5) for d, o in ops
            if not (OUT / d / o / VERSION / f"run{n}/r3/scores_{pa.tag(d, o)}.json").exists()]
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for line in pool.imap_unordered(chain, todo):
            print(line, flush=True)
    print(calls(), "calls", flush=True)


# ------------------------------------------------------------------ validation maps
def shares(side: str, dom: str) -> dict:
    """run|operator|candidate -> its result on the validation maps (round 1 is the saved one)."""
    f = {"taxi": "taxi_through", "boxworld": "boxworld_through_new"}.get(dom, dom)
    out = sv.read(sv.HOME / "validation" / f"{f}.json")
    if side == "feedback":
        return out
    first = {k: v for k, v in out.items() if k.split("|")[2].startswith("r1")}
    return first | sv.read(HOME / "validation" / f"{dom}.json")


def validate(dom: str, jobs: int) -> None:
    f = HOME / "validation" / f"{dom}.json"
    res = sv.read(f)
    exact = dom in se.OPS
    if exact:
        if " " not in sx.SET["boxworld"]:
            raise SystemExit("set BOXWORLD_NEW=1, as for the saved candidates")
        sx.setup(dom, VERSION, sx.SET[dom])
        sx.STARTS.update({op: sx.starts(env) for op, env in sx.TASK.env.items()})
    else:
        sr.use(VERSION)
        for op in OPS[dom]:
            sv.TRAIN[op] = gr.training(dom, op)
            env = gr.test_env(dom, op, sv.VALIDATION[dom])
            sv.ENVS[op] = env, gr.test_starts(
                env, sv.HOME / "validation" / f"starts_{dom}_{op}.json")
    todo = [((dom,) * exact + (n, op, h)) for op in OPS[dom] for n in range(5)
            for h in history("none", dom, op, n)
            if h["round"] > 1 and works(h) and f"{n}|{op}|{sv.cid(h)}" not in res]
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=4) as pool:
        go = (sx if exact else sv)._validate  # noqa: SLF001
        for n, op, c, r in pool.imap_unordered(go, todo):
            res[f"{n}|{op}|{c}"] = r
            sv.write(f, res)
    print(dom, len(res), "new candidates", flush=True)


def picks(side: str, dom: str, last: int = 3) -> dict[int, dict[str, dict] | None]:
    """Run -> operator -> the candidate with the highest success on the validation maps, among the
    safe ones if there are any. None if an operator has no working candidate: the task fails."""
    val, out = shares(side, dom), {}
    for n in range(5):
        got = {}
        for op in OPS[dom]:
            hs = [h for h in history(side, dom, op, n) if works(h) and h["round"] <= last]

            def held(h: dict) -> tuple:
                r = val[f"{n}|{op}|{sv.cid(h)}"]  # noqa: B023
                return -round(r["twice"], 2), round(r["unseen"], 2), *pl.RULES[""](h["result"])
            if hs:
                got[op] = min([h for h in hs if h["result"]["unsafe"] == 0] or hs, key=held)
        out[n] = got if len(got) == len(OPS[dom]) else None
    return out


# ------------------------------------------------------------------ whole task, new maps
def names_of(dom: str) -> dict[str, tuple[str, dict]]:
    """"side_run" (all three rounds) and "first_run" (round 1, the same on both sides)."""
    out = {}
    for label, side, last in (("feedback", "feedback", 3), ("none", "none", 3),
                              ("first", "feedback", 1)):
        for n, p in picks(side, dom, last).items():
            if p:
                out[f"{label}_{n}"] = (f"{label}{n}:" + ",".join(
                    sv.cid(p[op]) for op in OPS[dom]), p)
    return out


def test(dom: str, jobs: int) -> None:
    f = HOME / "test" / f"{dom}.json"
    res, names = sv.read(f), names_of(dom)
    sv.write(f.with_name(f"{dom}_picks.json"), {k: i for k, (i, _) in names.items()})
    if dom in se.OPS:
        for t in TESTS[dom]:
            sx.setup(dom, VERSION, t)
            todo = [(dom, i, p, s) for i, p in names.values() for s in gr.SEEDS
                    if f"{i}|{t}|{s}" not in res]
            with mp.get_context("fork").Pool(jobs) as pool:
                for i, s, r in pool.imap_unordered(sx._test, todo):  # noqa: SLF001
                    res[f"{i}|{t}|{s}"] = r
                    sv.write(f, res)
            print(dom, t, "done", flush=True)
        return
    sr.use(VERSION)
    gt.STARTS = {t: gt.saved_starts(dom, t) for t in TESTS[dom]}
    gt.VALUES = {}
    sv.TRAIN.update({op: gr.training(dom, op) for op in OPS[dom]})
    with mp.get_context("fork").Pool(jobs) as pool:
        for m, op, cand, x in pool.imap_unordered(sv._values, [  # noqa: SLF001
                (i, op, h["cand"]) for i, p in names.values() for op, h in p.items()]):
            gt.VALUES[m, op] = v = gr.Values.__new__(gr.Values)
            vars(v).update(x, code=sv.sp.gp.candidate_code(cand))
    todo = [(i, dom, t, "zero", s) for s in gr.SEEDS for t in TESTS[dom]
            for i, _ in names.values() if f"{i}|{t}|{s}" not in res]
    print(len(todo), "jobs", flush=True)
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for (m, _, t, _, s), r in pool.imap_unordered(gt._job, todo):  # noqa: SLF001
            res[f"{m}|{t}|{s}"] = r["done"]
            sv.write(f, res)


# ------------------------------------------------------------------ the table
def interval(diffs: list[list[float]]) -> tuple[float, float, float]:
    """Mean over groups of the mean paired difference of the runs, and its 95% interval from
    resampling runs within each group."""
    rng = np.random.default_rng(0)
    draws = np.mean([np.array(d)[rng.integers(0, len(d), (20_000, len(d)))].mean(1)
                     for d in diffs], 0)
    return (float(np.mean([np.mean(d) for d in diffs])),
            *(float(x) for x in np.percentile(draws, [2.5, 97.5])))


def table() -> None:
    show = lambda x: "{:+.3f} [{:+.3f}, {:+.3f}]".format(*interval(x))  # noqa: E731
    whole: dict = {"feedback": [], "none": [], "first": []}
    print("| Domain | Round 1 | 12, no feedback | 12, feedback |\n|---|---|---|---|")
    for dom in OPS:
        f = HOME / "test" / f"{dom}.json"
        if not f.exists():
            print(f"| {dom} | not run |")
            continue
        res, ids = sv.read(f), sv.read(f.with_name(f"{dom}_picks.json"))
        for side, w in whole.items():
            w.append([np.mean([res[f"{ids[f'{side}_{n}']}|{t}|{s}"] for t in TESTS[dom]
                               for s in gr.SEEDS]) if f"{side}_{n}" in ids else 0.
                      for n in range(5)])
        print(f"| {dom} | " + " | ".join(f"{np.mean(whole[s][-1]):.3f}"
                                         for s in ("first", "none", "feedback")) + " |")
    minus = lambda a, b: [[x - y for x, y in zip(u, v, strict=True)]  # noqa: E731
                          for u, v in zip(whole[a], whole[b], strict=True)]
    print("\nMain measure, whole task on fresh maps:")
    for a, b in (("feedback", "none"), ("none", "first"), ("feedback", "first")):
        print(f"  {a} minus {b}:", show(minus(a, b)))
    per: dict = {}
    print("\n| Operator | crashed | safe | unsafe share | validation, mean of rounds 2-3 |")
    print("|---|---|---|---|---|")
    for dom in OPS:
        for op in OPS[dom]:
            cells = []
            for side in reversed(SIDES):
                val = shares(side, dom)
                runs = [[h for h in history(side, dom, op, n) if h["round"] > 1]
                        for n in range(5)]
                hs = [h for r in runs for h in r]
                ok = [h["result"] for h in hs if works(h)]
                v = [float(np.mean([val[f"{n}|{op}|{sv.cid(h)}"]["twice"] if works(h) else 0
                                    for h in r])) for n, r in enumerate(runs)]
                u = [float(np.mean([h["result"]["uncovered_share"] for h in r if works(h)] or [1]))
                     for r in runs]
                per.setdefault(side, []).append((v, u))
                cells.append((len(hs) - len(ok), sum(r["unsafe"] == 0 for r in ok), np.mean(u),
                              np.mean(v)))
            print(f"| {dom} {op} | " + " | ".join(
                f"{a:{w}} / {b:{w}}" for a, b, w in zip(*cells, ("d", "d", ".3f", ".3f"),
                                                        strict=True)) + " |")
    print("(no feedback / feedback)")
    for k, what in enumerate(("validation success", "unsafe share")):
        print(f"  {what}, feedback minus none:", show([
            [x - y for x, y in zip(a[k], b[k], strict=True)]
            for a, b in zip(per["feedback"], per["none"], strict=True)]))


def main(argv: list[str]) -> int:
    if not gr.SAMPLED:
        raise SystemExit("set GRID_SAMPLED=1")
    if argv[0] == "run":
        run(int(argv[1]) if len(argv) > 1 else 6)
    elif argv[0] == "table":
        table()
    else:
        {"validate": validate, "test": test}[argv[0]](argv[1], int(argv[2]) if len(argv) > 2 else 4)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
