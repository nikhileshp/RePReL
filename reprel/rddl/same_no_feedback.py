"""Does the feedback help? Rounds 2 and 3 of the saved LLM runs again with the prompt of round 1, so
without earlier candidates, scores or counterexamples (results/studies/no_feedback/PLAN.md).

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 BOXWORLD_NEW=1 OMP_NUM_THREADS=1
    python -m reprel.rddl.same_no_feedback run [jobs]              # at most 160 Haiku calls
    python -m reprel.rddl.same_no_feedback validate DOMAIN [jobs]  # the new candidates
    python -m reprel.rddl.same_no_feedback test DOMAIN [jobs]      # whole task, both sides
    python -m reprel.rddl.same_no_feedback table
    python -m reprel.rddl.same_no_feedback more [jobs]             # rounds 4 to 6 with feedback, at
                                                                   # most 240 further calls
    python -m reprel.rddl.same_no_feedback rounds [figure.png]     # every round

``validate`` and ``test`` take a third argument: ``more`` for the rounds 4 to 6, ``loops`` for the
runs with "no loops" as feedback (``same_no_loops``).
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import random
import shutil
import sys
from pathlib import Path

import numpy as np

from . import grid_run as gr
from . import grid_task as gt
from . import prompt_ablation as pa
from . import prompt_larger as pl
from . import same_d2l_slack as ds
from . import same_exact as se
from . import same_planar as sl
from . import same_prompt as sp
from . import same_run as sr
from . import same_validate as sv
from . import same_validate_exact as sx
from .taxi_exact import SUFFIX
from . import taxi_new_maps as tn

HOME = Path("results/studies/no_feedback")
OUT = HOME / "proposals"
# "around": the repeats of results/studies/main/PLAN.md, with fewer calls (no Taxi)
VERSION = os.environ.get("SAME_VERSION", "through")
MOST = 160 if VERSION == "through" else 140
SIDES = ("feedback", "none")
MORE, LAST, MOST_MORE = HOME / "proposals_more", 6, 240
FIXED = Path("results/studies/learning_rate/picks")  # the picks of every table (FINAL_TEST.md)
MARK = ""  # "|twice": the second measure
LOOPS, LESR = Path("results/studies/no_loops"), Path("results/studies/lesr")
OPS = {**{d: list(gt.OPS[d]) for d in sv.TESTS}, **{d: list(x) for d, x in se.OPS.items()}}
OPS = {d: x for d, x in OPS.items() if d not in os.environ.get("SKIP", "").split()}  # domains
if "taxifuel" not in os.environ.get("WITH", "").split():  # its LLM calls are not approved yet
    OPS.pop("taxifuel", None)
TESTS = {**{d: [t.replace("new", "fresh") for t in ts] for d, ts in sv.TESTS.items()},
         "taxi": list(tn.LARGE),
         "boxworld": [f"{w} fresh {k}" for w in ("three", "four", "ten") for k in range(8)]}


def home(side: str, dom: str) -> Path:
    if side in ("more", "loops", "lesr", "cause"):
        return {"more": MORE, "loops": LOOPS / "proposals", "lesr": LESR / "proposals",
                "cause": Path("results/studies/loop_cause/proposals")}[side]
    if side == "feedback" and dom in se.OPS and SUFFIX:  # the runs on sampled data
        return Path("results/studies/sampled_two/proposals")
    return OUT if side == "none" else sr.HOME / sv.PROPOSALS.get(dom, "proposals_v2")


def history(side: str, dom: str, op: str, n: int) -> list[dict]:
    hs = pa.history(home(side, dom), dom, op, VERSION, n)
    if {h["round"] for h in hs} != set(range(1, (LAST if side == "more" else 3) + 1)):
        raise SystemExit(f"{side} {dom} {op} run {n} is not complete")
    return hs


def works(h: dict) -> bool:
    return "error" not in h["result"]


# ------------------------------------------------------------------ the calls
def calls() -> int:
    return len(list(OUT.glob(f"*/*/{VERSION}/run*/r[23]/reply_*.json")))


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


def more_chain(job: tuple) -> str:
    """Rounds 4 to 6 of a saved run, with the prompt of ``same_prompt`` or ``same_planar``."""
    dom, op, n = job
    sp.use(VERSION)
    run, name = MORE / dom / op / VERSION / f"run{n}", pa.tag(dom, op)
    make = sl.prompt if dom in se.OPS else sp.prompt
    saved = home("feedback", dom) / dom / op / VERSION / f"run{n}"
    try:
        for r in (1, 2, 3):
            if r == 3:  # the saved prompt of round 3 must come out again
                old = (saved / "r3" / f"prompt_{name}.txt").read_text()
                if not (run / "r3").exists() and make(dom, op, VERSION, run).strip() != old.strip():
                    raise ValueError("the prompt of round 3 is not the saved one")
            if not (run / f"r{r}").exists():
                shutil.copytree(saved / f"r{r}", run / f"r{r}")
        for r in range(4, LAST + 1):
            rd = run / f"r{r}"
            f = rd / f"answer_{name}.json"
            if (rd / f"scores_{name}.json").exists():
                continue
            if not f.exists():
                if len(list(MORE.glob("*/*/*/run*/r[456]/reply_*.json"))) >= MOST_MORE:
                    raise RuntimeError(f"{MOST_MORE} calls are used")
                rd.mkdir(parents=True, exist_ok=True)
                text = make(dom, op, VERSION, run)
                (rd / f"prompt_{name}.txt").write_text(text)
                f.write_text(json.dumps(pa.ask(text, rd, name), indent=1))
            res = [score(dom, op, c) for c in json.loads(f.read_text())["candidates"]]
            (rd / f"scores_{name}.json").write_text(json.dumps(res, indent=1, default=list))
    except Exception as e:  # noqa: BLE001 - the other runs go on
        return f"{run} FAILED: {type(e).__name__}: {str(e)[:300]}"
    return f"{run} ok"


def more(jobs: int) -> None:
    ops = [(d, o) for d in OPS for o in OPS[d]]
    for d, o in ops:
        ready(d, o)
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for line in pool.imap_unordered(more_chain, [(d, o, n) for n in range(5)
                                                     for d, o in ops]):
            print(line, flush=True)


# ------------------------------------------------------------------ validation maps
def shares(side: str, dom: str) -> dict:
    """run|operator|candidate -> its result on the validation maps (round 1 is the saved one)."""
    f = {"taxi": "taxi_through", "boxworld": "boxworld_through_new"}.get(dom, dom)
    out = sv.read(sv.HOME / "validation" / f"{f}.json")  # "twice" only
    for k, (done, unseen) in sv.read(FIXED / f"{dom}.json")["validation"].items():
        kind, _, k = k.partition("|")
        if kind == "llm":
            out[k] = {**out[k], "done": done, "unseen": unseen}
    if side == "feedback":
        return out
    if side == "more":
        return out | sv.read(HOME / "validation_more" / f"{dom}.json")
    first = {k: v for k, v in out.items() if k.split("|")[2].startswith("r1")}
    return first | sv.read(HOME / ("validation" if side == "none" else f"validation_{side}")
                           / f"{dom}.json")


CASES: dict = {}  # operator -> (environment, starts, normal step limit)


def _validate(j: tuple) -> tuple:
    """Success within the normal step limit ("done") and within twice the fewest steps."""
    dom, n, op, h = j
    code = se.llm_code(dom, h["cand"]) if dom in se.OPS else sp.gp.candidate_code(h["cand"])
    t = gt.Table(gr.Values((sx if dom in se.OPS else sv).TRAIN[op], code), "zero")
    return f"{n}|{op}|{sv.cid(h)}", alone(*CASES[op], t.best)


def alone(env: gr.gd.Env, starts: list, limit: int, best) -> dict:  # noqa: ANN001
    """``same_d2l_slack.alone``, asking the policy once per state."""
    memo: dict = {}

    def once(e: gr.gd.Env, m: int) -> list[int]:
        if m not in memo:
            memo[m] = best(e, m)
        return memo[m]
    return ds.alone(env, starts, limit, once)


def validate(dom: str, jobs: int, side: str = "none") -> None:
    f = HOME / f"validation{'' if side == 'none' else '_' + side}" / f"{dom}.json"
    res = sv.read(f)
    exact = dom in se.OPS
    if exact:
        if " " not in sx.SET["boxworld"]:
            raise SystemExit("set BOXWORLD_NEW=1, as for the saved candidates")
        sx.setup(dom, VERSION, sx.SET[dom])
        CASES.update({op: (env, sx.starts(env), sx.TASK.horizon)
                      for op, env in sx.TASK.env.items()})
    else:
        sr.use(VERSION)
        for op in OPS[dom]:
            sv.TRAIN[op] = gr.training(dom, op)
            env = gr.test_env(dom, op, sv.VALIDATION[dom])
            CASES[op] = env, gr.test_starts(
                env, sv.HOME / "validation" / f"starts_{dom}_{op}.json"), gt.HORIZON
    todo = [(dom, n, op, h) for op in OPS[dom] for n in range(5)
            for h in history(side, dom, op, n)
            if h["round"] > (3 if side == "more" else 1) and works(h)
            and f"{n}|{op}|{sv.cid(h)}" not in res]
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=4) as pool:
        for k, r in pool.imap_unordered(_validate, todo):
            res[k] = r
            sv.write(f, res)
    print(dom, len(res), "new candidates", flush=True)


def fix(dom: str, jobs: int) -> None:
    """Ours on the validation maps, all three rounds, and its picks, for a domain whose rules are
    new: writes the domain's file in ``FIXED`` ("held_n" = ``picks``, "now_n" = the rule on the
    training data alone). D2L's picks come from its own runs."""
    f, saved = sv.HOME / "validation" / f"{dom}.json", FIXED / f"{dom}.json"
    if saved.exists():
        raise SystemExit(f"{saved} exists")
    sr.use(VERSION)
    for op in OPS[dom]:
        sv.TRAIN[op] = gr.training(dom, op)
        env = gr.test_env(dom, op, sv.VALIDATION[dom])
        CASES[op] = env, gr.test_starts(
            env, sv.HOME / "validation" / f"starts_{dom}_{op}.json"), gt.HORIZON
    hs = {(n, op): [h for h in history("feedback", dom, op, n) if works(h)]
          for n in range(5) for op in OPS[dom]}
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=4) as pool:
        res = dict(pool.imap_unordered(_validate, [(dom, n, op, h) for (n, op), x in hs.items()
                                                   for h in x]))
    sv.write(f, res)
    out = {"validation": {f"llm|{k}": [r["done"], r["unseen"]] for k, r in sorted(res.items())}}
    sv.write(saved, out)
    held = picks("feedback", dom)
    for n in range(5):
        if held[n]:
            out[f"held_{n}"] = {op: sv.cid(h) for op, h in held[n].items()}
            out[f"now_{n}"] = {op: sv.cid(min(hs[n, op], key=lambda h: pl.RULES[""](h["result"])))
                               for op in OPS[dom]}
    sv.write(saved, out)


def picks(side: str, dom: str, last: int = 3, by: str = "any"
          ) -> dict[int, dict[str, dict] | None]:
    """Run -> operator -> the candidate with the highest success on the validation maps within the
    normal step limit, the rule of ``FIXED``. None if an operator has no working candidate: the
    task fails. ``by`` "pi*": among the safe ones if there are any; "no loops": among those without
    a loop or a wrong end on the training data if there are any."""
    val, out = shares(side, dom), {}
    test = sv.read(LOOPS / "test" / side / f"{dom}.json") if by == "no loops" else {}
    for n in range(5):
        got = {}
        for op in OPS[dom]:
            hs = [h for h in history(side, dom, op, n) if works(h) and h["round"] <= last]

            def held(h: dict) -> tuple:
                r = val[f"{n}|{op}|{sv.cid(h)}"]  # noqa: B023
                return -round(r["done"], 2), round(r["unseen"], 2), *pl.RULES[""](h["result"])
            if hs:
                ok = [h for h in hs if by != "any" and (
                    test[f"{n}|{op}|{sv.cid(h)}"]["bad"] if test else h["result"]["unsafe"]) == 0]
                got[op] = min(ok or hs, key=held)
        out[n] = got if len(got) == len(OPS[dom]) else None
    return out


# ------------------------------------------------------------------ whole task, new maps
def names_of(dom: str, which: str = "") -> dict[str, tuple[str, dict]]:
    """"side_run" (all three rounds) and "first_run" (round 1, the same on both sides). With
    "more": "upto<r>_run", the pick from the rounds up to r with feedback. With "loops": the runs
    with "no loops" as feedback, and "+" for the pick with the test "no loops" on every side."""
    out = {}
    if which.startswith("main"):  # "main_<distance>", every method and both pick rules
        from .same_main import names
        return names(dom)
    if which == "plans":
        from .same_no_loops import plan_picks
    if which in ("lesr", "cause", "plans"):
        for n, p in (plan_picks(dom) if which == "plans" else picks(which, dom)).items():
            if p:
                side = "feedback" if which == "plans" else which  # the same candidates
                out[f"{which}_{n}"] = f"{side}{n}:" + ",".join(sv.cid(p[op]) for op in OPS[dom]), p
        return out
    if which == "loops":
        for label, side, by in ((s + mark, s, by) for s in ("feedback", "none", "loops")
                                for mark, by in (("", "any"), ("*", "pi*"), ("+", "no loops"))
                                if mark or s == "loops"):
            for n, p in picks(side, dom, 3, by).items():
                if p:
                    out[f"{label}_{n}"] = (f"{side}{n}:" + ",".join(
                        sv.cid(p[op]) for op in OPS[dom]), p)
        return out
    for label, side, last in [(f"upto{r}", "more", r) for r in range(1, LAST + 1)] if which else (
            ("feedback", "feedback", 3), ("none", "none", 3), ("first", "feedback", 1)):
        for n, p in picks(side, dom, last).items():
            if p:
                out[f"{label}_{n}"] = (f"{'' if which else label}{n}:" + ",".join(
                    sv.cid(p[op]) for op in OPS[dom]), p)
    return out


def test(dom: str, jobs: int, which: str = "") -> None:
    f = HOME / (f"test_{which}" if which else "test") / f"{dom}.json"
    res, names = sv.read(f), names_of(dom, which)
    sv.write(f.with_name(f"{dom}_picks.json"), {k: i for k, (i, _) in names.items()})
    once = dict(names.values())  # rounds with the same pick share its scores
    if which == "plans" or which == "main_through":  # picks that were scored before
        for t in ("test", *(("test_lesr", "test_plans", "test_loops") if which != "plans" else ())):
            res |= {k: r for k, r in sv.read(HOME / f"{t}/{dom}.json").items()
                    if k.split("|")[0] in once}
        sv.write(f, res)
    if dom in se.OPS:
        for t in TESTS[dom]:
            sx.setup(dom, VERSION, t)
            todo = [(dom, i, p, s) for i, p in once.items() for s in gr.SEEDS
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
                (i, op, h["cand"]) for i, p in once.items() for op, h in p.items()]):
            gt.VALUES[m, op] = v = gr.Values.__new__(gr.Values)
            vars(v).update(x, code=sv.sp.gp.candidate_code(cand))
    todo = [(i, dom, t, "zero", s) for s in gr.SEEDS for t in TESTS[dom]
            for i in once if f"{i}|{t}|{s}" not in res]
    print(len(todo), "jobs", flush=True)
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for (m, _, t, _, s), r in pool.imap_unordered(_per_map, todo):
            res[f"{m}|{t}|{s}"], res[f"{m}|{t}|{s}|twice"] = r
            sv.write(f, res)


def task_score(task: gt.Task, agents: dict, starts: list, seed: int) -> tuple[float, float]:
    """Success within the normal step limit (the main measure) and within twice the plan's steps,
    as ``new_maps.score`` of the learning rate study. The policies do not change."""
    out, memo = [], {}
    for k, (node, n) in enumerate(starts):
        rng, end = random.Random(1000 * seed + k), 0
        for t in range(1, task.limit + 1):
            if node not in memo:
                memo[node] = agents[node[0]].best(task.envs[node[0]], node[1])
            if not memo[node]:
                break
            node = task.step(node, rng.choice(memo[node]))[1]
            if node in (gt.DONE, gt.FAILED):
                end = t if node == gt.DONE else 0
                break
        out.append((end > 0, 0 < end <= 2 * n))
    done, twice = np.mean(out, 0)
    return round(float(done), 4), round(float(twice), 4)


def per_map(task: gt.Task, agents: dict, starts: list, seed: int) -> list[list[float]]:
    """[success of every map, the same within twice the plan's steps]. ``starts``: those of
    ``grid_task.saved_starts``."""
    by: dict = {}
    for k, s, n in starts:
        by.setdefault(k, []).append((task.enter(k, s), n))
    return [list(x) for x in zip(*(task_score(task, agents, by[k], seed) for k in sorted(by)),
                                 strict=True)]


def _per_map(j: tuple) -> tuple[tuple, list[list[float]]]:
    """``grid_task._job`` with the success of every map by itself."""
    method, name, t, mode, seed = j
    agents = gt._agents(method, mode, name, seed)  # noqa: SLF001
    return j, per_map(gt.Task(name, t), agents, gt.STARTS[t], seed)


def by_map(name: str, x: np.ndarray) -> np.ndarray:
    """[run, start] -> [run, map]: the 96 starts of a fresh set lie on 32 maps, three in a row on
    each. In Dungeon World's large room the three pairs of enemy types share the seeds, so starts i,
    i + 32 and i + 64 have the enemies in the same cells. Means stay as they are; ``both`` then
    resamples the 32 maps and not the starts, which are not independent."""
    if x.shape[1] != 96 or not name.endswith("fresh"):
        return x
    return x.reshape(len(x), 3, 32).mean(1) if name == "large room fresh" else x.reshape(
        len(x), 32, 3).mean(2)


def whole(res: dict, ids: dict, names: list[str], dom: str) -> list[np.ndarray]:
    """For every size of the domain [run, map] success, mean over the seeds. ``names``: the five
    runs' names in ``ids``; a run that is not there solves nothing. A set of one map is a map of
    its size (Taxi, Box World)."""
    sizes: dict = {}
    for t in TESTS[dom]:
        mark = "" if dom in se.OPS else MARK  # one measure in Taxi and Box World
        got = [np.mean([np.atleast_1d(res[f"{ids[n]}|{t}|{s}{mark}"]) for s in gr.SEEDS], 0)
               if n in ids else None for n in names]
        maps = max((len(g) for g in got if g is not None), default=1)
        one = by_map(t, np.array([np.zeros(maps) if g is None else g for g in got]))
        key = t.rsplit({"taxi": "_", "boxworld": " "}[dom], 1)[0] if dom in se.OPS else t
        sizes.setdefault(key, []).append(one)
    return [np.concatenate(x, 1) for x in sizes.values()]


def middle(sizes: list[np.ndarray]) -> float:
    return float(np.mean([x.mean() for x in sizes]))


def both(diffs: list[list[np.ndarray]]) -> tuple[float, float, float]:
    """Mean over domains of the mean over sizes, and its 95% interval from resampling the runs of
    every domain and the maps of every size together."""
    rng, draws = np.random.default_rng(0), []
    for sizes in diffs:
        n = len(sizes[0])
        runs = rng.integers(0, n, (4000, n))
        some = []
        for x in sizes:
            maps = rng.integers(0, x.shape[1], (4000, x.shape[1]))
            some.append(np.array([x[r][:, m].mean() for r, m in zip(runs, maps, strict=True)]))
        draws.append(np.mean(some, 0))
    lo, hi = np.percentile(np.mean(draws, 0), [2.5, 97.5])
    return float(np.mean([middle(x) for x in diffs])), float(lo), float(hi)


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
    task: dict = {"feedback": [], "none": [], "first": []}
    print("| Domain | Round 1 | 12, no feedback | 12, feedback |\n|---|---|---|---|")
    for dom in OPS:
        f = HOME / "test" / f"{dom}.json"
        if not f.exists():
            print(f"| {dom} | not run |")
            continue
        res, ids = sv.read(f), sv.read(f.with_name(f"{dom}_picks.json"))
        for side, w in task.items():
            w.append(whole(res, ids, [f"{side}_{n}" for n in range(5)], dom))
        print(f"| {dom} | " + " | ".join(f"{middle(task[s][-1]):.3f}"
                                         for s in ("first", "none", "feedback")) + " |")
    print("\nMain measure, whole task on fresh maps (intervals from resampling runs and maps):")
    for a, b in (("feedback", "none"), ("none", "first"), ("feedback", "first")):
        print(f"  {a} minus {b}:", "{:+.3f} [{:+.3f}, {:+.3f}]".format(*both(
            [[x - y for x, y in zip(u, v, strict=True)]
             for u, v in zip(task[a], task[b], strict=True)])))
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
                v = [float(np.mean([val[f"{n}|{op}|{sv.cid(h)}"]["done"] if works(h) else 0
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


def rounds(figure: str = "") -> None:
    """Every round with feedback: its 4 candidates, and the pick from all rounds so far."""
    rs = range(1, LAST + 1)
    rows: dict = {}
    for dom in OPS:
        val = shares("more", dom)
        for op in OPS[dom]:
            hs = [history("more", dom, op, n) for n in range(5)]

            def v(n: int, h: dict) -> float:
                return val[f"{n}|{op}|{sv.cid(h)}"]["done"] if works(h) else 0.  # noqa: B023
            for r in rs:
                now = [[h for h in x if h["round"] == r] for x in hs]
                far = [[h for h in x if h["round"] <= r] for x in hs]
                for what, y in (
                        ("mean of the round", [np.mean([v(n, h) for h in x])
                                               for n, x in enumerate(now)]),
                        ("best of the round", [max(v(n, h) for h in x)
                                               for n, x in enumerate(now)]),
                        ("best so far", [max(v(n, h) for h in x) for n, x in enumerate(far)]),
                        ("unsafe share of the round", [np.mean(
                            [h["result"]["uncovered_share"] for h in x if works(h)] or [1])
                            for x in now]),
                        ("smallest unsafe share so far", [min(
                            [h["result"]["uncovered_share"] for h in x if works(h)] or [1])
                            for x in far]),
                        ("runs with a safe one so far", [float(any(
                            works(h) and h["result"]["unsafe"] == 0 for h in x)) for x in far])):
                    rows.setdefault(what, {}).setdefault((dom, op), []).append(
                        [float(z) for z in y])
        f = HOME / "test_more" / f"{dom}.json"
        if f.exists():
            res, ids = sv.read(f), sv.read(f.with_name(f"{dom}_picks.json"))
            rows.setdefault("whole task, fresh maps, pick so far", {})[dom, ""] = [
                np.mean([x.mean(1) for x in whole(
                    res, ids, [f"upto{r}_{n}" for n in range(5)], dom)], 0).tolist() for r in rs]
    for what, by in rows.items():
        print(f"\n| {what} | " + " | ".join(map(str, rs)) + " |\n|" + "---|" * (LAST + 1))
        for k, x in by.items():
            print(f"| {' '.join(k)} | " + " | ".join(f"{np.mean(y):.2f}" for y in x) + " |")
        print("| mean | " + " | ".join(
            f"{np.mean([x[r - 1] for x in by.values()]):.3f}" for r in rs) + " |")
        for a, b in ((3, 1), (6, 1), (6, 3)):
            print(f"round {a} minus {b}: " + "{:+.3f} [{:+.3f}, {:+.3f}]".format(*interval(
                [[p - q for p, q in zip(x[a - 1], x[b - 1], strict=True)] for x in by.values()])))
    if figure:
        draw(rows, figure)


def draw(rows: dict, figure: str) -> None:
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt

    mpl.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, len(OPS) // 2 + 1, figsize=(7.2, 3.6), sharex=True, sharey=True)
    title = {"goldminer": "Gold Miner", "craftworld": "CraftWorld", "minigrid": "MiniGrid",
             "dungeon": "Dungeon World", "office": "Office", "taxi": "Taxi",
             "boxworld": "Box World", "taxifuel": "Taxi with fuel"}
    whole = rows.get("whole task, fresh maps, pick so far", {})
    rs = range(1, LAST + 1)
    for ax, dom in zip(axes.flat, [*OPS, ""], strict=False):
        for what, color, label in (
                ("mean of the round", "#8a8a8a", "4 candidates of the round, mean"),
                ("best of the round", "#2a6fbb", "4 candidates of the round, best")):
            x = [y for (d, _), y in rows[what].items() if dom in ("", d)]
            ax.plot(rs, np.mean(x, (0, 2)), "o-", ms=3, lw=1.3, color=color, label=label)
        x = [y for (d, _), y in whole.items() if dom in ("", d)]
        if x:
            ax.plot(rs, np.mean(x, (0, 2)), "s-", ms=3, lw=1.6, color="#c8511b",
                    label="whole task, larger maps, pick so far")
        ax.set_title(title.get(dom, "Mean"), fontsize=8)
        ax.set_ylim(0, 1.04)
        ax.set_xticks(rs)
    fig.supxlabel("round", fontsize=8)
    fig.supylabel("success", fontsize=8)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper center", ncol=3,
               frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(figure, dpi=250)


def main(argv: list[str]) -> int:
    global MARK
    if not gr.SAMPLED:
        raise SystemExit("set GRID_SAMPLED=1")
    if argv[0] == "run":
        run(int(argv[1]) if len(argv) > 1 else 6)
    elif argv[0] == "more":
        more(int(argv[1]) if len(argv) > 1 else 6)
    elif argv[0] == "table":
        MARK = "|twice" if "twice" in argv else ""
        table()
    elif argv[0] == "rounds":
        rounds(*argv[1:])
    else:
        {"validate": validate, "test": test, "fix": fix}[argv[0]](
            argv[1], int(argv[2]) if len(argv) > 2 else 4, *argv[3:])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
