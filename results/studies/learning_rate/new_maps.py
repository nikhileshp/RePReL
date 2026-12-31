"""The addendum of PLAN.md: the choice on validation maps, the validation pick with the normal step
limit, and the final test on new maps. No LLM call.

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 PYTHONPATH=. OMP_NUM_THREADS=1 BOXWORLD_NEW=1
    python results/studies/learning_rate/new_maps.py choose DOMAIN [jobs]
    python results/studies/learning_rate/new_maps.py picks DOMAIN [jobs]
    python results/studies/learning_rate/new_maps.py final DOMAIN SETTING [jobs]
    python results/studies/learning_rate/new_maps.py long DOMAIN SETTING METHOD STARTS [jobs]
    python results/studies/learning_rate/new_maps.py more DOMAIN SETTING METHOD STARTS JOBS SEEDS
    python results/studies/learning_rate/new_maps.py rates DOMAIN METHOD [jobs]
    python results/studies/learning_rate/new_maps.py slack DOMAIN [jobs]
    python results/studies/learning_rate/new_maps.py check DOMAIN SETTING [jobs]
    python results/studies/learning_rate/new_maps.py starts DOMAIN [jobs]

``starts`` (third addendum): more rates and the start ``low``, on the validation maps.

``long`` (fourth addendum) has the validation picks of METHOD, llm, d2l or d2l-slack, and
saves after every checkpoint of ``longer.LONG``; the same command continues interrupted jobs. STARTS
is "low", "low,scratch" and so on. Its step 0 is the greedy policy of the starting
values. D2L with slack has a zero-shot policy of its own, the transitions it calls good, which
``slack`` scores (its validation pick and "paper").

``more`` (fifth addendum) goes on from there to ``longer.MORE``. ``rates`` compares shrinking rates
on validation maps as large as the test maps, ``RATE_MAPS``.

Every success is a pair [normal limit, twice the plan's steps]; in Taxi and Box World one number,
the normal limit.
"""

from __future__ import annotations

import fcntl
import json
import logging
import multiprocessing as mp
import random
import re
import shutil
import sys
import time
from pathlib import Path

import longer
import numpy as np
import run as base

from reprel.rddl import grid_domains as gd
from reprel.rddl import grid_run as gr
from reprel.rddl import grid_task as gt
from reprel.rddl import prompt_larger as pl
from reprel.rddl import same_d2l_slack as ss
from reprel.rddl import same_exact as se
from reprel.rddl import same_prompt as sp
from reprel.rddl import same_run as sr
from reprel.rddl import same_validate as sv
from reprel.rddl import same_validate_d2l as sd
from reprel.rddl import same_validate_exact as sx

HOME, EXACT = base.HOME, base.EXACT
VALIDATION = {**sv.VALIDATION, **sx.SET}
TESTS = {**sv.TESTS, **sd.EXACT_TESTS}
LLM_ONLY = True  # D2L is selected again with its paper's slack; its final test waits for that
RATES = ("0.5/50", "1/1", "0.1", "0.1/250", "0.1/50", "0.1/10", "0.01", "0.001")
LONG_RULES = {"llm": "held", "d2l": "d2l-held"}  # method -> its validation picks
RATE_MAPS = {"craftworld": ("10x10 rates new", "12x12 rates new", "14x14 rates new"),
             "minigrid": ("14x14 rates new", "18x18 rates new"),
             "goldminer": ("8x8 rates new", "10x10 rates new")}
LOW_RATES = [("0.01", "low"), ("0.01/1000", "low"), ("0.01/10000", "low")]
RATE_CASES = {"d2l": LOW_RATES, "llm": LOW_RATES + [
    ("0.1/250", "scratch"), ("0.1/1000", "scratch"), ("0.1/10000", "scratch")]}
PICKS: dict = {}  # name -> operator -> training values
CASES: dict = {}  # operator -> (environment, starts, step limit)
TRAIN: dict = {}


def score(task: gt.Task, agents: dict, starts: list, seeds: tuple) -> dict:
    """``grid_task.score`` with both limits. The policy does not change during a call."""
    out, memo = [], {}
    for seed in seeds:
        for k, (node, n) in enumerate(starts):
            rng, end = random.Random(1000 * seed + k), 0
            for t in range(1, max(task.limit, 2 * n) + 1):
                if node not in memo:
                    memo[node] = agents[node[0]].best(task.envs[node[0]], node[1])
                if not memo[node]:
                    break
                node = task.step(node, rng.choice(memo[node]))[1]
                if node in (gt.DONE, gt.FAILED):
                    end = t if node == gt.DONE else 0
                    break
            out.append((0 < end <= task.limit, 0 < end <= 2 * n))
    return {gt.DONE: [round(float(x), 4) for x in np.mean(out, 0)]}


def _job(j: tuple) -> tuple:
    dom, name, maps, setting, start, seed = j
    vs = PICKS[name]
    if start == "zero":
        agents = {op: gt.Table(v, "zero") for op, v in vs.items()}
    else:
        agents = {op: base.Rate(v, setting, start) for op, v in vs.items()}
    task, starts = base.WORLD[maps]
    if dom in EXACT:
        return j, (se.success(task, agents, random.Random(seed)) if start == "zero"
                   else se.learn(task, agents, seed))
    gt.score = score
    task = base._task(dom, maps)  # noqa: SLF001
    starts = [(task.enter(k, s), n) for k, s, n in starts]
    return j, (score(task, agents, starts, (seed,))[gt.DONE] if start == "zero"
               else gt.learn(task, agents, starts, seed))


def _state(part: str, j: tuple) -> Path:
    return Path("temp/few_shot_state") / part / (re.sub(r"[^\w.,-]+", "_", "_".join(map(str, j)))
                                                 + ".pkl")


def wait_for_memory(gb: float = 14) -> None:
    """Other programs on this machine grow: jobs start one after the other, and only when ``gb`` GB
    are available."""
    lock = Path("temp/start.lock")
    lock.parent.mkdir(exist_ok=True)
    with lock.open("w") as h:
        fcntl.flock(h, fcntl.LOCK_EX)
        while True:
            info = dict(x.split(":") for x in Path("/proc/meminfo").read_text().splitlines())
            free = int(info["MemAvailable"].split()[0]) / 2**20
            if free > gb:
                break
            time.sleep(20)
        time.sleep(8 if free < 3 * gb else 0)  # the job before gets its memory first


def _long(j: tuple) -> tuple:
    wait_for_memory()
    (dom, name, maps, setting, start, seed), steps, part = j
    agents = {op: base.Rate(v, setting, start) for op, v in PICKS[name].items()}
    task, starts = base.WORLD[maps]
    if dom in EXACT:
        world = longer.Exact(task)

        def success() -> float:
            return se.success(task, agents, random.Random(seed))
    else:
        task = base._task(dom, maps)  # noqa: SLF001
        starts = [(task.enter(k, s), n) for k, s, n in starts]
        world = longer.Grid(task)  # after the starts, which it keeps

        def success() -> list[float]:
            return score(task, agents, starts, (seed,))[gt.DONE]
    f = _state(part, j[0])
    old = _state(part.replace("more_", "long_"), j[0])
    if not f.exists() and old.exists():  # goes on from the shorter run
        f.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(old, f)
    return j[0], longer.learn(world, agents, success, seed, steps, f)


def run_long(dom: str, part: str, maps: tuple, cases: list, seeds: range, jobs: int,
             steps: tuple[int, ...]) -> dict:
    """``run`` with checkpoints ``steps``. The last saved state of a job stays, for more steps."""
    f = HOME / part / f"{dom}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(f.read_text()) if f.exists() else {"steps": list(steps)}
    if res["steps"] != list(steps):
        raise ValueError(f"{f} has other checkpoints")
    for t in maps:
        base.world(dom, t)
    todo = [((dom, p, t, c, start, s), steps, part) for s in seeds for c, start in cases
            for t in maps for p in PICKS if f"{p}|{t}|{c}|{start}|{s}" not in res]
    print(dom, part, len(PICKS), "different picks,", len(todo), "jobs", flush=True)
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for k, r in pool.imap_unordered(_long, todo):
            res["|".join(map(str, k[1:]))] = r
            new = f.with_suffix(".new")
            new.write_text(json.dumps(res))
            new.replace(f)
            print(*k, r[0], r[-1], flush=True)
    return res


def check_long(dom: str, old: str, cases: list, jobs: int) -> None:
    """Do the first 50,000 steps give the curves saved in ``old``? One seed."""
    res = run_long(dom, f"{old}_check", TESTS[dom], cases, range(1), jobs, longer.OLD)
    was = json.loads((HOME / old / f"{dom}.json").read_text())
    same = [res[k] == was[k] for k in res if k != "steps"]
    print("CHECK", dom, old, sum(same), "of", len(same), "curves equal the saved ones", flush=True)


def run(dom: str, part: str, maps: tuple, cases: list, seeds: range, jobs: int) -> None:
    f = HOME / part / f"{dom}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(f.read_text()) if f.exists() else {}
    for t in maps:
        base.world(dom, t)
    todo = [(dom, p, t, c, start, s) for s in seeds for c, start in cases for t in maps
            for p in PICKS if f"{p}|{t}|{c}|{start}|{s}" not in res]
    print(dom, len(PICKS), "different picks,", len(todo), "jobs", flush=True)
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for (_, *k), r in pool.imap_unordered(_job, todo):
            res["|".join(map(str, k))] = r
            f.write_text(json.dumps(res))
            print(*k, r if k[3] == "zero" else (r[0], r[-1]), flush=True)


# ------------------------------------------------------------------ the validation pick
def setup(dom: str) -> tuple[dict, dict]:
    """(run -> operator -> working LLM candidates, operator -> name -> D2L's selections)."""
    sr.PROPOSALS = "proposals_v3" if dom == "dungeon" else "proposals_v2"
    (se if dom in EXACT else sr).use(base.V)
    ops = list(se.OPS[dom]) if dom in EXACT else gt.OPS[dom]
    TRAIN.update({op: sd.training(dom, op) for op in ops})
    try:
        d2l = sd.candidates(dom)
    except FileNotFoundError as e:  # the new Office: D2L has not been selected there yet
        print("no D2L selection for", dom, "-", e.filename, flush=True)
        d2l = {}
    return sr.llm_runs(dom, ops, base.V, {}), d2l


def values(dom: str, op: str, kind: str, c: dict) -> gr.Values:
    if kind == "d2l":
        code = sr.d2l_code(TRAIN[op], base.V, c["features"])
    else:
        code = se.llm_code(dom, c["cand"]) if dom in EXACT else sp.gp.candidate_code(c["cand"])
    return gr.Values(TRAIN[op], code)


def _alone(j: tuple) -> tuple:
    """Share of the operator's starts that end in success, and that stop at an unseen state."""
    dom, kind, n, op, name, c = j
    env, starts, limit = CASES[op]
    t, memo, out = gt.Table(values(dom, op, kind, c), "zero"), {}, []
    for seed in gr.SEEDS:
        for k, m in enumerate(starts):
            rng, how = random.Random(1000 * seed + k), (0, 0)
            for _ in range(limit):
                if m not in memo:
                    memo[m] = t.best(env, m)
                if not memo[m]:
                    how = (0, 1)
                    break
                m = env.outcome(env.rows(m)[rng.choice(memo[m])][1])
                if m < 0:
                    how = (int(m == gd.SUCCESS), 0)
                    break
            out.append(how)
    return kind, n, op, name, [round(float(x), 4) for x in np.mean(out, 0)]


def cases(dom: str) -> None:
    if dom in EXACT:
        task = se.Task(dom, VALIDATION[dom])
        CASES.update({op: (e, [m for m, _ in sx.starts(e)], task.horizon)
                      for op, e in task.env.items()})
        return
    for op in gt.OPS[dom]:
        env = gr.test_env(dom, op, VALIDATION[dom])
        f = sv.HOME / "validation" / f"starts_{dom}_{op}.json"
        CASES[op] = env, [m for m, _ in gr.test_starts(env, f)], gt.HORIZON


def picks(dom: str, jobs: int) -> None:
    llm, d2l = setup(dom)
    cases(dom)
    todo = [(dom, "llm", n, op, sv.cid(h), h) for n, ops in llm.items() for op, hs in ops.items()
            for h in hs]
    todo += [(dom, "d2l", 0, op, k, c) for op, cs in d2l.items() for k, c in cs.items()]
    with mp.get_context("fork").Pool(jobs) as pool:
        got = {(k, n, op, name): r for k, n, op, name, r in pool.imap_unordered(_alone, todo)}
    old = {k: {op: sv.cid(h) for op, h in p.items()} for k, p in (
        sx.picks(dom, base.V) if dom in EXACT else sv.picks(dom)).items()}
    out: dict = {"validation": {"|".join(map(str, k)): r for k, r in sorted(got.items())}}
    for n, ops in llm.items():
        rank = {op: lambda h, op=op, n=n: (
            -round(got["llm", n, op, sv.cid(h)][0], 2), round(got["llm", n, op, sv.cid(h)][1], 2),
            *pl.RULES[""](h["result"])) for op in ops}
        out[f"now_{n}"] = {op: sv.cid(min(hs, key=lambda h: pl.RULES[""](h["result"])))
                           for op, hs in ops.items()}
        out[f"held_{n}"] = {op: sv.cid(min(hs, key=rank[op])) for op, hs in ops.items()}
        out[f"saved_{n}"] = old[f"{'held-all' if dom in EXACT else 'held3'}_{n}"]
    out["d2l"] = {op: "greedy8" for op in d2l}
    out["d2l-held"] = {op: min(cs, key=lambda k, op=op, cs=cs: (
        -round(got["d2l", 0, op, k][0], 2), round(got["d2l", 0, op, k][1], 2),
        cs[k]["uncovered"], k[-1])) for op, cs in d2l.items()}
    out["d2l-saved"] = sd.picks(dom)["held"]
    f = HOME / "picks" / f"{dom}.json"
    f.parent.mkdir(exist_ok=True)
    f.write_text(json.dumps(out, indent=1))
    diff = [(n, op) for n in llm for op in out[f"held_{n}"]
            if out[f"held_{n}"][op] != out[f"saved_{n}"][op]]
    print("PICKS", dom, "LLM differs from the saved pick in", len(diff), "of",
          sum(len(o) for o in llm.values()), diff, "| D2L", out["d2l-held"], "saved",
          out["d2l-saved"], flush=True)


# ------------------------------------------------------------------ the runs
def rate_maps() -> None:
    """Makes ``RATE_MAPS`` known to ``grid_domains``: like the "new" sets, 4 maps with the seeds 800
    to 803. From now on this process must not build a test set."""
    gd.NEW_SEEDS = gd.FRESH_SEEDS = range(800, 804)  # both: else CraftWorld makes 8 maps
    for t in RATE_MAPS["craftworld"]:
        gd.CW_TESTS[t] = gd.CW_TESTS[t.replace("rates ", "")]
    for t, n in zip(RATE_MAPS["minigrid"], (14, 18), strict=True):
        gd.MG_SETS[t] = [(n, 1, 4)]
    for t, n in zip(RATE_MAPS["goldminer"], (8, 10), strict=True):
        gd.GM_SETS[t] = [(n, n, 4)]


def load(dom: str, final: bool, rules: tuple = ("now", "held")) -> None:
    """Fills ``PICKS``; equal picks of one run are scored once, under "run:candidates"."""
    llm, d2l = setup(dom)
    if final:
        p = json.loads((HOME / "picks" / f"{dom}.json").read_text())
    else:
        p = {f"now_{n}": {op: sv.cid(min(hs, key=lambda h: pl.RULES[""](h["result"])))
                          for op, hs in ops.items()} for n, ops in llm.items()}
        p["d2l"] = {op: "greedy8" for op in d2l}
    for k in p:
        rule, _, n = k.partition("_")
        if n and rule in rules:
            name = f"llm{n}:" + ",".join(p[k].values())
            PICKS.setdefault(name, None)
            PICKS[name] = PICKS[name] or {op: values(dom, op, "llm", next(
                h for h in llm[int(n)][op] if sv.cid(h) == c)) for op, c in p[k].items()}
        elif k in rules or (k in ("d2l", "d2l-held") and not (final and LLM_ONLY)):
            name = "d2l:" + ",".join(p[k].values())
            PICKS.setdefault(name, None)
            PICKS[name] = PICKS[name] or {op: values(dom, op, "d2l", d2l[op][c])
                                          for op, c in p[k].items()}


def slack(dom: str) -> dict[str, dict[str, dict]]:
    """Pick -> operator -> selection of D2L with slack; ``setup`` comes first."""
    cs = ss.candidates(dom)
    p = json.loads((ss.HOME / base.V / f"picks_{dom}.json").read_text())
    return {k: {op: cs[op][n] for op, n in zip(cs, p[k].split(","), strict=True)}
            for k in ("held", "paper")}


def load_slack(dom: str) -> None:
    setup(dom)
    names = json.loads((ss.HOME / base.V / f"picks_{dom}.json").read_text())
    PICKS[f"d2l-slack:{names['held']}"] = {
        op: values(dom, op, "d2l", c) for op, c in slack(dom)["held"].items()}


def _slack(j: tuple) -> tuple:
    dom, pick, maps, seed = j
    agents = {op: ss.Agent(ss.Policy(TRAIN[op], c, c["rule"])) for op, c in CASES[pick].items()}
    task, starts = base.WORLD[maps]
    if dom in EXACT:
        return j, se.success(task, agents, random.Random(seed))
    task = base._task(dom, maps)  # noqa: SLF001
    starts = [(task.enter(k, s), n) for k, s, n in starts]
    return j, score(task, agents, starts, (seed,))[gt.DONE]


def slack_zero(dom: str, jobs: int) -> None:
    """The zero-shot success of D2L with slack on the test maps, 5 seeds."""
    setup(dom)
    CASES.update(slack(dom))
    for t in TESTS[dom]:
        base.world(dom, t)
    todo = [(dom, k, t, s) for k in CASES for t in TESTS[dom] for s in range(5)]
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        res = {"|".join(map(str, j[1:])): r for j, r in pool.imap_unordered(_slack, todo)}
    f = HOME / "slack_zero" / f"{dom}.json"
    f.parent.mkdir(exist_ok=True)
    f.write_text(json.dumps(dict(sorted(res.items())), indent=0))
    for k in CASES:
        print("SLACK", dom, k, {t: np.mean([res[f"{k}|{t}|{s}"] for s in range(5)], 0).tolist()
                                for t in TESTS[dom]}, flush=True)


def main(cmd: str, dom: str, *a: str) -> int:
    if cmd == "picks":
        picks(dom, int(a[0]) if a else 4)
    elif cmd == "choose":
        load(dom, final=False)
        run(dom, "choose_validation", (VALIDATION[dom],), [(c, "warm") for c in base.SETTINGS],
            range(3), int(a[0]) if a else 4)
    elif cmd == "final":
        load(dom, final=True)
        c = a[0]
        todo = [("-", "zero"), (c, "warm"), (c, "scratch")] + [("0.1", "warm")] * (c != "0.1")
        run(dom, "final", TESTS[dom], todo, range(5), int(a[1]) if len(a) > 1 else 4)
    elif cmd == "starts":
        load(dom, final=True, rules=("held",))
        run(dom, "starts_validation", (VALIDATION[dom],),
            [(c, x) for c in RATES for x in ("warm", "scratch", "low")], range(3),
            int(a[0]) if a else 4)
    elif cmd == "slack":
        slack_zero(dom, int(a[0]) if a else 4)
    elif cmd == "check":
        load(dom, final=True, rules=("held",))
        check_long(dom, "final", [(a[0], "warm"), (a[0], "scratch")], int(a[1]))
    elif cmd in ("long", "more"):
        c, method, starts, jobs, seeds = (*a, *("", "llm", "low", "4", "5")[len(a):])
        if method == "d2l-slack":
            load_slack(dom)
        else:
            load(dom, final=True, rules=(LONG_RULES[method],))
        run_long(dom, f"{cmd}_{method}", TESTS[dom], [(c, x) for x in starts.split(",")],
                 range(int(seeds)), int(jobs), longer.LONG if cmd == "long" else longer.MORE)
    elif cmd == "rates":
        rate_maps()
        load(dom, final=True, rules=(LONG_RULES[a[0]],))
        run_long(dom, f"rates_{a[0]}", RATE_MAPS[dom], RATE_CASES[a[0]], range(3),
                 int(a[1]) if len(a) > 1 else 4, longer.LONG)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    raise SystemExit(main(*sys.argv[1:]))
