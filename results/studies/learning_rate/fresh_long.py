"""The learning curves on the final test maps (PLAN.md, seventh addendum). No LLM call.

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 PYTHONPATH=. OMP_NUM_THREADS=1 BOXWORLD_NEW=1
    python results/studies/learning_rate/fresh_long.py run DOMAIN METHOD START [jobs] [steps]
    python results/studies/learning_rate/fresh_long.py check          # an old curve, 50,000 steps
    python results/studies/learning_rate/fresh_long.py still DOMAIN   # rate 0: a constant score
    python results/studies/learning_rate/fresh_long.py table [twice]

METHOD: llm ("through", picks not filtered for loops), llm-around and llm-both (loop-free by "plan
starts": PLAN.md, eleventh addendum; a run without a pick has no curve, ``table`` counts it as 0),
llm-checked (the runs that ../learning_check changes, table: its check.py row),
d2l, d2l-around, d2l-slack and d2l-slack-around (greedy, ``d2l_around.py``), or ground (no
abstraction, START scratch). Steps: 1M (default) or 5M; 5M goes on from the saved states. In the
grid domains the 32 maps of a set are 4 groups of 8, by their seeds, and "10x10 fresh#2" is the
third group; the seed of the learner is the number of the group. In Box World every map is learned
alone, with the seed (number of the map) modulo 4.
"""

from __future__ import annotations

import ctypes
import gc
import json
import logging
import multiprocessing as mp
import random
import re
import shutil
import sys

import long_table as lt
import longer
import new_maps as nm
import numpy as np

from reprel.rddl import grid_domains as gd
from reprel.rddl import grid_task as gt
from reprel.rddl import same_exact as se
from reprel.rddl import same_no_feedback as nf

GROUPS, SIZE = 4, 8
NAMES = {"d2l-slack": "D2L with slack, greedy (through)",
         "d2l-slack-around": "D2L with slack, greedy (around)"}
RATE = {"low": "0.01", "scratch": "0.1/250", "warm": "0.5/50"}
STEPS = {"1M": longer.LONG, "5M": longer.MORE, "50k": longer.OLD, "time": (0, 50_000, 100_000)}


def groups(dom: str, name: str) -> list[int]:
    """The group of every map of a set, by its seed (600 to 631; the "new" sets have one group)."""
    keys: dict = {}  # the maps in the order of ``grid_task.Task``
    for i in (gd.gm_resets(name) if dom == "goldminer"
              else gd.grid(dom).instances(gt.OPS[dom][0], name)):
        keys.setdefault(re.match(r".*_s\d+", i.key).group())
    seeds = [int(k.rsplit("_s", 1)[1]) for k in keys]
    return [(s - min(seeds)) // SIZE for s in seeds]


def grid(dom: str, name: str, g: int) -> tuple[gt.Task, list]:
    """The task on the maps of one group, and its starts."""
    task = gt.Task(dom, name)
    keep = [k for k, x in enumerate(groups(dom, name)) if x == g]
    if not keep or (len(keep) % SIZE and name != "12x9"):
        raise RuntimeError(f"{dom} {name} group {g} has {len(keep)} maps")
    task.sims, task.layouts = ([x[k] for k in keep] for x in (task.sims, task.layouts))
    gc.collect()  # on the large Office maps the other groups take 3 GB
    ctypes.CDLL("libc.so.6").malloc_trim(0)
    return task, [(keep.index(k), s, n) for k, s, n in gt.saved_starts(dom, name) if k in keep]


def units(dom: str) -> list[tuple[str, int]]:
    """(maps, seed)."""
    if dom in nm.EXACT:
        return [(t, int(t.rsplit(" ", 1)[1]) % GROUPS) for t in nf.TESTS[dom]]
    return [(f"{t}#{g}", g) for t in nf.TESTS[dom] for g in range(GROUPS)]


def _job(j: tuple) -> tuple:
    (dom, pick, maps, rate, start, seed), steps, part = j
    nm.wait_for_memory()
    agents = {op: nm.base.Rate(v, rate, start) for op, v in nm.PICKS[pick].items()}
    if dom in nm.EXACT:
        task = nm.base.WORLD[maps][0]
        world = longer.Exact(task)

        def success() -> float:
            return se.success(task, agents, random.Random(seed))
    else:
        name, _, g = maps.partition("#")
        task, saved = grid(dom, name, int(g))
        starts = [(task.enter(k, s), n) for k, s, n in saved]
        world = longer.Grid(task)  # after the starts, which it keeps

        def success() -> list[float]:
            for ((op, m), _), (_, s, _) in zip(starts, saved, strict=True):
                if task.envs[op].members[m][1] != s:
                    raise RuntimeError("the scoring does not begin in the saved starts")
            return nm.score(task, agents, starts, (seed,))[gt.DONE]
    f = nm._state(part, j[0])  # noqa: SLF001
    old = nm._state(part.replace("fresh5M_", "fresh_"), j[0])  # noqa: SLF001
    if not f.exists() and old.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(old, f)
    curve = longer.learn(world, agents, success, seed, steps, f)
    zero = None
    if start in ("low", "warm"):
        # The first checkpoint must be the score of the training values in which an unseen pair has
        # the mean value, as in learning ("warm"). The zero-shot rule ("zero") cannot use such a
        # pair, so its score can differ (PLAN.md, ninth addendum).
        # D2L with slack also has a zero-shot policy of its own, which is scored elsewhere.
        zero = []
        for mode in ("warm", "zero"):
            tables = {op: gt.Table(v, mode) for op, v in nm.PICKS[pick].items()}
            if dom in nm.EXACT:
                zero.append(se.success(task, tables, random.Random(seed)))
            else:
                task, saved = grid(dom, name, int(g))
                zero.append(nm.score(task, tables, [(task.enter(k, s), n) for k, s, n in saved],
                                     (seed,))[gt.DONE])
    return j[0], curve, zero


def _pool(dom: str, f: object, todo: list, jobs: int) -> None:
    if dom in nm.EXACT:
        nm.wait_for_memory()
        nm.base.world(dom, todo[0][0][2])
    res = json.loads(f.read_text())
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for k, r, zero in pool.imap_unordered(_job, todo):
            res["|".join(map(str, k[1:]))] = r
            if zero is not None:
                print("ZERO", "same" if zero[0] == r[0] else "DIFFERENT", *k, r[0],
                      "strict", zero[1], flush=True)
            new = f.with_suffix(".new")
            new.write_text(json.dumps(res))
            new.replace(f)
            print(*k, r[0], r[-1], flush=True)


def load_main(dom: str, version: str) -> None:
    """The loop-free picks of "around", or of both distances (``../both_distances``)."""
    import loop_free as lf  # sets the version for the whole process

    folder = lf.OUT
    if version == "both":
        sys.path.insert(0, str(nm.HOME.parent / "both_distances"))
        import both

        folder = both.HERE / dom
        both.use(dom)
    if version == "checked":  # only the runs that ``../learning_check`` changes
        folder = nm.HOME.parent / "learning_check" / "picks"
    lf.use("around" if version == "checked" else version, dom)
    nm.sd.candidates = lambda _: {}
    nm.setup(dom)
    p = json.loads((folder / f"picks_{dom}_{version}_plans.json").read_text())["picks"]
    for n, pick in p.items():
        if not all(pick.values()):  # no loop-free candidate: the run failed, its curve is 0
            continue
        hs = {op: {lf.sv.cid(h): h for h in lf.history(dom, op, int(n))} for op in pick}
        nm.PICKS[f"llm{n}:" + ",".join(pick.values())] = {
            op: nm.values(dom, op, "llm", hs[op][c]) for op, c in pick.items()}


def run(dom: str, method: str, start: str, jobs: int, steps: str, only: int | None = None
        ) -> None:
    if method == "ground":
        (se if dom in nm.EXACT else nm.sr).use(nm.base.V)
        make = gt.Ground if dom in nm.EXACT else longer.Ground
        nm.PICKS["ground"] = {op: make() for op in nf.OPS[dom]}
    else:
        if method in ("llm-around", "llm-both", "llm-checked"):
            load_main(dom, method.removeprefix("llm-"))
        elif method in ("d2l-around", "d2l-slack-around", "d2l-slack") or (
                method, dom) == ("d2l", "office"):
            import d2l_around  # sets the version for the whole process

            d2l_around.load(dom, method)
        else:
            nm.load(dom, final=True, rules=(nm.LONG_RULES[method],))
    rate = "1" if method == "ground" else RATE[start]
    part = {"1M": "fresh", "5M": "fresh5M"}.get(steps, f"fresh_{steps}") + f"_{method}"
    f = nm.HOME / part / f"{dom}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    if not f.exists():
        f.write_text(json.dumps({"steps": list(STEPS[steps])}))
    res = json.loads(f.read_text())
    todo = [((dom, p, t, rate, start, s), STEPS[steps], part) for t, s in units(dom)
            for p in nm.PICKS if f"{p}|{t}|{rate}|{start}|{s}" not in res][:only]
    print(dom, part, start, len(todo), "jobs", flush=True)
    if dom not in nm.EXACT:
        _pool(dom, f, todo, jobs)
        return
    for t in dict.fromkeys(j[0][2] for j in todo):  # one model at a time in the memory
        p = mp.get_context("fork").Process(target=_pool, args=(
            dom, f, [j for j in todo if j[0][2] == t], jobs))
        p.start()
        p.join()
        if p.exitcode:
            raise SystemExit(f"{dom} {t} failed")


def check() -> None:
    """This code gives the saved curve on an old set, whose 8 maps are one group. The scores of
    ``long_llm`` are right up to 50,000 steps only (PLAN.md)."""
    dom, t = "craftworld", "10x10 new"
    nm.load(dom, final=True, rules=("held",))
    old = json.loads((nm.HOME / "long_llm" / f"{dom}.json").read_text())
    p = next(iter(nm.PICKS))
    k = (dom, p, f"{t}#0", "0.01", "low", 0)
    nm._state("fresh_check", k).unlink(missing_ok=True)  # noqa: SLF001
    got = _job((k, longer.LONG[:7], "fresh_check"))[1]
    print("CHECK", got[:5] == old[f"{p}|{t}|0.01|low|0"][:5], got)


def still(dom: str) -> None:
    """With rate 0 every checkpoint must have the first score, also past several rounds of
    forgetting and after a stop (old maps)."""
    nm.load(dom, final=True, rules=("held",))
    for pick in list(nm.PICKS)[:2]:
        old = f"{nm.TESTS[dom][0]}#0" if dom != "office" else "12x9#0"  # Office: validation maps
        k = (dom, pick, old, "0", "low", 0)
        nm._state("fresh_still", k).unlink(missing_ok=True)  # noqa: SLF001
        steps = (0, 50_000, 75_000, 100_000, 125_000)
        with mp.get_context("fork").Pool(1) as pool:  # a new process each time
            pool.apply(_job, ((k, steps[:3], "fresh_still"),))
        with mp.get_context("fork").Pool(1) as pool:
            _, curve, zero = pool.apply(_job, ((k, steps, "fresh_still"),))
        print("STILL", dom, pick, all(x == zero[0] for x in curve), zero, curve, flush=True)


def table(twice: bool) -> None:
    """Mean over the groups or maps of a size and the runs, then over the sizes."""
    for steps in ("fresh", "fresh5M"):
        for method in ("llm-both", "llm-around", "llm", "ground", "d2l-around", "d2l",
                       "d2l-slack-around", "d2l-slack"):
            for start in RATE:
                rows = []
                for dom in lt.DOMAINS:
                    f = nm.HOME / f"{steps}_{method}" / f"{dom}.json"
                    res = json.loads(f.read_text()) if f.exists() else {"steps": []}
                    by: dict = {}
                    for k, v in res.items():
                        if k != "steps" and k.split("|")[3] == start:
                            size = re.split(r"#| fresh", k.split("|")[1])[0]
                            by.setdefault(size, []).append(
                                [x[int(twice)] if isinstance(x, list) else x for x in v])
                    if by:
                        runs = {k.split(":")[0] for k in res if k != "steps"}
                        part = len(runs) / 5 if method in ("llm-around", "llm-both") else 1
                        x = np.concatenate([np.array(v) for v in by.values()])
                        rows.append((dom, res["steps"], x, part * np.mean(
                            [np.mean(v, 0) for v in by.values()], 0)))
                if rows:
                    print(f"\n{steps} {NAMES.get(method, method)} {start}\n\n| domain | curves | "
                          + " | ".join(f"{s // 1000}k" for s in rows[0][1])
                          + " | fell | low at end |\n" + "|---" * (len(rows[0][1]) + 4) + "|")
                for dom, _, x, m in rows:
                    print(f"| {dom} | {len(x)} | " + " | ".join(f"{y:.2f}" for y in m)
                          + f" | {lt.fell(x)} | {(x[:, -1] < lt.LOW).sum()} |")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cmd, *a = sys.argv[1:]
    if cmd == "run":
        d, m, s, n, k = (*a, *("", "llm", "low", "4", "1M")[len(a):])
        run(d, m, s, int(n), k)
    elif cmd == "check":
        check()
    elif cmd == "still":
        still(a[0])
    else:
        table("twice" in a)
