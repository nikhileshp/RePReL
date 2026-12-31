"""Zero-shot success of the fixed picks on the fresh maps, per map (PLAN.md). No LLM call.

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 PYTHONPATH=. OMP_NUM_THREADS=1 BOXWORLD_NEW=1
    python results/studies/fresh_maps/run.py check DOMAIN     # the saved scores of the "new" maps
    python results/studies/fresh_maps/run.py score DOMAIN [jobs]
    python results/studies/fresh_maps/run.py table

Only the five grid domains so far. Results: pick|maps|seed -> for every map [normal limit, twice].
"""

from __future__ import annotations

import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

HOME = Path(__file__).parent
sys.path.insert(0, str(HOME.parent / "learning_rate"))

import new_maps as nm  # noqa: E402

from reprel.rddl import grid_task as gt  # noqa: E402
from reprel.rddl import same_no_feedback as nf  # noqa: E402

GRIDS = ("minigrid", "craftworld", "goldminer", "dungeon", "office")
RULES = ("held", "now", "d2l-held", "d2l")
SEEDS = range(5)


def names(dom: str) -> dict[str, str]:
    """Rule and run -> the name of the pick in ``new_maps.PICKS``."""
    p = json.loads((nm.HOME / "picks" / f"{dom}.json").read_text())
    return {k: ("d2l" if k.startswith("d2l") else f"llm{k[-1]}") + ":" + ",".join(p[k].values())
            for k in p if k.partition("_")[0] in RULES}


def _job(j: tuple) -> tuple:
    dom, pick, maps, per_map = j
    nm.wait_for_memory()
    task, by = gt.Task(dom, maps), {}
    for k, s, n in gt.saved_starts(dom, maps):
        by.setdefault(k if per_map else 0, []).append((task.enter(k, s), n))
    agents = {op: gt.Table(v, "zero") for op, v in nm.PICKS[pick].items()}
    return j, [[nm.score(task, agents, by[k], (s,))[gt.DONE] for k in sorted(by)] for s in SEEDS]


def load(dom: str) -> None:
    nm.load(dom, final=True, rules=RULES)
    if missing := set(names(dom).values()) - set(nm.PICKS):
        raise RuntimeError(f"picks that were not loaded: {missing}")


def check(dom: str) -> None:
    old = json.loads((nm.HOME / "final" / f"{dom}.json").read_text())
    load(dom)
    same = []
    for t in nm.TESTS[dom]:
        for p in nm.PICKS:
            if f"{p}|{t}|-|zero|0" in old:
                got = _job((dom, p, t, False))[1]
                same += [got[s][0] == old[k] for s in SEEDS
                         if (k := f"{p}|{t}|-|zero|{s}") in old]  # old D2L: some seeds
    print("CHECK", dom, sum(same), "of", len(same), "scores equal the saved ones", flush=True)


def score(dom: str, jobs: int) -> None:
    f = HOME / "scores" / f"{dom}.json"
    f.parent.mkdir(exist_ok=True)
    res = json.loads(f.read_text()) if f.exists() else {}
    load(dom)
    todo = [(dom, p, t, True) for t in nf.TESTS[dom] for p in nm.PICKS if f"{p}|{t}|0" not in res]
    print(dom, len(nm.PICKS), "different picks,", len(todo), "jobs", flush=True)
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for (_, p, t, _), r in pool.imap_unordered(_job, todo):
            res |= {f"{p}|{t}|{s}": x for s, x in zip(SEEDS, r, strict=True)}
            f.write_text(json.dumps(res))
            print(p, t, len(r[0]), "maps", np.mean(r, (0, 1)).round(3).tolist(), flush=True)


def table() -> None:
    show = "{:.2f} [{:.2f}, {:.2f}]".format
    runs = {r: [f"{r}_{n}" for n in range(5)] if r in ("held", "now") else [r] for r in RULES}
    for limit, what in enumerate(("normal step limit", "twice the plan's steps")):
        got: dict = {}
        for dom in GRIDS:
            f = HOME / "scores" / f"{dom}.json"
            if f.exists():
                res = {k: np.array(x)[:, limit] for k, x in json.loads(f.read_text()).items()}
                got[dom] = {r: nf.whole(res, names(dom), runs[r], dom) for r in RULES}
        less = {"LLM - D2L, validation picks": ("held", "d2l-held"),
                "LLM, validation pick - rule so far": ("held", "now")}
        print(f"\n{what}\n\n| domain | maps | LLM, validation pick | LLM, rule so far | "
              "D2L, validation pick | D2L, greedy | " + " | ".join(less) + " |\n"
              + "|---" * 8 + "|")

        def row(doms: list[str]) -> str:
            cells = [show(*nf.both([got[d][r] for d in doms])) for r in RULES]  # noqa: B023
            cells += [show(*nf.both([[x - y for x, y in zip(got[d][a], got[d][b], strict=True)]  # noqa: B023
                                     for d in doms])) for a, b in less.values()]  # noqa: B023
            return " | ".join(cells)
        for d in got:
            print(f"| {d} | {sum(x.shape[1] for x in got[d]['held'])} | {row([d])} |")
        print(f"| **mean of {len(got)}** | | {row(list(got))} |")


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    if cmd == "table":
        table()
    elif cmd == "check":
        check(a[0])
    else:
        score(a[0], int(a[1]) if len(a) > 1 else 1)
