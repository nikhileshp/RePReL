"""Sample efficiency, the final test (results/studies/sample_efficiency/PLAN.md): the candidates
that the validation maps picked for Fixed and Staged, on the whole task on larger maps, zero-shot.
No LLM call and no choice by the test maps.

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=1
    python -m reprel.rddl.sample_test test DOMAIN [jobs]
    python -m reprel.rddl.sample_test table

``test/<domain>.json``: "<method>_<budget>k_run<n>|<set>|<seed>" -> the success on every map
(normal step limit), and with "|twice" at the end within twice the plan's steps (FINAL_TEST.md).
Other methods add their own keys to the same file.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import pickle
import sys
from pathlib import Path

from . import grid_domains as gd
from . import grid_methods as gm
from . import grid_run as gr
from . import grid_task as gt
from . import same_no_feedback as nf
from . import same_prompt as sp
from . import same_validate as sv
from . import sample_efficiency as se
from . import sample_llm as sl
from . import sample_stages as ss

HOME = se.OUT / "test"
METHODS = ("fixed", "staged")
DATA: dict = {}


def name_of(method: str, budget: int, run: int) -> str:
    return f"{method}_{budget // 1000}k_run{run}"


def picked(method: str, dom: str, budget: int, run: int) -> dict[str, str]:
    """Operator -> the candidate, such as "r3c1", that was picked on the validation maps."""
    out = se.OUT / "llm_stages" / f"{budget // 1000}k" if method == "staged" else sl.out_dir(
        budget, False)
    got = json.loads((out / "validation" / f"{dom}_run{run}.json").read_text())
    return {op: o["picked"] for op, o in got["operators"].items()}


def candidate(method: str, dom: str, op: str, budget: int, run: int, cid: str) -> dict:
    d = ss.home(dom, budget, run) / f"stage{ss.STAGES}" / op if method == "staged" else (
        sl.out_dir(budget, False) / dom / op / sl.VERSION / f"run{run}")
    r, _, c = cid[1:].partition("c")
    f: Path = d / f"r{r}" / f"answer_{dom}_{op}.json"
    return json.loads(f.read_text())["candidates"][int(c)]


def training(method: str, dom: str, op: str, budget: int, run: int) -> gm.Train:
    t = pickle.loads((ss.home(dom, budget, run) / f"{op}.pkl").read_bytes()  # noqa: S301
                     ) if method == "staged" else se.saved(dom, op, budget, run)
    t.env.dom = gd.grid(dom)
    return t


def _values(j: tuple) -> tuple:
    """The abstract Q-values of one pick from the data of its own run."""
    method, dom, budget, run, op, cand = j
    v = gr.Values(training(method, dom, op, budget, run), sp.gp.candidate_code(cand))
    return name_of(method, budget, run), op, cand, {k: x for k, x in vars(v).items() if k != "code"}


def test(dom: str, jobs: int) -> None:
    sp.use(sl.VERSION)
    f = HOME / f"{dom}.json"
    res = sv.read(f)
    gt.STARTS = {t: gt.saved_starts(dom, t) for t in nf.TESTS[dom]}
    gt.VALUES = {}
    runs = [(m, dom, b, n) for m in METHODS for b in se.BUDGETS for n in range(se.RUNS)]
    todo = [(name_of(m, b, n), dom, t, "zero", s) for s in gr.SEEDS for t in nf.TESTS[dom]
            for m, _, b, n in runs if f"{name_of(m, b, n)}|{t}|{s}" not in res]
    open_ = {j[0] for j in todo}
    cands = [(*r, op, candidate(r[0], dom, op, r[2], r[3], cid)) for r in runs
             if name_of(r[0], *r[2:]) in open_ for op, cid in picked(*r).items()]
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for name, op, cand, x in pool.imap_unordered(_values, cands):
            gt.VALUES[name, op] = v = gr.Values.__new__(gr.Values)
            vars(v).update(x, code=sp.gp.candidate_code(cand))
    print(dom, len(todo), "jobs", flush=True)
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for (m, _, t, _, s), r in pool.imap_unordered(nf._per_map, todo):  # noqa: SLF001
            res[f"{m}|{t}|{s}"], res[f"{m}|{t}|{s}|twice"] = r
            sv.write(f, res)


# ------------------------------------------------------------------ the table
def success(dom: str, method: str, budget: int) -> list:
    """For every size of the domain [run, map] success, mean over the seeds."""
    names = [name_of(method, budget, n) for n in range(se.RUNS)]
    return nf.whole(sv.read(HOME / f"{dom}.json"), {n: n for n in names}, names, dom)


def minus(a: list, b: list) -> list:
    return [x - y for x, y in zip(a, b, strict=True)]


def table() -> None:
    show = lambda d: "{:+.3f} [{:+.3f}, {:+.3f}]".format(*nf.both(d))  # noqa: E731
    got = {(d, m, b): success(d, m, b) for d in se.NAMES for m in METHODS for b in se.BUDGETS}
    print("Whole task, zero-shot, larger maps, mean of 5 runs. Intervals resample runs and maps.\n")
    print("| Domain | Steps | Fixed | Staged | Staged minus Fixed |\n|---|---|---|---|---|")
    for d in se.NAMES:
        for b in se.BUDGETS:
            x, y = got[d, "fixed", b], got[d, "staged", b]
            print(f"| {d} | {b // 1000}k | {nf.middle(x):.3f} | {nf.middle(y):.3f} | "
                  f"{show([minus(y, x)])} |")
    gain = lambda bs: show([minus(got[d, "staged", b], got[d, "fixed", b])  # noqa: E731
                            for d in se.NAMES for b in bs])
    print("\nBar 1, Fixed at 1M minus Fixed at 3M (at least -.05 in both domains):")
    for d in se.NAMES:
        print(f"  {d}:", show([minus(got[d, "fixed", 1_000_000], got[d, "fixed", 3_000_000])]))
    print("Bar 3, Staged minus Fixed, mean of the domains:")
    print("  mean of 100k and 300k (at least +.10):", gain((100_000, 300_000)))
    print("  3M (at least -.05):", gain((3_000_000,)))


def main(argv: list[str]) -> int:
    if not gr.SAMPLED:
        raise SystemExit("set GRID_SAMPLED=1")
    if argv[0] == "table":
        table()
    else:
        test(argv[1], int(argv[2]) if len(argv) > 2 else 4)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
