"""Five runs of the greedy D2L versions for the final zero-shot figure, each on its own data
(results/studies/d2l_runs/PLAN.md). Run 0 is the saved single selection; runs 1 to 4 are new.

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=1
    python -m reprel.rddl.d2l_runs collect DOMAIN OP RUN     # same acting rules and steps as run 0
    python -m reprel.rddl.d2l_runs select DOMAIN OP RUN [jobs]    # sizes 4 to 8
    python -m reprel.rddl.d2l_runs validate DOMAIN [jobs]    # validation maps, and the picks
    python -m reprel.rddl.d2l_runs test DOMAIN [jobs]        # final maps, once
    python -m reprel.rddl.d2l_runs ties DOMAIN [jobs]        # after the test, not a pick: see below

D2L's greedy has no chance in it, so its runs differ in the data: ``grid_sampled`` with the run's
number as the seed. Selection is that of ``sample_d2l`` (features generated on the run's own data).
Starts, pick rule and measures are those of results/studies/no_feedback/FINAL_TEST.md: per operator
the highest success on the validation maps within the normal step limit, then fewer unseen states,
then the fewest failing training states, then the smaller size.

With SAME_VERSION=around the distances go around obstacles, and everything is kept in ``around/``:
the same data, runs 0 to 4 all selected here, and no final test before the paper's main distance is
fixed (PLAN.md).

A size with slack is a candidate twice, without and with ("+q") the fallback to the highest mean
Q-value where no known step is good. When the two tie on the validation maps, the rule's last step
takes the one without. ``ties`` scores the other one, to show what that tie is worth.
"""

from __future__ import annotations

import functools
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

from . import d2l_greedy_slack as dg
from . import grid_domains as gd
from . import grid_methods as gm
from . import grid_run as gr
from . import grid_sampled as gs
from . import grid_task as gt
from . import same_d2l_slack as sd
from . import same_no_feedback as nf
from . import same_run as sr
from . import same_validate as sv
from . import same_validate_d2l as vd
from . import sample_d2l as d2
from .paths import LEARNED_Q, RESULTS, place

HOME, RUNS = RESULTS / "studies/d2l_runs", (1, 2, 3, 4)
if sd.V == "around":  # run 0 too: there is no saved selection by the current rules
    HOME, RUNS = HOME / "around", (0, *RUNS)
CASES: dict = {}
STARTS: dict = {}


def out(kind: str, dom: str, op: str, run: int) -> Path:
    return HOME / kind / f"{dom}_{op}_run{run}.json"


@functools.cache
def training(dom: str, op: str, run: int) -> gm.Train:
    t = gs.saved(dom, op, run)
    t.env.dom = gd.grid(dom)
    return t


def collect(dom: str, op: str, run: int) -> None:
    steps = sv.read(place(dom, LEARNED_Q, f"{dom}_{op}_s0.json"))["steps"]
    gs.main(dom, op, steps, run)


def select(dom: str, op: str, run: int, jobs: int) -> None:
    sr.use(sd.V)
    res = d2.search(training(dom, op, run), jobs)
    sv.write(out("select", dom, op, run), res)
    print("DONE", dom, op, run, res["states"], "states", res["pool"], "features", res["seconds"],
          "s", flush=True)


def _alone(j: tuple) -> tuple:
    dom, op, run, method, n = j
    c = sv.read(out("select", dom, op, run))[method][n]
    return j, nf.alone(*CASES[op], d2.table_of(method, training(dom, op, run), c).best)


def validate(dom: str, jobs: int) -> None:
    sr.use(sd.V)
    f = HOME / f"validation_{dom}.json"
    res = sv.read(f)
    todo = []
    for op in gt.OPS[dom]:
        env = gr.test_env(dom, op, sv.VALIDATION[dom])
        starts = sv.HOME / "validation" / f"starts_{dom}_{op}.json"
        CASES[op] = env, gr.test_starts(env, starts), gt.HORIZON
        for run in RUNS:
            got = sv.read(out("select", dom, op, run))
            todo += [(dom, op, run, m, n) for m in d2.METHODS for n in got.get(m, {})
                     if f"{op}|run{run}|{m}|{n}" not in res]
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for (_, op, run, m, n), r in pool.imap_unordered(_alone, todo):
            res[f"{op}|run{run}|{m}|{n}"] = r
            sv.write(f, res)
    sv.write(HOME / f"picks_{dom}.json", picks(dom, res))


def picks(dom: str, val: dict) -> dict[str, dict[str, str]]:
    """"slack_run1" -> operator -> candidate, for the runs in which every operator is ready."""
    res: dict = {}
    for m in d2.METHODS:
        for run in RUNS:
            cs = {op: sv.read(out("select", dom, op, run)).get(m) for op in gt.OPS[dom]}
            if not all(cs.values()):
                continue

            def order(n: str, op: str, cs: dict = cs, m: str = m, run: int = run) -> tuple:
                r = val[f"{op}|run{run}|{m}|{n}"]
                return -round(r["done"], 2), round(r["unseen"], 2), cs[op][n]["bad"], n
            res[f"{m}_run{run}"] = {op: min(cs[op], key=lambda n, op=op: order(n, op))
                                    for op in cs}
            print(dom, m, run, res[f"{m}_run{run}"], flush=True)
    return res


def _test(j: tuple) -> tuple:
    """Every set and seed of one run, so that its policies are built once."""
    dom, name, pick = j
    m, run = name.split("_run")
    agents = {op: d2.table_of(m, training(dom, op, int(run)),
                              sv.read(out("select", dom, op, int(run)))[m][n])
              for op, n in pick.items()}
    got = {}
    for t, starts in STARTS.items():
        task = gt.Task(dom, t)
        for s in gr.SEEDS:
            got[f"{name}|{t}|{s}"], got[f"{name}|{t}|{s}|twice"] = nf.per_map(
                task, agents, starts, s)
    return name, got


def test(dom: str, jobs: int) -> None:
    if sd.V != "through":
        raise SystemExit("the final maps stay closed for this distance (PLAN.md)")
    sr.use(sd.V)
    f = HOME / f"test_{dom}.json"
    res = sv.read(f)
    STARTS.update({t: gt.saved_starts(dom, t) for t in nf.TESTS[dom]})
    todo = [(dom, n, p) for n, p in sv.read(HOME / f"picks_{dom}.json").items()
            if not any(k.startswith(n + "|") for k in res)]
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for name, got in pool.imap_unordered(_test, todo):
            res |= got
            sv.write(f, res)
            print(dom, name, round(float(np.mean([np.mean(x) for k, x in got.items()
                                                  if not k.endswith("|twice")])), 3), flush=True)


def _ties(j: tuple) -> tuple:
    """One set and run with "+q" added to its picks. Run 0 has its own files."""
    dom, run, pick, t = j
    agents = {op: dg.best(dom, op, n, "slack") if run == 0 else d2.table_of(
        "slack", training(dom, op, run), sv.read(out("select", dom, op, run))["slack"][n])
        for op, n in pick.items()}
    task = gt.Task(dom, t)
    return run, t, {s: nf.per_map(task, agents, STARTS[t], s) for s in gr.SEEDS}


def ties(dom: str, jobs: int) -> None:
    if sd.V != "through":
        raise SystemExit("the final maps stay closed for this distance (PLAN.md)")
    sd.HOME = dg.home(.01)
    sd.cheapest = lambda cs: {n: c for n, c in sorted(cs.items()) if c["features"]}
    sd.setup(dom)
    sd.TRAIN.update({op: vd.training(dom, op) for op in gt.OPS[dom]})
    f = HOME / f"ties_{dom}.json"
    res, val = sv.read(f), sv.read(HOME / f"validation_{dom}.json")
    first = sv.read(sd.HOME / sd.V / f"validation_{dom}.json")
    STARTS.update({t: gt.saved_starts(dom, t) for t in nf.TESTS[dom]})
    todo = []
    for run in (0, *RUNS):
        pick = sd.picks(dom)["held"] if run == 0 else sv.read(HOME / f"picks_{dom}.json").get(
            f"slack_run{run}", {})
        new = {}
        for op, n in pick.items():
            r = [first[f"{op}|{x}"] if run == 0 else val[f"{op}|run{run}|slack|{x}"]
                 for x in (n, n.removesuffix("+q") + "+q")]
            tie = all(round(r[0][k], 2) == round(r[1][k], 2) for k in ("done", "unseen"))
            new[op] = n.removesuffix("+q") + "+q" if tie else n
        print(dom, run, pick, "->", new, flush=True)
        todo += [(dom, run, new, t) for t in STARTS if pick and f"run{run}|{t}|0" not in res]
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for run, t, got in pool.imap_unordered(_ties, todo):
            for s, (done, twice) in got.items():
                res[f"run{run}|{t}|{s}"], res[f"run{run}|{t}|{s}|twice"] = done, twice
            sv.write(f, res)
            print(dom, run, t, round(float(np.mean([x[0] for x in got.values()])), 3), flush=True)


if __name__ == "__main__":
    cmd, dom_, *a = sys.argv[1:]
    if cmd == "collect":
        collect(dom_, a[0], int(a[1]))
    elif cmd == "select":
        select(dom_, a[0], int(a[1]), int(a[2]) if len(a) > 2 else 1)
    else:
        {"validate": validate, "test": test, "ties": ties}[cmd](dom_, int(a[0]) if a else 1)
