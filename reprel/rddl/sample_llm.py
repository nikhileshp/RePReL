"""Sample efficiency, step 1: the LLM proposes abstractions from the data of one budget only
(results/studies/sample_efficiency/PLAN.md). The method Fixed.

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=1
    python -m reprel.rddl.sample_llm refine DOMAIN OP BUDGET RUN   # its refined abstraction, no LLM
    python -m reprel.rddl.sample_llm show DOMAIN OP BUDGET RUN [plain]             # first prompt
    python -m reprel.rddl.sample_llm run BUDGET [--plain] [--ops goldminer/reach] [--jobs 4]

The loop, prompt and scores are those of ``same_prompt`` ("through"). Three things differ: the
training data, the refined abstraction in the prompt (refined on the same data), and, in a domain
that has a second task, the sentence ``OTHER_TASK``. ``--plain`` leaves that sentence out.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

from . import abstraction as ab
from . import grid_domains as gd
from . import grid_methods as gm
from . import grid_run as gr
from . import grid_task as gt
from . import same_prompt as sp
from . import sample_efficiency as se

VERSION = "through"
OTHER_TASK = ("The test may also use another tool and another target object, so features must not "
              "name the tool or the target.")  # Nick, Dec 30
SECOND_TASK = ("craftworld", "minigrid")
GROWING = sp.growing


def refined_file(name: str, op: str, budget: int, run: int) -> Path:
    return se.folder(name, budget, run) / f"refined_{op}.json"


def refined(name: str, op: str, train: gm.Train) -> dict:
    """Written in the form that the prompt reads. Refine ends with the same check as the LLM's
    candidates get: a shared optimal abstract action in every abstract state."""
    t0 = time.time()
    train.env.dom = gd.grid(name)
    rows, qs, key, phi, psi, pruned, conflicts, _ = gm.refine_and_prune(
        gm.lifted_table(train), lambda _: None, criterion="pi_star")  # Nick, Dec 30
    e = ab.evaluate_astar(rows, qs, phi, psi, key)
    return {f"{name}/{op}": {"phi": phi, "psi": psi, "states": e["abstract_states"],
                             "unsafe": e["unsafe_states"], "pruned": [str(b) for b in pruned],
                             "conflicts": conflicts, "seconds": round(time.time() - t0)}}


def refine(name: str, op: str, budget: int, run: int) -> dict:
    out = refined(name, op, se.saved(name, op, budget, run))
    refined_file(name, op, budget, run).write_text(json.dumps(out, indent=1))
    print(json.dumps(out), flush=True)
    return out


def out_dir(budget: int, plain: bool) -> Path:
    return se.OUT / ("llm_plain" if plain else "llm") / f"{budget // 1000}k"


def use(budget: int, run: int, plain: bool) -> None:
    """From now on ``same_prompt`` sees only the data of this budget and run."""
    cache: dict = {}

    def train_of(name: str, op: str) -> gm.Train:
        if (name, op) not in cache:
            cache[name, op] = t = se.saved(name, op, budget, run)
            t.env.dom = gd.grid(name)
        return cache[name, op]

    def growing(name: str) -> str:
        return GROWING(name) + (f" {OTHER_TASK}" if name in SECOND_TASK and not plain else "")

    sp.use(VERSION)
    sp.train_of, sp.growing = train_of, growing


def prompt(name: str, op: str, budget: int, run: int, folder: Path) -> str:
    sp.ABSTRACTIONS = refined_file(name, op, budget, run)
    return sp.prompt(name, op, VERSION, folder)


def chain(job: tuple) -> str:
    name, op, budget, run, plain = job
    use(budget, run, plain)
    sp.ABSTRACTIONS = refined_file(name, op, budget, run)
    return sp.chain((name, op, VERSION, run, out_dir(budget, plain)))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("refine", "show"):
        a = sub.add_parser(cmd)
        a.add_argument("domain")
        a.add_argument("op")
        a.add_argument("budget", type=int, choices=se.BUDGETS)
        a.add_argument("run", type=int)
        if cmd == "show":
            a.add_argument("plain", nargs="?", choices=["plain"])
    a = sub.add_parser("run")
    a.add_argument("budget", type=int, choices=se.BUDGETS)
    a.add_argument("--plain", action="store_true")
    a.add_argument("--ops", nargs="*", default=[f"{d}/{o}" for d in se.NAMES for o in gt.OPS[d]])
    a.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args(argv)
    if not gr.SAMPLED:
        raise SystemExit("set GRID_SAMPLED=1")
    if a.cmd == "refine":
        refine(a.domain, a.op, a.budget, a.run)
        return 0
    if a.cmd == "show":
        use(a.budget, a.run, bool(a.plain))
        print(prompt(a.domain, a.op, a.budget, a.run, Path("/nonexistent")))
        return 0
    jobs = [(*x.split("/"), a.budget, run, a.plain) for run in range(se.RUNS) for x in a.ops]
    missing = [j for j in jobs if not refined_file(*j[:4]).exists()]
    if missing:
        raise SystemExit(f"refine these first: {missing}")
    with mp.get_context("fork").Pool(a.jobs, maxtasksperchild=1) as pool:
        for line in pool.imap_unordered(chain, jobs):
            print(line, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
