"""``taxi_cell_start`` in Box World: few-shot learning in exact cells, started from the Q-values
of the LLM's abstraction.

    PYTHONHASHSEED=0 python -m reprel.rddl.bw_cell_start run <test set> [jobs]
    python -m reprel.rddl.bw_cell_start table

Both learners start from the picks "6_least". "as_is" learns in the abstract states; "cells" in
(abstract state, cell of the agent, cell of the operator's key or lock), whose Q-values start from
those of the abstract state. The learner is that of ``bw_overall``, five seeds.
"""

from __future__ import annotations

import copy
import json
import multiprocessing as mp
import sys
from statistics import mean

from . import bw_eval as be
from . import bw_overall as bw
from . import proposal_picks as pp

DIR = be.OUT / "runs/whole_task/cell_start"
SETS = ("new6", "eight", "three", "four", "five", "ten", "twelve")
RUNS: dict = {}  # (proposal run, learner) -> Run; filled before the fork


def in_cells(base: bw.Run, test: be.Data) -> bw.Run:
    run = copy.copy(base)
    run.env, run.init = {}, {op: {} for op in base.init}
    for i, (op, x, acts) in base.env.items():
        name = base.key[i][:-1].split("(")[1]
        v = test.view(i)
        z = (x, v["agent"], v["keys" if op == "pick_key" else "locks"][name]["at"])
        run.env[i] = (op, z, acts)
        for b, *_ in acts:
            if (x, b) in base.init[op]:
                run.init[op][z, b] = base.init[op][x, b]
    return run


def one(job: tuple) -> tuple:
    n, kind, seed = job
    return job, bw.fewshot(RUNS[n, kind], True, seed)


def learn(s: str, jobs: int) -> None:
    be.TESTS = [s]
    train, test = be.load(be.TRAIN), be.load(s)
    pp.ROUNDS = "6_least"
    out: dict = {}
    for n, ms in enumerate(bw.proposal_runs().values()):
        base = RUNS[n, "as_is"] = bw.Run(ms, train, test)
        RUNS[n, "cells"] = in_cells(base, test)
        out[n] = {"zero_shot": base.zero_shot()["success_random"]} | {
            f"states_{k}": len({e[:2] for e in RUNS[n, k].env.values()})
            for k in ("as_is", "cells")}
    todo = [(n, k, seed) for n in out for k in ("as_is", "cells") for seed in bw.SEEDS]
    with mp.get_context("fork").Pool(jobs) as pool:
        got = dict(pool.imap_unordered(one, todo, chunksize=1))
    for n, r in out.items():
        for k in ("as_is", "cells"):
            r[k] = [got[n, k, seed] for seed in bw.SEEDS]
    DIR.mkdir(parents=True, exist_ok=True)
    (DIR / f"{s}.json").write_text(json.dumps(out))
    print("DONE", s, flush=True)


def table() -> None:
    marks = (0, 5, 10, 25, 50)
    text = ["Whole Box World task, success after few-shot steps. Mean over five proposal runs and"
            " five seeds (Expert-written: five seeds).", "",
            "| test set | learner | states | " + " | ".join(f"{m}k" for m in marks) + " |",
            "|---" * (len(marks) + 3) + "|"]
    for s in SETS:
        if not (DIR / f"{s}.json").exists():
            continue
        runs = json.loads((DIR / f"{s}.json").read_text()).values()
        expert = json.loads((bw.OUT / f"{s}.json").read_text())["methods"]["dfoci / operators"]
        for name, curves, size in (
                ("LLM abstraction", [c for r in runs for c in r["as_is"]],
                 f"{mean(r['states_as_is'] for r in runs):.0f}"),
                ("LLM start, exact cells", [c for r in runs for c in r["cells"]],
                 f"{mean(r['states_cells'] for r in runs):.0f}"),
                ("Expert-written", expert["success"]["warm"], "")):
            text.append(f"| {s} | {name} | {size} | " + " | ".join(
                f"{mean(c[m] for c in curves):.2f}" for m in marks) + " |")
    (DIR / "table.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))


def main(argv: list[str]) -> int:
    if argv[0] == "table":
        table()
    else:
        learn(argv[1], int(argv[2]) if len(argv) > 2 else 4)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
