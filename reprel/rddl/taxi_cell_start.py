"""Few-shot learning in exact cells, started from the Q-values of the LLM's abstraction.

    PYTHONHASHSEED=0 python -m reprel.rddl.taxi_cell_start run [jobs]
    python -m reprel.rddl.taxi_cell_start table

Zero-shot is that of the picks "6_least". On the new map every (abstract state, cell of the taxi,
cell of the operator's goal) has its own Q-values, which start from those of the abstract state:
the states of Expert-written with a start learned on the training maps. The learner is that of
``taxi_overall``. "cold" is the control: the same states, all starting from the operator's mean
training value.
"""

from __future__ import annotations

import copy
import json
import multiprocessing as mp
import sys
from statistics import mean

from . import taxi_cells as tc
from . import taxi_new_maps as nm
from . import taxi_online_split as os_
from . import taxi_overall as to
from .proposal_picks import RUNS, picks

DIR = nm.DIR.parent / "cell_start"


def one(job: tuple) -> None:
    s, n = job
    f = DIR / s / f"run{n}.json"
    if f.exists():
        return
    tc.ROUNDS = "6_least"
    model = nm._model(s)
    base = to.Run(os_.OPS, f"haiku_{n}", s, model)
    cells = os_.questions(base, model)
    run = copy.copy(base)
    run.env = {i: (op, (x, cells[i]), acts) for i, (op, x, acts) in base.env.items()}
    run.init = {op: {((x, z), b): base.init[op][x, b]
                     for o, (x, z), acts in run.env.values() if o == op
                     for b, _g in acts if (x, b) in base.init[op]} for op in os_.OPS}
    cold = copy.copy(run)
    cold.init = {op: {} for op in os_.OPS}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({
        "states": len({e[:2] for e in run.env.values()}),
        "warm": [to.fewshot(run, k) for k in to.SEEDS],
        "cold": [to.fewshot(cold, k) for k in to.SEEDS]}))
    print(s, n, flush=True)


def table() -> None:
    P, marks = picks("taxi")["6_least"], (0, 5, 10, 15, 20, 25, 50)
    text = ["Whole task on the eight new maps. Mean over the maps of a size, five proposal runs and"
            " five seeds.", "", "| size | learner | " + " | ".join(f"{m}k" for m in marks) + " |",
            "|---" * (len(marks) + 2) + "|"]
    for w, size in (("five", "5x5"), ("six", "6x6")):
        maps = [s for s in nm.MAPS if s.startswith(w)]
        stems = ["run{}_{}".format(n, "_".join(
            f"r{P[op][n]['round']}c{P[op][n]['index']}" for op in os_.OPS)) for n in RUNS]
        got = {
            "LLM abstraction": [c for s in maps for t in stems for c in json.loads(
                (nm.DIR / s / f"{t}.json").read_text())["few_shot"]],
            "LLM start, exact cells": [c for s in maps for n in RUNS for c in json.loads(
                (DIR / s / f"run{n}.json").read_text())["warm"]],
            "no start, exact cells": [c for s in maps for n in RUNS for c in json.loads(
                (DIR / s / f"run{n}.json").read_text())["cold"]],
            "Expert-written": [c for s in maps for c in json.loads(
                (nm.DIR / s / "dfoci.json").read_text())["few_shot"]]}
        for name, curves in got.items():
            text.append(f"| {size} | {name} | " + " | ".join(
                f"{mean(c[m] for c in curves):.2f}" for m in marks) + " |")
    (DIR / "table.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))


def main(argv: list[str]) -> int:
    if argv[0] == "table":
        table()
        return 0
    with mp.get_context("spawn").Pool(int(argv[1]) if len(argv) > 1 else 4) as pool:
        for _ in pool.imap(one, [(s, n) for s in nm.MAPS for n in RUNS], chunksize=1):
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
