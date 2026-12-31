"""The two extra rows on the final maps with the code of the main table (``per_map`` and ``whole`` of
``same_no_feedback``): these are the numbers for the paper. Zero-shot, seeds 0 to 4. No LLM call.

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 PYTHONPATH=. OMP_NUM_THREADS=1 BOXWORLD_NEW=1
    python results/studies/both_distances/paper.py ROW DOMAIN     # around, both or check
    python results/studies/both_distances/paper.py table

"around" is a test: it must give the numbers of ``../main/TABLE.md``. "check" scores only the runs
that ``../learning_check`` changes; the table takes the others from "around".
"""

from __future__ import annotations

import json
import random
import sys

import both
import loop_free as lf
import loop_free_score as ls
import new_maps as nm

from reprel.rddl import grid_run as gr
from reprel.rddl import grid_task as gt
from reprel.rddl import same_exact as se
from reprel.rddl import same_no_feedback as nf
from reprel.rddl import same_validate as sv

ROWS = ("around", "both", "check")
OUT = both.HERE / "paper"
CHOICES = {"both": both.HERE / "final" / "choices.json",
           "check": both.HERE.parent / "learning_check" / "final" / "choices.json"}


def picks(row: str, dom: str) -> dict[str, dict]:
    """Run -> operator -> candidate, for the runs that this row scores."""
    p = json.loads(CHOICES[row].read_text())[dom] if row in CHOICES else sv.read(
        both.AROUND / f"picks_{dom}_around_plans.json")["picks"]
    return {n: q for n, q in p.items() if all(q.values())}


def main(row: str, dom: str) -> None:
    both.use(dom, "both" if row == "both" else "around")
    nm.sd.candidates = lambda _: {}
    nm.setup(dom)
    res, ids = {}, {}
    for n, q in picks(row, dom).items():
        ids[n] = i = ls.name(q, int(n))
        hs = {op: {sv.cid(h): h for h in lf.history(dom, op, int(n))} for op in q}
        agents = {op: gt.Table(nm.values(dom, op, "llm", hs[op][c]), "zero")
                  for op, c in q.items()}
        for t in nf.TESTS[dom]:
            nm.wait_for_memory()
            exact = dom in se.OPS
            task = se.Task(dom, t) if exact else gt.Task(dom, t)
            for s in gr.SEEDS:
                if exact:
                    res[f"{i}|{t}|{s}"] = se.success(task, agents, random.Random(s))
                else:
                    x = nf.per_map(task, agents, gt.saved_starts(dom, t), s)
                    res[f"{i}|{t}|{s}"], res[f"{i}|{t}|{s}|twice"] = x
        print(row, dom, i, "scored", flush=True)
    sv.write(OUT / f"{row}_{dom}.json", {"ids": ids, "scores": res})


def table() -> None:
    print("| domain | " + " | ".join(ROWS) + " |\n" + "|---" * 4 + "|")
    means: dict = {row: [] for row in ROWS}
    for dom in both.DOMAINS:
        got = {row: sv.read(OUT / f"{row}_{dom}.json") for row in ROWS}
        cells = []
        for row in ROWS:
            x = got[row]
            if row == "check" and got["around"]:
                x = {k: got["around"][k] | (x or {k: {}})[k] for k in ("ids", "scores")}
            if not x:
                cells.append("-")
                continue
            m = nf.middle(nf.whole(x["scores"], x["ids"], [str(n) for n in range(5)], dom))
            means[row].append(m)
            cells.append(f"{m:.3f} ({len(x['ids'])})")
        print(f"| {dom} | " + " | ".join(cells) + " |")
    print("| mean | " + " | ".join(f"{sum(m) / max(len(m), 1):.3f}" for m in means.values()) + " |")


if __name__ == "__main__":
    table() if sys.argv[1] == "table" else main(*sys.argv[1:])
