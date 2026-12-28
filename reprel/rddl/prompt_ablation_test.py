"""Whole-task success of the picks of ``prompt_ablation``, zero-shot and few-shot.

    export GRID_SAMPLED=1 PYTHONHASHSEED=0
    python -m reprel.rddl.prompt_ablation_test run <domain> OUT [jobs] [set ...]
    python -m reprel.rddl.prompt_ablation_test table OUT
    python -m reprel.rddl.prompt_ablation_test curves <domain> OUT [jobs]

The tests of the paper's tables, unchanged: ``grid_task``, ``planning_task``, ``taxi_overall`` and
``bw_overall`` (50,000 steps, five seeds, training Q-values as there). Run n of one operator is
paired with run n of the others. The picks are those of ``prompt_ablation.table``, made on the
training data. In Taxi every legal action is available on the sides ``with`` and ``without``. A
feature that raises an error in a test state gives that state a value never seen in training.
Results: OUT/test/<domain>.json, method -> set -> {"zero", "few"} -> one value per seed.

``curves`` runs the side ``with`` again on every test set of the domain and keeps the whole few-shot
curve, for the figures: OUT/curves/<domain>.json, in the format of runs/whole_task/<domain>.json.
"""

from __future__ import annotations

import functools
import json
import multiprocessing as mp
import os
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

from . import prompt_ablation as pa
from . import taxi_v1_propose as v1

SETS = {"taxi": ("walls_new_2p", "five_2p", "six_open_2p", "six_walls_2p", "four_open_3p"),
        "boxworld": ("new6", "eight", "three", "four"),
        "blocksworld": ("blocks6", "blocks7", "blocks10")}
GRIDS = ("minigrid", "dungeon", "craftworld", "goldminer")
SEEDS = (0, 1, 2, 3, 4)
JOB: list[Callable[[tuple], tuple]] = []  # one entry, set before the fork


def forgiving() -> None:
    """Every module's ``compile_fn``: an error becomes a value of its own."""
    strict = v1.compile_fn

    def compile_fn(code: str) -> Callable:
        f = strict(code)

        def call(*args):  # noqa: ANN002, ANN202
            try:
                out = f(*args)
                hash(out)
            except Exception:  # noqa: BLE001 - proposer code
                return "error"
            return out
        return call

    for name, module in list(sys.modules.items()):
        if name.startswith("reprel.") and hasattr(module, "compile_fn"):
            module.compile_fn = compile_fn


def picks(out: Path, dom: str) -> dict[str, dict[str, dict]]:
    """method (side_run) -> operator -> candidate, for the runs complete for every operator."""
    ops = [op for d, op in pa.OPS if d == dom]
    found: dict = {}
    for kind in (*pa.KINDS, pa.REMOVED):
        for n in range(10):
            got = {}
            for op in ops:
                hist = pa.history(out, dom, op, kind, n)
                if hist and max(h["round"] for h in hist) == 3:
                    got[op] = min(hist, key=lambda h: pa.least(h["result"]))["cand"]
            if len(got) == len(ops):
                found[f"{kind}_{n}"] = got
    return found


def grids(dom: str, cands: dict, sets: list[str]) -> list[tuple]:
    from . import grid_domains as gd
    from . import grid_propose as gp
    from . import grid_run as gr
    from . import grid_task as gt
    forgiving()
    if not gr.SAMPLED:
        raise SystemExit("set GRID_SAMPLED=1")
    gt.STARTS = {t: gt.saved_starts(dom, t) for t in gd.grid(dom).tests if not sets or t in sets}
    trains = {op: gr.training(dom, op) for op in gt.OPS[dom]}
    gt.VALUES = {(m, op): gr.Values(trains[op], gp.candidate_code(c))
                 for m, ops in cands.items() for op, c in ops.items()}

    def job(j: tuple) -> tuple:
        m, t, mode, seed = j
        r = gt._job((m, dom, t, "zero" if mode == "zero" else "warm", seed))[1]  # noqa: SLF001
        return j, r["done"] if mode == "zero" else r[-1]
    JOB[:] = [job]
    return [(m, t, mode, s) for mode in ("zero", "few") for s in SEEDS for t in gt.STARTS
            for m in cands]


def blocks(dom: str, cands: dict, sets: list[str]) -> list[tuple]:
    from . import planning_task as pt
    forgiving()
    pt.STARTS = {t: pt.draw(dom, t) for t in sets or SETS[dom]}
    pt.VALUES = {(m, op): pt.Values(dom, op, pt.llm(dom, c))
                 for m, ops in cands.items() for op, c in ops.items()}

    def job(j: tuple) -> tuple:
        m, t, mode, seed = j
        r = pt._job((m, dom, t, "zero" if mode == "zero" else "warm", seed))[1]  # noqa: SLF001
        return j, r["done"] if mode == "zero" else r[-1]
    JOB[:] = [job]
    return [(m, t, mode, s) for mode in ("zero", "few") for s in SEEDS for t in pt.STARTS
            for m in cands]


def taxi(dom: str, cands: dict, sets: list[str]) -> list[tuple]:
    """One job per method and test map: both modes and every seed."""
    from . import taxi_cells as tc
    from . import taxi_generalize as tg
    from . import taxi_overall as to
    forgiving()
    load, rows = tc.tp.load_rows, tc.test_rows
    tc.table_candidate = lambda op, method: cands[method][op]

    def job(j: tuple) -> tuple:
        m, t, _, _ = j
        kept = tg.ACTIONS_KEPT  # the dict of taxi_propose
        if not m.startswith(pa.REMOVED):
            kept |= {"pickup": lambda a, p: True, "drop": lambda a, p: True}
        tc.tp.load_rows, tc.test_rows = functools.cache(load), functools.cache(rows)
        run = to.Run(("pickup", "drop"), m, t, tc.test_rows("task", t)[1]["model"])
        return j, {"zero": run.zero_shot()["success_random_per_seed"],
                   "few": [to.fewshot(run, s)[-1] for s in SEEDS]}
    JOB[:] = [job]
    return [(m, t, "both", 0) for t in sets or SETS[dom] for m in cands]


def boxworld(dom: str, cands: dict, sets: list[str]) -> list[tuple]:
    from . import bw_eval as be
    from . import bw_eval_ours as eo
    from . import bw_overall as bo
    forgiving()
    train = be.load(be.TRAIN)
    tests: dict = {}

    def job(j: tuple) -> tuple:
        m, t, _, _ = j
        be.TESTS = [t]
        test = tests.get(t) or tests.setdefault(t, be.load(t))
        # round and index only name the candidate in a label
        run = bo.Run({op: eo.ours(op, {"cand": cands[m][op], "round": 0, "index": 0})
                      for op in be.OPS}, train, test)
        return j, {"zero": run.zero_shot()["success_random_per_seed"],
                   "few": [bo.fewshot(run, True, s)[-1] for s in SEEDS]}
    JOB[:] = [job]
    return [(m, t, "both", 0) for t in sets or SETS[dom] for m in cands]


def _call(j: tuple) -> tuple:
    return JOB[0](j)


def run(dom: str, out: Path, jobs: int, sets: list[str], cands: dict | None = None) -> None:
    """``cands``: method -> operator -> candidate, instead of ``picks``."""
    f = out / "test" / f"{dom}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(f.read_text()) if f.exists() else {}
    family = grids if dom in GRIDS else {"blocksworld": blocks, "taxi": taxi,
                                         "boxworld": boxworld}[dom]
    todo = family(dom, cands or picks(out, dom), sets)
    have = lambda m, t, mode, s: (  # noqa: E731
        "few" in res.get(m, {}).get(t, {}) if mode == "both"
        else str(s) in res.get(m, {}).get(t, {}).get(mode, {}))
    todo = [j for j in todo if not have(*j)]
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for i, ((m, t, mode, s), r) in enumerate(pool.imap_unordered(_call, todo), 1):
            at = res.setdefault(m, {}).setdefault(t, {})
            if mode == "both":
                at |= {k: dict(zip(map(str, SEEDS), v, strict=True)) for k, v in r.items()}
            else:
                at.setdefault(mode, {})[str(s)] = r
            f.write_text(json.dumps(res))
            print(f"{i}/{len(todo)}", m, t, mode, s, r, flush=True)


def curves(dom: str, out: Path, jobs: int) -> None:
    f = out / "curves" / f"{dom}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    cands = {m: c for m, c in picks(out, dom).items() if m.startswith("with_")}
    if dom == "blocksworld":
        from . import planning_task as pt
        blocks(dom, cands, [*SETS[dom], "blocks20"])
        steps, sets, one = list(range(0, pt.STEPS + 1, pt.EVERY)), list(pt.STARTS), pt._job  # noqa: SLF001
    else:
        from . import grid_run as gr
        from . import grid_task as gt
        grids(dom, cands, [])
        steps, sets, one = list(range(0, gr.STEPS + 1, gr.EVERY)), list(gt.STARTS), gt._job  # noqa: SLF001
    res: dict = {"domain": dom, "steps": steps, "methods": {}}
    JOB[:] = [one]
    todo = [(m, dom, t, mode, s) for mode in ("zero", "warm") for s in SEEDS for t in sets
            for m in cands]
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for i, ((m, _, t, mode, s), r) in enumerate(pool.imap_unordered(_call, todo), 1):
            res["methods"].setdefault(m, {}).setdefault(t, {}).setdefault(mode, {})[str(s)] = r
            print(f"{i}/{len(todo)}", m, t, mode, s, flush=True)
    f.write_text(json.dumps(res))


def table(out: Path) -> None:
    per: dict = {}  # domain -> mode -> side -> one mean per run
    lines = ["| domain | zero-shot, with / without | few-shot, with / without |", "|---|---|---|"]
    for f in sorted((out / "test").glob("*.json")):
        res = json.loads(f.read_text())
        if f.stem == "summary":
            continue
        per[f.stem] = {mode: {side: [float(np.mean([np.mean(list(t[mode].values()))
                                                    for t in v.values()]))
                                     for m, v in sorted(res.items()) if m.split("_")[0] == side]
                              for side in (*pa.KINDS, pa.REMOVED)} for mode in ("zero", "few")}
        cell = lambda mode: " / ".join(  # noqa: E731
            f"{np.mean(v):.3f} ({', '.join(f'{x:.2f}' for x in v)})"
            for v in per[f.stem][mode].values() if v)  # noqa: B023
        lines.append(f"| {f.stem} | {cell('zero')} | {cell('few')} |")
    diffs = {mode: pa.interval([(d[mode]["with"], d[mode]["without"]) for d in per.values()])
             for mode in ("zero", "few")}
    lines += ["", *(f"{m}-shot: with - without = {d[0]:+.3f}, 97.5% interval [{d[1]:+.3f}, "
                    f"{d[2]:+.3f}]" for m, d in diffs.items())]
    (out / "test/summary.json").write_text(json.dumps({"runs": per, "differences": diffs},
                                                      indent=1))
    (out / "test/table.md").write_text("\n".join(lines) + "\n")
    print(*lines, sep="\n")


if __name__ == "__main__":
    if sys.argv[1] == "table":
        table(Path(sys.argv[2]))
    elif sys.argv[1] == "curves":
        curves(sys.argv[2], Path(sys.argv[3]).resolve(),
               int(sys.argv[4]) if len(sys.argv) > 4 else os.cpu_count() or 1)
    else:
        run(sys.argv[2], Path(sys.argv[3]).resolve(),
            int(sys.argv[4]) if len(sys.argv) > 4 else os.cpu_count() or 1, sys.argv[5:])
