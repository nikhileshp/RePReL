"""Box World D2L rows under D2L's own encoding (state: zero / non-zero of each feature, action:
sign of its change) at k = 9 and k = 5, with two selections:

  greedy  d2l_select.greedy_chg on every training row; candidates are the k = 5 / k = 9 features
          of the earlier greedy rows (no BFS features, no Star)
  maxsat  D2L's weighted Max-SAT, as bw_d2l_maxsat (k = 12): its pool cut at complexity k, same
          sample and solver; transitions no feature separates are left out and counted

    uv run --with scipy python -m reprel.rddl.bw_d2l_select select --op unlock --k 9 --rule maxsat
    uv run python -m reprel.rddl.bw_d2l_select eval --op unlock --set three
    uv run python -m reprel.rddl.bw_d2l_select run --set three      # -> d2l_chg/three.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from . import bw_cells as bc
from . import bw_eval as be
from . import bw_fewshot_picks as fp
from .bw_d2l import GHN_BW, feature_names
from .bw_d2l_maxsat import OPS
from .bw_d2l_maxsat import ROOT as POOLS
from .bw_d2l_table import FEATURES
from .bw_zeroshot_ties import best_available
from .d2l_ilp import is_bfs, select
from .d2l_select import greedy_chg

OUT = be.OUT / "abstractions/d2l_chg"
GPY = Path("/home/nick/Projects/third_party/GHN/grl_env/bin/python")
ROWS = [(rule, k) for rule in ("greedy", "maxsat") for k in (9, 5)]
ROWS.append(("maxsat", 12))  # the whole task only; the operators' k = 12 is bw_d2l_maxsat


def read(d: Path) -> tuple[list[str], list[int], np.ndarray, dict, np.ndarray]:
    """featuregen's names, complexities and raw values of a sample; its row index and goals."""
    lines = (d / "feature-info.io").read_text().splitlines()
    mat = np.loadtxt(d / "feature-matrix.io", dtype=np.int64, ndmin=2)
    row, goal, off = {}, np.zeros(len(mat), dtype=bool), 0
    for it in json.loads((d / "instances.json").read_text())["instances"]:
        goals = set(it["goals"])
        for n, i in enumerate(it["states"]):
            row[(it["key"], i)] = off + n
            goal[off + n] = i in goals
        off += len(it["states"])
    return ([n.replace(" ", "") for n in lines[0].split("\t")],
            [int(x) for x in lines[1].split("\t")], mat, row, goal)


def run_select(op: str, rule: str, k: int, deadline: float | None) -> None:
    (OUT / op).mkdir(parents=True, exist_ok=True)
    d = (Path(GHN_BW).with_name(f"bw_k{k}") / op) if rule == "greedy" else (
        POOLS / op / ("pool_k12" if k == 12 else "pool"))
    names, comp, mat, row, goal = read(d)
    if rule == "greedy":
        use = set(feature_names(d / FEATURES))
        cols = [c for c, n in enumerate(names) if n in use]
        roots = None
    else:
        cols = [c for c, n in enumerate(names) if comp[c] <= k and not is_bfs(n)]
        inst = json.loads((d / "instances.json").read_text())["instances"]
        roots = {(it["key"], i) for it in inst for i in it["roots"]}
    names, comp, mat = [names[c] for c in cols], [comp[c] for c in cols], mat[:, cols]
    data = be.load(be.TRAIN)
    rows = [r for r in be.rows_of(data, op) if roots is None or (r[0], r[2]) in roots]
    s, t = (mat[[row[(r[0], r[c])] for r in rows]] for c in (2, 4))
    bad = np.array([be._loss(data, r[0], r[2], r[3]) > be.TOL for r in rows])
    if rule == "greedy":
        ids: dict = {}
        state = np.array([ids.setdefault((r[0], r[2]), len(ids)) for r in rows])
        chosen = greedy_chg(s, t, np.zeros(len(rows), dtype=np.int64), state, bad, comp)
        res: dict = {"status": "greedy"}
    else:
        nz = (mat != 0).astype(np.int8)

        def progress(rounds: int, cols: list[int]) -> None:
            (OUT / op / f"progress_k{k}.json").write_text(json.dumps(
                {"rounds": rounds, "cost": sum(comp[c] for c in cols),
                 "selected": [names[c] for c in cols]}, indent=1))

        codes = (3 * (s != 0) + np.sign(t - s) + 1).astype(np.int8)
        res = select(codes, np.zeros(len(rows), dtype=np.int64), ~bad, nz[goal], nz[~goal], comp,
                     deadline, True, lambda m: print(m, flush=True), progress,
                     OUT / op / f"clauses_k{k}.npz")
        chosen = res.pop("chosen")
        res.pop("left_out", None)
    out = OUT / op
    out.mkdir(parents=True, exist_ok=True)
    res = {"op": op, "rule": rule, "k": k, "candidates": len(names), "transitions": len(rows),
           **res, "selected": [{"feature": names[c], "complexity": comp[c]} for c in chosen]}
    (out / f"{rule}_k{k}.json").write_text(json.dumps(res, indent=1))
    if res["status"] != "NO_SOLUTION":
        (out / f"{rule}_k{k}.txt").write_text("".join(f"{names[c]}\t{comp[c]}\n" for c in chosen))
    print({k: v for k, v in res.items() if k != "selected"}, len(chosen), "features", flush=True)


def run_eval(op: str, s: str, jobs: int) -> None:
    """Values of every selection on one set, one evaluator call per selection."""
    d = Path(GHN_BW) / op if s == be.TRAIN else Path(GHN_BW) / f"test_{s}" / op
    n = sum(len(i["states"]) for i in json.loads((d / "instances.json").read_text())["instances"])
    for rule, k in ROWS:
        f = (OUT / op / f"{rule}_k{k}.txt").resolve()
        if not f.exists() or (d / f"sel_{rule}_k{k}.npy").exists():
            continue
        if not f.read_text().strip():  # nothing selected: one abstract state, one abstract action
            np.save(d / f"sel_{rule}_k{k}.npy", np.zeros((n, 0), dtype=np.int64))
            continue
        subprocess.run([GPY, POOLS / "eval_features.py", "--dir", d, "--features", f, "--out",
                        f"sel_{rule}_k{k}", "--jobs", str(jobs)], check=True, cwd=POOLS)


def methods(op: str) -> dict[str, be.Method]:
    """The selections evaluated on the training set and on be.TESTS."""
    dirs = [Path(GHN_BW) / op, *(Path(GHN_BW) / f"test_{s}" / op for s in be.TESTS)]
    return {f"{rule}_chg_k{k}": bc.maxsat_method(op, "qual", bc.values(op, f"sel_{rule}_k{k}"))
            for rule, k in ROWS if all((d / f"sel_{rule}_k{k}.npy").exists() for d in dirs)}


def run(s: str, jobs: int) -> None:
    be.TESTS = [s]
    data = {n: be.load(n) for n in (be.TRAIN, s)}
    res: dict = {"set": s, "checkpoints": fp.STEPS, "seeds": list(fp.SEEDS), "ops": {}}
    fp.RUNS = {}
    for op in be.OPS:
        for n, m in methods(op).items():
            _t, st = be.train(m, data[be.TRAIN], op)
            z = best_available(m, bc.add(op, n, m, data), data[s], op)
            res["ops"].setdefault(op, {})[n] = {**st, "zero_shot": z}
            print(op, s, n, st, "zero-shot", round(z["success_random"], 3), "coverage",
                  round(z["coverage"], 3), flush=True)
    curves = bc.curves(bc.learn(jobs))
    for op in be.OPS:
        for n, c in curves[op][s].items():
            res["ops"][op][n]["success"] = c
            print(op, s, n, np.round(np.mean(c["warm"], 0)[[0, 10, 50]], 3).tolist(), flush=True)
    (OUT / f"{s}.json").write_text(json.dumps(res))
    print("DONE", s, flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["select", "eval", "run"])
    ap.add_argument("--op", choices=list(OPS))
    ap.add_argument("--k", type=int, choices=[5, 9, 12])
    ap.add_argument("--rule", choices=["greedy", "maxsat"])
    ap.add_argument("--set", default=be.TRAIN)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--deadline", type=float, default=None, help="unix time")
    a = ap.parse_args(argv)
    if a.cmd == "select":
        run_select(a.op, a.rule, a.k, a.deadline)
    elif a.cmd == "eval":
        run_eval(a.op, a.set, a.jobs)
    else:
        run(a.set, a.jobs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
