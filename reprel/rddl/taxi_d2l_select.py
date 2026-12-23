"""Taxi D2L rows under D2L's own encoding (state: zero / non-zero of each feature, action: action
name + sign of each feature's change) at k = 9 and k = 5, selected greedily (d2l_select.greedy_chg,
all training rows, the candidates of the earlier greedy rows) or by weighted Max-SAT (the k = 12
pool cut at complexity k, same sample and solver; transitions no feature separates are left out
and counted). Values for taxi_cells: DIR/sel_<rule>_k<k>_chg.npy.

    uv run --with scipy python -m reprel.rddl.taxi_d2l_select select --op drop --k 9 --rule maxsat
    uv run python -m reprel.rddl.taxi_d2l_select eval --op drop --set five_2p
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from . import taxi_d2l as td
from . import taxi_d2l_maxsat as mx
from . import taxi_propose as tp
from .d2l_ilp import select
from .d2l_select import greedy_chg

OUT = mx.OUT / "abstractions/d2l_chg"
GPY = Path("/home/nick/Projects/third_party/GHN/grl_env/bin/python")
ROWS = [(rule, k) for rule in ("greedy", "maxsat") for k in (9, 5)]
TASK_ROWS = [("maxsat", k) for k in (12, 9, 5)]


def run_select(op: str, rule: str, k: int, deadline: float | None) -> None:
    rows, data = tp.load_rows(op)
    (OUT / op).mkdir(parents=True, exist_ok=True)
    if rule == "greedy":
        d = td.GHN_TAXI / f"rddl4x4_k{k}" / op
        names, comp, mat = mx.read_raw(d)
        td.NO_BFS["on"] = True
        cols = td.grl_features(d, names)
        cols = [cols[p] for p in td.kept_positions(names, cols)]
    else:
        d = mx.ROOT / op / "pool_k12"
        mx.OPTS["no_bfs"] = True
        names, comp, mat = mx.pool_matrix(d)
        cols = [c for c in range(len(names)) if comp[c] <= k]
    names, comp, mat = [names[c] for c in cols], [comp[c] for c in cols], mat[:, cols]
    tr = mx.transitions(op, d, rows, data, td.state_table(d, mat), only_roots=rule == "maxsat")
    if rule == "greedy":
        name = td._codes(np.array([b[0] for b in tr["psi"]]))
        chosen = greedy_chg(tr["s"], tr["sp"], name, tr["state"], ~tr["good"], comp)
        res: dict = {"status": "greedy"}
    else:
        gnz, unz = mx.goal_rows(d, mat)
        res = select(mx.qual_codes(tr, "chg"), mx.psi_codes(tr, "chg"), tr["good"], gnz, unz, comp,
                     deadline, True, lambda m: print(m, flush=True), None,
                     OUT / op / f"clauses_k{k}.npz")
        chosen = res.pop("chosen")
        res.pop("left_out", None)
    out = OUT / op
    out.mkdir(parents=True, exist_ok=True)
    res = {"op": op, "rule": rule, "k": k, "candidates": len(names),
           "transitions": len(tr["good"]), **res,
           "selected": [{"feature": names[c], "complexity": comp[c]} for c in chosen]}
    (out / f"{rule}_k{k}.json").write_text(json.dumps(res, indent=1))
    if res["status"] != "NO_SOLUTION":
        (out / f"{rule}_k{k}.txt").write_text("".join(f"{names[c]}\t{comp[c]}\n" for c in chosen))
    print({x: v for x, v in res.items() if x != "selected"}, len(chosen), "features", flush=True)


def run_eval(op: str, s: str | None, jobs: int) -> None:
    d = mx.ROOT / op if s is None else mx.ROOT / f"test_{s}" / op
    n = sum(len(i["states"]) for i in json.loads((d / "instances.json").read_text())["instances"])
    for rule, k in TASK_ROWS if op == "task" else ROWS:
        f = (OUT / op / f"{rule}_k{k}.txt").resolve()
        if not f.exists():  # no solution
            continue
        if not f.read_text().strip():
            np.save(d / f"sel_{rule}_k{k}_chg.npy", np.zeros((n, 0), dtype=np.int64))
            continue
        subprocess.run([GPY, mx.ROOT / "eval_features.py", "--dir", d, "--features", f, "--out",
                        f"sel_{rule}_k{k}_chg", "--jobs", str(jobs)], check=True, cwd=mx.ROOT)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["select", "eval"])
    ap.add_argument("--op", required=True, choices=["pickup", "drop", "task"])
    ap.add_argument("--k", type=int, choices=[5, 9, 12])
    ap.add_argument("--rule", choices=["greedy", "maxsat"])
    ap.add_argument("--set", default=None, help="a test set (default: the training set)")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--deadline", type=float, default=None, help="unix time")
    a = ap.parse_args(argv)
    if a.cmd == "select":
        run_select(a.op, a.rule, a.k, a.deadline)
    else:
        run_eval(a.op, a.set, a.jobs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
