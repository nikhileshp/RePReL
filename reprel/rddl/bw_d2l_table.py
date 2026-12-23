"""Tabular D2L rows on Box World, as the Taxi D2L rows (taxi_d2l): the abstract state is the
tuple of D2L feature values (BFS features, Dist over adj, removed), all features or the greedy
subset chosen on the training layouts (d2l_greedy: fewest ground states in unsafe abstract
states, then fewest abstract states); abstract action = direction of the move.

Zero-shot: bw_zeroshot_ties.best_available. Few-shot: bw_eval.fewshot, continued to 50,000 steps
as bw_fewshot_picks.

    uv run python -m reprel.rddl.bw_d2l_table --k 5 --jobs 9  # -> results/boxworld/abstractions/d2l_k5_nobfs
    uv run python -m reprel.rddl.bw_d2l_table --k 9 --time    # only measure the selection's cost
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from . import bw_eval as be
from . import bw_fewshot_picks as fp
from .bw_d2l import GHN_BW, GRLInputs, feature_names
from .bw_zeroshot_ties import best_available
from .d2l_greedy import FastUnsafe, _codes, _refine, greedy
from .fewshot_report import report

FEATURES = "features_nobfs.io"


class BWUnsafe(FastUnsafe):
    """FastUnsafe on Box World rows (psi = direction)."""

    def __init__(self, rows: list, data: be.Data, inp: GRLInputs) -> None:
        sid: dict[tuple, int] = {}
        self.state = np.array([sid.setdefault((key, i), len(sid)) for key, _x, i, _a, _j in rows])
        self.b0 = _codes(np.array([str(be._move(data.view(i), a)) for _k, _x, i, a, _j in rows]))
        self.bad = np.array([be._loss(data, key, i, a) > be.TOL
                             for key, _x, i, a, _j in rows]).astype(np.int64)
        vals = np.stack([inp.state(*s) for s in sorted(sid, key=sid.get)])
        self.xcode = np.stack([_codes(vals[:, j]) for j in range(vals.shape[1])], axis=1)
        self.abits, self.n = None, len(sid)


def method(op: str, inputs: dict[str, GRLInputs], cols: list[int]) -> be.Method:
    def phi(d: be.Data, i: int, x: str) -> tuple:
        return tuple(int(v) for v in inputs[d.name].state(f"{op}({x})", i)[cols])

    return be.Method("d2l", phi, lambda d, i, x, a, j: be._move(d.view(i), a), "")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=9)
    ap.add_argument("--time", action="store_true", help="time one selection step and stop")
    a = ap.parse_args(argv)
    root = Path(GHN_BW).with_name(f"bw_k{a.k}")
    out = be.OUT / f"abstractions/d2l_k{a.k}_nobfs"
    data = {n: be.load(n) for n in (be.TRAIN, *be.TESTS)}
    res: dict = {}
    jobs = []
    for op in be.OPS:
        names = feature_names(root / op / FEATURES)
        dirs = {be.TRAIN: root / op, **{n: root / f"test_{n}" / op for n in be.TESTS}}
        for d in dirs.values():
            if Path((d / "grl_features.txt").read_text().strip()) != root / op / FEATURES:
                raise ValueError(f"{d} was not evaluated with the training features")
        inputs = {n: GRLInputs(d, len(names)) for n, d in dirs.items()}
        rows = be.rows_of(data[be.TRAIN], op)
        fu = BWUnsafe(rows, data[be.TRAIN], inputs[be.TRAIN])
        if a.time:
            x, _ = fu.ids(list(range(5)), None)
            t0, n = time.time(), min(100, len(names))
            for c in range(n):
                fu.evaluate_ids(_refine(x, fu.xcode[:, c]), fu.b0)
            one = (time.time() - t0) / n
            print(f"{op} k={a.k}: {len(names)} features, {fu.n} states, {one * 1000:.1f} ms per "
                  f"evaluation, {one * len(names):.0f} s per added feature", flush=True)
            continue
        out.mkdir(parents=True, exist_ok=True)
        print(op, len(names), "features in use; greedy on the training layouts", flush=True)
        t0 = time.time()
        sub = greedy(fu, list(range(len(names))))
        print(f"greedy: {len(sub)} features in {time.time() - t0:.0f}s", flush=True)
        (out / f"{op}_features_greedy.txt").write_text("".join(names[c] + "\n" for c in sub))
        for label, cols in (("all", list(range(len(names)))), ("greedy", sub)):
            m = method(op, inputs, cols)
            _table, st = be.train(m, data[be.TRAIN], op)
            u, _us, nx = fu.evaluate(cols)
            if (st["unsafe"], st["abstract_states"]) != (u, nx):
                raise RuntimeError(f"fast scorer disagrees with bw_eval.train: {st} {(u, nx)}")
            q = be.q_init(m, data[be.TRAIN], op)
            r = {"features": [names[c] for c in cols], "n_features": len(cols), **st,
                 "zero_shot": {n: best_available(m, q, d, op) for n, d in data.items()}}
            res.setdefault(op, {})[label] = r
            print(op, label, len(cols), st, {n: (round(z["success_random"], 3), round(z["coverage"], 3))
                                             for n, z in r["zero_shot"].items()}, flush=True)
            name = f"D2L k={a.k} {label} ({len(cols)} features, {nx} states, {u} unsafe)"
            for s in be.TESTS:
                fp.RUNS[(op, s, name)] = (be.env_of(m, data[s], op), q,
                                          float(np.mean(list(q.values()))))
    if a.time:
        return 0
    (out / "scores.json").write_text(json.dumps(res, indent=1))
    jobs = [(*k, mode, sd) for k in fp.RUNS for mode in ("warm", "cold") for sd in fp.SEEDS]
    with mp.get_context("fork").Pool(a.jobs) as pool:
        got = dict(pool.imap_unordered(fp.one, jobs, chunksize=1))
    curves: dict = {}
    saved = json.loads((be.OUT / "runs/few_shot/fewshot_picks.json").read_text())["curves"]
    for op in be.OPS:
        for s in be.TESTS:
            ours = next(iter(saved[op][s].items()))
            curves.setdefault(op, {})[s] = {ours[0]: ours[1], **{
                n: {m: [got[(o, t, n, m, sd)] for sd in fp.SEEDS] for m in ("warm", "cold")}
                for o, t, n in fp.RUNS if (o, t) == (op, s)}}
    report(curves, fp.STEPS, out, f"Box World few-shot: tabular D2L k={a.k} without BFS features",
           "Protocol of bw_fewshot_picks (bw_eval.fewshot to 50,000 steps). 5 seeds.")
    print("ALL DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
