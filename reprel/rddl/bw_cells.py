"""The Box World rows that were missing: few-shot to 50,000 steps for the bw_eval baselines, and
D2L's own selection (bw_d2l_maxsat): training unsafe count, strict zero-shot
(bw_zeroshot_ties.best_available) and few-shot (bw_eval.fewshot, 5 seeds, 50,000 steps).

Max-SAT rows: abstract action = signs of change of the selected features (D2L's effects);
abstract state = zero / non-zero of each (D2L's, "qual") or their values ("num").

    uv run python -m reprel.rddl.bw_cells baselines --jobs 4
    uv run python -m reprel.rddl.bw_cells maxsat --op unlock --jobs 4
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from . import bw_eval as be
from . import bw_fewshot_picks as fp
from .bw_d2l import GHN_BW
from .bw_zeroshot_ties import best_available
from .fewshot_report import report

INF = 2**31 - 1


def learn(jobs_n: int) -> dict:
    jobs = [(*k, mode, sd) for k in fp.RUNS for mode in ("warm", "cold") for sd in fp.SEEDS]
    with mp.get_context("fork").Pool(jobs_n) as pool:
        return dict(pool.imap_unordered(fp.one, jobs, chunksize=1))


def curves(got: dict) -> dict:
    out: dict = {}
    for op, s, n in fp.RUNS:
        out.setdefault(op, {}).setdefault(s, {})[n] = {
            m: [got[(op, s, n, m, sd)] for sd in fp.SEEDS] for m in ("warm", "cold")}
    return out


def add(op: str, name: str, m: be.Method, data: dict) -> dict:
    q = be.q_init(m, data[be.TRAIN], op)
    for s in be.TESTS:
        fp.RUNS[(op, s, name)] = (be.env_of(m, data[s], op), q, float(np.mean(list(q.values()))))
    return q


def baselines(jobs: int) -> None:
    data = {n: be.load(n) for n in (be.TRAIN, *be.TESTS)}
    for op in be.OPS:
        for name in ("dfoci", "pddl", "refined", "none"):
            add(op, name, be.builtin(name, op), data)
    c = curves(learn(jobs))
    saved = json.loads((be.OUT / "runs/few_shot/eval" / "results.json").read_text())["methods"]
    for op, sets in c.items():
        for s, runs in sets.items():
            for n, modes in runs.items():
                for m, per_seed in modes.items():
                    if not np.allclose([x[:fp.SHORT] for x in per_seed], saved[n][op]["fewshot"][s][m]):
                        raise ValueError(f"{op} {s} {n} {m}: first 10k steps differ from eval")
    out = be.OUT / "runs/few_shot/eval_50k"
    out.mkdir(parents=True, exist_ok=True)
    report(c, fp.STEPS, out, "Box World baselines, few-shot to 50,000 steps",
           "Protocol of bw_fewshot_picks; the first 10,000 steps equal results/boxworld/runs/few_shot/eval.")
    print("baselines done; first 10k steps identical to eval", flush=True)


def values(op: str, name: str = "sel_maxsat") -> dict[str, dict]:
    """set -> {(grounding, state): selected feature values}"""
    root, out = Path(GHN_BW), {}
    for s in (be.TRAIN, *be.TESTS):
        d = root / op if s == be.TRAIN else root / f"test_{s}" / op
        v = np.load(d / f"{name}.npy")
        v[v == -1] = INF
        off, tab = 0, {}
        for it in json.loads((d / "instances.json").read_text())["instances"]:
            for n, i in enumerate(it["states"]):
                tab[(it["key"], i)] = v[off + n]
            off += len(it["states"])
        out[s] = tab
    return out


def maxsat_method(op: str, kind: str, val: dict[str, dict]) -> be.Method:
    def psi(d: be.Data, i: int, x: str, a: str, j: int) -> tuple:
        t = val[d.name]
        return tuple(int(v) for v in np.sign(t[(f"{op}({x})", j)] - t[(f"{op}({x})", i)]))

    def phi(d: be.Data, i: int, x: str) -> tuple:
        v = val[d.name][(f"{op}({x})", i)]
        return tuple(int(u != 0) for u in v) if kind == "qual" else tuple(int(u) for u in v)

    return be.Method(kind, phi, psi, "")


def maxsat(op: str, jobs: int) -> None:
    data = {n: be.load(n) for n in (be.TRAIN, *be.TESTS)}
    val = values(op)
    out = be.OUT / "abstractions/d2l_maxsat_nobfs" / op
    sel = json.loads((out / "selection.json").read_text())
    res = {"selection": {k: sel[k] for k in sel if k != "selected"}, "n_features": len(sel["selected"])}
    for kind in ("qual", "num"):
        m = maxsat_method(op, kind, val)
        _t, st = be.train(m, data[be.TRAIN], op)
        name = f"D2L Max-SAT, {'zero / non-zero' if kind == 'qual' else 'values'}"
        label = f"{name} ({st['abstract_states']} states, {st['unsafe']} unsafe)"
        q = add(op, label, m, data)
        res[kind] = {**st, "zero_shot": {s: best_available(m, q, d, op) for s, d in data.items()}}
        print(op, label, {s: (round(z["success_random"], 3), round(z["coverage"], 3))
                          for s, z in res[kind]["zero_shot"].items()}, flush=True)
    (out / "scores.json").write_text(json.dumps(res, indent=1))
    report(curves(learn(jobs)), fp.STEPS, out, f"Box World {op}: D2L Max-SAT without BFS features",
           "Protocol of bw_fewshot_picks. 5 seeds.")
    print(op, "maxsat done", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["baselines", "maxsat"])
    ap.add_argument("--op", choices=list(be.OPS))
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args(argv)
    baselines(a.jobs) if a.cmd == "baselines" else maxsat(a.op, a.jobs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
