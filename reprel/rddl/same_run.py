"""D2L and GRL on the shared facts (``same_facts``), and every method's score on larger maps, for
the five grid domains (results/studies/same_facts/PLAN.md).

    export GRID_SAMPLED=1 PYTHONHASHSEED=0
    python -m reprel.rddl.same_run d2l DOMAIN OP VERSION [seconds]   # features of size <= 8
    python -m reprel.rddl.same_run grl DOMAIN OP VERSION [jobs]      # needs d2l's pool; 5 seeds
    python -m reprel.rddl.same_run score DOMAIN VERSION [jobs] [zero|warm]

An infinite distance is a large number for D2L and 0 for GRL's network, as in their code.
"""

from __future__ import annotations

import functools
import json
import multiprocessing as mp
import os
import pickle
import sys
from pathlib import Path

import numpy as np

from . import grid_domains as gd
from . import grid_methods as gm
from . import grid_run as gr
from . import grid_task as gt
from . import planning_grl as grl
from . import prompt_larger as pl
from . import same_facts as sf
from . import same_prompt as sp

HOME = Path("results/studies/same_facts")
K = 8
PROPOSALS = os.environ.get("SAME_PROPOSALS", "proposals")  # the LLM runs to score, under HOME


def score_file(version: str, name: str) -> Path:
    """Scores are kept per set of LLM runs; a new set starts with the scores of D2L and GRL."""
    old = HOME / version / "score" / f"{name}.json"
    f = old if PROPOSALS == "proposals" else HOME / version / f"score_{PROPOSALS}" / f"{name}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    if not f.exists() and old.exists():
        f.write_text(json.dumps({k: x for k, x in json.loads(old.read_text()).items()
                                 if not k.startswith("llm")}))
    return f


def llm_runs(name: str, ops: list[str], version: str, res: dict) -> dict[int, dict[str, list]]:
    """Run -> operator -> its working candidates. A complete run without a working candidate for
    some operator fails the whole task: it is noted in ``res`` and counts as 0."""
    out = {}
    for n in range(5):
        hist = {op: sp.scored(HOME / PROPOSALS, name, op, version, n) for op in ops}
        if not all(hist.values()):
            print(name, version, "LLM run", n, "is not complete", flush=True)
            continue
        good = {op: [x for x in h if "error" not in x["result"]] for op, h in hist.items()}
        if all(good.values()):
            out[n] = good
        else:
            res[f"llm_{n}|failed"] = [op for op, h in good.items() if not h]
            print(name, version, "LLM run", n, "has no working candidate:", res[f"llm_{n}|failed"])
    return out


def d2l_file(version: str, name: str, op: str, k: int = K) -> Path:
    f = HOME / version / "d2l" / f"{name}_{op}_k{k}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    return f


def net_file(version: str, name: str, op: str) -> Path:
    f = HOME / version / "grl" / f"{name}_{op}.pkl"
    f.parent.mkdir(parents=True, exist_ok=True)
    return f


class ForGRL(sf.Feature):
    def evaluate(self, *a) -> int:  # noqa: ANN002
        n = super().evaluate(*a)
        return 0 if n == sf.FAR else n


class DL(sf.DL):
    """``sf.DL`` whose parsed features have finite values too."""

    def __init__(self, train: gm.Train, version: str, kind: type = sf.Feature) -> None:
        super().__init__(train, version)
        plain, wrap = self.factory, kind

        class Factory:
            @staticmethod
            def parse_boolean(n: str):  # noqa: ANN205
                return sf.Enough.parse(self, n) if n.startswith(sf.Enough.HEAD) else (
                    plain.parse_boolean(n))

            @staticmethod
            def parse_numerical(n: str) -> sf.Feature:
                return wrap(sf.Level(self, n) if n in ("n_fuel", "n_tank") else
                            plain.parse_numerical(n))
        self.parser = Factory


def use(version: str, kind: type = sf.Feature) -> None:
    """From now on the grid code works on the shared facts in this version."""
    sp.use(version)
    gr.d2l_file = functools.partial(d2l_file, version)

    def make(train: gm.Train) -> DL:
        dl = DL(train, version, kind)
        if kind is ForGRL:  # ``gr.Inputs`` only parses, it does not generate
            dl.factory = dl.parser
        return dl
    gm.DL = make


def d2l_code(train: gm.Train, version: str, features: list[str]) -> gm.CodeFn:
    dl = DL(train, version)
    dl.factory = dl.parser
    return gm.dl_code(dl, features)


def _inputs(name: str, op: str, version: str) -> tuple[gr.Inputs, gm.Train]:
    train = gr.training(name, op)
    names = json.loads(d2l_file(version, name, op).read_text())["pool_names"]
    return gr.Inputs(train, names), train


def train_nets(name: str, op: str, version: str, jobs: int) -> None:
    """After ``use(version, ForGRL)``."""
    gt.GRL_TRAIN = _inputs(name, op, version)
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        got = dict(pool.imap_unordered(gt._net, gr.SEEDS))  # noqa: SLF001
    net_file(version, name, op).write_bytes(pickle.dumps((gt.GRL_TRAIN[0].scale, got)))
    print(name, op, version, "networks saved", flush=True)


# ------------------------------------------------------------------ scoring
def score(name: str, version: str, jobs: int, modes: tuple[str, ...]) -> None:
    """Every method that is complete for all operators of the domain; saved after each job."""
    use(version)
    ops = gt.OPS[name]
    trains = {op: gr.training(name, op) for op in ops}
    gt.STARTS = {t: gt.saved_starts(name, t) for t in gd.grid(name).tests}
    gt.VALUES = {}
    files = {op: d2l_file(version, name, op) for op in ops}
    d2l = {op: json.loads(f.read_text()) for op, f in files.items() if f.exists()}
    for kind in ("maxsat", "greedy"):
        if all("features" in d2l.get(op, {}).get(kind, {}) for op in ops):
            for op in ops:
                gt.VALUES[kind, op] = gr.Values(
                    trains[op], d2l_code(trains[op], version, d2l[op][kind]["features"]))
    f = score_file(version, name)
    res = json.loads(f.read_text()) if f.exists() else {}
    for n, hist in llm_runs(name, ops, version, res).items():
        for rule, key in pl.RULES.items():
            for op, h in hist.items():
                for x in h:
                    x["result"]["growth"] = {"new": x["result"].get("new", 0)}
                best = min(h, key=lambda x, key=key: key(x["result"]))
                gt.VALUES[f"llm{rule}_{n}", op] = gr.Values(
                    trains[op], sp.gp.candidate_code(best["cand"]))
    methods = sorted({m for m, _ in gt.VALUES})
    if all(net_file(version, name, op).exists() for op in ops):
        gm_dl = gm.DL
        use(version, ForGRL)
        gt.NETS = {}
        for op in ops:
            inp, _ = _inputs(name, op, version)
            for seed, p in pickle.loads(net_file(version, name, op).read_bytes())[1].items():  # noqa: S301
                net = grl.MLP(inp.size, np.random.default_rng(seed))
                net.p = p
                gt.NETS[op, seed] = (inp, net)
        gm.DL = gm_dl
        methods.append("grl")
    f.write_text(json.dumps(res))
    todo = [(m, name, t, mode, s) for mode in modes for s in gr.SEEDS for t in gt.STARTS
            for m in methods if f"{m}|{t}|{mode}|{s}" not in res]
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for (m, _, t, mode, s), r in pool.imap_unordered(gt._job, todo):  # noqa: SLF001
            res[f"{m}|{t}|{mode}|{s}"] = r
            f.write_text(json.dumps(res))
            print(m, t, mode, s, r if mode == "zero" else r[-1], flush=True)


def main(argv: list[str]) -> int:
    if not gr.SAMPLED:
        raise SystemExit("set GRID_SAMPLED=1")
    cmd, name, *a = argv
    if cmd == "d2l":
        op, version = a[:2]
        use(version)
        gr.select(name, op, K, float(a[2]) if len(a) > 2 else 600)
    elif cmd == "grl":
        op, version = a[:2]
        use(version, ForGRL)
        train_nets(name, op, version, int(a[2]) if len(a) > 2 else 5)
    elif cmd == "score":
        score(name, a[0], int(a[1]) if len(a) > 1 else 4, tuple(a[2:3]) or ("zero", "warm"))
    else:
        raise SystemExit(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
