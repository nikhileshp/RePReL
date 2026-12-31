"""D2L on the validation maps of the LLM's candidates (results/studies/validation/PLAN.md). Its
candidates are its settings: greedy with features of size <= 4 to 8, and the saved exact selection.

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 BOXWORLD_NEW=1
    python -m reprel.rddl.same_validate_d2l select DOMAIN OP    # greedy at sizes 4 to 7
    python -m reprel.rddl.same_validate_d2l validate DOMAIN [jobs]
    python -m reprel.rddl.same_validate_d2l test DOMAIN [jobs]
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import random
import sys

import numpy as np

from . import grid_methods as gm
from . import grid_run as gr
from . import grid_task as gt
from . import planning_d2l as d2
from . import same_exact as se
from . import same_run as sr
from . import same_validate as sv
from . import same_validate_exact as sx

V = os.environ.get("SAME_VERSION", "through")
DIR = sv.HOME / ("d2l" if V == "through" else f"d2l_{V}")
KS = (4, 5, 6, 7)
EXACT_TESTS = {"taxi": ("six_walls_2p",), "boxworld": ("three new", "four new", "ten new")}
TRAIN: dict = {}
CASES: dict = {}


def ops(dom: str) -> list[str]:
    return list(se.OPS[dom]) if dom in se.OPS else gt.OPS[dom]


_grid_training = gr.training  # ``same_exact.use`` replaces it for the whole process


def training(dom: str, op: str) -> gm.Train:
    return (se.training if dom in se.OPS else _grid_training)(dom, op)


def out(dom: str, op: str):  # noqa: ANN201
    return DIR / f"{dom}_{op}.json"


def select(dom: str, op: str) -> None:
    """The saved pool of size 8 holds, for every size k, the pool of size k: of equal features it
    keeps the smallest."""
    (se if dom in se.OPS else sr).use(V)
    train = training(dom, op)
    names = json.loads(sr.d2l_file(V, dom, op).read_text())["pool_names"]
    dl = gm.DL(train)

    def saved(*_: object) -> list:
        make = {True: dl.parser.parse_boolean, False: dl.parser.parse_numerical}
        fs = [make[n.startswith("b_")](n) for n in names]
        return [f for f in fs if f.compute_complexity() <= max(KS)]
    dl.generate = saved
    p = gm.pool(dl, train, max(KS))
    size = np.array([f.compute_complexity() for f in p.feats])
    if len(p.feats) != len(saved()):
        raise RuntimeError("the saved pool has equal features")
    res = {}
    for k in KS:
        at = np.flatnonzero(size <= k)
        q = gm.Pool([p.feats[c] for c in at], p.nz[:, at], p.chg[:, at], None)
        cols = d2.greedy(train, q, max_steps=14, log=lambda _: None)
        r = d2._score(train, q, cols)  # noqa: SLF001
        res[f"greedy{k}"] = {"features": [str(q.feats[c]) for c in cols], "pool": len(at),
                             "uncovered": r[0], "abstract_states": r[1], "unsafe": r[2]}
        print(dom, op, k, len(at), "features", len(cols), "chosen", r, flush=True)
        sv.write(out(dom, op), res)


def candidates(dom: str) -> dict[str, dict[str, dict]]:
    res = {}
    for op in ops(dom):
        d = json.loads(sr.d2l_file(V, dom, op).read_text())
        res[op] = {**sv.read(out(dom, op)), "greedy8": d["greedy"], "exact8": d["maxsat"]}
    return res


def _values(dom: str, op: str, c: dict) -> gr.Values:
    return gr.Values(TRAIN[op], sr.d2l_code(TRAIN[op], V, c["features"]))


def _validate(j: tuple) -> tuple:
    dom, op, n, c = j
    env, starts = CASES[op]
    v = _values(dom, op, c)
    if dom in se.OPS:
        return op, n, gr.share(env, starts, sx._best(v, env), gr.SEEDS)  # noqa: SLF001
    return op, n, gr.zero_shot(v, env, starts)


def validate(dom: str, jobs: int) -> None:
    if dom in se.OPS:
        sx.setup(dom, V, sx.SET[dom])
        TRAIN.update(sx.TRAIN)
        CASES.update({op: (env, sx.starts(env)) for op, env in sx.TASK.env.items()})
    else:
        sr.use(V)
        for op in ops(dom):
            TRAIN[op] = training(dom, op)
            env = gr.test_env(dom, op, sv.VALIDATION[dom])
            f = sv.HOME / "validation" / f"starts_{dom}_{op}.json"
            CASES[op] = env, gr.test_starts(env, f)
    res: dict = {}
    todo = [(dom, op, n, c) for op, cs in candidates(dom).items() for n, c in cs.items()]
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for op, n, r in pool.imap_unordered(_validate, todo):
            res[f"{op}|{n}"] = r
            sv.write(DIR / f"validation_{dom}.json", res)
            print(dom, op, n, r, flush=True)


def picks(dom: str) -> dict[str, dict[str, str]]:
    val = sv.read(DIR / f"validation_{dom}.json")
    got: dict = {"greedy8": {}, "exact8": {}, "held": {}}
    for op, cs in candidates(dom).items():
        def held(n: str) -> tuple:
            r = val[f"{op}|{n}"]  # noqa: B023
            return -round(r["twice"], 2), round(r["unseen"], 2), cs[n]["uncovered"], n[-1]  # noqa: B023
        got["greedy8"][op], got["exact8"][op] = "greedy8", "exact8"
        got["held"][op] = min(cs, key=held)
    return got


def _exact(j: tuple) -> tuple:
    dom, key, names, s = j
    cs = candidates(dom)
    agents = {op: gt.Table(_values(dom, op, cs[op][n]), "zero") for op, n in names.items()}
    return key, s, se.success(sx.TASK, agents, random.Random(s))


def test(dom: str, jobs: int) -> None:
    ps = picks(dom)
    ids = {k: ",".join(p.values()) for k, p in ps.items()}
    f = DIR / f"test_{dom}.json"
    res = sv.read(f)
    sv.write(DIR / f"picks_{dom}.json", ids)
    if dom in se.OPS:
        for t in EXACT_TESTS[dom]:
            todo = {(ids[k], s): (dom, ids[k], p, s) for k, p in ps.items() for s in gr.SEEDS
                    if f"{ids[k]}|{t}|{s}" not in res}
            if not todo:
                continue
            sx.setup(dom, V, t)
            TRAIN.update(sx.TRAIN)
            with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
                for i, s, r in pool.imap_unordered(_exact, todo.values()):
                    res[f"{i}|{t}|{s}"] = r
                    sv.write(f, res)
    else:
        sr.use(V)
        gt.STARTS = {t: gt.saved_starts(dom, t) for t in sv.TESTS[dom]}
        TRAIN.update({op: training(dom, op) for op in ops(dom)})
        cs = candidates(dom)
        gt.VALUES = {(ids[k], op): _values(dom, op, cs[op][n]) for k, p in ps.items()
                     for op, n in p.items()}
        todo = [(m, dom, t, "zero", s) for m in sorted(set(ids.values())) for t in sv.TESTS[dom]
                for s in gr.SEEDS]
        with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
            for (m, _, t, _, s), r in pool.imap_unordered(gt._job, todo):  # noqa: SLF001
                res[f"{m}|{t}|{s}"] = r["done"]
                sv.write(f, res)
    for k, i in ids.items():
        by: dict = {}
        for key, x in res.items():
            if key.startswith(i + "|"):
                by.setdefault(key.split("|")[1], []).append(x)
        print(dom, f"{k:8}", i, {t: round(float(np.mean(x)), 3) for t, x in by.items()}, flush=True)


if __name__ == "__main__":
    cmd, name, *a = sys.argv[1:]
    if cmd == "select":
        select(name, a[0])
    else:
        {"validate": validate, "test": test}[cmd](name, int(a[0]) if a else 4)
