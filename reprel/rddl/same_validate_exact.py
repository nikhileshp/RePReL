"""Held-out validation in Taxi and Box World, two ways: among all 12 candidates of a run and
operator, or among its safe ones (all 12 if none is safe). See ``same_validate``. No LLM call.

    export PYTHONHASHSEED=0 SAME_PROPOSALS=proposals_v2
    python -m reprel.rddl.same_validate_exact validate DOMAIN VERSION [jobs]
    python -m reprel.rddl.same_validate_exact test DOMAIN VERSION SET [jobs]

Validation: Taxi on five_2p, Box World on eight. An operator is run alone from up to 200 states of
the whole task's model in which the plan starts it, up to twice its fewest steps.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import random
import sys

import numpy as np

from . import grid_domains as gd
from . import grid_run as gr
from . import grid_task as gt
from . import prompt_larger as pl
from . import same_exact as se
from . import same_run as sr
from . import same_validate as sv

SET = {"taxi": "five_2p", "boxworld": "eight"}
if os.environ.get("BOXWORLD_NEW"):  # 4 new validation maps instead of 1
    SET["boxworld"] = "eight few"
N = 200
TRAIN: dict = {}
TASK: se.Task
STARTS: dict = {}


def fewest(env: se.Env) -> np.ndarray:
    """Fewest steps from every member to the operator's end (inf: cannot be reached)."""
    n = len(env.members)
    d = np.full(n, np.inf)
    rows = [(m, j) for m in range(n) for _, j, _ in env.rows(m)]
    m, j = np.array(rows).T
    while True:
        new = d.copy()
        np.minimum.at(new, m, 1 + np.where(j == gd.SUCCESS, 0, np.where(j >= 0, d[j], np.inf)))
        if np.array_equal(new, d):
            return d
        d = new


def starts(env: se.Env) -> list[tuple[int, int]]:
    d = fewest(env)
    ok = np.flatnonzero(np.isfinite(d))
    return [(int(m), int(d[m])) for m in np.random.default_rng(0).permutation(ok)[:N]]


def _values(dom: str, op: str, h: dict) -> gr.Values:
    return gr.Values(TRAIN[op], se.llm_code(dom, h["cand"]))


def _validate(j: tuple) -> tuple:
    dom, n, op, h = j
    env = TASK.env[op]
    return n, op, sv.cid(h), gr.share(env, STARTS[op], _best(_values(dom, op, h), env), gr.SEEDS)


def _best(v: gr.Values, env: se.Env):  # noqa: ANN202
    t = gt.Table(v, "zero")
    return lambda m: t.best(env, m)


def setup(dom: str, version: str, name: str) -> None:
    global TASK
    se.use(version)
    TRAIN.update({op: se.training(dom, op) for op in se.OPS[dom]})
    TASK = se.Task(dom, name)


def candidates(dom: str, version: str) -> dict:
    return sr.llm_runs(dom, list(se.OPS[dom]), version, {})


def validate(dom: str, version: str, jobs: int) -> None:
    setup(dom, version, SET[dom])
    STARTS.update({op: starts(env) for op, env in TASK.env.items()})
    f = sv.HOME / "validation" / f"{dom}_{version}{'_new' * (' ' in SET[dom])}.json"
    res = sv.read(f)
    todo = [(dom, n, op, h) for n, ops in candidates(dom, version).items()
            for op, hs in ops.items() for h in hs if f"{n}|{op}|{sv.cid(h)}" not in res]
    with mp.get_context("fork").Pool(jobs) as pool:
        for n, op, c, r in pool.imap_unordered(_validate, todo):
            res[f"{n}|{op}|{c}"] = r
            sv.write(f, res)
    print(dom, version, len(res), "candidates", flush=True)


def picks(dom: str, version: str) -> dict[str, dict[str, dict]]:
    val = sv.read(sv.HOME / "validation" / f"{dom}_{version}{'_new' * (' ' in SET[dom])}.json")
    out: dict = {}
    for n, ops in candidates(dom, version).items():
        for op, hs in ops.items():
            def held(h: dict) -> tuple:
                r = val[f"{n}|{op}|{sv.cid(h)}"]  # noqa: B023
                return -round(r["twice"], 2), round(r["unseen"], 2), *pl.RULES[""](h["result"])
            safe = [h for h in hs if h["result"]["unsafe"] == 0]
            for rule, key, of in (("now", lambda h: pl.RULES[""](h["result"]), hs),
                                  ("now-fewest", lambda h: pl.RULES["-fewest"](h["result"]), hs),
                                  ("held-all", held, hs), ("held-safe", held, safe or hs)):
                out.setdefault(f"{rule}_{n}", {})[op] = min(of, key=key)
    return out


def _test(j: tuple) -> tuple:
    dom, ids, ops, s = j
    agents = {op: gt.Table(_values(dom, op, h), "zero") for op, h in ops.items()}
    return ids, s, se.success(TASK, agents, random.Random(s))


def test(dom: str, version: str, name: str, jobs: int) -> None:
    setup(dom, version, name)
    ps = picks(dom, version)
    names = {k: f"{k.rpartition('_')[2]}:" + ",".join(sv.cid(p[op]) for op in se.OPS[dom])
             for k, p in ps.items()}
    sv.write(sv.HOME / "test" / f"{dom}_{version}{'_new' * (' ' in SET[dom])}_picks.json", {k: {
        "id": names[k], "safe": {op: h["result"]["unsafe"] == 0 for op, h in p.items()},
        "states": {op: h["result"]["abstract_states"] for op, h in p.items()}}
        for k, p in ps.items()})
    f = sv.HOME / "test" / f"{dom}_{version}_{name.replace(' ', '_')}.json"
    res = sv.read(f)
    todo = {(names[k], s): (dom, names[k], p, s) for k, p in ps.items() for s in gr.SEEDS
            if f"{names[k]}|{s}" not in res}
    with mp.get_context("fork").Pool(jobs) as pool:
        for i, s, r in pool.imap_unordered(_test, todo.values()):
            res[f"{i}|{s}"] = r
            sv.write(f, res)
    for rule in ("now", "now-fewest", "held-all", "held-safe"):
        x = [np.mean([res[f"{names[f'{rule}_{n}']}|{s}"] for s in gr.SEEDS]) for n in range(5)
             if f"{rule}_{n}" in names]
        print(dom, version, name, f"{rule:10}", np.mean(x).round(3), np.round(x, 2), flush=True)


def main(cmd: str, dom: str, version: str, *a: str) -> int:
    if cmd == "validate":
        validate(dom, version, int(a[0]) if a else 4)
    else:
        test(dom, version, a[0], int(a[1]) if len(a) > 1 else 4)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
