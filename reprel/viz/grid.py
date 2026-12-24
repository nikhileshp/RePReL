"""Policies and episodes of MiniGrid, Dungeon World, Office, CraftWorld and Gold Miner.

    PYTHONHASHSEED=0 GRID_SAMPLED=1 python -m reprel.viz.grid <domain> [jobs] [method ...]

Learns every policy of ``grid_task`` again, stops if a zero-shot score or a few-shot curve is not
the saved one, and keeps the policies and the episodes of ``record.EPISODES`` starts. GRL needs its
networks (``grid_task nets <domain> <operator>``).
"""

from __future__ import annotations

import ast
import json
import multiprocessing as mp
import random
import sys
from pathlib import Path

from reprel.rddl import grid_domains as gd
from reprel.rddl import grid_run as gr
from reprel.rddl import grid_task as gt

from . import record as rc

FEATURES: dict[tuple[str, str], dict[str, list[str]]] = {}  # (method, operator); set before fork
INPUTS = "the network reads the k = 9 description-logic features and the action, no abstraction"


def _parts(v) -> tuple[str, ...]:  # noqa: ANN001
    """The values of an abstract state or action (proposed code returns the repr of a tuple)."""
    if isinstance(v, str):
        try:
            v = ast.literal_eval(v)
        except (ValueError, SyntaxError):  # a set
            return (v,)
    return tuple(rc.text(x) for x in v) if isinstance(v, tuple) else (rc.text(v),)


def decision(task: gt.Task, agent, method: str, node: gt.Node) -> rc.Decision:  # noqa: ANN001
    op, m = node
    env = task.envs[op]
    s = env.members[m][1]
    acts = [str(a) for a, *_ in env.rows(m)]
    if method == "flat":
        name, layout = None, env.members[m][0]
    else:
        i = env.members[m][0]
        name, layout = str(env.instances[i].op), task.layout[op][i]
    atoms = tuple(sorted(map(str, s.atoms)))
    if not isinstance(agent, gt.Table) or method in ("flat", "none"):
        x, bs = None, [(a,) for a in acts]
    else:
        x, bs = agent.v.code(env, m)
        x, bs = _parts(x), [_parts(b) for b in bs]
    if isinstance(agent, gt.Table) and method != "flat":
        known = [p < agent.v.seen for p in agent.v.pairs(env, m)]
        seen = any(known)
    else:
        known, seen = [True] * len(acts), True
    return rc.Decision(name, str(layout), atoms, x, seen,
                       tuple(zip(acts, bs, known, strict=True)))


def replay(task: gt.Task, agents: dict, method: str, mode: str, seed: int, k: int,
           node: gt.Node, n: int, keep: bool) -> tuple[str, rc.Episode | None]:
    """The episode of ``grid_task.score`` from start ``k``."""
    rng, how, steps, last = random.Random(1000 * seed + k), "slow", [], None
    for _ in range(2 * n):
        op, m = node
        agent, env = agents[op], task.envs[op]
        rows = agent.best(env, m)
        r = rng.choice(rows) if rows else -1
        if keep:
            q = agent.values(env, m)
            steps.append((decision(task, agent, method, node), r,
                          [None if v is None else round(float(v), 3) for v in q]))
        if not rows:
            how = "unseen"
            last = env.members[m][1]
            break
        last = env.rows(m)[r][2]
        node = task.step(node, r)[1]
        if node in (gt.DONE, gt.FAILED):
            how = node
            break
    if not keep:
        return how, None
    return how, rc.Episode(mode, seed, k, n, steps, how, tuple(sorted(map(str, last.atoms))))


def policy(agent) -> dict:  # noqa: ANN001
    """What the agent learned, without the task's objects."""
    if isinstance(agent, gt.Net):
        return {"weights": agent.net.p, "table": agent.table}
    ids = {} if isinstance(agent.v, gt.Ground) else {i: k for k, i in agent.v.ids.items()}
    return {"default": agent.v.default,
            "q": [(*map(_key, ids[p]), q) if p in ids else (p, q) for p, q in agent.q.items()]}


def _key(v) -> object:  # noqa: ANN001
    return repr(v) if not isinstance(v, str) else v


def job(j: tuple) -> tuple:
    method, name, t, seed = j
    curves, out = {}, []
    modes = ("cold",) if method == "flat" else ("zero", "warm")
    for mode in modes:
        for (m, _op), v in gt.VALUES.items():  # as in the process of its own that a mode had
            if m == method:
                v._pairs.clear()  # keyed by id(env), which the next task can reuse
                v.ids = {k: i for k, i in v.ids.items() if i < v.seen}
        task = (gt.Flat if method == "flat" else gt.Task)(name, t)
        starts = [(task.enter(k, s), n) for k, s, n in gt.STARTS[t]]
        agents = gt._agents(method, mode, name, seed)
        if mode == "zero":
            curves[mode] = gt.score(task, agents, starts, (seed,))
        else:
            curves[mode] = gt.learn(task, agents, starts, seed)
            rc.save({op: policy(a) for op, a in agents.items()}, "policies", name,
                    rc.slug(t, method, f"s{seed}") + ".pkl.gz")
        keep, done = rc.picked(len(starts)), 0
        for k, (node, n) in enumerate(starts):
            how, e = replay(task, agents, method, mode, seed, k, node, n, k in keep)
            done += how == gt.DONE
            if e:
                out.append(e)
        want = curves[mode]["done"] if mode == "zero" else curves[mode][-1]
        if round(done / len(starts), 4) != want:
            raise ValueError(f"{j} {mode}: replayed {done / len(starts)}, scored {want}")
    return j, curves, out


def features(method: str, ops: list[str]) -> dict:
    if method == "flat":
        return {"": {"phi": ["ground state"], "psi": ["ground action"]}}
    if method == "grl":
        return {op: {"phi": [INPUTS], "psi": ["ground action"]} for op in ops}
    return {op: FEATURES[method, op] for op in ops}


def run(name: str, jobs: int, only: list[str]) -> None:
    saved = json.loads(gt.result_file(name).read_text())["methods"]
    gt.STARTS = {t: gt.saved_starts(name, t) for t in gd.grid(name).tests}
    methods = only or [m for m in saved if m != "random" and not m.startswith("old_")]
    methods = [m for m in methods if not all(
        Path(rc.STORE / "raw" / name / (rc.slug(t, m) + ".pkl.gz")).exists() for t in gt.STARTS)]
    gt.VALUES = {}
    for op in gt.OPS[name]:
        train = gr.training(name, op)
        skip = {"d2l_greedy_k5", "d2l_greedy_k9", "initial", *saved} - set(methods)
        for n, info, code in gr.methods(name, op, train, skip, lambda *_: None):
            if n in methods:
                gt.VALUES[n, op] = gr.Values(train, code)
                FEATURES[n, op] = {"phi": info["phi"], "psi": list(info["psi"])}
        print(name, op, "training values ready", flush=True)
    if "grl" in methods:
        gt.NETS = gt.load_nets(name)
    todo = [(m, name, t, sd) for m in methods for t in gt.STARTS for sd in gt.SEEDS]
    got: dict[tuple[str, str], rc.Recording] = {}
    count: dict = {}
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for (m, _, t, sd), curves, eps in pool.imap_unordered(job, todo):
            old = {mode: saved[m][t][mode][str(sd)] for mode in curves}
            same = curves == old
            print(name, m, t, sd, "identical" if same else f"DIFFERENT {curves} {old}", flush=True)
            r = got.setdefault((m, t), rc.Recording(name, t, m, features(m, gt.OPS[name])))
            if not same:
                gap = max((abs(a - b) for a, b in zip(curves.get("warm", []), old.get("warm", []),
                                                      strict=True)), default=0)
                r.note += f"seed {sd}, by up to {gap:.0%} of the starts while learning. "
            for mode, c in curves.items():
                r.success.setdefault(mode, {})[sd] = c["done"] if mode == "zero" else c[-1]
            r.episodes += eps
            count[m, t] = count.get((m, t), 0) + 1
            if count[m, t] == len(gt.SEEDS):
                rc.save_recording(got.pop((m, t)))


def main(argv: list[str]) -> int:
    run(argv[0], int(argv[1]) if len(argv) > 1 else 2, argv[2:])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
