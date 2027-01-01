"""D2L with its slack (``d2l_slack``) in the seven domains of ``same_facts``: selection, validation
maps and the new test maps. Its candidates are the feature sizes 4 to 8, as before.

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 BOXWORLD_NEW=1
    python -m reprel.rddl.same_d2l_slack select DOMAIN OP [seconds] [workers] [sizes]
    python -m reprel.rddl.same_d2l_slack redo DOMAIN OP SIZE [seconds] [workers]
    python -m reprel.rddl.same_d2l_slack validate DOMAIN [jobs]
    python -m reprel.rddl.same_d2l_slack test DOMAIN [jobs]

The policy is D2L's own: a random one of the actions whose class is good, and a stop if there is
none. "+q": where there is none, the action with the highest mean Q-value among those that
training showed. Which of the two and which size is used is picked on the validation maps.

``D2L_TAG=_k7`` keeps a second set of results with sizes 4 to 7: ``redo`` copies the first set and
searches a size that the solver did not finish there again with more time.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

from . import d2l_slack as ds
from . import grid_domains as gd
from . import grid_methods as gm
from . import grid_run as gr
from . import grid_task as gt
from . import planning_d2l as d2
from . import same_exact as se
from . import same_run as sr
from . import same_validate as sv
from . import same_validate_d2l as vd
from . import same_validate_exact as sx
from .taxi_exact import GAMMA, TERMINAL_REWARD

V = os.environ.get("SAME_VERSION", "through")
DELTA = int(os.environ.get("D2L_DELTA", "2"))
FIRST = sv.HOME / f"d2l_slack{DELTA}"
HOME = sv.HOME / f"d2l_slack{DELTA}{os.environ.get('D2L_TAG', '')}"
KS = (4, 5, 6, 7, 8)
RULES = ("", "+q")


def pool(train: gm.Train, dom: str, op: str, k: int) -> gm.Pool:
    """The saved features of size <= k."""
    names = json.loads(sr.d2l_file(V, dom, op).read_text())["pool_names"]
    dl = gm.DL(train)

    def saved(*_: object) -> list:
        make = {True: dl.parser.parse_boolean, False: dl.parser.parse_numerical}
        fs = [make[n.startswith("b_")](n) for n in names]
        return [f for f in fs if f.compute_complexity() <= k]
    dl.generate = saved
    return gm.pool(dl, train, k)


def steps_left(q: np.ndarray) -> np.ndarray:
    """The number of steps to the goal that a Q-value of the grid domains stands for (the domains
    are deterministic: d - 1 steps of STEP_REWARD, then the last one with the terminal reward)."""
    d = np.arange(1, 600)
    v = gd.STEP_REWARD * (1 - GAMMA**d) / (1 - GAMMA) + GAMMA ** (d - 1) * TERMINAL_REWARD
    at = np.clip(np.searchsorted(-v, -q), 0, len(d) - 1)
    lower = np.clip(at - 1, 0, None)
    near = np.where(np.abs(v[lower] - q) < np.abs(v[at] - q), lower, at)
    return np.where(np.abs(v[near] - q) < 1e-6, d[near], ds.DEAD)


def model(train: gm.Train, exact: bool) -> tuple[np.ndarray, np.ndarray]:
    """Where every row leads and every node's fewest steps, as ``d2l_slack.Problem`` has them."""
    nxt = train.row_next
    out = np.unique(nxt[nxt >= train.n])
    to = np.where(nxt == gd.SUCCESS, -1, np.where(nxt < 0, -2, nxt))
    to = np.where(nxt >= train.n, train.n + np.searchsorted(out, nxt), to)
    start = np.full(train.n + len(out), ds.DEAD)
    exact = exact and not len(out)  # sampled Taxi and Box World also have states beyond the data
    if not exact:  # a state that was seen but not kept: its learned Q-value gives its distance
        d = steps_left(train.row_q)
        far = to >= train.n
        np.minimum.at(start, to[far], np.where(d[far] < ds.DEAD, d[far] - 1, ds.DEAD))
    dist = ds.distances(train.n, train.row_m, to, start)
    if not exact:
        best = np.full(train.n, ds.DEAD)
        np.minimum.at(best, train.row_m, steps_left(train.row_q))
        if (best != dist[:train.n]).any():
            raise RuntimeError("the distances do not agree with the Q-values")
    return to, dist


def problem(train: gm.Train, p: gm.Pool, exact: bool) -> ds.Problem:
    to, dist = model(train, exact)
    nxt = train.row_next
    goal = (p.dst[nxt == gd.SUCCESS] != 0).astype(np.int8)
    goal = d2.unique_rows(goal)[0] if len(goal) else goal  # none in very small data
    live = d2.unique_rows(p.nz)[0]
    codes = np.empty(p.chg.shape, np.int8, order="F")  # by column, to save memory
    for c in range(codes.shape[1]):
        codes[:, c] = 3 * p.nz[train.row_m, c] + p.chg[:, c]
    return ds.Problem(train.n, train.row_m, to, dist, codes, train.row_name, goal, live,
                      np.array([f.compute_complexity() for f in p.feats]))


def out(dom: str, op: str) -> Path:
    return HOME / V / f"{dom}_{op}.json"


def setup(dom: str) -> None:
    (se if dom in se.OPS else sr).use(V)


def redo(dom: str, op: str, k: int, seconds: float, workers: int) -> None:
    """Copies the first set up to size k. If the solver did not finish size k there, searches it
    again from every selection that is known. A size that has been redone is not run again."""
    if HOME == FIRST:
        raise SystemExit("set D2L_TAG, so that the first results are kept")
    first, now = sv.read(FIRST / V / f"{dom}_{op}.json"), sv.read(out(dom, op))
    done = lambda n: first[n]["status"] == "OPTIMUM"  # noqa: E731
    rank = lambda c: (c["states_left_out"], c["cost"])  # noqa: E731
    small, large = f"k{k - 1}", f"k{k + 1}"
    if done(small) and done(large) and rank(first[small]) == rank(first[large]) and \
            not first[small]["states_left_out"]:
        first[f"k{k}"] = {**first[small], "from": small}  # the optimum lies between equal ones
    todo = not done(f"k{k}") and f"k{k}" not in now
    keep = {n: c for n, c in first.items() if int(n[1:]) < k or (int(n[1:]) == k and not todo)}
    sv.write(out(dom, op), {**keep, **now})
    if todo:
        select(dom, op, seconds, workers, (k,), same=True)
        now = sv.read(out(dom, op))
        if not now[f"k{k}"]["features"] or rank(first[f"k{k}"]) < rank(now[f"k{k}"]):
            sv.write(out(dom, op), {**now, f"k{k}": {
                **first[f"k{k}"], "from": "first set",
                "again": {n: y for n, y in now[f"k{k}"].items() if n not in ("good", "features")}}})


def select(dom: str, op: str, seconds: float, workers: int, sizes: tuple[int, ...],
           same: bool = False) -> None:
    """Small sizes first: a size starts from the features of the size before it and from the saved
    selection with optimal transitions only. Sizes under 8 get a third of ``seconds``, or all of it
    with ``same``."""
    setup(dom)
    train = vd.training(dom, op)
    p = pool(train, dom, op, max(sizes))
    names = [str(f) for f in p.feats]
    size = np.array([f.compute_complexity() for f in p.feats])
    whole = problem(train, p, dom in se.OPS)
    strict = json.loads(sr.d2l_file(V, dom, op).read_text())["maxsat"].get("features", [])
    for k in sizes:
        at = np.flatnonzero(size <= k)
        index = {names[c]: i for i, c in enumerate(at)}
        starts = [strict, *(x["features"] for f in dict.fromkeys(
            (FIRST / V / f"{dom}_{op}.json", out(dom, op))) for x in sv.read(f).values())]
        t0 = time.time()
        r = ds.search(ds.Problem(**{**vars(whole), "codes": whole.codes[:, at],
                                    "goal": whole.goal[:, at], "live": whole.live[:, at],
                                    "cost": size[at]}),
                      [[index[n] for n in fs] for fs in starts if fs and set(fs) <= set(index)],
                      DELTA, seconds if k == 8 or same else seconds / 3, workers,
                      log=lambda s: print(s, flush=True))
        cols = r.pop("chosen", [])
        good = [[str(train.actions[a]), *c] for a, *c in r.pop("good", [])]
        r = {"pool": len(at), "features": [names[at[c]] for c in cols], "good": good, **r}
        print(dom, op, k, json.dumps({x: y for x, y in r.items() if x != "good"}),
              f"{time.time() - t0:.0f}s", flush=True)
        sv.write(out(dom, op), {**sv.read(out(dom, op)), f"k{k}": r})


# ------------------------------------------------------------------ the policy
class Policy:
    """``best(env, member)``: the rows whose class is good."""

    def __init__(self, train: gm.Train, c: dict, rule: str) -> None:
        self.code = sr.d2l_code(train, V, c["features"])
        self.good = {(a, *x) for a, *x in c["good"]}
        self.v = gr.Values(train, self.code) if rule == "+q" else None
        self.memo: dict = {}

    def best(self, env: gd.Env, m: int) -> list[int]:
        key = (id(env), m)
        if key not in self.memo:
            x, bs = self.code(env, m)
            rows = [r for r, (a, *ch) in enumerate(bs) if (
                a, *(3 * int(z) + s + 1 for z, s in zip(x, ch, strict=True))) in self.good]
            if not rows and self.v:
                q = [round(self.v.q0[p], 9) if p < self.v.seen else None
                     for p in self.v.pairs(env, m)]
                top = max((y for y in q if y is not None), default=None)
                rows = [] if top is None else [r for r, y in enumerate(q) if y == top]
            self.memo[key] = rows
        return self.memo[key]


def cheapest(found: dict[str, dict]) -> dict[str, dict]:
    """Size -> its selection. The features of a smaller size are in the pool of a larger one, so
    where the larger search ran out of time with a more expensive selection, or left out more
    states, the smaller size's selection is the larger one's too ("from")."""
    got: dict[str, dict] = {}
    for n in sorted(found):  # k4 to k8
        for m, c in list(got.items()) + [(n, found[n])]:
            if c["features"] and (n not in got or (c["states_left_out"], c["cost"])
                                  < (got[n]["states_left_out"], got[n]["cost"])):
                got[n] = {**c, "from": c.get("from", m)}
    return got


def candidates(dom: str) -> dict[str, dict[str, dict]]:
    """Operator -> size and rule -> the selection. A size without any feature is left out."""
    return {op: {n + rule: {**c, "rule": rule} for n, c in cheapest(sv.read(out(dom, op))).items()
                 for rule in RULES} for op in vd.ops(dom)}


TRAIN: dict = {}
CASES: dict = {}


def alone(env: gd.Env, starts: list[tuple[int, int]], limit: int, best) -> dict:  # noqa: ANN001
    """The operator alone: the share of starts that end in success within the normal step limit
    ("done") and within twice the fewest steps ("twice"), and that stop for want of an action."""
    out = []
    for seed in gr.SEEDS:
        for k, (m, fewest) in enumerate(starts):
            rng, how = random.Random(1000 * seed + k), (0, 0, 0)
            for t in range(1, limit + 1):
                rows = best(env, m)
                if not rows:
                    how = (0, 0, 1)
                    break
                m = env.outcome(env.rows(m)[rng.choice(rows)][1])
                if m < 0:
                    how = (int(m == gd.SUCCESS), int(m == gd.SUCCESS and t <= 2 * fewest), 0)
                    break
            out.append(how)
    return dict(zip(("done", "twice", "unseen"), np.round(np.mean(out, 0), 4).tolist(),
                    strict=True))


def _validate(j: tuple) -> tuple:
    op, n, c = j
    return op, n, alone(*CASES[op], Policy(TRAIN[op], c, c["rule"]).best)


def validate(dom: str, jobs: int) -> None:
    if dom in se.OPS:
        sx.setup(dom, V, sx.SET[dom])
        TRAIN.update(sx.TRAIN)
        CASES.update({op: (env, sx.starts(env), sx.TASK.horizon)
                      for op, env in sx.TASK.env.items()})
    else:
        setup(dom)
        for op in vd.ops(dom):
            TRAIN[op] = vd.training(dom, op)
            env = gr.test_env(dom, op, sv.VALIDATION[dom])
            f = sv.HOME / "validation" / f"starts_{dom}_{op}.json"
            CASES[op] = env, gr.test_starts(env, f), gt.HORIZON
    res: dict = {}
    todo = [(op, n, c) for op, cs in candidates(dom).items() for n, c in cs.items()]
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pl:
        for op, n, r in pl.imap_unordered(_validate, todo):
            res[f"{op}|{n}"] = r
            sv.write(HOME / V / f"validation_{dom}.json", res)
            print(dom, op, n, r, flush=True)


def picks(dom: str) -> dict[str, dict[str, str]]:
    """"paper": all features of size <= 8 and D2L's own policy. "held": per operator the highest
    success on the validation maps within the normal step limit, then fewer unseen states, then the
    fewest failing training states, then the smaller size. "held-twice": the same with success
    within twice the fewest steps, as a check."""
    val = sv.read(HOME / V / f"validation_{dom}.json")
    got: dict = {"paper": {}, "held": {}, "held-twice": {}}
    for op, cs in candidates(dom).items():
        def held(n: str, by: str = "done") -> tuple:
            r, c = val[f"{op}|{n}"], cs[n]  # noqa: B023
            return (-round(r[by], 2), round(r["unseen"], 2),
                    c["stuck"] + c["late"] + c["never"], n)
        got["held"][op] = min(cs, key=held)
        got["held-twice"][op] = min(cs, key=lambda n: held(n, "twice"))  # noqa: B023
        got["paper"][op] = "k8" if "k8" in cs else max(n for n in cs if "+" not in n)
    return got


def _exact(j: tuple) -> tuple:
    i, names, s = j
    cs = candidates(sx.TASK.dom)
    agents = {op: Policy(TRAIN[op], cs[op][n], cs[op][n]["rule"]) for op, n in names.items()}
    return i, s, se.success(sx.TASK, agents, random.Random(s))


class Agent(gt.Table):
    """An operator's policy in ``grid_task``."""

    def __init__(self, p: Policy) -> None:  # noqa: D107
        self.p = p

    def best(self, env: gd.Env, m: int) -> list[int]:
        return self.p.best(env, m)


def _grid(j: tuple) -> tuple:
    i, names, t, s = j
    dom, ops = CASES["dom"], vd.ops(CASES["dom"])
    task = gt.Task(dom, t)
    cs = candidates(dom)
    agents = {op: Agent(Policy(TRAIN[op], cs[op][names[op]], cs[op][names[op]]["rule"]))
              for op in ops}
    starts = [(task.enter(k, x), n) for k, x, n in CASES["starts"][t]]
    return i, t, s, gt.score(task, agents, starts, (s,))["done"]


def test(dom: str, jobs: int) -> None:
    ps = picks(dom)
    ids = {k: ",".join(p.values()) for k, p in ps.items()}
    f = HOME / V / f"test_{dom}.json"
    res = sv.read(f)
    sv.write(HOME / V / f"picks_{dom}.json", ids)
    if dom in se.OPS:
        for t in vd.EXACT_TESTS[dom]:
            todo = {(ids[k], s): (ids[k], p, s) for k, p in ps.items() for s in gr.SEEDS
                    if f"{ids[k]}|{t}|{s}" not in res}
            if not todo:
                continue
            sx.setup(dom, V, t)
            TRAIN.update(sx.TRAIN)
            with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pl:
                for i, s, r in pl.imap_unordered(_exact, todo.values()):
                    res[f"{i}|{t}|{s}"] = r
                    sv.write(f, res)
    else:
        setup(dom)
        CASES["dom"] = dom
        CASES["starts"] = {t: gt.saved_starts(dom, t) for t in sv.TESTS[dom]}
        TRAIN.update({op: vd.training(dom, op) for op in vd.ops(dom)})
        todo = list({(ids[k], t, s): (ids[k], p, t, s) for k, p in ps.items()
                     for t in sv.TESTS[dom] for s in gr.SEEDS
                     if f"{ids[k]}|{t}|{s}" not in res}.values())
        with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pl:
            for i, t, s, r in pl.imap_unordered(_grid, todo):
                res[f"{i}|{t}|{s}"] = r
                sv.write(f, res)
    for k, i in ids.items():
        by: dict = {}
        for key, x in res.items():
            if key.startswith(i + "|"):
                by.setdefault(key.split("|")[1], []).append(x)
        print(dom, f"{k:10}", i, {t: round(float(np.mean(x)), 3) for t, x in by.items()},
              flush=True)


if __name__ == "__main__":
    cmd, name, *a = sys.argv[1:]
    if cmd == "select":
        select(name, a[0], float(a[1]) if len(a) > 1 else 600, int(a[2]) if len(a) > 2 else 4,
               tuple(int(x) for x in a[3].split(",")) if len(a) > 3 else KS)
    elif cmd == "redo":
        redo(name, a[0], int(a[1]), float(a[2]) if len(a) > 2 else 7200,
             int(a[3]) if len(a) > 3 else 4)
    else:
        {"validate": validate, "test": test}[cmd](name, int(a[0]) if a else 4)
