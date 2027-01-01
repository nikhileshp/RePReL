"""Greedy selection of D2L features with D2L's slack (delta = 2). Our own variant: the published D2L
uses a solver (``d2l_slack``).

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 BOXWORLD_NEW=1
    python -m reprel.rddl.d2l_greedy_slack select DOMAIN OP [jobs]    # every size
    python -m reprel.rddl.d2l_greedy_slack validate DOMAIN [jobs]
    python -m reprel.rddl.d2l_greedy_slack test DOMAIN [jobs]
    python -m reprel.rddl.d2l_greedy_slack fresh DOMAIN [jobs] [slack|solver|d2l]

``d2l``'s greedy counts only optimal transitions as good. Here the good classes (transitions that
the chosen features and the action's name do not tell apart) follow from the features:

  drift(class) = mean of V*(s) - V*(s') over its transitions. A drift of 1 / delta or more gives
  on average at most delta times the fewest steps. A class with a transition into a dead end, or
  one after which delta times the fewest steps is out of reach, is never good.
  policy(features): the classes with a drift of at least t, for the t in ``DRIFTS`` that is best.
  value(features): the chance that a random good transition in every step reaches the goal within
  delta times the fewest steps, mean over the training states (``goal_reaching.chance``).

A step looks at every feature of the pool with a quick score (states with a class of drift
1 / delta), takes the best ``SHORT`` to the full value, and adds the best. It stops when all states
are solved for sure, or when no feature raises the value or the quick score. At the end the solver
looks for a policy on the chosen features that solves every state (``d2l_slack.exists``). Maps,
Two tolerances: with ``TOL`` = 0 the highest value wins. With .01, values that round to the same
hundredth count as equal, the fewest classes win (as the fewest abstract states do in the greedy of
``planning_d2l``), and a feature has to raise the value by .01. ``D2L_TOL`` picks one of the two;
picks and rules are those of ``same_d2l_slack``.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import random
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from . import d2l_slack as ds
from . import goal_reaching as goal
from . import grid_run as gr
from . import grid_task as gt
from . import same_d2l_slack as sd
from . import same_exact as se
from . import same_validate as sv
from . import same_validate_d2l as vd
from . import same_validate_exact as sx
from .same_no_feedback import FIXED, TESTS, alone, per_map

DRIFTS, SHORT, MOST = (1.0, .75, .5, .25), 16, 14
TOL = float(os.environ.get("D2L_TOL", "0.01"))


def home(tol: float) -> Path:
    return sv.HOME / f"d2l_greedy_slack{sd.DELTA}{'_tol' if tol else ''}"


class Judge:
    """Quick score and value of a partition of the transitions."""

    def __init__(self, p: ds.Problem, delta: int) -> None:
        self.p, self.delta = p, delta
        here = p.dist[p.state]
        after = np.where(p.to >= 0, p.dist[p.to], np.where(p.to == -1, 0, ds.DEAD))
        self.alive = p.dist[:p.n] < ds.DEAD
        self.live = here < ds.DEAD
        self.never = self.live & ((after >= ds.DEAD) | (after + 1 > delta * here))
        self.gain = np.where(self.live & ~self.never, here - after, 0).astype(float)

    def drift(self, g: np.ndarray) -> np.ndarray:
        """[class] its drift, -inf if it can never be good."""
        n = np.bincount(g, weights=self.live)
        out = np.bincount(g, weights=self.gain) / np.maximum(n, 1)
        out[(n == 0) | (np.bincount(g, weights=self.never) > 0)] = -np.inf
        return out

    def quick(self, g: np.ndarray) -> int:
        has = np.zeros(self.p.n, bool)
        has[self.p.state[self.drift(g)[g] >= 1 / self.delta - 1e-9]] = True
        return int((has & self.alive).sum())

    def value(self, g: np.ndarray) -> tuple[float, np.ndarray]:
        """(value, good transitions) for the best threshold."""
        d, best = self.drift(g)[g], (-1., np.zeros(len(g), bool))
        for t in DRIFTS:
            good = d >= t - 1e-9
            if good.any():
                v = float(goal.chance(self.p, good, self.delta)[self.alive].mean())
                if v > best[0] + 1e-9:
                    best = v, good
        return best


def refine(g: np.ndarray, code: np.ndarray) -> np.ndarray:
    x = g * 6 + code
    return (np.cumsum(np.bincount(x) > 0) - 1)[x]


def greedy(p: ds.Problem, delta: int = 2, log: Callable = print, tol: float = 0,
           among: np.ndarray | None = None) -> dict:
    j = Judge(p, delta)
    g = np.unique(p.name, return_inverse=True)[1].reshape(-1)
    chosen: list[int] = []
    among = np.arange(len(p.cost)) if among is None else among
    now = (max(j.value(g)[0], 0.), j.quick(g))
    while now[0] < 1 - 1e-9 and len(chosen) < MOST:
        t0 = time.time()
        quick = np.array([-1 if f in chosen else j.quick(g * 6 + p.codes[:, f]) for f in among])
        # the best by quick score, cheap features first
        short = [i for i in np.lexsort((p.cost[among], -quick))[:SHORT] if quick[i] >= 0]
        full = []
        for i in short:
            f = int(among[i])
            h = refine(g, p.codes[:, f])
            v = j.value(h)[0]
            key = (round(v / tol), -int(h.max())) if tol else (round(v, 6), 0)
            full.append((*key, int(quick[i]), -int(p.cost[f]), -f, v))
        *_, q, _, f, v = max(full)
        if v <= now[0] + max(tol, 1e-6) and (q <= now[1] or (tol and now[0] > 0)):
            break
        chosen.append(-f)
        g, now = refine(g, p.codes[:, -f]), (v, q)
        log(f"  + feature {-f}: value {v:.4f}, quick {q} of {int(j.alive.sum())} "
            f"({time.time() - t0:.0f}s)")
    return {"chosen": chosen, "value": now[0], "mask": j.value(g)[1], "group": g}


def finish(p: ds.Problem, r: dict, delta: int, seconds: float) -> dict:
    """The good classes: the solver's if it finds a policy that solves every state."""
    cols, good = sorted(r["chosen"]), r["mask"]
    how = "greedy"
    c = ds.check(p, good, delta)
    if any(c[k].any() for k in ("stuck", "late", "never")):
        e = ds.exists(p, r["group"], delta, seconds)
        how = {True: "solver", False: "greedy, no policy solves all", None: "greedy, undecided"}[
            e["found"]]
        if e["found"]:
            good = np.isin(r["group"], e["good"])
            c = ds.check(p, good, delta)
    v = float(goal.chance(p, good, delta)[p.dist[:p.n] < ds.DEAD].mean())
    return {"chosen": cols, "policy": how, "value": round(v, 4),
            **{k: int(c[k].sum()) for k in ("stuck", "late", "never")},
            "good": sorted({(int(a), *x) for a, x in zip(
                p.name[good], p.codes[good][:, cols].tolist(), strict=True)})}


DATA: tuple


def _select(kt: tuple[int, float]) -> tuple:
    (k, tol), (p, _, _) = kt, DATA
    t0, lines = time.time(), []
    r = greedy(p, sd.DELTA, lines.append, tol, np.flatnonzero(p.cost <= k))
    r = finish(p, r, sd.DELTA, 60)
    r |= {"pool": int((p.cost <= k).sum()), "seconds": round(time.time() - t0, 1)}
    return k, tol, r, lines


def select(dom: str, op: str, jobs: int) -> None:
    """The features of size <= 8 hold those of every smaller size."""
    global DATA
    sd.setup(dom)
    train = vd.training(dom, op)
    pl = sd.pool(train, dom, op, max(sd.KS))
    p = sd.problem(train, pl, dom in se.OPS)
    p.codes = np.asfortranarray(p.codes)
    DATA = p, pl, train
    todo = [(k, tol) for k in sorted(sd.KS, reverse=True) for tol in (0, .01)]
    got: dict = {0: {}, .01: {}}
    with mp.get_context("fork").Pool(jobs) as pool:
        for k, tol, r, lines in pool.imap_unordered(_select, todo):
            cols, good = r.pop("chosen"), r.pop("good")
            got[tol][f"k{k}"] = {"features": [str(pl.feats[c]) for c in cols],
                                 "good": [[str(train.actions[a]), *c] for a, *c in good], **r}
            print(f"{dom} {op} {k} {tol}: {len(cols)} features", json.dumps(r), *lines, sep="\n",
                  flush=True)
    for tol, r in got.items():
        sv.write(home(tol) / sd.V / f"{dom}_{op}.json", r)


def best(dom: str, op: str, name: str, method: str) -> gt.Table:
    """The policy of a pick: with slack by its good classes, "d2l" by the mean Q-value."""
    if method == "d2l":
        vd.TRAIN.update(sd.TRAIN)
        return gt.Table(vd._values(dom, op, vd.candidates(dom)[op][name]), "zero")  # noqa: SLF001
    c = sd.candidates(dom)[op][name]
    return sd.Agent(sd.Policy(sd.TRAIN[op], c, c["rule"]))


def _alone(j: tuple) -> tuple:
    dom, op, n = j
    return op, n, alone(*sd.CASES[op], best(dom, op, n, "d2l").best)


def validate_d2l(dom: str, jobs: int) -> None:
    """The greedy without slack on the validation maps, where no saved pick fits (new rules, or
    distances around obstacles), and its pick, ``FINAL_TEST.md``: normal step limit, fewer unseen
    states, own training score."""
    if dom in se.OPS:
        sx.setup(dom, sd.V, sx.SET[dom])
        sd.TRAIN.update(sx.TRAIN)
        sd.CASES.update({op: (env, sx.starts(env), sx.TASK.horizon)
                         for op, env in sx.TASK.env.items()})
    else:
        sd.setup(dom)
        for op in vd.ops(dom):
            sd.TRAIN[op] = vd.training(dom, op)
            env = gr.test_env(dom, op, sv.VALIDATION[dom])
            f = sv.HOME / "validation" / f"starts_{dom}_{op}.json"
            sd.CASES[op] = env, gr.test_starts(env, f), gt.HORIZON
    cs = {op: {n: c for n, c in x.items() if n.startswith("greedy")}
          for op, x in vd.candidates(dom).items()}
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        res = {(op, n): r for op, n, r in pool.imap_unordered(
            _alone, [(dom, op, n) for op in cs for n in cs[op]])}
    pick = {op: min(cs[op], key=lambda n, op=op: (
        -round(res[op, n]["done"], 2), round(res[op, n]["unseen"], 2), cs[op][n]["uncovered"],
        n[-1])) for op in cs}
    sv.write(vd.DIR / f"validation_{dom}.json",
             {"|".join(k): r for k, r in sorted(res.items())})
    sv.write(vd.DIR / f"picks_{dom}.json", {"d2l-held": pick})
    for k, r in sorted(res.items()):
        print(dom, *k, r, "PICK" if pick[k[0]] == k[1] else "", flush=True)


def _fresh(j: tuple) -> tuple:
    pick, t, s, method = j
    dom = sd.CASES["dom"]
    agents = {op: best(dom, op, n, method) for op, n in pick.items()}
    return t, s, per_map(gt.Task(dom, t), agents, sd.CASES["starts"][t], s)


def _exact(j: tuple) -> tuple:
    pick, s, method = j
    agents = {op: best(sx.TASK.dom, op, n, method) for op, n in pick.items()}
    return s, se.success(sx.TASK, agents, random.Random(s))


def fresh_exact(dom: str, jobs: int, method: str, pick: dict, name: str, f: Path) -> None:
    """Box World and Taxi: every set is one map with its solved model, one measure."""
    res = sv.read(f)
    for t in TESTS[dom]:
        todo = [(pick, s, method) for s in gr.SEEDS if f"{name}|{t}|{s}" not in res]
        if not todo:
            continue
        sx.setup(dom, sd.V, t)
        sd.TRAIN.update(sx.TRAIN)
        with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
            for s, r in pool.imap_unordered(_exact, todo):
                res[f"{name}|{t}|{s}"] = r
                sv.write(f, res)
        print(dom, method, t, round(float(np.mean([res[f"{name}|{t}|{s}"] for s in gr.SEEDS])), 3),
              flush=True)


def fresh(dom: str, jobs: int, method: str = "slack") -> None:
    """The validation pick on the larger test sets with both measures, the rule and the keys of
    results/studies/no_feedback/FINAL_TEST.md. "d2l": the greedy with optimal transitions only."""
    sets, f = TESTS[dom], sd.HOME / sd.V / f"fresh_{dom}.json"
    if method == "d2l":
        f, own = (vd.DIR / f"{x}_{dom}.json" for x in ("fresh", "picks"))
        pick = {**sv.read(own), **(sv.read(FIXED / f"{dom}.json") if sd.V == "through" else {})
                }["d2l-held"]
    else:
        pick = sd.picks(dom)["held"]
    pick = {op: pick[op] for op in vd.ops(dom)}
    name, res = ",".join(pick.values()), sv.read(f)
    if dom in se.OPS:
        fresh_exact(dom, jobs, method, pick, name, f)
        return
    sd.setup(dom)
    with mp.get_context("fork").Pool(jobs) as pool:
        starts = pool.starmap(gt.saved_starts, [(dom, t) for t in sets])
    sd.CASES.update(dom=dom, starts=dict(zip(sets, starts, strict=True)))
    sd.TRAIN.update({op: vd.training(dom, op) for op in pick})
    todo = [(pick, t, s, method) for t in sets for s in gr.SEEDS
            if f"{name}|{t}|{s}|twice" not in res]
    with mp.get_context("fork").Pool(jobs, maxtasksperchild=1) as pool:
        for t, s, r in pool.imap_unordered(_fresh, todo):
            res[f"{name}|{t}|{s}"], res[f"{name}|{t}|{s}|twice"] = r
            sv.write(f, res)
    for t in sets:
        done, twice = (np.mean([res[f"{name}|{t}|{s}{m}"] for s in gr.SEEDS]) for m in
                       ("", "|twice"))
        print(f"{dom} {f.parent.parent.name if method != 'd2l' else 'd2l'} {t}: {done:.3f}, "
              f"within twice the plan {twice:.3f}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] != "fresh" or "solver" not in sys.argv:  # those of same_d2l_slack
        sd.HOME = home(TOL)
        sd.cheapest = lambda cs: {n: c for n, c in sorted(cs.items()) if c["features"]}
    cmd, name, *a = sys.argv[1:]
    if cmd == "select":
        select(name, a[0], int(a[1]) if len(a) > 1 else 4)
    else:
        run = {"validate": sd.validate, "validate-d2l": validate_d2l, "test": sd.test,
               "fresh": fresh}[cmd]
        run(name, int(a[0]) if a else 4, *a[1:])
