"""Greedy selection of D2L features with D2L's slack (delta = 2). Our own variant: the published D2L
uses a solver (``d2l_slack``).

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 BOXWORLD_NEW=1
    python -m reprel.rddl.d2l_greedy_slack select DOMAIN OP SIZE
    python -m reprel.rddl.d2l_greedy_slack validate DOMAIN [jobs]
    python -m reprel.rddl.d2l_greedy_slack test DOMAIN [jobs]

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
picks and rules are those of ``same_d2l_slack``.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable

import numpy as np

from . import d2l_slack as ds
from . import goal_reaching as goal
from . import same_d2l_slack as sd
from . import same_exact as se
from . import same_validate as sv
from . import same_validate_d2l as vd

DRIFTS, SHORT, MOST = (1.0, .75, .5, .25), 16, 14
HOME = sv.HOME / f"d2l_greedy_slack{sd.DELTA}"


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
    return np.unique(g * 6 + code, return_inverse=True)[1].reshape(-1)


def greedy(p: ds.Problem, delta: int = 2, log: Callable = print) -> dict:
    j = Judge(p, delta)
    g = np.unique(p.name, return_inverse=True)[1].reshape(-1)
    chosen: list[int] = []
    now = (max(j.value(g)[0], 0.), j.quick(g))
    while now[0] < 1 - 1e-9 and len(chosen) < MOST:
        t0 = time.time()
        quick = np.array([-1 if f in chosen else j.quick(refine(g, p.codes[:, f]))
                          for f in range(len(p.cost))])
        # the best by quick score, cheap features first
        short = [f for f in np.lexsort((p.cost, -quick))[:SHORT].tolist() if quick[f] >= 0]
        full = [(round(j.value(refine(g, p.codes[:, f]))[0], 6), int(quick[f]), -int(p.cost[f]),
                 -f) for f in short]
        v, q, _, f = max(full)
        if v <= now[0] + 1e-6 and q <= now[1]:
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


def select(dom: str, op: str, k: int) -> None:
    sd.setup(dom)
    train = vd.training(dom, op)
    pl = sd.pool(train, dom, op, k)
    p = sd.problem(train, pl, dom in se.OPS)
    t0 = time.time()
    r = greedy(p, sd.DELTA, lambda s: print(s, flush=True))
    r = finish(p, r, sd.DELTA, 60)
    cols, good = r.pop("chosen"), r.pop("good")
    r = {"pool": len(p.cost), "features": [str(pl.feats[c]) for c in cols],
         "good": [[str(train.actions[a]), *c] for a, *c in good], **r,
         "seconds": round(time.time() - t0, 1)}
    print(dom, op, k, json.dumps({x: y for x, y in r.items() if x != "good"}), flush=True)
    sv.write(HOME / sd.V / "sizes" / f"{dom}_{op}_{k}.json", r)


def gather(dom: str) -> None:
    """One file per operator, as ``same_d2l_slack`` reads them."""
    for op in vd.ops(dom):
        fs = {f"k{k}": HOME / sd.V / "sizes" / f"{dom}_{op}_{k}.json" for k in sd.KS}
        sv.write(sd.out(dom, op), {n: json.loads(f.read_text()) for n, f in fs.items()})


if __name__ == "__main__":
    sd.HOME = HOME
    cmd, name, *a = sys.argv[1:]
    if cmd == "select":
        select(name, a[0], int(a[1]))
    else:
        gather(name)
        {"validate": sd.validate, "test": sd.test}[cmd](name, int(a[0]) if a else 4)
