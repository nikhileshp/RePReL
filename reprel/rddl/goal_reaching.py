"""Is an LLM candidate's abstraction goal-reaching: does SOME policy on it reach the goal from every
training state within twice the fewest steps (D2L's condition with delta = 2)? No LLM call.

    export GRID_SAMPLED=1 PYTHONHASHSEED=0 SAME_PROPOSALS=proposals_v2   # dungeon: proposals_v3
    python -m reprel.rddl.goal_reaching run DOMAIN OP [jobs] [seconds]
    python -m reprel.rddl.goal_reaching table

A policy picks, for every abstract state, one or more abstract actions; all ground actions behind a
picked one have to work, since one of them is drawn at random. Every candidate is in one group:

  safe        every abstract state has an abstract action that is optimal in all its states
  ours works  not safe, but the policy we run (highest mean Q-value) reaches the goal
  other works ours fails, another policy reaches the goal: the policy is at fault
  none works  proven that no policy does: the abstraction is at fault
  undecided   the solver ran out of time

Counted per candidate: the policies tested (ours is the first), and the verification steps: the
transitions followed in these tests, one per state and picked action, a policy at a time. They are
looked up in the training data, so they are not environment steps.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time

import numpy as np

from . import d2l_slack as ds
from . import grid_methods as gm
from . import same_d2l_slack as sl
from . import same_exact as se
from . import same_prompt as sp
from . import same_validate as sv
from . import same_validate_d2l as vd
from . import same_validate_exact as sx

HOME = sv.HOME / "goal_reaching"
GROUPS = ("safe", "ours works", "other works", "none works", "undecided")
DATA: tuple


def problem(train: gm.Train, exact: bool) -> ds.Problem:
    none = np.zeros((0, 0), np.int8)
    to, dist = sl.model(train, exact)
    return ds.Problem(train.n, train.row_m, to, dist, np.zeros((len(to), 0), np.int8),
                      train.row_name, none, none, np.zeros(0, int))


def groups(train: gm.Train, code: gm.CodeFn) -> tuple[np.ndarray, np.ndarray]:
    """(abstract state of every state, abstract state and action of every row)."""
    xs: dict = {}
    bs: dict = {}
    x, b = [], []
    for m in range(train.n):
        a, acts = code(train.env, m)
        i = xs.setdefault(a, len(xs))
        x.append(i)
        b += [bs.setdefault((i, y), len(bs)) for y in acts]
    return np.array(x), np.array(b)


def chance(p: ds.Problem, good: np.ndarray, delta: int = 2) -> np.ndarray:
    """[state] the probability that a random good row in every step reaches the goal within
    ``delta`` times the fewest steps."""
    rows = np.flatnonzero(good)
    n = np.bincount(p.state[rows], minlength=p.n)
    limit = delta * p.dist[:p.n]
    now, out = np.zeros(len(p.dist)), np.zeros(p.n)
    known = p.dist < ds.DEAD
    for k in range(1, int(limit[limit < ds.DEAD].max()) + 1):
        now[p.n:] = known[p.n:] & (p.dist[p.n:] < k)  # beyond the data: the fewest steps
        to = p.to[rows]
        new = np.bincount(p.state[rows], np.where(to >= 0, now[to], to == -1), p.n)
        now = np.concatenate([new / np.maximum(n, 1), now[p.n:]])
        out = np.where(limit == k, now[:p.n], out)
    return out


def judge(train: gm.Train, p: ds.Problem, x: np.ndarray, b: np.ndarray, seconds: float) -> dict:
    t0 = time.time()
    nb = int(b.max()) + 1
    of = np.zeros(nb, int)
    of[b] = x[train.row_m]
    size = np.bincount(x)
    member = np.unique(b * train.n + train.row_m) // train.n
    ok = (np.bincount(member, minlength=nb) == size[of]) & (
        np.bincount(b, weights=~train.row_opt, minlength=nb) == 0)
    safe = np.zeros(len(size), bool)
    safe[of[ok]] = True
    # ours: among the actions of the state, the highest mean Q-value
    q = np.round(np.bincount(b, weights=train.row_q) / np.bincount(b), 9)
    top = np.full(train.n, -np.inf)
    np.maximum.at(top, train.row_m, q[b])
    good = q[b] == top[train.row_m]
    c = ds.check(p, good, 2)
    fail = c["stuck"] | c["late"] | c["never"]
    out = {"abstract_states": len(size), "pairs": nb, "unsafe": int((~safe).sum()),
           "ours_solves": round(float(1 - fail.mean()), 4),
           "ours_chance": round(float(chance(p, good).mean()), 4),
           "policy_space_log10": round(float(np.log10(np.bincount(of)).sum()), 1),
           "policies_tested": 1, "transitions_followed": int(good.sum())}
    if not fail.any():
        out["group"] = "safe" if safe.all() else "ours works"
        return {**out, "seconds": round(time.time() - t0, 2)}
    r = ds.exists(p, b, 2, seconds)
    out["policies_tested"] += r["policies_tested"]
    out["transitions_followed"] += r["transitions_followed"]
    out["group"] = {True: "other works", False: "none works", None: "undecided"}[r["found"]]
    out["safe_but_ours_fails"] = bool(safe.all())
    return {**out, "seconds": round(time.time() - t0, 2)}


def _job(j: tuple) -> tuple:
    key, dom, h, seconds = j
    train, p = DATA
    code = se.llm_code(dom, h["cand"]) if dom in se.OPS else sp.gp.candidate_code(h["cand"])
    return key, judge(train, p, *groups(train, code), seconds)


def run(dom: str, op: str, jobs: int, seconds: float) -> None:
    global DATA
    sl.setup(dom)
    train = vd.training(dom, op)
    DATA = train, problem(train, dom in se.OPS)
    every = sx.candidates(dom, sl.V) if dom in se.OPS else sv.candidates(dom)
    f = HOME / f"{dom}_{op}.json"
    res = sv.read(f)
    todo = [(f"{n}|{sv.cid(h)}", dom, h, seconds) for n, ops in every.items() for h in ops[op]
            if f"{n}|{sv.cid(h)}" not in res]
    with mp.get_context("fork").Pool(jobs) as pool:
        for key, r in pool.imap_unordered(_job, todo):
            res[key] = r
            sv.write(f, res)
    count = {g: sum(r["group"] == g for r in res.values()) for g in GROUPS}
    print(dom, op, train.n, "states,", json.dumps(count), flush=True)


def table() -> None:
    val = {}
    for dom in (*sv.VALIDATION, *se.OPS):
        old = sorted((sv.HOME / "validation").glob(f"{dom}*.json"))
        val[dom] = {k: v for f in old for k, v in sv.read(f).items() if "|" in k}
    print("| Domain | Operator | " + " | ".join(GROUPS) + " | States our policy always solves | "
          "Success of our policy on training states | "
          "Policies tested, median (most) | Verification steps, median (most) |\n"
          + "|---" * 11 + "|")
    by: dict = {}
    for f in sorted(HOME.glob("*.json")):
        dom, _, op = f.stem.partition("_")
        rs = sv.read(f)
        n = {g: sum(r["group"] == g for r in rs.values()) for g in GROUPS}
        t = [r["policies_tested"] for r in rs.values()]
        s = [r["transitions_followed"] for r in rs.values()]
        print(f"| {dom} | {op} | " + " | ".join(str(n[g]) for g in GROUPS)
              + f" | {np.mean([r['ours_solves'] for r in rs.values()]):.2f}"
              f" | {np.mean([r['ours_chance'] for r in rs.values()]):.2f}"
              f" | {np.median(t):.0f} ({max(t):,}) | {np.median(s):,.0f} ({max(s):,}) |")
        for k, r in rs.items():
            run_, c = k.split("|")
            v = val[dom].get(f"{run_}|{op}|{c}")
            if v:
                by.setdefault((dom, r["group"]), []).append(v["twice"])
    print("\nMean success on the validation maps, one operator alone\n")
    print("| Domain | " + " | ".join(GROUPS) + " |\n" + "|---" * 6 + "|")
    for dom in dict.fromkeys(d for d, _ in by):
        print(f"| {dom} | " + " | ".join(
            f"{np.mean(by[dom, g]):.2f} ({len(by[dom, g])})" if (dom, g) in by else "" for g in
            GROUPS) + " |")


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    if cmd == "table":
        table()
    else:
        run(a[0], a[1], int(a[2]) if len(a) > 2 else 4, float(a[3]) if len(a) > 3 else 30)
