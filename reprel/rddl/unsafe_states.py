"""When does an unsafe abstract state hurt?

An abstraction only sees x, so on a set of maps the best it can do is the best *fixed* policy: per
abstract state a ranking of abstract actions, of which the first available one is taken (the rule
of the learners). ``ceiling`` finds the largest share of start states any such policy brings to the
goal, by branch and bound over the rankings: only states that provably fail under the rankings
fixed so far are counted, so the bound is exact when the search finishes.

    python -m reprel.rddl.unsafe_states --models DIR     # -> results/studies/selection/unsafe_states.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .bw_propose import view
from .locality import ACT, layout
from .locality_bw import Rows as BoxRows
from .policy_rule import q_star
from .selection import ids_of, taxi_views
from .taxi_v1_propose import code_view, compile_fn

TAXI_TESTS = {"new 4x4": ["four_w3", "four_w4", "four_w5"], "5x5": ["five"],
              "6x6 walls": ["six_walls"]}
BOX_TESTS = {"new 6x6": "new6", "8x8": "eight", "three boxes": "three"}
DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]


class Problem:
    """States of one operator on a set of maps, seen through a candidate (phi, psi).

    x: abstract state. lab[s, a]: abstract action of ground action a, -1 if not available.
    to[s, a]: next state, GOAL or FAIL. opt[s, a]: optimal."""

    def __init__(self, x: np.ndarray, lab: np.ndarray, to: np.ndarray, opt: np.ndarray,
                 q: np.ndarray) -> None:
        self.x, self.lab, self.opt, self.q = np.ravel(x), lab, opt, q
        n = self.n = len(x)
        self.to = np.where(to == -1, n, np.where(to == -2, n + 1, to))  # n: goal, n + 1: fail

    def unsafe(self) -> np.ndarray:
        """Per state: is its abstract state unsafe on these maps?"""
        bad = {}
        for i in np.unique(self.x):
            m = self.x == i
            labs = np.unique(self.lab[m])
            bad[i] = not any((((self.lab[m] == j) & self.opt[m]).any(1)).all()
                             for j in labs[labs >= 0])
        return np.array([bad[i] for i in self.x])

    def outcome(self, rank: dict[int, tuple[int, ...]]) -> tuple[np.ndarray, np.ndarray]:
        """Where each state ends: n goal, n + 1 fail (also loops), else the state it waits in."""
        n = self.n
        go = np.arange(n + 2)
        for i, labs in rank.items():
            todo = np.nonzero(self.x == i)[0]
            for j in labs:
                hit = self.lab[todo] == j
                has = hit.any(1)
                go[todo[has]] = self.to[todo[has], hit[has].argmax(1)]
                todo = todo[~has]
        # a self-loop of a decided state is a failure, not a state that waits
        waits = go[:n] == np.arange(n)
        decided = np.zeros(n, bool)
        for i, labs in rank.items():
            m = self.x == i
            decided[m] = np.isin(self.lab[m], labs).any(1)
        go[:n][waits & decided] = n + 1
        end = go.copy()
        for _ in range(int(np.ceil(np.log2(n + 2))) + 1):
            end = end[end]
        stuck = go[end] != end  # still moving after more than n steps: a loop
        end[stuck] = n + 1
        return end[:n], decided

    def ceiling(self, budget: float = 60.0) -> dict:
        """Largest number of states a fixed policy brings to the goal."""
        t0 = time.time()
        best = [self.n + 1, {}]
        nodes = 0
        done = True

        def rec(rank: dict) -> None:
            nonlocal nodes, done
            nodes += 1
            if time.time() - t0 > budget:
                done = False
                return
            end, _ = self.outcome(rank)
            lost = int((end == self.n + 1).sum())
            if lost >= best[0]:
                return
            wait = end[end < self.n]
            if not len(wait):
                best[:] = [lost, dict(rank)]
                return
            # branch where most runs wait
            xs = self.x[wait]
            i = int(np.bincount(xs).argmax())
            here = np.unique(wait[xs == i])
            used = rank.get(i, ())
            labs = [int(j) for j in np.unique(self.lab[self.x == i]) if j >= 0 and j not in used]
            labs = [j for j in labs if (self.lab[here] == j).any()]
            if not labs:  # nothing left to try: these states have no action
                labs = [-9]
            score = {j: -float(((self.lab[here] == j) & self.opt[here]).any(1).mean())
                     for j in labs}
            for j in sorted(labs, key=score.get):
                rec({**rank, i: (*used, j)})
                if best[0] == 0 or not done:
                    return

        rec({})
        return {"ceiling": 1 - best[0] / self.n, "exact": done, "nodes": nodes, "rank": best[1]}


    def ceiling_sat(self, longest: int) -> dict:
        """The same number by MaxSAT, exact. ``longest``: most states a run can visit without a
        loop (Taxi: the cells of the map)."""
        from pysat.examples.rc2 import RC2Stratified
        from pysat.formula import WCNF

        f, ids = WCNF(), {}

        def var(*k) -> int:  # noqa: ANN002
            return ids.setdefault(k, len(ids) + 1)

        groups = {(self.x[s], tuple(self.lab[s])) for s in range(self.n)}
        for x, lab in groups:  # one choice per availability pattern, all from one ranking of x
            on = [j for j in lab if j >= 0]
            f.append([var("do", x, lab, j) for j in on])
            for j in on:
                for k in on:
                    if j != k:
                        f.append([-var("do", x, lab, j), var("over", x, j, k)])
        for x in np.unique(self.x):
            js = sorted({j for y, lab in groups if y == x for j in lab if j >= 0})
            for j in js:
                for k in js:
                    if j < k:
                        f.append([-var("over", x, j, k), -var("over", x, k, j)])
                        f.append([var("over", x, j, k), var("over", x, k, j)])
                    for m in js:
                        if len({j, k, m}) == 3:
                            f.append([-var("over", x, j, k), -var("over", x, k, m),
                                      var("over", x, j, m)])
        for s in range(self.n):
            lab = tuple(self.lab[s])
            for t in range(1, longest + 1):  # win(s, t): the goal is reached within t steps
                for a, j in enumerate(lab):
                    if j < 0:
                        continue
                    nx = self.to[s, a]
                    if nx == self.n:
                        continue
                    ok = [var("win", int(nx), t - 1)] if nx < self.n and t > 1 else []
                    f.append([-var("win", s, t), -var("do", self.x[s], lab, j), *ok])
            f.append([var("win", s, longest)], weight=1)
        with RC2Stratified(f) as solver:
            solver.compute()
            return {"ceiling": 1 - solver.cost / self.n, "exact": True, "nodes": 0}


def detours(tr: Problem, te: Problem, seeds: int = 5, steps: int = 200) -> dict:
    """Zero-shot runs under the shared rule (highest mean training Q* among the available abstract
    actions, random ties): what happens after a wrong action in a state seen in training."""
    tot: dict = {}
    for s in range(tr.n):
        for a, j in enumerate(tr.lab[s]):
            if j >= 0:
                c = tot.setdefault((tr.x[s], j), [0.0, 0])
                c[0] += tr.q[s, a]
                c[1] += 1
    val = np.array([[round(c[0] / c[1], 9) if (c := tot.get((te.x[s], j))) else -np.inf
                     for j in te.lab[s]] for s in range(te.n)])
    best = (val == val.max(1, keepdims=True)) & np.isfinite(val)
    clean, wrong, wrong_ok = [], [], []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        cur, bad = np.arange(te.n), np.zeros(te.n, bool)
        for _ in range(steps):
            on = np.nonzero(cur < te.n)[0]
            use = best[cur[on]]
            act = (use * rng.random(use.shape)).argmax(1)
            has = use.any(1)
            bad[on] |= has & ~te.opt[cur[on], act]
            cur[on] = np.where(has, te.to[cur[on], act], te.n + 1)
        ok = cur == te.n
        clean.append(ok[~bad].mean() if (~bad).any() else np.nan)
        wrong.append(bad.mean())
        wrong_ok.append(ok[bad].mean() if bad.any() else np.nan)
    return {"runs_with_wrong_action": float(np.mean(wrong)),
            "success_after_wrong_action": float(np.nanmean(wrong_ok)),
            "success_without": float(np.nanmean(clean))}


# ------------------------------------------------------------------ the two domains
def labels(col: list[list], n_act: int, ids: dict) -> np.ndarray:
    return np.array([[-1 if v is None else ids.setdefault(v, len(ids)) for v in row]
                     for row in col]).reshape(-1, n_act)


def taxi(cand: dict, names: list[str], ids: dict) -> Problem:
    from . import locality

    ms = [layout(n) for n in names]
    rows = locality.Rows([m for m, _ in ms], [g for _, g in ms])
    vs = taxi_views(rows, [m for m, _ in ms], [g for _, g in ms])
    phi = [compile_fn(f["code"]) for f in cand["phi"]]
    x = ids_of([tuple(f(v, "p1") for f in phi) for v in vs], ids)
    # psi of these candidates is the move direction, plus pickup
    lab = np.where(rows.nxt >= 0, np.arange(4), -1)
    lab = np.concatenate([lab, np.full((len(rows), 1), ACT)], 1)
    pick = np.where(rows.opt[:, ACT], -1, np.arange(len(rows)))  # an illegal pickup changes nothing
    to = np.concatenate([np.where(rows.nxt >= 0, rows.nxt, -2), pick[:, None]], 1)
    return Problem(x, lab, to, rows.opt, q_star(rows))


def box(cand: dict, rows: BoxRows, ids: dict) -> Problem:
    phi = [compile_fn(f["code"]) for f in cand["phi"]]
    psi = [compile_fn(f["code"]) for f in cand["psi"]]
    vs = [(code_view(view(s)), i[1]) for s, i in zip(rows.states, rows.info, strict=True)]
    x = ids_of([tuple(f(v, p) for f in phi) for v, p in vs], ids.setdefault("x", {}))
    lab = []
    for (v, p), av in zip(vs, rows.avail, strict=True):
        r, c = v["agent"]
        lab.append([tuple(g(v, p, {"name": "move", "to": (r + a, c + b)}) for g in psi)
                    if ok else None for (a, b), ok in zip(DIRS, av, strict=True)])
    to = np.where(rows.done, -1, np.where(rows.nxt >= 0, rows.nxt, -2))
    return Problem(x, labels(lab, 4, ids.setdefault("a", {})), to, rows.opt[:, :4], rows.q)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", type=Path, required=True, help="Box World models (bw_exact)")
    ap.add_argument("--box", type=Path, required=True, help="Box World proposer directory")
    ap.add_argument("--taxi", type=Path, default=Path("results/taxi/proposals/main/pickup"))
    ap.add_argument("--budget", type=float, default=60.0, help="seconds per search")
    a = ap.parse_args(argv)
    out = []

    def report(op: str, name: str, test: str, tr: Problem, p: Problem,
               longest: int = 0) -> None:
        bad = p.unsafe()
        c = p.ceiling_sat(longest) if longest else p.ceiling(a.budget)
        out.append({"op": op, "candidate": name, "test": test, "states": p.n,
                    "abstract_states": len(np.unique(p.x)),
                    "unsafe_abstract_states": len(np.unique(p.x[bad])),
                    "share_in_unsafe": float(bad.mean()),
                    **{k: c[k] for k in ("ceiling", "exact", "nodes")}, **detours(tr, p)})
        print(out[-1], flush=True)

    def cand(root: Path, op: str, name: str) -> dict:
        r, c = name[1:].split("c")
        return json.loads((root / f"r{r}" / f"answer_{op}.json").read_text())["candidates"][int(c)]

    for name in ("r1c0", "r1c3", "r1c2", "r2c0"):
        c, ids = cand(a.taxi, "pickup", name), {}
        tr = taxi(c, ["four_open", "four_w0", "four_w1", "four_w2"], ids)
        for t, maps in TAXI_TESTS.items():
            report("pickup", name, t, tr, taxi(c, maps, ids),
                   max(int(layout(m)[0].sum()) for m in maps))
    for op, names in (("unlock", ("r1c1", "r3c0")), ("pick_key", ("r10c0", "r10c3"))):
        rows = {t: BoxRows(a.models, t, op) for t in ("train", *BOX_TESTS.values())}
        for name in names:
            c, ids = cand(a.box / op, op, name), {}
            tr = box(c, rows["train"], ids)
            for t, s in BOX_TESTS.items():
                report(op, name, t, tr, box(c, rows[s], ids))
    Path("results/studies/selection/unsafe_states.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
