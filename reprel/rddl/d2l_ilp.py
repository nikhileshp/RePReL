"""D2L feature selection (Frances, Bonet & Geffner, AAAI-21) solved exactly as an integer program.

The weighted Max-SAT of ``taxi_d2l_maxsat`` has only clauses "select at least one of these
features" (hard) and "do not select f" (soft, weight = complexity): a weighted hitting set. HiGHS
(scipy.optimize.milp, gap 0) solves the same problem to the same optimum, much faster than RC2.
Clauses are added lazily as there: solve, find the good / bad transitions (and goal / non-goal
states) of the sample that the selection does not separate, add them, repeat until none is left.
Each round's cost is a lower bound; the last one is the optimum for the whole sample.

Before each solve, clauses implied by another one are dropped, and features that a cheaper (or
equally complex, earlier) one covers in every clause; neither changes the optimal cost.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import numpy as np


def is_bfs(name: str) -> bool:
    """A graph search over the grid (Nick, Dec 21 and 22): shortest paths, Dist[C1;R;C2] with adj in
    R, or reachability, transitive closure Star(R) with adj in R. Dist / Star over at, inside,
    dest, ... follow relations and stay."""
    if name.startswith("Dist[") and "adj" in name[len("Dist["):].split(";")[1]:
        return True
    for part in name.split("Star(")[1:]:
        depth, role = 1, ""
        for ch in part:
            depth += {"(": 1, ")": -1}.get(ch, 0)
            if depth == 0:
                break
            role += ch
        if "adj" in role:
            return True
    return False


def _codes(a: np.ndarray) -> np.ndarray:
    return np.unique(a, return_inverse=True)[1].reshape(-1).astype(np.int64)


def _key(codes: np.ndarray, cols: list[int], start: np.ndarray) -> np.ndarray:
    key = start
    for c in cols:
        v = codes[:, c].astype(np.int64)
        key = _codes(key * (int(v.max()) - int(v.min()) + 1) + v - v.min())
    return key


def _mixed(key: np.ndarray, good: np.ndarray) -> list[tuple[int, int]]:
    """One (good, bad) pair per class that holds both."""
    g: dict[int, int] = {}
    b: dict[int, int] = {}
    for k in np.flatnonzero(good):
        g.setdefault(int(key[k]), int(k))
    for k in np.flatnonzero(~good):
        b.setdefault(int(key[k]), int(k))
    return [(k, b[c]) for c, k in g.items() if c in b]


def _minimal_rows(a: np.ndarray) -> np.ndarray:
    a = np.unique(a, axis=0)
    a = a[np.argsort(a.sum(1), kind="stable")]
    kept: list[np.ndarray] = []
    for r in a:
        if not kept or not (np.stack(kept) <= r).all(1).any():
            kept.append(r)
    return np.stack(kept)


def _useful_columns(a: np.ndarray, cost: np.ndarray) -> np.ndarray:
    first: dict[bytes, int] = {}
    for f in np.flatnonzero(a.any(0)):
        k = a[:, f].tobytes()
        if k not in first or cost[f] < cost[first[k]]:
            first[k] = int(f)
    order = sorted(first.values(), key=lambda f: (cost[f], -a[:, f].sum(), f))
    keep: list[int] = []
    cover = np.zeros((len(order), a.shape[0]), dtype=bool)
    for f in order:
        if keep and cover[:len(keep)][:, a[:, f]].all(1).any():
            continue
        cover[len(keep)] = a[:, f]
        keep.append(f)
    return np.array(keep)


def _greedy_cover(a: np.ndarray, cost: np.ndarray) -> list[int]:
    """A cheap feature set hitting every clause: most new clauses per cost first."""
    left, out = np.ones(len(a), dtype=bool), []
    while left.any():
        f = int(np.argmax(a[left].sum(0) / cost))
        out.append(f)
        left &= ~a[:, f]
    return out


def select(codes: np.ndarray, pcode: np.ndarray, good: np.ndarray, goal: np.ndarray,
           nongoal: np.ndarray, cost: list[int], deadline: float | None = None,
           skip_inseparable: bool = False, log: Callable = print,
           on_round: Callable | None = None, checkpoint: Path | None = None,
           warm_seconds: float = 300) -> dict:
    """codes: transition x feature codes two transitions must differ in; pcode: abstract action
    code already separating them; goal / nongoal: [f != 0] of the states of constraint (8).

    skip_inseparable: transitions that agree on every feature and pcode, some good and some bad,
    are left out, good and bad alike; so are goal and non-goal states that agree on every feature.
    checkpoint: file with the clauses found so far (read at the start, written every round): the
    clauses only say "these two must differ", so any start leads to the same optimal cost. Before
    the first integer program, greedy covers collect clauses for up to ``warm_seconds``."""
    from scipy.optimize import Bounds, LinearConstraint, milp

    w = np.asarray(cost)
    states = np.concatenate([goal, nongoal])
    is_goal = np.arange(len(states)) < len(goal)

    def violated(cols: list[int]) -> tuple[list, list]:
        return (_mixed(_key(codes, cols, _codes(pcode)), good),
                _mixed(_key(states, cols, np.zeros(len(states), dtype=np.int64)), is_goal))

    every = list(range(codes.shape[1]))
    tx, gl = violated(every)
    lost = {}
    if (gl or tx) and not skip_inseparable:
        return {"status": "UNSAT", "undistinguishable_pairs": len(tx),
                "undistinguishable_goal_pairs": len(gl)}
    if tx:  # leave out every transition whose class, with all features, holds good and bad ones
        key = _key(codes, every, _codes(pcode))
        out = np.isin(key, key[[a for a, _b in tx]])
        lost = {"inseparable_classes": len(tx), "transitions_left_out": int(out.sum()),
                "share_left_out": round(float(out.mean()), 4),
                "left_out": np.flatnonzero(out).tolist()}
        log(f"no exact solution: {len(tx)} classes ({int(out.sum())} transitions) cannot be "
            "separated by any feature and are left out")
        if out.all():
            return {**lost, "status": "NO_SOLUTION", "chosen": []}
        codes, pcode, good = codes[~out], pcode[~out], good[~out]
    if gl:  # the same for goal and non-goal states that no feature tells apart
        key = _key(states, every, np.zeros(len(states), dtype=np.int64))
        out = np.isin(key, key[[a for a, _b in gl]])
        lost.update(goal_states_left_out=int(out[is_goal].sum()),
                    nongoal_states_left_out=int(out[~is_goal].sum()))
        log(f"{int(out[is_goal].sum())} goal and {int(out[~is_goal].sum())} non-goal states "
            "cannot be separated by any feature and are left out")
        states, is_goal = states[~out], is_goal[~out]
    rows: list[np.ndarray] = []
    chosen: list[int] = []
    t0, rounds, status = time.time(), 0, "OPTIMUM"
    if checkpoint and checkpoint.exists():
        rows = list(np.load(checkpoint)["rows"])
        log(f"resumed with {len(rows)} clauses from {checkpoint.name}")
    while time.time() - t0 < warm_seconds:
        chosen = _greedy_cover(np.array(rows), w) if rows else []
        tx, gl = violated(chosen)
        if not tx and not gl:
            break
        rows += [codes[a] != codes[b] for a, b in tx] + [states[a] != states[b] for a, b in gl]
    if rows:
        rows = list(_minimal_rows(np.array(rows)))
        log(f"  start: {len(rows)} clauses from greedy covers ({time.time() - t0:.0f}s)")
    fresh = bool(rows)
    while True:
        tx, gl = violated(chosen)
        if not tx and not gl and not fresh:
            break
        fresh = False
        if deadline and time.time() > deadline:
            status = "STOPPED_AT_DEADLINE"
            break
        rounds += 1
        rows += [codes[a] != codes[b] for a, b in tx] + [states[a] != states[b] for a, b in gl]
        a = _minimal_rows(np.array(rows))
        rows = list(a)
        keep = _useful_columns(a, w)
        r = milp(w[keep].astype(float), integrality=np.ones(len(keep)), bounds=Bounds(0, 1),
                 constraints=LinearConstraint(a[:, keep].astype(float), lb=1),
                 options={"mip_rel_gap": 0,
                          **({"time_limit": max(deadline - time.time(), 1)} if deadline else {})})
        if r.status != 0:
            status = "STOPPED_AT_DEADLINE"
            log(f"  round {rounds}: solver stopped ({r.message}); keeping round {rounds - 1}")
            break
        chosen = [int(f) for f in keep[np.round(r.x) > 0]]
        log(f"  round {rounds}: +{len(tx)} transition, +{len(gl)} goal pairs; {len(a)} clauses x "
            f"{len(keep)} features -> {len(chosen)} features, cost {int(w[chosen].sum())} "
            f"({time.time() - t0:.0f}s)")
        if on_round:
            on_round(rounds, chosen)
        if checkpoint:
            np.savez_compressed(checkpoint.with_suffix(".tmp.npz"), rows=np.array(rows))
            checkpoint.with_suffix(".tmp.npz").replace(checkpoint)
    return {**lost, "status": status, "solver": "HiGHS integer program", "rounds": rounds,
            "cost": int(w[chosen].sum()), "chosen": sorted(chosen),
            "unseparated": [len(tx), len(gl)], "solve_seconds": round(time.time() - t0, 1)}
