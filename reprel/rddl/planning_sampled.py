"""Q*_o of Blocksworld, Hanoi and Logistics learned from sampled transitions: act and reset only.

    python -m reprel.rddl.planning_sampled hanoi [steps] [seed]    # collect, learn, compare
    python -m reprel.rddl.planning_sampled check hanoi    # would Haiku's picks change?

Collection, learning and the choice of the states kept are those of ``grid_sampled``; problems are
reset as in ``planning_starts`` on a training instance drawn at random. The result is one file per
operator: for every row of the exact training data (``planning_d2l.load``) the learned Q (nan: never
tried), and for every state whether it is kept. The exact data only name the rows and score the
result.
"""

from __future__ import annotations

import json
import random
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from reprel.core.state import State
from reprel.planning.operators import OperatorInstance
from reprel.planning.planner import PlanningFailure

from . import planning_eval as pe
from . import planning_features as pf
from .grid_sampled import ENDS, EPSILON, HORIZON, Q0, replay, trusted
from .paths import LEARNED_Q, place
from .planning_domains import DOMS, STEP_REWARD
from .planning_exact import _graph
from .planning_starts import reset
from .taxi_exact import GAMMA

STEPS = 2_000_000
Key = tuple[str, str]  # instance, operator grounding


@dataclass
class Sampled:
    """The kept part of an operator's training data, in the fields that scoring reads."""

    data: pf.Data
    q: np.ndarray  # per row of ``data``; nan: never tried
    keep: np.ndarray  # per member

    @cached_property
    def rows(self) -> np.ndarray:
        return np.flatnonzero(self.keep[self.data.row_m])

    @property
    def n(self) -> int:
        return int(self.keep.sum())

    @cached_property
    def row_m(self) -> np.ndarray:
        return (np.cumsum(self.keep) - 1)[self.data.row_m[self.rows]]

    @cached_property
    def row_q(self) -> np.ndarray:
        return self.q[self.rows]

    @cached_property
    def row_opt(self) -> np.ndarray:
        best = np.full(self.n, -np.inf)
        np.maximum.at(best, self.row_m, self.row_q)
        return self.row_q >= best[self.row_m] - pf.TOL


def collect(name: str, steps: int, seed: int, log: Callable = print
            ) -> dict[Key, dict[tuple[int, int], int]]:
    """Per instance and grounding, the observed outcome of every (state, action number) tried."""
    dom, rng, planner = DOMS[name], random.Random(seed), DOMS[name].planner()
    q: dict[Key, dict[int, list[float]]] = {}
    seen: dict[Key, dict[tuple[int, int], int]] = {}
    ends: dict[tuple[str, str, int], int | None] = {}
    insts = dom.sets["train"]
    t0, t, stuck = time.time(), 0, 0
    ops: dict[tuple[str, int, tuple], object] = {}

    def end(op: OperatorInstance, inst: str, j: int, s: State) -> int | None:
        k = str(op), inst, j
        if k not in ends:
            ends[k] = (-1 if op.is_terminated(s, signature=dom.predicates) else
                       None if op.precondition_holds(s, signature=dom.predicates) else -2)
        return ends[k]

    while t < steps:
        inst = rng.choice(insts)
        states, moves = _graph(name, inst)
        s, goal = reset(name, states, rng)
        left = HORIZON
        while left and t < steps:
            if (inst, s, goal) not in ops:
                try:
                    plan = planner.plan(states[s], goal)
                except PlanningFailure:  # Blocksworld, after some explorations: reset
                    plan, stuck = [], stuck + 1
                ops[inst, s, goal] = plan[0] if plan else None
            op = ops[inst, s, goal]
            if op is None:
                break
            key = inst, str(op)
            table, log_o = q.setdefault(key, {}), seen.setdefault(key, {})

            j = 0
            while left and t < steps and j >= 0:
                v = table.setdefault(s, [Q0] * len(moves[s]))
                if rng.random() < EPSILON:
                    r = rng.randrange(len(v))
                else:
                    top = max(v)
                    r = rng.choice([i for i, x in enumerate(v) if x >= top - 1e-12])
                nxt = moves[s][r][1]
                j = nxt if (e := end(op, inst, nxt, states[nxt])) is None else e
                log_o[s, r] = j
                v[r] = ENDS[j] if j < 0 else STEP_REWARD + GAMMA * max(
                    table.setdefault(nxt, [Q0] * len(moves[nxt])))
                s, left, t = nxt, left - 1, t + 1
                if t % (steps // 5) == 0:
                    log(f"[{time.time() - t0:.0f}s] {t} steps: "
                        f"{sum(map(len, seen.values()))} state-action pairs")
    log(f"{stuck} of {len(ops)} planned states had no plan")
    return seen


def sampled(name: str, op_name: str, seen: dict) -> Sampled:
    data = pf.load(name, op_name, DOMS[name].sets["train"], pe.FIRST.get(name, lambda op: True))
    q, keep = np.full(len(data.row_m), np.nan), np.zeros(data.n, bool)
    first = np.searchsorted(data.row_m, np.arange(data.n))
    learned: dict[Key, tuple[dict, set[int]]] = {}
    for m, (op, inst, s) in enumerate(data.members):
        key = inst, str(op)
        if key not in seen:
            continue
        if key not in learned:
            count = list(map(len, _graph(name, inst)[1]))
            learned[key] = replay(seen[key]), set(trusted(seen[key], count.__getitem__))
        values, good = learned[key]
        keep[m] = s in good
        for r in range(len(_graph(name, inst)[1][s])):
            q[first[m] + r] = values.get((s, r), np.nan)
    return Sampled(data, q, keep)


def saved(name: str, op_name: str, data: pf.Data, seed: int = 0) -> Sampled:
    f = np.load(place(name, LEARNED_Q, f"{name}_{op_name}_s{seed}.npz"))
    return Sampled(data, f["q"], f["keep"])


def check(name: str) -> int:
    """Each proposer run's candidate, picked on the exact and on the sampled training data."""
    from . import planning_haiku_table as ht
    from . import planning_propose as pp

    for spec in DOMS[name].operators:
        op = spec.name
        data = pf.load(name, op, DOMS[name].sets["train"], pe.FIRST.get(name, lambda op: True))
        d = saved(name, op, data)
        out: dict = {}
        for kind, dirs in ht.runs(op).items():
            for run in dirs:
                hist = ht.allowed_first(run, op, set(ht.EXCLUDED))[1]
                for h in hist:
                    x, b, _ = pp.values(data, h["cand"], kind == "disguised")
                    (xi,), (bi,) = pp._code(x), pp._code(b)
                    h["score"] = {}
                    for on, t, u, v in (("exact", data, xi, bi),
                                        ("sampled", d, xi[d.keep], bi[d.rows])):
                        uncovered, n_x, unsafe = pf.failing(pf.ids([u], t.n), pf.pairs(t, v))
                        h["score"][on] = int(n_x), int(unsafe), uncovered / t.n
                pick = {on: min(hist, key=lambda h, on=on: (0, h["score"][on][0])
                                if h["score"][on][1] == 0 else (1, h["score"][on][2]))
                        for on in ("exact", "sampled")}
                out[f"{kind} {run.name}"] = {"candidates": len(hist), "safe_verdict_differs": sum(
                    (h["score"]["exact"][1] == 0) != (h["score"]["sampled"][1] == 0)
                    for h in hist), **{on: {"candidate": ht.name(h), **{
                        k: h["score"][k][:2] for k in h["score"]}} for on, h in pick.items()}}
                print(name, op, kind, run.name, json.dumps(out[f"{kind} {run.name}"]), flush=True)
        place(name, LEARNED_Q, f"check_{name}_{op}.json").write_text(json.dumps(out, indent=1))
    return 0


def main(name: str, steps: int = STEPS, seed: int = 0) -> int:
    seen = collect(name, steps, seed, lambda s: print(s, flush=True))
    for spec in DOMS[name].operators:
        d = sampled(name, spec.name, seen)
        np.savez_compressed(place(name, LEARNED_Q, f"{name}_{spec.name}_s{seed}.npz"),
                            q=d.q, keep=d.keep)
        exact = d.data.row_opt[d.rows]
        wrong = np.unique(d.row_m[d.row_opt != exact])
        err = np.abs(d.row_q - d.data.row_q[d.rows])
        res = {"domain": name, "operator": spec.name, "seed": seed, "steps": steps,
               "states": d.data.n, "states_kept": d.n,
               "same_optimal_actions": round(1 - len(wrong) / max(d.n, 1), 5),
               "q_error_mean": round(float(err.mean()), 5),
               "q_error_max": round(float(err.max()), 4)}
        print(json.dumps(res), flush=True)
        place(name, LEARNED_Q, f"{name}_{spec.name}_s{seed}.json").write_text(
            json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    if sys.argv[1] == "check":
        raise SystemExit(check(sys.argv[2]))
    raise SystemExit(main(sys.argv[1], *map(int, sys.argv[2:])))
