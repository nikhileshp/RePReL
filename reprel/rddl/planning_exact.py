"""Exact models and exact Q* of the operators of the planning domains (``planning_domains``).

Every reachable state of an instance is enumerated, and Q*_o of an operator grounding is solved
exactly with the HTN wrapper's reward used for Taxi and Box World:
    r_o(s, a, s') = -0.1 + tR [s' |= beta_o] - tR [s' |/= beta_o and s' |/= pre_o],
tR = 11, gamma = 0.99, over the states where pre_o holds and beta_o does not.

    python -m reprel.rddl.planning_exact            # sizes of every set
"""

from __future__ import annotations

import itertools
from functools import lru_cache

import numpy as np

from reprel.core.state import State
from reprel.planning.operators import OperatorInstance

from .planning_domains import DOMS, STEP_REWARD, Dom
from .taxi_exact import GAMMA, TERMINAL_REWARD


@lru_cache(maxsize=None)
def _graph(name: str, inst: str) -> tuple[list[State], list[list[tuple[str, int]]]]:
    dom = DOMS[name]
    states = list(dom.starts(inst))
    index = {s: i for i, s in enumerate(states)}
    moves: list[list[tuple[str, int]]] = []
    i = 0
    while i < len(states):
        row = []
        for a, t in dom.successors(states[i]):
            if t not in index:
                index[t] = len(states)
                states.append(t)
            row.append((a, index[t]))
        moves.append(row)
        i += 1
    return states, moves


def reachable(dom: Dom, inst: str) -> list[State]:
    return _graph(dom.name, inst)[0]


def moves_of(dom: Dom, inst: str) -> list[list[tuple[str, int]]]:
    return _graph(dom.name, inst)[1]


def groundings(dom: Dom, op_name: str, inst: str) -> list[OperatorInstance]:
    spec = next(o for o in dom.operators if o.name == op_name)
    s = dom.starts(inst)[0]
    names = [s.objects_of_type(t) for _, t in spec.params]
    return [spec.instantiate(x) for x in itertools.product(*names) if len(set(x)) == len(x)]


@lru_cache(maxsize=None)
def solve(name: str, inst: str, op: OperatorInstance) -> tuple[np.ndarray, np.ndarray, list]:
    """(live state indices, beta per state, Q rows): Q rows[k] is [(action, next state, Q*)] of
    live state k."""
    dom = DOMS[name]
    states, moves = _graph(name, inst)
    beta = np.array([op.is_terminated(s, signature=dom.predicates) for s in states])
    pre = np.array([op.precondition_holds(s, signature=dom.predicates) for s in states])
    live = np.flatnonzero(pre & ~beta)
    src = np.concatenate([np.full(len(moves[i]), i) for i in live])
    dst = np.array([j for i in live for _, j in moves[i]])
    r = STEP_REWARD + TERMINAL_REWARD * beta[dst] - TERMINAL_REWARD * (~beta[dst] & ~pre[dst])
    go = (pre & ~beta)[dst]
    v = np.zeros(len(states))
    while True:
        q = r + GAMMA * v[dst] * go
        new = np.full(len(states), -np.inf)
        np.maximum.at(new, src, q)
        new[~np.isfinite(new)] = 0.0
        if np.abs(new - v).max() < 1e-10:
            break
        v = new
    rows, k = [], 0
    for i in live:
        rows.append([(a, j, float(q[k + n])) for n, (a, j) in enumerate(moves[i])])
        k += len(moves[i])
    return live, beta, rows


def q_star(dom: Dom, inst: str, op: OperatorInstance) -> dict[State, dict[str, float]]:
    states = reachable(dom, inst)
    live, _, rows = solve(dom.name, inst, op)
    return {states[i]: {a: q for a, _, q in row} for i, row in zip(live, rows, strict=True)}


def main() -> int:
    for dom in DOMS.values():
        for set_name, insts in dom.sets.items():
            print(dom.name, set_name, {i: len(reachable(dom, i)) for i in insts}, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
