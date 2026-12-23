"""Two selections of D2L features under D2L's own encoding (Frances, Bonet and Geffner 2021): a
feature enters the abstract state as zero / non-zero and the abstract action as the sign of its
change. Shared by Taxi and Box World.

``greedy_chg`` is the greedy rule of planning_d2l (Blocksworld, Hanoi, Logistics): add the feature
that leaves the fewest training states without a shared optimal abstract action, then the fewest
abstract states, then the lower complexity, until every state is covered or none helps. The
weighted Max-SAT selection is d2l_ilp.select.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

MAX_FEATURES = 40


def _ids(a: np.ndarray) -> np.ndarray:
    return np.unique(a, return_inverse=True)[1].reshape(-1)


def uncovered(x: np.ndarray, b: np.ndarray, state: np.ndarray, bad: np.ndarray
              ) -> tuple[int, int, int]:
    """(training states not served by the best abstract action of their abstract state, abstract
    states, unsafe abstract states). x: abstract state of every row, b: abstract action, state:
    ground state, bad: the row's action is not optimal. An abstract action serves a state when it
    is available there and all its ground actions there are optimal."""
    n = int(state.max()) + 1
    xs = np.zeros(n, dtype=np.int64)
    xs[state] = x
    size = np.bincount(xs)
    g = _ids(x * (int(b.max()) + 1) + b)
    pair, inv = np.unique(g * n + state, return_inverse=True)
    good = np.bincount(inv.reshape(-1), weights=bad, minlength=len(pair)) == 0
    served = np.bincount(pair // n, weights=good, minlength=int(g.max()) + 1).astype(np.int64)
    x_of = np.zeros(len(served), dtype=np.int64)
    x_of[g] = x
    cover = np.zeros(len(size), dtype=np.int64)
    np.maximum.at(cover, x_of, served)
    return int((size - cover).sum()), len(size), int((cover < size).sum())


def greedy_chg(src: np.ndarray, dst: np.ndarray, name: np.ndarray, state: np.ndarray,
               bad: np.ndarray, comp: list[int], log: Callable = print) -> list[int]:
    """src, dst: feature values before and after every training row; name: action name code."""
    nz = (src != 0).astype(np.int64)
    chg = (np.sign(dst - src) + 1).astype(np.int64)
    order, seen = [], set()
    for c in sorted(range(src.shape[1]), key=lambda c: (comp[c], c)):
        k = (nz[:, c].astype(np.int8).tobytes(), chg[:, c].astype(np.int8).tobytes())
        if k not in seen:  # features equal under the encoding are one candidate
            seen.add(k)
            order.append(c)
    log(f"greedy: {len(order)} distinct candidates of {src.shape[1]}")
    chosen: list[int] = []
    x, b = np.zeros(len(state), dtype=np.int64), _ids(name)
    cur = uncovered(x, b, state, bad)
    while cur[0] and len(chosen) < MAX_FEATURES:
        best = None
        for c in order:
            x2, b2 = _ids(x * 2 + nz[:, c]), _ids(b * 3 + chg[:, c])
            r = uncovered(x2, b2, state, bad)
            if best is None or r[:2] < best[0]:
                best = (r[:2], c, r, x2, b2)
        if best[2][0] >= cur[0]:
            log("greedy: no feature covers more states; stop")
            break
        _k, c, cur, x, b = best
        chosen.append(c)
        log(f"  + feature {c}: uncovered {cur[0]}, states {cur[1]}, unsafe {cur[2]}")
    return chosen
