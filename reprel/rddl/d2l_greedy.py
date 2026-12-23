"""Greedy D2L feature selection, verbatim from taxi_d2l on the Taxi branch (rddl-taxi-pc):
FastUnsafe's evaluation and ``greedy``. This branch's taxi_d2l is another implementation.
Subclasses fill ``state``, ``b0``, ``bad``, ``xcode``, ``abits`` and ``n``.
"""

from __future__ import annotations

import numpy as np


def _codes(a: np.ndarray) -> np.ndarray:
    return np.unique(a, return_inverse=True)[1].reshape(-1).astype(np.int64)


def _refine(cur: np.ndarray, code: np.ndarray) -> np.ndarray:
    return _codes(cur * (int(code.max()) + 1) + code)


class FastUnsafe:
    def ids(self, cols: list[int], pos: list[int] | None) -> tuple[np.ndarray, np.ndarray]:
        x = np.zeros(self.n, dtype=np.int64)
        b = self.b0
        for c in cols:
            x = _refine(x, self.xcode[:, c])
        if self.abits is not None:
            for k in pos or []:
                b = _refine(b, self.abits[:, k].astype(np.int64))
        return x, b

    def evaluate_ids(self, xs: np.ndarray, b: np.ndarray) -> tuple[int, int, int]:
        """(#unsafe abstract states, #ground states in them, #abstract states)."""
        nx = int(xs.max()) + 1
        size = np.bincount(xs, minlength=nx)
        x_row = xs[self.state]
        g = _codes(x_row * (int(b.max()) + 1) + b)
        ng = int(g.max()) + 1
        # a group (x, b) is safe when every member state of x has it and all its rows are optimal
        pairs = np.unique(g * self.n + self.state)
        n_mem = np.bincount(pairs // self.n, minlength=ng)
        bad = np.bincount(g, weights=self.bad, minlength=ng)
        gx = np.zeros(ng, dtype=np.int64)
        gx[g] = x_row
        ok = (n_mem == size[gx]) & (bad == 0)
        safe = np.zeros(nx, dtype=bool)
        safe[gx[ok]] = True
        return int((~safe).sum()), int(size[~safe].sum()), nx

    def evaluate(self, cols: list[int], pos: list[int] | None = None) -> tuple[int, int, int]:
        return self.evaluate_ids(*self.ids(cols, pos))


def greedy(fu: FastUnsafe, cand: list[int], pos_of: dict[int, int] | None = None,
           log=print) -> list[int]:  # noqa: ANN001
    """Forward greedy: add the feature leaving the fewest ground states in unsafe abstract
    states (ties: fewer abstract states, lower column = lower D2L complexity) until none is
    unsafe or no feature helps; then (if 0 unsafe) drop features whose removal keeps 0 unsafe."""
    chosen: list[int] = []
    x, b = fu.ids([], None)
    cur = fu.evaluate_ids(x, b)
    while cur[0]:
        best = None
        for c in cand:
            if c in chosen:
                continue
            x2 = _refine(x, fu.xcode[:, c])
            b2 = _refine(b, fu.abits[:, pos_of[c]].astype(np.int64)) if pos_of else b
            u, us, nx = fu.evaluate_ids(x2, b2)
            k = (us, nx, c)
            if best is None or k < best[0]:
                best = (k, c, (u, us, nx), x2, b2)
        if best is None or best[2][1] >= cur[1]:
            log("greedy: no feature reduces the unsafe states; stop")
            break
        chosen.append(best[1])
        cur, x, b = best[2], best[3], best[4]
        log(f"  +col {best[1]}: unsafe {cur[0]} ({cur[1]} states), {cur[2]} abstract states")
    if cur[0] == 0:
        for c in list(reversed(chosen)):
            rest = [y for y in chosen if y != c]
            if fu.evaluate(rest, [pos_of[y] for y in rest] if pos_of else None)[0] == 0:
                chosen = rest
                log(f"  -col {c}: still 0 unsafe")
    return chosen
