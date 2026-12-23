"""Is zero-shot success more than luck? Random actions, and success within tighter step limits.

``random``: uniformly random available actions, exact probability of reaching the goal within the
step limit of the evaluations (Taxi 200, Box World 100), mean over start states. For each
candidate, the zero-shot policy of ``unsafe_states.detours`` is scored by the share of start
states solved within the limit, within twice the fewest steps, and in the fewest steps.

    python -m reprel.rddl.random_baseline --models DIR --box DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .locality_bw import Rows as BoxRows
from .unsafe_states import BOX_TESTS, TAXI_TESTS, Problem, box, taxi

LIMIT = {"pickup": 200, "unlock": 100, "pick_key": 100}


def fewest(p: Problem) -> np.ndarray:
    """Fewest steps to the goal per state, following optimal actions."""
    d = np.full(p.n + 2, np.inf)
    d[p.n] = 0
    pick = p.opt.argmax(1)
    nxt = p.to[np.arange(p.n), pick]
    for _ in range(p.n):
        new = 1 + d[nxt]
        if (new == d[:p.n]).all():
            break
        d[:p.n] = new
    return d[:p.n]


def chances(p: Problem, prob: np.ndarray, limit: int, d: np.ndarray) -> dict:
    """Exact probability per measure when ground action a is taken with prob[s, a]."""
    v = np.zeros(p.n + 2)
    v[p.n] = 1
    at = {}
    need = {int(k) for k in d} | {int(2 * k) for k in d} | {limit}
    for t in range(1, max(need) + 1):
        w = (prob * v[p.to]).sum(1)
        v = np.append(w, [1, 0])
        if t in need:
            at[t] = w
    i = np.arange(p.n)
    grab = lambda k: float(np.mean([at[int(k[s])][s] for s in i]))  # noqa: E731
    return {"limit": float(at[limit].mean()), "twice": grab(2 * d), "fewest": grab(d)}


def policy(tr: Problem, te: Problem) -> np.ndarray:
    """Shared rule: highest mean training Q* among available abstract actions, ties uniform."""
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
    return best / np.maximum(best.sum(1, keepdims=True), 1)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--box", type=Path, required=True)
    ap.add_argument("--taxi", type=Path, default=Path("results/taxi/proposals/main/pickup"))
    a = ap.parse_args(argv)
    out = []

    def cand(root: Path, op: str, name: str) -> dict:
        r, c = name[1:].split("c")
        return json.loads((root / f"r{r}" / f"answer_{op}.json").read_text())["candidates"][int(c)]

    def report(op: str, names: tuple, tests: dict, make) -> None:  # noqa: ANN001
        for k, name in enumerate(names):
            c, ids = cand(a.taxi if op == "pickup" else a.box / op, op, name), {}
            tr = make(c, "train", ids)
            for t in tests:
                te = make(c, t, ids)
                d = fewest(te)
                if k == 0:
                    ok = te.lab >= 0
                    out.append({"op": op, "test": t, "policy": "random", "mean_fewest": d.mean(),
                                **chances(te, ok / ok.sum(1, keepdims=True), LIMIT[op], d)})
                    print(out[-1], flush=True)
                out.append({"op": op, "test": t, "policy": name,
                            **chances(te, policy(tr, te), LIMIT[op], d)})
                print(out[-1], flush=True)

    maps = {"train": ["four_open", "four_w0", "four_w1", "four_w2"], **TAXI_TESTS}
    report("pickup", ("r1c0", "r1c3", "r1c2", "r2c0"), TAXI_TESTS,
           lambda c, t, ids: taxi(c, maps[t], ids))
    for op, names in (("unlock", ("r1c1", "r3c0")), ("pick_key", ("r10c0", "r10c3"))):
        rows = {t: BoxRows(a.models, s, op) for t, s in {"train": "train", **BOX_TESTS}.items()}
        report(op, names, BOX_TESTS, lambda c, t, ids, rows=rows: box(c, rows[t], ids))
    Path("results/studies/selection/random_baseline.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
