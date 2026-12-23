"""When can a fixed-size, search-free feature keep an optimal action? (Taxi pickup / drop)

After pruning, pickup(P) and drop(P) in Taxi are "reach cell G, then act": the optimal moves in
a state depend only on (free cells, taxi's cell, G). This script computes them by breadth-first
search on many maps (the search is the *judge*; no feature uses it) and asks, for a feature set
phi, how phi behaves on maps it was not trained on.

Every zero-shot failure is one of three kinds:
  unseen    the abstract state never occurred on the training maps (a data problem)
  wrong     it occurred, but the action learned for it is not optimal here (a feature problem)
and a feature is unsafe on a set of maps when some abstract state has no action that is
optimal in all of its members.

    python -m reprel.rddl.locality check     # reproduces the stored exact-model numbers
    python -m reprel.rddl.locality blocks    # same wall count, larger wall blocks
    python -m reprel.rddl.locality search    # the same primitives, enumerated without an LLM
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))
ACT = 4  # index of the operator's own action (pickup / drop) in the action mask
R = 3  # radius of the stored egocentric patch
OUT = Path("results/studies/locality/taxi")


# ------------------------------------------------------------------ maps
def connected(free: np.ndarray) -> bool:
    cells = list(zip(*np.nonzero(free), strict=False))
    todo, seen = [cells[0]], {cells[0]}
    while todo:
        r, c = todo.pop()
        for dr, dc in DIRS:
            n = (r + dr, c + dc)
            if 0 <= n[0] < free.shape[0] and 0 <= n[1] < free.shape[1] and free[n] \
                    and n not in seen:
                seen.add(n)
                todo.append(n)
    return len(seen) == len(cells)


def block_map(n: int, walls: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """n x n map with ``walls`` wall cells in blocks of exactly ``w`` (8-connected inside a
    block, no two blocks touching), free cells connected."""
    while True:
        wall = np.zeros((n, n), bool)
        ok = True
        for _ in range(walls // w):
            for _try in range(200):
                block = {(int(rng.integers(n)), int(rng.integers(n)))}
                while len(block) < w:
                    r, c = sorted(block)[rng.integers(len(block))]
                    dr, dc = rng.integers(-1, 2, 2)
                    q = (int(r + dr), int(c + dc))
                    if 0 <= q[0] < n and 0 <= q[1] < n:
                        block.add(q)
                if all(not wall[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2].any()
                       for r, c in block):
                    for q in block:
                        wall[q] = True
                    break
            else:
                ok = False
                break
        if ok and connected(~wall):
            return ~wall


# ------------------------------------------------------------------ rows
class Rows:
    """All (map, taxi, goal) states of a list of maps, with the mask of optimal actions."""

    def __init__(self, maps: list[np.ndarray], goals: list[list] | None = None) -> None:
        cols: dict[str, list] = {k: [] for k in ("dr", "dc", "patch", "opt", "nxt", "map")}
        off = 0
        for m, free in enumerate(maps):
            n, k = free.shape
            cells = [tuple(map(int, x)) for x in zip(*np.nonzero(free), strict=False)]
            idx = {c: i for i, c in enumerate(cells)}
            pad = np.zeros((n + 2 * R, k + 2 * R), bool)
            pad[R:R + n, R:R + k] = free
            patches = np.array([pad[r:r + 2 * R + 1, c:c + 2 * R + 1] for r, c in cells])
            nb = np.array([[idx.get((r + a, c + b), -1) for a, b in DIRS] for r, c in cells])
            xy = np.array(cells)
            for g in (goals[m] if goals else cells):
                dist = np.full(len(cells) + 1, 10**6)  # last entry: a wall
                dist[idx[g]] = 0
                todo = [idx[g]]
                for u in todo:
                    for v in nb[u]:
                        if v >= 0 and dist[v] == 10**6:
                            dist[v] = dist[u] + 1
                            todo.append(v)
                opt = np.zeros((len(cells), 5), bool)
                opt[:, :4] = (dist[nb] == dist[:-1, None] - 1) & (nb >= 0)
                opt[idx[g], ACT] = True
                cols["dr"].append(g[0] - xy[:, 0])
                cols["dc"].append(g[1] - xy[:, 1])
                cols["patch"].append(patches)
                cols["opt"].append(opt)
                cols["nxt"].append(np.where(nb >= 0, nb + off, -1))
                cols["map"].append(np.full(len(cells), m))
                off += len(cells)
        self.__dict__.update({k: np.concatenate(v) for k, v in cols.items()})

    def __len__(self) -> int:
        return len(self.dr)

    def free(self, dr: int, dc: int) -> np.ndarray:
        return self.patch[:, R + dr, R + dc]


# ------------------------------------------------------------------ features
def ring(r: int) -> list[tuple[int, int]]:
    """Cells the agent looks at: r=0 none, 1 the 4 neighbours, 1.5 the 8 neighbours,
    2 / 3 the full (2r+1)^2 patch."""
    if r == 0:
        return []
    if r == 1:
        return list(DIRS)
    k = int(r)
    return [(a, b) for a in range(-k, k + 1) for b in range(-k, k + 1) if (a, b) != (0, 0)]


def phi(rows: Rows, cap: int, r: float) -> np.ndarray:
    """(offset to the goal clipped to +-cap per axis, free bits of ring(r)); one abstract
    state on the goal itself."""
    cols = [np.clip(rows.dr, -cap, cap), np.clip(rows.dc, -cap, cap)]
    cols += [rows.free(a, b) for a, b in ring(r)]
    x = np.stack([c.astype(np.int16) for c in cols], 1)
    x[(rows.dr == 0) & (rows.dc == 0)] = 99
    return x


_MIX = np.random.default_rng(0).integers(1, 2**62, 256, dtype=np.int64) | 1


def encode(train_x: np.ndarray, test_x: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Integer ids (rows hashed to 64 bits); a test row whose x is not in training gets -1."""
    ha, hb = (x.astype(np.int64) @ _MIX[:x.shape[1]] for x in (train_x, test_x))
    keys, a = np.unique(ha, return_inverse=True)
    pos = np.minimum(np.searchsorted(keys, hb), len(keys) - 1)
    return a, np.where(keys[pos] == hb, pos, -1), len(keys)


def fit(ids: np.ndarray, opt: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Per abstract state: the action optimal in most members, and whether x is unsafe."""
    hits = np.zeros((n, 5))
    np.add.at(hits, ids, opt)
    size = np.bincount(ids, minlength=n)
    return hits.argmax(1), hits.max(1) < size


def run(rows: Rows, ids: np.ndarray, pi: np.ndarray, max_steps: int = 200) -> dict:
    """Zero-shot result: a state fails if its x is unseen or the policy never reaches G."""
    seen = ids >= 0
    a = np.where(seen, pi[np.maximum(ids, 0)], -1)
    right = np.zeros(len(rows), bool)
    right[seen] = rows.opt[np.nonzero(seen)[0], a[seen]]
    at_goal = rows.opt[:, ACT]
    # follow the policy; an unseen x, a wall or a wrong pickup ends the run in failure
    nxt = np.full(len(rows), -1)
    mv = seen & (a >= 0) & (a < 4)
    nxt[mv] = rows.nxt[np.nonzero(mv)[0], a[mv]]
    done = at_goal & (a == ACT)
    reach = done.copy()
    # what ends each failing run: an unseen state, or a wrong action (wall, loop)
    cur = np.arange(len(rows))
    hit_unseen = ~seen
    for _ in range(max_steps):
        ok = cur >= 0
        reach[ok] |= done[cur[ok]]
        hit_unseen[ok] |= ~seen[cur[ok]] & ~reach[ok]
        cur = np.where(ok & ~reach & ~hit_unseen, nxt[np.maximum(cur, 0)], -1)
        if (cur < 0).all():
            break
    return {"seen": float(seen.mean()),
            "optimal_if_seen": float(right[seen].mean()) if seen.any() else 0.0,
            "reached": reach, "success": float(reach.mean()),
            "fail_unseen": float((~reach & hit_unseen).mean()),
            "fail_wrong": float((~reach & ~hit_unseen).mean())}


def evaluate(tr: Rows, te: Rows, xtr: np.ndarray, xte: np.ndarray) -> dict:
    a, b, n = encode(xtr, xte)
    pi, unsafe = fit(a, tr.opt, n)
    res = run(te, b, pi)
    del res["reached"]
    return {"abstract_states": n, "unsafe_train": int(unsafe.sum()), **res}


# ------------------------------------------------------------------ experiments
def layout(name: str) -> tuple[np.ndarray, list]:
    from reprel.domains.taxi_layouts import LAYOUTS

    from .taxi_exact import four_wall_layouts, register_test_layouts

    four_wall_layouts(8)
    register_test_layouts()
    g = LAYOUTS[name]
    n = 1 + max(max(c) for c in g.free_cells)
    free = np.zeros((n, n), bool)
    for c in g.free_cells:
        free[c] = True
    return free, [tuple(c) for c in g.depots.values()]


def check() -> list[dict]:
    """Ours on the real training / test layouts, goals = depots (as in the exact models)."""
    def rows(names: list[str]) -> Rows:
        ms = [layout(n) for n in names]
        return Rows([m for m, _ in ms], [g for _, g in ms])
    tr = rows(["four_open", "four_w0", "four_w1", "four_w2"])
    out = []
    for t in (["four_open", "four_w0", "four_w1", "four_w2"], ["four_w3", "four_w4"], ["five"],
              ["six_open"], ["six_walls"]):
        te = rows(t)
        out.append({"test": "+".join(t), **evaluate(tr, te, phi(tr, 2, 1), phi(te, 2, 1))})
    return out


def blocks(n: int, walls: int, sizes: list[int], n_train: list[int], n_test: int,
           seeds: int) -> list[dict]:
    out = []
    for w in sizes:
        for seed in range(seeds):
            rng = np.random.default_rng([seed, w, n])
            te = Rows([block_map(n, walls, w, rng) for _ in range(n_test)])
            pool = [block_map(n, walls, w, rng) for _ in range(max(n_train))]
            for k in n_train:
                tr = Rows(pool[:k])
                for cap, r in ((2, 0), (2, 1), (2, 1.5), (2, 2), (3, 3)):
                    res = evaluate(tr, te, phi(tr, cap, r), phi(te, cap, r))
                    out.append({"block": w, "seed": seed, "train_maps": k, "cap": cap,
                                "radius": r, **res})
            print(f"block {w} seed {seed} done", flush=True)
    return out


PRIMS = {  # the same vocabulary the LLM's candidates use, as separate switches
    "sign_dr": lambda s: [np.sign(s.dr)], "sign_dc": lambda s: [np.sign(s.dc)],
    "cap2_offset": lambda s: [np.clip(s.dr, -2, 2), np.clip(s.dc, -2, 2)],
    "cap3_offset": lambda s: [np.clip(s.dr, -3, 3), np.clip(s.dc, -3, 3)],
    "manhattan3": lambda s: [np.minimum(abs(s.dr) + abs(s.dc), 3)],
    "free4": lambda s: [s.free(a, b) for a, b in DIRS],
    "free_diag": lambda s: [s.free(a, b) for a in (-1, 1) for b in (-1, 1)],
    "free4_at2": lambda s: [s.free(2 * a, 2 * b) for a, b in DIRS],
    "free_toward": lambda s: [
        np.where(s.dr == 0, -1, np.where(s.dr > 0, s.free(1, 0), s.free(-1, 0))),
        np.where(s.dc == 0, -1, np.where(s.dc > 0, s.free(0, 1), s.free(0, -1)))],
    "free_count": lambda s: [sum(s.free(a, b).astype(int) for a, b in DIRS)],
    "same_row": lambda s: [s.dr == 0], "same_col": lambda s: [s.dc == 0],
}


def taxi_sets() -> tuple[Rows, dict[str, Rows]]:
    """The 4 training maps and the held-out maps of the stored Taxi results."""
    def rows(names: list[str]) -> Rows:
        ms = [layout(n) for n in names]
        return Rows([m for m, _ in ms], [g for _, g in ms])
    return rows(["four_open", "four_w0", "four_w1", "four_w2"]), {
        t: rows(t.split("+")) for t in ("four_w3+four_w4", "five", "six_open", "six_walls")}


def search() -> list[dict]:
    """Every subset of PRIMS, judged as the LLM's candidates are (0 unsafe on the 4 training
    maps), then tested zero-shot."""
    tr, tests = taxi_sets()

    def x(names: tuple, s: Rows) -> np.ndarray:
        cols = [c for n in names for c in PRIMS[n](s)]
        return np.stack([np.asarray(c).astype(np.int16) for c in cols], 1)
    found: dict[bytes, dict] = {}  # one entry per distinct partition of the training states
    n_subsets = 0
    for k in range(1, len(PRIMS) + 1):
        for names in itertools.combinations(PRIMS, k):
            n_subsets += 1
            a, _, n = encode(x(names, tr), x(names, tr)[:0])
            _, first = np.unique(a, return_index=True)
            rank = np.empty(n, int)
            rank[np.argsort(first)] = np.arange(n)
            key = rank[a].tobytes()
            if key not in found:
                _, unsafe = fit(a, tr.opt, n)
                found[key] = {"features": names, "abstract_states": n,
                              "unsafe": int(unsafe.sum())}
    out = sorted(found.values(), key=lambda o: (o["unsafe"] > 0, o["abstract_states"]))
    for o in out:
        o["zero_shot"] = {t: evaluate(tr, te, x(o["features"], tr), x(o["features"], te))["success"]
                          for t, te in tests.items()}
    return [{"subsets": n_subsets, "distinct": len(out),
             "safe": sum(not o["unsafe"] for o in out)}, *out]


def ladder() -> list[dict]:
    """Coarse to fine on the real maps: does a failing run end in an unseen state or a wrong
    move?"""
    tr, tests = taxi_sets()

    def prims(*names: str):  # noqa: ANN202
        return lambda s: np.stack([np.asarray(c).astype(np.int16)
                                   for n in names for c in PRIMS[n](s)], 1)
    sets = {"offset signs": prims("sign_dr", "sign_dc"),
            "offset signs, next cell toward P free": prims("sign_dr", "sign_dc", "free_toward"),
            "offset capped at 2, 4 neighbours": lambda s: phi(s, 2, 1),
            "offset capped at 2, 8 neighbours": lambda s: phi(s, 2, 1.5),
            "offset capped at 2, 5x5 patch": lambda s: phi(s, 2, 2)}
    return [{"features": n, "test": t, **evaluate(tr, te, f(tr), f(te))}
            for n, f in sets.items() for t, te in {"train": tr, **tests}.items()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["check", "blocks", "search", "ladder"])
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--walls", type=int, default=12)
    ap.add_argument("--sizes", default="1,2,3,4,6,12")
    ap.add_argument("--train", default="4,16,64,256")
    ap.add_argument("--test", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--tag", default="", help="suffix of the output file (parallel runs)")
    a = ap.parse_args(argv)
    t0 = time.time()
    ints = lambda s: [int(x) for x in s.split(",")]  # noqa: E731
    res = {"check": check, "search": search, "ladder": ladder,
           "blocks": lambda: blocks(a.n, a.walls, ints(a.sizes), ints(a.train), a.test,
                                    a.seeds)}[a.cmd]()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.cmd}{a.tag}.json").write_text(json.dumps(res, indent=1, default=list))
    if a.cmd != "blocks":
        for o in res[:25]:
            print(o)
    print(f"{time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
