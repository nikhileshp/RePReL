"""Box World: the features Haiku's candidates are built from, enumerated without an LLM.

Every subset of FEATURES is judged on the 4 training layouts as the LLM's candidates are (an
abstract state is unsafe if no move direction is optimal in all of its members, exact Q*),
then tested zero-shot on the held-out sets. Models come from ``bw_exact`` (--models DIR).

    python -m reprel.rddl.locality_bw --op unlock --models DIR
"""

from __future__ import annotations

import argparse
import itertools
import json
import pickle
from pathlib import Path

import numpy as np

from .bw_eval import view as state_view
from .bw_exact import LAYOUTS, SETS, SIG, operator_instances
from .locality import DIRS, encode, fit
from .taxi_exact import OUT as TAXI_OUT

TESTS = ("new6", "eight", "three")
MAX_STEPS = 100


class Rows:
    """States of op(X) in one set of layouts: obstacles, offset to X, optimal directions."""

    def __init__(self, models: Path, name: str, op: str) -> None:
        with open(models / name / "model.pkl", "rb") as f:
            saved = pickle.load(f)
        model, qs = saved["model"], saved["q"]
        sizes = {}
        for lo, hi, lay in model.bounds:
            sizes.update(dict.fromkeys(range(lo, hi), LAYOUTS[lay][1]))
        ops = {str(o): o for o in operator_instances(model)}
        self.info, opt, nxt, done, qv, index = [], [], [], [], [], {}
        lay_of = [m for m, (lo, hi, _) in enumerate(model.bounds) for _ in range(lo, hi)]
        self.states, self.map = [], []
        for key, oq in qs.items():
            if not key.startswith(op + "("):
                continue
            x = key[key.index("(") + 1:-1]
            beta = [ops[key].is_terminated(s, signature=SIG) for s in model.states]
            for i in oq.states:
                v = state_view(model.states[i], sizes[i])
                q = oq.q[i]
                best = max(q.values()) - 1e-6
                o, n, d, w = [False] * 5, [None] * 4, [False] * 4, [np.nan] * 4
                for a, j, _r, _d in model.moves[i]:
                    r, c = _target(a)
                    k = DIRS.index((r - v["agent"][0], c - v["agent"][1]))
                    o[k], n[k], d[k], w[k] = q[a] >= best, (key, j), beta[j], q[a]
                index[key, i] = len(self.info)
                self.info.append((v, x, op))
                self.states.append(model.states[i]), self.map.append(lay_of[i])
                opt.append(o), nxt.append(n), done.append(d), qv.append(w)
        self.opt, self.map = np.array(opt), np.array(self.map)
        self.nxt = np.array([[index.get(t, -1) if t else -1 for t in n] for n in nxt])
        self.done = np.array(done)
        self.q = np.array(qv)
        self.avail = np.array([[t is not None for t in n] for n in nxt])
        self.cache: dict[str, np.ndarray] = {}

    def x(self, names: tuple[str, ...]) -> np.ndarray:
        for n in names:
            if n not in self.cache:
                ids: dict = {}
                col = [FEATURES[n](*t) for t in self.info]
                self.cache[n] = _stable(col, ids)
        return np.stack([self.cache[n] for n in names], 1)

    def reached(self, ids: np.ndarray, pi: np.ndarray) -> np.ndarray:
        """Per state: does the policy reach beta (an unseen abstract state fails)?"""
        cur = np.arange(len(ids))
        ok = np.zeros(len(ids), bool)
        for _ in range(MAX_STEPS):
            live = (cur >= 0) & ~ok
            if not live.any():
                break
            c = cur[live]
            a = np.where(ids[c] >= 0, pi[np.maximum(ids[c], 0)], 4)
            good = a < 4
            step = np.full(len(c), -1)
            fin = np.zeros(len(c), bool)
            step[good] = self.nxt[c[good], a[good]]
            fin[good] = self.done[c[good], a[good]]
            where = np.nonzero(live)[0]
            ok[where] = fin
            cur[where] = step
        return ok

    def success(self, ids: np.ndarray, pi: np.ndarray) -> float:
        return float(self.reached(ids, pi).mean())


def _target(a: str) -> tuple[int, int]:
    from reprel.core.atoms import Atom
    from reprel.domains.boxworld import cell_of

    return cell_of(Atom.parse(a).args[0])


_VALUES: dict = {}


def _stable(col: list, _ids: dict) -> np.ndarray:
    return np.array([_VALUES.setdefault(v, len(_VALUES)) for v in col])


# ------------------------------------------------------------------ features
def goal(v: dict, x: str) -> tuple[int, int]:
    return (v["keys"].get(x) or v["locks"].get(x))["at"]


def obstacles(v: dict, x: str) -> set:
    """Cells the agent should not step on: locked keys, locks its key does not open and, when
    X is a lock, free keys of another colour (stepping on one replaces the owned key)."""
    own = v["keys"][v["own"]]["colour"] if v["own"] else None
    out = {k["at"] for k in v["keys"].values() if k["at"] and k["locked"]}
    out |= {k["at"] for k in v["locks"].values() if k["at"] and k["colour"] != own}
    if x in v["locks"]:
        out |= {k["at"] for k in v["keys"].values()
                if k["at"] and not k["locked"] and k["colour"] != own}
    return out - {goal(v, x)}


def tag(v: dict, x: str, r: int, c: int) -> int:
    if not (0 <= r < v["size"] and 0 <= c < v["size"]):
        return 0
    return 2 if (r, c) == goal(v, x) else int((r, c) not in obstacles(v, x))


def offset(v: dict, x: str, cap: int) -> tuple[int, int]:
    g = goal(v, x)
    return tuple(max(-cap, min(cap, g[i] - v["agent"][i])) for i in (0, 1))


def near(v: dict, x: str, cells: list) -> tuple:
    r, c = v["agent"]
    return tuple(tag(v, x, r + a, c + b) for a, b in cells)


def toward(v: dict, x: str) -> tuple:
    a, b = offset(v, x, 1)
    return (near(v, x, [(a, 0)])[0] if a else -1, near(v, x, [(0, b)])[0] if b else -1)


def l_clear(v: dict, x: str, start: tuple[int, int]) -> bool:
    """One of the two L-shaped routes from start to X has no obstacle (whole-map test)."""
    (r, c), (gr, gc), ob = start, goal(v, x), obstacles(v, x)
    row = lambda i, a, b: any((i, j) in ob for j in range(min(a, b), max(a, b) + 1))  # noqa: E731
    col = lambda j, a, b: any((i, j) in ob for i in range(min(a, b), max(a, b) + 1))  # noqa: E731
    return not (col(c, r, gr) or row(gr, c, gc)) or not (row(r, c, gc) or col(gc, r, gr))


DIAG = [(a, b) for a in (-1, 1) for b in (-1, 1)]
FEATURES = {
    "sign_offset": lambda v, x, o: offset(v, x, 1),
    "cap2_offset": lambda v, x, o: offset(v, x, 2),
    "cap3_offset": lambda v, x, o: offset(v, x, 3),
    "manhattan3": lambda v, x, o: min(3, sum(map(abs, offset(v, x, 99)))),
    "free4": lambda v, x, o: near(v, x, list(DIRS)),
    "free_diag": lambda v, x, o: near(v, x, DIAG),
    "free4_at2": lambda v, x, o: near(v, x, [(2 * a, 2 * b) for a, b in DIRS]),
    "free_toward": lambda v, x, o: toward(v, x),
    "free_count": lambda v, x, o: sum(t > 0 for t in near(v, x, list(DIRS))),
    "l_clear_here": lambda v, x, o: l_clear(v, x, v["agent"]),
    "l_clear_next": lambda v, x, o: tuple(
        l_clear(v, x, (v["agent"][0] + a, v["agent"][1] + b)) for a, b in DIRS),
}
WHOLE_MAP = {"l_clear_here", "l_clear_next"}
# The route check repeated after every move works out the best move, so the paper leaves it out.
PER_MOVE = {"l_clear_next"}


def search(op: str, models: Path, allowed_only: bool = False) -> list[dict]:
    names_all = [f for f in FEATURES if not (allowed_only and f in PER_MOVE)]
    tr = Rows(models, "train", op)
    tests = {t: Rows(models, t, op) for t in TESTS if t in SETS}
    found: dict[bytes, dict] = {}
    n_subsets = 0
    for k in range(1, len(names_all) + 1):
        for names in itertools.combinations(names_all, k):
            n_subsets += 1
            a, _, n = encode(tr.x(names), tr.x(names)[:0])
            _, first = np.unique(a, return_index=True)
            rank = np.empty(n, int)
            rank[np.argsort(first)] = np.arange(n)
            key = rank[a].tobytes()
            local = not set(names) & WHOLE_MAP
            if key in found:
                found[key]["local"] |= local
                continue
            _, unsafe = fit(a, tr.opt, n)
            found[key] = {"features": names, "abstract_states": n, "unsafe": int(unsafe.sum()),
                          "local": local}
    out = sorted(found.values(), key=lambda o: (o["unsafe"] > 0, o["abstract_states"]))
    for o in out:
        o["zero_shot"] = {}
        for t, te in tests.items():
            a, b, n = encode(tr.x(o["features"]), te.x(o["features"]))
            pi, _ = fit(a, tr.opt, n)
            o["zero_shot"][t] = te.success(b, pi)
    head = {"op": op, "ground_states": len(tr.info), "subsets": n_subsets, "distinct": len(out),
            "safe": sum(not o["unsafe"] for o in out),
            "safe_local": sum(not o["unsafe"] and o["local"] for o in out)}
    return [head, *out]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--op", choices=["pick_key", "unlock"], required=True)
    ap.add_argument("--models", type=Path, default=Path("results/rddl_boxworld"))
    ap.add_argument("--allowed-only", action="store_true", help="leave out PER_MOVE features")
    a = ap.parse_args(argv)
    res = search(a.op, a.models, a.allowed_only)
    out = TAXI_OUT.parent / "rddl_boxworld" / "locality"
    out.mkdir(parents=True, exist_ok=True)
    name = f"search_{a.op}{'_allowed' if a.allowed_only else ''}.json"
    (out / name).write_text(json.dumps(res, indent=1, default=list))
    for o in res[:8]:
        print(o)
    return 0


if __name__ == "__main__":
    from reprel.rddl import locality_bw as _module

    raise SystemExit(_module.main())
