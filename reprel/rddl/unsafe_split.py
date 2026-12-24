"""The fallback of a proposal run without a safe candidate (Nick, Dec 24): split only the unsafe
abstract states of its best candidate. This counts what that costs in the grid and planning domains.

    GRID_SAMPLED=1 PYTHONHASHSEED=0 python -m reprel.rddl.unsafe_split <domain> [...]
    python -m reprel.rddl.unsafe_split table

An unsafe state has no abstract action that is optimal in all its members. It is split by questions
"feature = value" about the features of every candidate of the same run (``taxi_train_split.tree``)
until the members of each part share one. Where no such question separates the members, the state
stays unsafe. Learned Q-values, training maps only. Results in results/<domain>/proposals.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Iterator

import numpy as np

from . import grid_domains as gd
from . import grid_propose as gp
from . import grid_run as gr
from . import planning_eval as pe
from . import planning_features as pf
from . import planning_haiku_table as ht
from . import planning_propose as pp
from . import planning_sampled as ps
from .grid_sampled import saved
from .paths import PROPOSALS, place
from .planning_domains import DOMS
from .taxi_train_split import flat, tree
from .taxi_v1_propose import compile_fn

FILE = "unsafe_split.json"


def columns(raw: list[list]) -> list[tuple]:
    """``tree``'s questions: per feature function (its value per member) and part of its value."""
    cols, known = [], set()
    for j, vals in enumerate(raw):
        parts = [flat(v) for v in vals]
        for part in range(max(map(len, parts))):
            ids: dict = {}
            col = np.array([ids.setdefault(repr(p[part]) if part < len(p) else None, len(ids))
                            for p in parts])
            if len(ids) > 1 and col.tobytes() not in known:
                known.add(col.tobytes())
                cols.append((j, part, col, list(ids)))
    return cols


def codes(values: list) -> np.ndarray:
    ids: dict = {}
    return np.array([ids.setdefault(repr(v), len(ids)) for v in values])


def split(x: np.ndarray, pairs: tuple, cols: list[tuple]) -> np.ndarray:
    """``x`` with the unsafe abstract states split."""
    m, b, good = pairs
    ok = np.zeros((len(x), int(b.max()) + 1))
    ok[m[good], b[good]] = 1
    out, following = x.copy(), int(x.max()) + 1

    def leaves(t: tuple | None, ms: np.ndarray) -> Iterator[np.ndarray]:
        if t is None:
            yield ms
            return
        j, part, v, yes, no = t
        col, vals = by[j, part]
        hit = col[ms] == vals.index(v)
        yield from leaves(yes, ms[hit])
        yield from leaves(no, ms[~hit])

    by = {(j, part): (col, vals) for j, part, col, vals in cols}
    done: Callable = lambda z: z.all(0).any()  # noqa: E731
    for k in range(following):
        ms = np.flatnonzero(x == k)
        if done(ok[ms]):
            continue
        for n, part in enumerate(leaves(tree(ms.tolist(), cols, ok, done), ms)):
            if n:
                out[part] = following
                following += 1
    return out


def one(train, x: np.ndarray, b: np.ndarray, raw: Callable[[], list[list]]) -> dict:  # noqa: ANN001
    p = pf.pairs(train, b)
    out = {}
    first = x
    for name in ("before", "after", "all questions"):
        if name != "before" and out["before"]["unsafe"]:
            if name == "after":
                cols = columns(raw())
                x = split(x, p, cols)
            else:  # every question asked of every member: what no split can go below
                x = np.unique(np.column_stack([first, *(c[2] for c in cols)]), axis=0,
                              return_inverse=True)[1].ravel()
        uncovered, n, unsafe = pf.failing(x, p)
        out[name] = {"states": n, "unsafe": unsafe, "uncovered": round(uncovered / train.n, 4)}
    # the members of an unsafe state without any optimal abstract action cannot be repaired by phi
    out["no optimal abstract action"] = train.n - len(np.unique(p[0][p[2]]))
    return out


def grid(name: str) -> Iterator[tuple[str, str, dict]]:
    for op in gd.grid(name).operators:
        op = getattr(op, "name", op)
        train = saved(name, op)
        for run, h in gr.haiku_runs(name, op).items():
            if not run.startswith("haiku_"):
                continue
            hist = gp.history(gr.RESULTS / name / PROPOSALS / f"run{run[6:]}", f"{name}_{op}")
            env, code = train.env, gp.candidate_code(h["cand"])
            cs = [code(env, m) for m in range(train.n)]

            def raw(hist: list = hist, env=env, n: int = train.n) -> list[list]:  # noqa: ANN001
                fns = [compile_fn(c) for c in pool(hist)]
                seen = [(gp.view(env.dom, env.members[m][1]), env.binding(m)) for m in range(n)]
                return [[f(v, p) for v, p in seen] for f in fns]

            yield op, run, one(train, codes([c[0] for c in cs]),
                               codes([k for c in cs for k in c[1]]), raw)


def planning(name: str) -> Iterator[tuple[str, str, dict]]:
    for spec in DOMS[name].operators:
        op = spec.name
        data = pf.load(name, op, DOMS[name].sets["train"], pe.FIRST.get(name, lambda op: True))
        d = ps.saved(name, op, data)
        done = json.loads(place(name, ps.LEARNED_Q, f"check_{name}_{op}.json").read_text())
        for run in ht.runs(op)["named"]:
            hist, allowed = ht.allowed_first(run, op, set(ht.EXCLUDED))
            h = next(h for h in allowed
                     if ht.name(h) == done[f"named {run.name}"]["sampled"]["candidate"])
            x, b, _ = pp.values(data, h["cand"])

            def raw(allowed: list = allowed, data=data, d=d) -> list[list]:  # noqa: ANN001
                every = {"phi": [{"code": c} for c in pool(allowed)]}
                rows = [v for v, k in zip(pp.values(data, every)[0], d.keep, strict=True) if k]
                return [list(c) for c in zip(*rows, strict=True)]

            yield op, run.name, one(d, codes([v for v, k in zip(x, d.keep, strict=True) if k]),
                                    codes(b)[d.rows], raw)


def pool(hist: list[dict]) -> list[str]:
    return list(dict.fromkeys(f["code"] for h in hist if "error" not in h["result"]
                              for f in h["cand"].get("phi", [])))


def main(argv: list[str]) -> int:
    if argv[0] == "table":
        names = [n for n in (*gd.NAMES, *DOMS) if place(n, PROPOSALS, FILE).exists()]
        print("| domain | operator | safe runs before | safe after | states before | after |")
        print("|---" * 6 + "|")
        for n in names:
            for op, runs in json.loads(place(n, PROPOSALS, FILE).read_text()).items():
                a, b = ([r[k] for r in runs.values()] for k in ("before", "after"))
                print(f"| {n} | {op} | " + " | ".join(
                    f"{sum(r['unsafe'] == 0 for r in v)}/{len(v)}" for v in (a, b)) + " | "
                    + " | ".join(", ".join(str(r["states"]) for r in v) for v in (a, b)) + " |")
        return 0
    for name in argv:
        out: dict = {}
        for op, run, r in (grid if name in gd.NAMES else planning)(name):
            out.setdefault(op, {})[run] = r
            print(name, op, run, json.dumps(r), flush=True)
        place(name, PROPOSALS, FILE).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
