"""Splits the LLM's abstract states on the training maps, then transfers. No new LLM calls.

    PYTHONHASHSEED=0 python -m reprel.rddl.taxi_train_split split [jobs]
    PYTHONHASHSEED=0 python -m reprel.rddl.taxi_train_split run [jobs]
    python -m reprel.rddl.taxi_train_split table

Starts from the picks "6_least". Inside one abstract state, members whose training Q-values differ
by more than TOL for the same abstract action are separated by a decision tree of questions
"feature = value". The features are those of every candidate of the same proposal run, so no
absolute cell is asked about. A state is left as it is once its Q-values agree or no question
lowers their squared error. The result is an ordinary candidate, tested as in ``taxi_new_maps``.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import re
import sys
import textwrap
from collections import defaultdict
from collections.abc import Callable
from statistics import mean

import numpy as np

from . import taxi_cells as tc
from . import taxi_new_maps as nm
from . import taxi_overall as to
from . import taxi_propose as tp
from .proposal_picks import RUNS, folder, picks
from .taxi_generalize import keys_of

OPS, TOL = ("pickup", "drop"), 0.05  # one more step changes a value by about 0.2
DIR = nm.DIR.parent / "train_split"
tp.SAFE_BUILTINS |= {"isinstance": isinstance, "type": type}  # for the code written by ``code``


def flat(v) -> list:  # noqa: ANN001
    return [w for u in v for w in flat(u)] if isinstance(v, tuple | list) else [v]


def agree(z: np.ndarray) -> bool:
    """The Q-values of these members differ by at most TOL per abstract action."""
    seen = ~np.isnan(z).all(0)
    return (np.nanmax(z[:, seen], 0) - np.nanmin(z[:, seen], 0)).max() <= TOL


def tree(members: list[int], cols: list[tuple], q: np.ndarray,
         done: Callable[[np.ndarray], bool] = agree) -> tuple | None:
    """None: leaf. Else (function, position, value, yes, no). ``q``: a row per member, a column
    per abstract action, nan where the action is not available; ``done`` ends the splitting."""
    def error(ms: np.ndarray) -> float:
        z = q[ms]
        n = (~np.isnan(z)).sum(0)
        z0 = np.nan_to_num(z)
        return float((z0**2).sum() - (z0.sum(0)[n > 0] ** 2 / n[n > 0]).sum())

    ms = np.array(members)
    if done(q[ms]):
        return None
    best = None
    for j, part, col, values in cols:
        c = col[ms]
        for k in np.unique(c):
            hit = c == k
            if hit.all():
                continue
            e = round(error(ms[hit]) + error(ms[~hit]), 6)
            if best is None or e < best[0]:
                best = (e, j, part, values[k], hit)
    if best is None or best[0] >= error(ms) - 1e-6:
        return None
    _e, j, part, v, hit = best
    return (j, part, v, *(tree(ms[side].tolist(), cols, q, done) for side in (hit, ~hit)))


def refine(op: str, run: int, *, safe: bool = False) -> dict:
    """``safe``: only the unsafe abstract states are split, until the members of each part share
    an optimal abstract action (Nick, Dec 24: the fallback of a run without a safe candidate)."""
    rows, data = tp.load_rows(op)
    cand = picks("taxi")["6_least"][op][run]["cand"]
    hist = tp.history(folder(op) / op / f"run{run}", op, lambda h: (h["round"], h["index"]))
    codes = list(dict.fromkeys(f["code"] for h in hist if "error" not in h["result"]
                               for f in h["cand"]["phi"]))
    states = list(dict.fromkeys((r[3], r[0]) for r in rows))
    at = {s: n for n, s in enumerate(states)}
    raw = keys_of({"phi": [{"code": c} for c in codes], "psi": []}, rows, data["model"])[0]
    feats: dict = {(r[3], r[0]): z for r, z in zip(rows, raw, strict=True)}
    cols, known = [], set()
    for j in range(len(codes)):
        parts = [flat(feats[s][j]) for s in states]
        for part in range(max(map(len, parts))):
            vals = [p[part] if part < len(p) else None for p in parts]
            ids: dict = {}
            col = np.array([ids.setdefault((type(v).__name__, v), len(ids)) for v in vals])
            if len(ids) > 1 and col.tobytes() not in known:
                known.add(col.tobytes())
                cols.append((j, part, col, [v for _t, v in ids]))
    xs, bs = keys_of(cand, rows, data["model"])
    acts = {b: n for n, b in enumerate(dict.fromkeys(bs))}
    total = np.zeros((len(states), len(acts)))
    count = np.zeros_like(total)
    good = np.ones_like(total)
    members: dict = defaultdict(dict)
    for (i, _p, a, key), x, b in zip(rows, xs, bs, strict=True):
        n = at[key, i]
        total[n, acts[b]] += data["q"][key].q[i][a]
        count[n, acts[b]] += 1
        good[n, acts[b]] *= data["q"][key].q[i][a] >= max(data["q"][key].q[i].values()) - 1e-6
        members[x][n] = None
    with np.errstate(invalid="ignore"):
        q = total / count
    goal = (np.where(count > 0, good, 0), lambda z: z.all(0).any()) if safe else (q, agree)
    trees = {x: t for x, m in members.items() if (t := tree(list(m), cols, *goal)) is not None}
    used = sorted({n[0] for t in trees.values() for n in nodes(t)})
    new = {"phi": [*cand["phi"], {"name": "split", "code": code(cand, codes, used, trees)}],
           "psi": cand["psi"]}
    before, after = (tp.score(op, c, rows, data) for c in (cand, new))
    keep = ("abstract_states", "unsafe", "mean_dev")
    return {"cand": new, "before": {k: before[k] for k in keep},
            "after": after if "error" in after else {k: after[k] for k in keep}}


def nodes(t: tuple | None) -> list[tuple]:
    return [] if t is None else [t, *nodes(t[3]), *nodes(t[4])]


def code(cand: dict, codes: list[str], used: list[int], trees: dict) -> str:
    """One feature function holding the trees and every function they ask about."""
    def named(src: str, name: str) -> str:
        return textwrap.indent(re.sub(r"^def \w+\(", f"def {name}(", src.strip(), count=1,
                                      flags=re.M), "    ")

    base = [f["code"] for f in cand["phi"]]
    functions = [named(c, f"base{n}") for n, c in enumerate(base)]
    functions += [named(codes[j], f"pool{j}") for j in used]
    return "\n".join([
        f"def f(s, P, T={trees!r}):", *functions,
        "    pool = {" + ", ".join(f"{j}: pool{j}" for j in used) + "}",
        "    def flat(v):",
        "        return [w for u in v for w in flat(u)] if isinstance(v, (tuple, list)) else [v]",
        "    node, path = T.get((" + "".join(f"base{n}(s, P), " for n in range(len(base)))
        + ")), []",
        "    while node is not None:",
        "        j, part, v, yes, no = node",
        "        got = flat(pool[j](s, P))",
        "        got = got[part] if part < len(got) else None",
        "        hit = type(got) == type(v) and got == v",
        "        path.append(hit)",
        "        node = yes if hit else no",
        "    return tuple(path)", ""])


def one_split(job: tuple) -> None:
    op, run = job
    r = refine(op, run)
    DIR.mkdir(parents=True, exist_ok=True)
    (DIR / f"{op}_run{run}.json").write_text(json.dumps(r, indent=1))
    print(op, run, r["before"], r["after"], flush=True)


def one(job: tuple) -> None:
    s, n = job
    f = DIR / s / f"run{n}.json"
    if f.exists():
        return
    saved = {op: json.loads((DIR / f"{op}_run{n}.json").read_text())["cand"] for op in OPS}
    tc.table_candidate = lambda op, _method: saved[op]
    run = to.Run(OPS, "split", s, nm._model(s))
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({
        "zero_shot": run.zero_shot(), "few_shot": [to.fewshot(run, k) for k in to.SEEDS],
        "states": len({e[:2] for e in run.env.values()})}))
    print(s, n, json.loads(f.read_text())["few_shot"][0][-1], flush=True)


def table() -> None:
    P = picks("taxi")["6_least"]
    text = ["Whole task on the eight new maps, states split on the training maps. Zero-shot, then"
            " after 50,000 steps. Mean over the maps of a size and five seeds.", "",
            "| size | learner | mean | run 1 | run 2 | run 3 | run 4 | run 5 |", "|---" * 8 + "|"]
    for w, size in (("five", "5x5"), ("six", "6x6")):
        for name in ("as is", "split"):
            got = []
            for n in RUNS:
                stem = "run{}_{}".format(n, "_".join(
                    f"r{P[op][n]['round']}c{P[op][n]['index']}" for op in OPS))
                ds = [json.loads(((nm.DIR / s / f"{stem}.json") if name == "as is" else
                                  (DIR / s / f"run{n}.json")).read_text())
                      for s in nm.MAPS if s.startswith(w)]
                got.append((mean(d["zero_shot"]["success_random"] for d in ds),
                            mean(c[-1] for d in ds for c in d["few_shot"])))
            got.insert(0, tuple(map(mean, zip(*got, strict=True))))
            text.append(f"| {size} | {name} | " + " | ".join(f"{a:.2f} / {b:.2f}" for a, b in got)
                        + " |")
    text += ["", "| operator | run | states | unsafe | mean Q-value error |", "|---" * 5 + "|"]
    for op in OPS:
        for n in RUNS:
            r = json.loads((DIR / f"{op}_run{n}.json").read_text())
            text.append(f"| {op} | {n + 1} | " + " | ".join(
                f"{r['before'][k]:.3g} -> {r['after'][k]:.3g}" for k in
                ("abstract_states", "unsafe", "mean_dev")) + " |")
    (DIR / "table.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))


def main(argv: list[str]) -> int:
    if argv[0] == "table":
        table()
        return 0
    jobs = ([(op, n) for op in OPS for n in RUNS] if argv[0] == "split" else
            [(s, n) for s in nm.MAPS for n in RUNS])
    with mp.get_context("spawn").Pool(int(argv[1]) if len(argv) > 1 else 4) as pool:
        for _ in pool.imap(one_split if argv[0] == "split" else one, jobs, chunksize=1):
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
