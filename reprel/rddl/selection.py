"""Which abstraction should be kept? Two selection rules on the same candidates.

  safe      (current) no unsafe abstract state on the training maps, mean Q* deviation ignored
            here, then fewest abstract states; if none is safe, the smallest unsafe share
  held-out  highest success on a training map left out of the fit (mean over the maps, an
            unseen abstract state fails), then fewest abstract states

Neither rule sees a test map. Candidates: the enumerated features (no LLM) and every candidate
Haiku wrote in the logged proposer rounds. Moves are kept as directions for all candidates.

    python -m reprel.rddl.selection --task taxi|pick_key|unlock [--models DIR] [--logs DIR]
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from . import locality, locality_bw
from .locality import encode, fit
from .taxi_v1_propose import compile_fn


def ids_of(col: list, table: dict) -> np.ndarray:
    return np.array([table.setdefault(v, len(table)) for v in col])[:, None]


def judge(tr, tests: dict, xtr: np.ndarray, xte: dict) -> dict:  # noqa: ANN001
    reached = lambda rows, b, pi: (rows.reached(b, pi) if hasattr(rows, "reached")  # noqa: E731
                                   else locality.run(rows, b, pi)["reached"])
    a, _, n = encode(xtr, xtr[:0])
    _, unsafe = fit(a, tr.opt, n)
    held = []
    for m in np.unique(tr.map):
        out = tr.map == m
        a, b, k = encode(xtr[~out], xtr)
        pi, _ = fit(a, tr.opt[~out], k)
        held.append(reached(tr, b, pi)[out].mean())
    res = {"abstract_states": n, "unsafe": int(unsafe.sum()), "held_out": float(np.mean(held)),
           "zero_shot": {}}
    for t, te in tests.items():
        a, b, k = encode(xtr, xte[t])
        pi, _ = fit(a, tr.opt, k)
        res["zero_shot"][t] = float(reached(te, b, pi).mean())
    return res


def pick(cands: list[dict]) -> dict:
    safe = min(cands, key=lambda o: (o["unsafe"] / o["abstract_states"], o["abstract_states"]))
    held = min(cands, key=lambda o: (-round(o["held_out"], 6), o["abstract_states"]))
    return {"candidates": len(cands), "n_safe": sum(not o["unsafe"] for o in cands),
            "safe": safe, "held_out": held}


# ------------------------------------------------------------------ candidates
def logged(logs: Path, op: str) -> list[tuple[str, dict]]:
    out = []
    for f in sorted(logs.glob(f"r*/answer_{op}.json")):
        if f.parent.name[1:].isdigit():
            out += [(f"{f.parent.name}c{i}", c)
                    for i, c in enumerate(json.loads(f.read_text())["candidates"])]
    return out


def taxi_views(rows: locality.Rows, maps: list, goals: list) -> list[dict]:
    """The proposer's state view for every row, in the order ``Rows`` builds them."""
    out = []
    for free, gs in zip(maps, goals, strict=False):
        cells = [tuple(map(int, x)) for x in zip(*np.nonzero(free), strict=False)]
        fs = frozenset(cells)
        for g in gs:
            for t in cells:
                out.append({"size": free.shape, "taxi": t, "free": fs, "passengers": {
                    "p1": {"at": tuple(g), "dest": tuple(g), "in_taxi": False,
                           "delivered": False}},
                    "window": {(a, b): (t[0] + a, t[1] + b) in fs
                               for a in range(-2, 3) for b in range(-2, 3)}})
    assert len(out) == len(rows)
    return out


def run_code(cand: dict, views: list[tuple[dict, str]]) -> list:
    fns = [compile_fn(f["code"]) for f in cand["phi"]]
    return [tuple(f(v, p) for f in fns) for v, p in views]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", choices=["taxi", "pick_key", "unlock"], required=True)
    ap.add_argument("--models", type=Path, default=Path("results/boxworld/models"))
    ap.add_argument("--logs", type=Path, required=True, help="proposer run directory")
    a = ap.parse_args(argv)
    if a.task == "taxi":
        tr, tests = locality.taxi_sets()
        feats = locality.PRIMS
        names = {"train": ["four_open", "four_w0", "four_w1", "four_w2"],
                 **{t: t.split("+") for t in tests}}

        def x(ns, s):  # noqa: ANN001, ANN202
            return np.stack([np.asarray(c).astype(np.int16) for n in ns
                             for c in locality.PRIMS[n](s)], 1)

        def views(t, s):  # noqa: ANN001, ANN202
            ms = [locality.layout(n) for n in names[t]]
            return [(v, "p1") for v in taxi_views(s, [m for m, _ in ms], [g for _, g in ms])]
        op = "pickup"
    else:
        from .bw_propose import view
        from .taxi_v1_propose import code_view

        op = a.task
        tr = locality_bw.Rows(a.models, "train", op)
        tests = {t: locality_bw.Rows(a.models, t, op) for t in locality_bw.TESTS}
        feats = locality_bw.FEATURES

        def x(ns, s):  # noqa: ANN001, ANN202
            return s.x(ns)

        def views(t, s):  # noqa: ANN001, ANN202
            return [(code_view(view(st)), i[1]) for st, i in zip(s.states, s.info, strict=False)]
    enum, seen = [], set()
    for k in range(1, len(feats) + 1):
        for ns in itertools.combinations(feats, k):
            xt = x(ns, tr)
            ids, _, n = encode(xt, xt[:0])
            _, first = np.unique(ids, return_index=True)
            rank = np.empty(n, int)
            rank[np.argsort(first)] = np.arange(n)
            key = rank[ids].tobytes()
            if key in seen:
                continue
            seen.add(key)
            enum.append({"features": ns, **judge(tr, tests, xt,
                                                 {t: x(ns, s) for t, s in tests.items()})})
    vs = {"train": views("train", tr), **{t: views(t, s) for t, s in tests.items()}}
    llm = []
    for name, c in logged(a.logs, op):
        table: dict = {}
        try:
            xs = {t: ids_of(run_code(c, v), table) for t, v in vs.items()}
        except Exception as e:  # noqa: BLE001 - a proposer bug is a failed candidate
            print(name, "error", e)
            continue
        llm.append({"features": [name, *[f["name"] for f in c["phi"]]],
                    **judge(tr, tests, xs["train"], xs)})
    res = {"task": a.task, "enumerated": pick(enum), "haiku": pick(llm), "all_haiku": llm,
           "all_enumerated": enum}
    out = Path("results/studies/selection")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.task}.json").write_text(json.dumps(res, indent=1, default=list))
    for src in ("enumerated", "haiku"):
        p = res[src]
        print(a.task, src, p["candidates"], "candidates,", p["n_safe"], "safe")
        for rule in ("safe", "held_out"):
            o = p[rule]
            print("  ", rule, list(o["features"]), o["abstract_states"], "states", o["unsafe"],
                  "unsafe", f"held-out {o['held_out']:.2f}",
                  {t: round(v, 2) for t, v in o["zero_shot"].items()})
    return 0


if __name__ == "__main__":
    from reprel.rddl import selection as _module

    raise SystemExit(_module.main())
