"""Is it the counterexample loop or the vocabulary? Taxi pickup(P), 2 x 2 conditions.

  loop    on:  every round after the first shows the ranked earlier candidates, their code and
               counterexamples (two merged states with no optimal move in common)
          off: every round repeats the first prompt, so both arms get as many candidates
  coords  on:  cells are (row, col)
          off: cells are opaque names and the code only gets the neighbour relation

The action abstraction is fixed (the direction of the move, or pickup), so only phi varies.
The answer format, rounds and candidates per round are the same in all four conditions.

    python -m reprel.rddl.loop_ablation prompt --dir DIR --loop on --coords off --round 1
    # the proposer writes DIR/r1/answer.json  {"candidates": [{"phi": [{"name", "code"}]}]}
    python -m reprel.rddl.loop_ablation eval --dir DIR --loop on --coords off --round 1
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from . import locality
from .locality import DIRS, encode, fit
from .selection import ids_of, judge, run_code, taxi_views

NAMES = {"train": ["four_open", "four_w0", "four_w1", "four_w2"],
         "four_w3+four_w4": ["four_w3", "four_w4"], "five": ["five"], "six_open": ["six_open"],
         "six_walls": ["six_walls"]}
MOVES = ("north", "south", "west", "east")

VIEW = {True: """s = {
  "size": (rows, cols),
  "taxi": (r, c),              # the taxi's cell
  "free": set of (r, c),       # cells the taxi can be on (others are walls)
  "passengers": {P: {"at": (r, c)}},
}""", False: """s = {
  "taxi": cell,                # the taxi's cell, an opaque name such as "c17"
  "nbr": {cell: {"north"|"south"|"west"|"east": cell}},   # neighbouring free cells only
  "passengers": {P: {"at": cell}},
}"""}


def views(name: str, coords: bool) -> tuple[locality.Rows, list[tuple[dict, str]]]:
    ms = [locality.layout(n) for n in NAMES[name]]
    rows = locality.Rows([m for m, _ in ms], [g for _, g in ms])
    vs = taxi_views(rows, [m for m, _ in ms], [g for _, g in ms])
    keep = ("size", "taxi", "free", "passengers")
    if coords:
        out = [{**{k: v[k] for k in keep}, "passengers": {"P": {"at": v["passengers"]["p1"]["at"]}}}
               for v in vs]
        return rows, [(v, "P") for v in out]
    rel: dict = {}
    out = []
    for v in vs:
        if v["free"] not in rel:
            cells = sorted(v["free"])
            ids = list(range(10, 10 + len(cells)))
            random.Random(len(rel)).shuffle(ids)  # the names carry no position
            nm = {c: f"c{i}" for c, i in zip(cells, ids, strict=False)}
            rel[v["free"]] = nm, {nm[c]: {m: nm[q] for m, (a, b) in zip(MOVES, DIRS, strict=False)
                                          if (q := (c[0] + a, c[1] + b)) in nm} for c in cells}
        nm, nbr = rel[v["free"]]
        out.append(({"taxi": nm[v["taxi"]], "nbr": nbr,
                     "passengers": {"P": {"at": nm[v["passengers"]["p1"]["at"]]}}}, "P"))
    return rows, out


def prompt(run: Path, loop: bool, coords: bool, rnd: int, k: int) -> str:
    lines = [
        "You design a compact state abstraction for one subtask of a grid Taxi domain: "
        "pickup(P), drive to passenger P and pick P up.",
        "Actions: move north, south, west or east to an adjacent free cell, and pickup(P), which "
        "works only on P's cell. Reward per step -0.1, +11 when P is in the taxi; discount 0.99.",
        "Training data: 4 maps of 4x4 with 0 or 2 wall cells. Test: new maps, larger maps and "
        "other walls. So features must NOT name cells, passengers or maps, and must have a "
        "fixed number of values whatever the map size.",
        "", "State given to your code:", VIEW[coords], "",
        "Write state features f(s, P). The abstract state is the tuple of the features' values. "
        "Rules: no search or path planning (no BFS, no shortest paths, no loops over cells to "
        "find routes); only the builtins abs, min, max, len, sum, sorted, set, frozenset, tuple, "
        "list, dict, range, any, all, int, bool, str, zip, enumerate, round; no imports; small "
        "hashable return values.",
        "Goal: in every abstract state some action must be optimal for all states in it "
        "(checked against exact Q*), with as few abstract states as possible.", "",
        f'Answer with JSON only: {{"candidates": [ ... {k} candidates ... ]}}, each '
        '{"phi": [{"name": ..., "code": "def f(s, P):\\n    ..."}]}.']
    hist = history(run, rnd) if loop else []
    if hist:
        lines += ["", "Earlier candidates, best first (unsafe = abstract states with no action "
                  "optimal for all members):"]
        lines += [f"- {h['id']}: " + (f"ERROR {h['error']}" if "error" in h else
                  f"{h['abstract_states']} states, unsafe {h['unsafe']}") for h in hist[:8]]
        good = [h for h in hist if "error" not in h]
        lines += ["", "Code of the best 3:"]
        lines += [f"- {h['id']}: {json.dumps(h['phi'])}" for h in good[:3]]
        bad = next((h for h in good if h["unsafe"]), None)
        if bad:
            lines += ["", f"Counterexamples for {bad['id']} (two states it merges, with their "
                      "optimal actions):", *map(json.dumps, bad["examples"])]
    return "\n".join(lines) + "\n"


def history(run: Path, before: int) -> list[dict]:
    out = []
    for r in range(1, before):
        out += json.loads((run / f"r{r}" / "scores.json").read_text())
    return sorted(out, key=lambda h: (1, 0, 0) if "error" in h else
                  (0, h["unsafe"] / h["abstract_states"], h["abstract_states"]))


def examples(rows: locality.Rows, vs: list, col: list, k: int = 3) -> list[dict]:
    acts = (*MOVES, "pickup")
    groups: dict = {}
    for i, x in enumerate(col):
        groups.setdefault(x, []).append(i)
    out = []
    for x, ms in groups.items():
        if rows.opt[ms].all(0).any():
            continue
        pair = next(((i, j) for i in ms for j in ms if not (rows.opt[i] & rows.opt[j]).any()),
                    (ms[0], ms[-1]))
        out.append({"abstract state": repr(x), "states": [
            {**{a: (sorted(b) if isinstance(b, (set, frozenset)) else b)
                for a, b in vs[i][0].items()},
             "optimal": [a for a, o in zip(acts, rows.opt[i], strict=False) if o]} for i in pair]})
        if len(out) == k:
            break
    return out


def evaluate(cands: list[dict], coords: bool, rnd: int) -> list[dict]:
    data = {t: views(t, coords) for t in NAMES}
    tr, tests = data["train"][0], {t: d[0] for t, d in data.items() if t != "train"}
    out = []
    for n, c in enumerate(cands):
        res = {"id": f"r{rnd}c{n}", "phi": c.get("phi", [])}
        table: dict = {}
        try:
            cols = {t: run_code(c, d[1]) for t, d in data.items()}
            xs = {t: ids_of(v, table) for t, v in cols.items()}
        except Exception as e:  # noqa: BLE001 - a proposer bug is a failed candidate
            out.append({**res, "error": f"{type(e).__name__}: {e}"})
            continue
        out.append({**res, **judge(tr, tests, xs["train"], xs),
                    "examples": examples(tr, data["train"][1], cols["train"])})
    return out


def ceiling(coords: bool) -> dict:
    """The finest abstraction the view allows with one step of look-ahead."""
    rows, vs = views("train", coords)
    if coords:
        return {}
    col = []
    for s, p in vs:
        t, g = s["taxi"], s["passengers"][p]["at"]
        n = s["nbr"][t]
        col.append((t == g, tuple((m in n, n.get(m) == g) for m in MOVES)))
    ids = ids_of(col, {})
    a, _, n = encode(ids, ids[:0])
    _, unsafe = fit(a, rows.opt, n)
    return {"abstract_states": n, "unsafe": int(np.sum(unsafe))}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["prompt", "eval", "ceiling"])
    ap.add_argument("--dir", type=Path, default=Path("results/studies/loop_ablation"))
    ap.add_argument("--loop", choices=["on", "off"], default="on")
    ap.add_argument("--coords", choices=["on", "off"], default="on")
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--k", type=int, default=4)
    a = ap.parse_args(argv)
    if a.cmd == "ceiling":
        print(ceiling(a.coords == "on"))
        return 0
    rd = a.dir / f"r{a.round}"
    rd.mkdir(parents=True, exist_ok=True)
    if a.cmd == "prompt":
        (rd / "prompt.txt").write_text(prompt(a.dir, a.loop == "on", a.coords == "on", a.round,
                                              a.k))
        print(rd / "prompt.txt")
        return 0
    cands = json.loads((rd / "answer.json").read_text())["candidates"]
    res = evaluate(cands, a.coords == "on", a.round)
    (rd / "scores.json").write_text(json.dumps(res, indent=1, default=str))
    for r in res:
        print({k: v for k, v in r.items() if k not in ("phi", "examples")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
