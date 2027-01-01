"""``same_prompt`` for Taxi and Box World, whose training data and scores are those of
``taxi_propose`` and ``bw_propose``.

    python -m reprel.rddl.same_planar show taxi pickup through
    python -m reprel.rddl.same_planar run OUT [--ops boxworld/unlock] [--runs 0-4] [--jobs 8]

It needs the training models (``taxi_exact --wall-layouts 3 --passengers 2``, ``bw_exact --set
train``). Taxi has no obstacles but walls, so it runs ``through`` only. In Box World a cell is
blocked if it holds a locked key or a lock that the owned key does not open.
"""

from __future__ import annotations

import argparse
import functools
import json
import multiprocessing as mp
import re
from pathlib import Path

from reprel.core.atoms import Atom
from reprel.core.state import State

from . import bw_propose as bp
from . import prompt_ablation as pa
from . import same_facts as sf
from . import same_prompt as sp
from . import taxi_propose as tp
from . import taxi_v1_propose as t1
from .prompt_larger import swap
from .taxi_exact import SUFFIX

OPS = [("taxi", "pickup"), ("taxi", "drop"), ("boxworld", "pick_key"), ("boxworld", "unlock")]
SAMPLED = Path("results/studies/sampled_two/abstractions.json")  # Refine and Prune on the samples
AGENT = {"taxi": "taxi", "boxworld": "agent"}
OLD = {"taxi": (tp.view, tp.action_view), "boxworld": (bp.view, bp.action_view)}


class Act(str):
    """An action's text that knows the state in which it is taken."""

    i: int


def view(dom: str, s: State) -> sp.View:
    v = OLD[dom][0](s)
    cells = frozenset(v["free"])
    key, call = (dom, cells, frozenset()), sp._names(cells)  # noqa: SLF001
    out = sp.View(sp._rename({k: x for k, x in v.items()  # noqa: SLF001
                              if k not in ("size", "free", "window")}, call))
    out["next"] = sp._graph(*key)[0]  # noqa: SLF001
    blocked: set = set()
    if dom == "boxworld":
        blocked = {k["at"] for k in v["keys"].values() if k["locked"]}
        blocked |= {k["at"] for k in v["locks"].values() if k["colour"] != v["owned"]}
        blocked.discard(None)
        out["free"] = frozenset(n for c, n in call.items() if c not in blocked)
    out.graph = key
    out.shut = frozenset(call[c] for c in blocked if c != v["agent"]
                         ) if sp.VERSION == "around" else frozenset()
    return out


@functools.cache
def data(dom: str, op: str) -> tuple[list, dict]:
    """The rows with every action, as in ``prompt_ablation``, and the exact Q*."""
    rows, d = pa.load(dom, op)
    out = []
    for i, p, a, key in rows:
        b = Act(a)
        b.i = i
        out.append((i, p, b, key))
    d["after"] = [{m[0]: m[1] for m in ms} for ms in d["model"].moves]
    return out, d


def score(dom: str, op: str, cand: dict) -> dict:
    rows, d = data(dom, op)
    states = d["model"].states
    seen = functools.cache(lambda i: view(dom, states[i]))

    def action_view(a: Act) -> sp.Action:
        cells = frozenset(OLD[dom][0](states[a.i])["free"])
        b = sp.Action(sp._rename(OLD[dom][1](a), sp._names(cells)))  # noqa: SLF001
        b.after = seen(d["after"][a.i][a])
        return b

    def example(op, x, phis, mem, by_b, rows, b_of, qs, views) -> dict:  # noqa: ANN001
        """As in ``taxi_propose._example``: two merged states with no optimal abstract action in
        common, or the first and the last."""
        best: dict = {}
        for ks in by_b.values():
            for k in ks:
                i, _, a, key = rows[k]
                if qs[key].q[i][a] >= max(qs[key].q[i].values()) - 1e-6:
                    best.setdefault((key, i), {}).setdefault(b_of[k], []).append(a)
        ms = sorted(mem)
        pair = next(((u, v) for n, u in enumerate(ms) for v in ms[n + 1:]
                     if not best[u].keys() & best[v].keys()), (ms[0], ms[-1]))
        return {"phi": dict(zip([n for n, _ in phis], x, strict=True)), "states": [
            {"P": key[key.index("(") + 1:-1], "s": _shown(dom, seen(i)),
             "optimal": [_say(dom, states[i], a) for as_ in best[key, i].values() for a in as_]}
            for key, i in pair]}

    mod = tp if dom == "taxi" else t1
    saved = (mod.view, mod.action_view, mod.compile_fn, mod._example)  # noqa: SLF001
    index = {id(s): i for i, s in enumerate(states)}
    mod.view, mod.action_view = (lambda s: seen(index[id(s)])), action_view
    mod.compile_fn, mod._example = sp.compile_fn, example  # noqa: SLF001
    cut, t1.code_view = t1.code_view, lambda v: v
    try:
        out = mod.score(op, cand, rows, d)
        if dom == "boxworld" and "error" not in out:
            fs = [sp.compile_fn(f["code"]) for f in cand.get("phi", [])]
            gs = [sp.compile_fn(f["code"]) for f in cand.get("psi", [])]
            bs = [action_view(a) for _, _, a, _ in rows]
            out["uncovered_share"] = tp.uncovered_share(
                rows, d["q"], [tuple(f(seen(i), p) for f in fs) for i, p, *_ in rows],
                [(b["name"], *(g(seen(i), p, b) for g in gs))
                 for (i, p, _, _), b in zip(rows, bs, strict=True)])
        return out
    finally:
        mod.view, mod.action_view, mod.compile_fn, mod._example = saved  # noqa: SLF001
        t1.code_view = cut


def _shown(dom: str, v: sp.View) -> dict:
    near = {v[AGENT[dom]]}
    for _ in range(sp.NEAR):
        near |= {n for c in near for n in v["next"][c].values()}
    out = {k: (sorted(x) if isinstance(x, frozenset) else x) for k, x in v.items()}
    out["next"] = {**{c: v["next"][c] for c in sorted(near)}, "...": "cells further away"}
    return out


def _say(dom: str, s: State, a: str) -> str:
    b = Atom.parse(a)
    if b.pred != "move":
        return str(a)
    v = OLD[dom][0](s)
    return f"move({sp._names(frozenset(v['free']))[OLD[dom][1](a)['to']]})"  # noqa: SLF001


# ------------------------------------------------------------------ the prompt
VIEW = {
    "taxi": f'''s = {{"taxi": cell,
     "passengers": {{p: {{"at": cell or None,   # None while in the taxi
                        "dest": cell, "in_taxi": bool, "delivered": bool}}}},
     {sp._CELLS}}}
a = {{"name": "move", "to": cell}}           # an adjacent free cell
  | {{"name": "pickup", "passenger": p}} | {{"name": "drop", "passenger": p}}''',
    "boxworld": f'''s = {{"agent": cell, "owned": colour or None,   # colour of the agent's key
     "keys":  {{k: {{"at": cell or None,         # None once collected
                   "locked": bool,             # still inside a closed box
                   "own": bool, "colour": c, "gem": bool}}}},
     "locks": {{l: {{"at": cell or None,         # None once opened
                   "open": bool, "colour": c,
                   "holds": k}}}},              # the key (or gem) inside this lock's box
     {sp._CELLS.replace("where a wall is", "at the edge")}
     {sp._FREE}}}   # not free: a locked key, or a lock
                                               # that the owned key does not open
a = {{"name": "move", "to": cell}}             # an adjacent cell; a cell that is not free is a
                                             # bump'''}
TRAIN = {
    "taxi": ("Test: larger maps, other walls, more passengers.",
             "Test: larger maps, other walls, more passengers."),
    "boxworld": ("Test: other 6x6 layouts, 8x8 grids and 3 boxes.",
                 "Test: other layouts, larger grids and more boxes.")}
FIXED = {"taxi": "directions, whether a passenger is in the taxi or delivered",
         "boxworld": "directions, whether a key is locked or owned and whether a lock is open"}


def prompt(dom: str, op: str, version: str, run: Path) -> str:
    """The prompt of ``prompt_ablation`` with the shared facts instead of coordinates."""
    old = tp if dom == "taxi" else bp
    text = pa.prompt(dom, op, run, "with", SAMPLED if SUFFIX else sp.ABSTRACTIONS)
    if SUFFIX:  # the words of the grid domains
        text = swap(text, "(checked against exact Q*)", "(checked against learned Q-values)")
    text = swap(text, old.VIEW, VIEW[dom])
    text = swap(text, old.RULE, sp.RULE.format(counts=sp.COUNTS[version]))
    text = re.sub(r"Rules: no search or path planning \([^)]*\);", "Rules:", text)
    text = swap(text, *TRAIN[dom])
    text = text.replace("t['agent']", f"t['{AGENT[dom]}']")
    lines = text.split("\n")
    at = next(i for i, x in enumerate(lines) if x.startswith("Training data:"))
    more = "passengers" if dom == "taxi" else "boxes"
    rest = sp.growing("craftworld").split("The agent has learned nothing")[1]
    lines.insert(at + 2, "Cells have names without a meaning, such as 'c7'. Directions: north, "
                 "south, west, east. What changes in the test. There are more cells and more "
                 f"{more}. "
                 f"These do not change: {FIXED[dom]}. The agent has learned nothing{rest}")
    return "\n".join(lines)


def chain(job: tuple) -> str:
    dom, op, version, n, out = job
    sp.use(version)
    run = out / dom / op / version / f"run{n}"
    try:
        for r in range(1, sp.ROUNDS + 1):
            rd = run / f"r{r}"
            if (rd / f"scores_{op}.json").exists():
                continue
            rd.mkdir(parents=True, exist_ok=True)
            text = prompt(dom, op, version, run)
            (rd / f"prompt_{op}.txt").write_text(text)
            ans = pa.ask(text, rd, op)
            (rd / f"answer_{op}.json").write_text(json.dumps(ans, indent=1))
            res = [score(dom, op, c) for c in ans["candidates"]]
            (rd / f"scores_{op}.json").write_text(json.dumps(res, indent=1, default=list))
    except Exception as e:  # noqa: BLE001 - the other runs go on
        return f"{run} FAILED: {type(e).__name__}: {str(e)[:300]}"
    return f"{run} ok"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("show")
    a.add_argument("dom")
    a.add_argument("op")
    a.add_argument("version", choices=sf.VERSIONS)
    a = sub.add_parser("run")
    a.add_argument("out", type=Path)
    a.add_argument("--ops", nargs="*", default=[f"{d}/{o}" for d, o in OPS])
    a.add_argument("--runs", default="0-4")
    a.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args(argv)
    if a.cmd == "show":
        sp.use(a.version)
        print(prompt(a.dom, a.op, a.version, Path("/nonexistent")))
        return 0
    lo, hi = (int(x) for x in (a.runs.split("-") * 2)[:2])
    ops = [tuple(x.split("/")) for x in a.ops]
    for d, o in ops:
        data(d, o)  # before the fork
    jobs = [(d, o, v, n, a.out) for n in range(lo, hi + 1) for d, o in ops
            for v in (("through",) if d == "taxi" else sf.VERSIONS)]
    with mp.get_context("fork").Pool(a.jobs, maxtasksperchild=1) as pool:
        for line in pool.imap_unordered(chain, jobs):
            print(line, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
