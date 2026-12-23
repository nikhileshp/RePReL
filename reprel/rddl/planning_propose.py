"""Generate for Blocksworld, Hanoi and Logistics: an LLM proposes state and action features as code.

Same loop as ``taxi_propose`` / ``bw_propose``; the domains are described by their rules only.

    R=results/rddl_planning/haiku/run0
    python -m reprel.rddl.planning_propose prompt --dom hanoi --op move_disk --dir $R --round 1
    # the proposer writes $R/r1/answer_move_disk.json  {"candidates": [...]}
    python -m reprel.rddl.planning_propose eval --dom hanoi --op move_disk --dir $R --round 1
    python -m reprel.rddl.planning_propose report --dom hanoi --op move_disk --dir $R

``eval`` uses the training instances only. ``report`` adds zero-shot on the held-out instances for
every candidate and must never be fed back to the proposer. The proposer must not see
``planning_features.py`` or its results: that list is the no-LLM comparison.

``prompt --disguise`` in round 1 starts a run in which the domain, objects, predicates, actions and
operator have neutral names (control for recalling a known puzzle); the rules, training data, scores
and feedback are the same. It is recorded in the run directory, so later commands take no flag.

A feature is {"name", "code": "def f(s, P):"} (state) or {"name", "code": "def g(s, P, a):"}
(action); ``P`` maps the operator's parameters to objects.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from reprel.core.atoms import Atom
from reprel.core.state import State

from . import planning_eval as pe
from . import planning_features as pf
from .planning_domains import DOMS, TRUCK
from .planning_exact import reachable
from .taxi_exact import TERMINAL_REWARD
from .taxi_v1_propose import compile_fn

RULES = {
    "blocksworld": (
        "Blocksworld: blocks stand on the table or on another block (at most one block directly on "
        "each block), and one arm holds at most one block. A block is clear when nothing is on it "
        "and it is not held. Actions: pickup(x) takes a clear block from the table (arm empty); "
        "putdown(x) puts the held block on the table; stack(x, y) puts the held block on a clear "
        "block y; unstack(x, y) takes a clear block x off y (arm empty).",
        """s = {"below": {block: block or "table" or None},   # what it stands on; None while held
     "clear": [blocks], "holding": block or None}
a = {"name": "pickup" | "putdown" | "stack" | "unstack", "args": [x] or [x, y]}""",
        "4 and 5 blocks", "6 and 7 blocks",
        {"clear": "make block X clear", "put_on": "get block X directly onto block Y"}),
    "hanoi": (
        "Tower of Hanoi: disks of different sizes on three rods. The action move(d, r) moves the "
        "top disk d of a rod to another rod r, never onto a smaller disk.",
        """s = {"rod": {disk: rod}, "size": {disk: int}, "rods": [rods]}   # size 1 = smallest
a = {"name": "move", "args": [d, r]}""",
        "3, 4 and 5 disks (every arrangement)", "6, 7 and 8 disks",
        {"move_disk": "get disk D onto rod R (the other disks may end up anywhere)"}),
    "logistics": (
        "Logistics: one truck that carries at most one box between cities; every city is reachable "
        "from every other in one drive. Actions: drive(c) (only when not docked); dock(c) and "
        "undock(c) in the truck's city; load(b) and unload(b) (only when docked, in the truck's "
        "city).",
        """s = {"truck": city, "docked": bool, "loaded": box or None,
     "box": {box: city or None},          # None while in the truck
     "dest": {box: city}}
a = {"name": "drive" | "dock" | "undock", "args": [c]}
  | {"name": "load" | "unload", "args": [b]}""",
        "3 cities, 2 boxes (every destination assignment)", "4 cities with 3 boxes, 6 with 4",
        {"load": "get box B into the truck", "deliver": "unload the loaded box B at its "
         "destination"}),
}

# Neutral names: whole words of the original vocabulary -> new words. Objects keep their number.
DISGUISE = {
    "blocksworld": {
        "below": "link", "table": "base", "clear": "open", "holding": "port", "on": "linked",
        "on-table": "at-base", "pickup": "take", "putdown": "release", "stack": "attach",
        "unstack": "detach", "put_on": "link_to", "b": "u"},
    "hanoi": {
        "rod": "site", "rods": "sites", "size": "rank", "on-rod": "at", "move": "shift",
        "move_disk": "relocate", "D": "T", "R": "Q", "R0": "Q0", "d": "t", "r": "q"},
    "logistics": {
        "truck": "marker", "docked": "fixed", "loaded": "linked", "box": "token", "dest": "target",
        "in": "linked", "drive": "shift", "dock": "fix", "undock": "free", "load": "attach",
        "unload": "detach", "deliver": "place", "B": "T", "C": "N", "C0": "N0", "b": "t",
        "c": "n"},
}
DISGUISED_RULES = {
    "blocksworld": (
        "A system of units: each unit is linked either to the base or to another unit (at most one "
        "unit is linked directly to each unit), and one port with room for one unit. A unit is "
        "open when no unit is linked to it and it is not in the port. Actions: take(x) moves an "
        "open unit from the base into the port (port empty); release(x) links the unit in the port "
        "to the base; attach(x, y) links the unit in the port to an open unit y; detach(x, y) "
        "moves an open unit x linked to y into the port (port empty).",
        """s = {"link": {unit: unit or "base" or None},   # what it is linked to; None in the port
     "open": [units], "port": unit or None}
a = {"name": "take" | "release" | "attach" | "detach", "args": [x] or [x, y]}""",
        "4 and 5 units", "6 and 7 units",
        {"clear": "make unit X open", "put_on": "get unit X linked directly to unit Y"}),
    "hanoi": (
        "A system of tokens with different ranks at three sites. The action shift(t, q) moves "
        "token t from its site to another site q; it is allowed only when no token of lower rank "
        "is at t's site or at q.",
        """s = {"site": {token: site}, "rank": {token: int}, "sites": [sites]}   # rank 1 = lowest
a = {"name": "shift", "args": [t, q]}""",
        "3, 4 and 5 tokens (every arrangement)", "6, 7 and 8 tokens",
        {"move_disk": "get token T to site Q (the other tokens may end up anywhere)"}),
    "logistics": (
        "A system of tokens on nodes and one marker that links at most one token; every node is "
        "reachable from every other in one shift. Actions: shift(n) (only when not fixed); fix(n) "
        "and free(n) at the marker's node; attach(t) and detach(t) (only when fixed, at the "
        "marker's node).",
        """s = {"marker": node, "fixed": bool, "linked": token or None,
     "token": {token: node or None},          # None while linked to the marker
     "target": {token: node}}
a = {"name": "shift" | "fix" | "free", "args": [n]}
  | {"name": "attach" | "detach", "args": [t]}""",
        "3 nodes, 2 tokens (every target assignment)", "4 nodes with 3 tokens, 6 with 4",
        {"load": "get token T linked to the marker", "deliver": "detach the linked token T at its "
         "target"}),
}


def is_disguised(run: Path) -> bool:
    return (run / "disguised").exists()


def rename(dom: str, x):  # noqa: ANN001, ANN201
    """``x`` (string, or dicts and lists of them) in the neutral vocabulary."""
    if isinstance(x, dict):
        return {rename(dom, k): rename(dom, v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [rename(dom, v) for v in x]
    if not isinstance(x, str):
        return x
    words = DISGUISE[dom]

    def word(m: re.Match) -> str:
        w = m.group()
        obj = re.fullmatch(r"([a-z])(\d+)", w)
        return words.get(w) or (words[obj[1]] + obj[2] if obj and obj[1] in words else w)

    return re.sub(r"[\w-]+", word, x)


def view(dom: str, s: State) -> dict:
    if dom == "blocksworld":
        below = dict.fromkeys(s.objects_of_type("block"))
        below |= {a.args[0]: a.args[1] for a in s.atoms_with("on")}
        below |= {a.args[0]: "table" for a in s.atoms_with("on-table")}
        return {"below": below, "clear": sorted(a.args[0] for a in s.atoms_with("clear")),
                "holding": next((a.args[0] for a in s.atoms_with("holding")), None)}
    if dom == "hanoi":
        rod = {a.args[0]: a.args[1] for a in sorted(s.atoms_with("on-rod"), key=str)}
        return {"rod": rod, "size": {d: int(d[1:]) for d in rod},
                "rods": sorted(s.objects_of_type("rod"))}
    at = {a.args[0]: a.args[1] for a in s.atoms_with("at")}
    return {"truck": at[TRUCK], "docked": bool(s.atoms_with("docked")),
            "loaded": next((a.args[0] for a in s.atoms_with("in")), None),
            "box": {b: at.get(b) for b in s.objects_of_type("box")},
            "dest": {a.args[0]: a.args[1] for a in sorted(s.atoms_with("dest"), key=str)}}


def values(data: pf.Data, cand: dict, hide: bool = False) -> tuple[list, list, list[dict]]:
    """phi per member, (name, *psi) per row, and the views."""
    phis = [compile_fn(f["code"]) for f in cand.get("phi", [])]
    psis = [compile_fn(f["code"]) for f in cand.get("psi", [])]
    dom = data.dom.name
    name = (lambda x: rename(dom, x)) if hide else (lambda x: x)
    cache: dict[tuple[str, int], dict] = {}
    views, binds = [], []
    for op, inst, i in data.members:
        if (inst, i) not in cache:
            cache[inst, i] = name(view(dom, reachable(data.dom, inst)[i]))
        views.append(cache[inst, i])
        binds.append(name(dict(zip(op.spec.roles, op.args, strict=True))))
    acts = {a: Atom.parse(a) for a in set(data.actions)}
    x = [tuple(f(v, b) for f in phis) for v, b in zip(views, binds, strict=True)]
    av = {a: name({"name": t.pred, "args": list(t.args)}) for a, t in acts.items()}
    b = [(av[a]["name"], *(g(views[m], binds[m], av[a]) for g in psis))
         for m, a in zip(data.row_m, data.actions, strict=True)]
    return x, b, views


def _code(*groups: list) -> list[np.ndarray]:
    ids: dict = {}
    return [np.array([ids.setdefault(repr(v), len(ids)) for v in g]) for g in groups]


def score(data: pf.Data, cand: dict, hide: bool = False) -> dict:
    try:
        x, b, views = values(data, cand, hide)
    except Exception as e:  # noqa: BLE001 - proposer code
        return {"error": f"{type(e).__name__}: {e}"}
    (xi,), (bi,) = _code(x), _code(b)
    p = pf.pairs(data, bi)
    uncovered, n_x, unsafe = pf.failing(xi, p)
    key = xi[data.row_m] * (bi.max() + 1) + bi
    inv = np.unique(key, return_inverse=True)[1]
    dev = np.abs(data.row_q - (np.bincount(inv, weights=data.row_q) / np.bincount(inv))[inv])
    per = np.zeros(data.n)
    np.maximum.at(per, data.row_m, dev)
    examples = _examples(data, cand, x, xi, bi, p, views) if unsafe else []
    if hide:  # views and feature values are renamed already; bindings and actions are not
        for st in (st for ex in examples for st in ex["states"]):
            st |= {k: rename(data.dom.name, st[k]) for k in ("P", "optimal", "not optimal")}
    return {"abstract_states": n_x, "unsafe": unsafe, "uncovered_share": uncovered / data.n,
            "mean_dev": float(per.mean()), "abstract_actions": int(bi.max()) + 1,
            "examples": examples}


def _examples(data, cand, x, xi, bi, p, views, k: int = 3) -> list[dict]:  # noqa: ANN001
    """Two states merged by phi with no optimal abstract action in common, for the abstract
    states with the most members."""
    good: list[set] = [set() for _ in range(data.n)]
    for m, b, g in zip(*p, strict=True):
        if g:
            good[m].add(b)
    names = [f["name"] for f in cand.get("phi", [])]
    out = []
    for c in np.argsort(-np.bincount(xi), kind="stable"):
        ms = np.flatnonzero(xi == c)
        pair = next(((ms[0], m) for m in ms[1:] if not good[ms[0]] & good[m]), None)
        if pair is None and not good[ms[0]]:
            pair = (ms[0],)
        if pair is None:
            continue
        states = []
        for m in pair:
            rows = np.flatnonzero(data.row_m == m)
            states.append({"P": data.binding(m), "s": views[m],
                           "optimal": [data.actions[r] for r in rows if data.row_opt[r]],
                           "not optimal": [data.actions[r] for r in rows
                                           if not data.row_opt[r]]})
        out.append({"phi": dict(zip(names, x[ms[0]], strict=True)), "states": states})
        if len(out) == k:
            break
    return out


def history(run: Path, op: str) -> list[dict]:
    out = []
    for f in sorted(run.glob(f"r*/scores_{op}.json")):
        cands = json.loads((f.parent / f"answer_{op}.json").read_text())["candidates"]
        for i, r in enumerate(json.loads(f.read_text())):
            out.append({"round": int(f.parent.name[1:]), "index": i, "cand": cands[i], "result": r})
    return sorted(out, key=lambda h: (9,) if "error" in h["result"] else (
        (0, h["result"]["abstract_states"]) if h["result"]["unsafe"] == 0
        else (1, h["result"]["uncovered_share"])))


def prompt_text(dom: str, op: str, run: Path, k: int) -> str:
    hide = is_disguised(run)
    text, shape, train, test, goals = (DISGUISED_RULES if hide else RULES)[dom]
    name = (lambda x: rename(dom, x)) if hide else (lambda x: x)
    spec = next(o for o in DOMS[dom].operators if o.name == op)
    roles = name(list(spec.roles))
    pre, beta = (name(" and ".join(map(str, c)) if c is spec.termination else
                      ", ".join(map(str, c))) for c in (spec.preconditions, spec.termination))
    lines = [
        f"You design a compact abstraction for one subtask, {name(op)}({', '.join(roles)}): "
        f"{goals[op]}.",
        text,
        f"The subtask ends when {beta}; it fails if its precondition ({pre}) stops "
        f"holding before that. Reward -0.1 per step, +{TERMINAL_REWARD:g} when it ends, "
        f"-{TERMINAL_REWARD:g} when it fails; discount 0.99.",
        "",
        f"Training data: {train}. Test: {test}. So features must NOT name objects, except through "
        "P, and must have a fixed number of values whatever the number of objects.",
        "",
        "State and action given to your code (P is a dict from the subtask's parameters "
        f"{roles} to objects):",
        shape,
        "",
        "Write state features f(s, P) and action features g(s, P, a). The abstract state is the "
        "tuple of state features; the abstract action is (a['name'],) + the tuple of action "
        "features. Rules: features describe the state or the action; no search or planning (do not "
        "simulate moves, and do not compute which action is best); only the given builtins (abs, "
        "min, max, len, sum, sorted, set, tuple, range, any, all, ...); no imports; small hashable "
        "return values.",
        "Goal: in every abstract state some abstract action must be optimal for all states in it "
        "(checked against exact Q*), with as few abstract states as possible.",
        "",
        f'Answer with JSON only: {{"candidates": [ ... {k} candidates ... ]}}, each '
        '{"phi": [{"name": ..., "code": "def f(s, P):\\n    ..."}], '
        '"psi": [{"name": ..., "code": "def g(s, P, a):\\n    ..."}]}.',
    ]
    hist = history(run, op)
    if hist:
        lines += ["", "Earlier candidates, best first (unsafe = abstract states with no action "
                  "optimal for all members):"]
        for h in hist[:8]:
            r, tag = h["result"], f"- r{h['round']}c{h['index']}"
            if "error" in r:
                lines.append(f"{tag}: ERROR {r['error']}")
                continue
            lines.append(f"{tag}: state {[f['name'] for f in h['cand'].get('phi', [])]}, action "
                         f"{[f['name'] for f in h['cand'].get('psi', [])]}: "
                         f"{r['abstract_states']} states, unsafe {r['unsafe']}, mean dev "
                         f"{r['mean_dev']:.3g}")
        top = next((h for h in hist if h["result"].get("unsafe")), None)
        if top:
            lines += ["", "Failures of the best unsafe candidate (states merged by its state "
                      "features; no abstract action has only optimal ground actions in all):"]
            lines += [json.dumps(ex) for ex in top["result"]["examples"]]
    return "\n".join(lines) + "\n"


def report(dom: str, op: str, run: Path) -> list[dict]:
    d = DOMS[dom]
    hide = is_disguised(run)
    train = pf.load(dom, op, d.sets["train"])
    tests = {n: pf.load(dom, op, i, pe.FIRST.get(dom, lambda op: True))
             for n, i in d.sets.items() if n not in ("train", "blocks7", "disks8")}
    out = []
    for h in history(run, op):
        r = h["result"]
        if "error" in r:
            continue
        row = {"candidate": f"r{h['round']}c{h['index']}",
               **{k: r[k] for k in ("abstract_states", "unsafe", "mean_dev")}, "test": {}}
        x, b, _ = values(train, h["cand"], hide)
        for n, data in tests.items():
            try:
                xt, bt, _ = values(data, h["cand"], hide)
            except Exception as e:  # noqa: BLE001 - proposer code
                row["test"][n] = {"error": f"{type(e).__name__}: {e}"}
                continue
            row["test"][n] = pe.evaluate(train, data, tuple(_code(x, xt)), tuple(_code(b, bt)))
        out.append(row)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["prompt", "eval", "report"])
    ap.add_argument("--dom", required=True, choices=list(DOMS))
    ap.add_argument("--op", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--disguise", action="store_true", help="prompt, round 1 only: neutral names")
    a = ap.parse_args(argv)
    run = Path(a.dir)
    rd = run / f"r{a.round}"
    if a.cmd == "prompt":
        if a.disguise and not is_disguised(run):
            if a.dom not in DISGUISE:
                ap.error(f"no neutral names for {a.dom}")
            if any(run.glob("r*/answer_*.json")):
                ap.error(f"{run} already has answers with the original names")
            run.mkdir(parents=True, exist_ok=True)
            (run / "disguised").touch()
        rd.mkdir(parents=True, exist_ok=True)
        f = rd / f"prompt_{a.op}.txt"
        f.write_text(prompt_text(a.dom, a.op, run, a.k))
        print(f)
    elif a.cmd == "eval":
        data = pf.load(a.dom, a.op, DOMS[a.dom].sets["train"])
        cands = json.loads((rd / f"answer_{a.op}.json").read_text())["candidates"]
        res = [score(data, c, is_disguised(run)) for c in cands]
        (rd / f"scores_{a.op}.json").write_text(json.dumps(res, indent=1))
        for i, r in enumerate(res):
            print(i, {k: v for k, v in r.items() if k != "examples"})
    else:
        rows = report(a.dom, a.op, run)
        (run / f"report_{a.op}.json").write_text(json.dumps(rows, indent=1))
        for r in rows:
            print(json.dumps(r))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
