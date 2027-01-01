"""Stage 2 for RDDL Taxi: an LLM proposes map-free state and action features as code.

The refined (phi, psi) after pruning uses absolute cells and the whole wall map. The proposer is
asked for fixed-size features that name no cell, passenger or map, and each candidate is scored
on every row of the instance set against exact Q*.

    # 1. prompt for round r (feedback from earlier rounds in DIR)
    uv run python -m reprel.rddl.taxi_propose prompt --op pickup --dir DIR --round 1
    # 2. the proposer writes DIR/r1/answer.json  {"candidates": [{"phi": [...], "psi": [...]}]}
    # 3. score every candidate
    uv run python -m reprel.rddl.taxi_propose eval --op pickup --dir DIR --round 1
    # 4. best candidate over all rounds (selection rule below)
    uv run python -m reprel.rddl.taxi_propose select --op pickup --dir DIR

A feature is {"name": str, "code": "def f(s, P):\n ..."} (state) or
{"name": str, "code": "def g(s, P, a):\n ..."} (action). ``s`` is a plain dict (see VIEW),
``P`` the operator's passenger, ``a`` = {"name": "move", "to": (r, c)} or
{"name": "pickup"|"drop", "passenger": p}. Code runs with a small set of builtins and no
imports; it must return a hashable value.

Selection (Nick, Dec 14): pass the Test (no unsafe abstract state vs exact Q*), then mean Q*
deviation <= DEV_MAX, then fewest abstract states, then fewest abstract actions.
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import statistics
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from reprel.core.atoms import Atom
from reprel.core.state import State
from reprel.domains.taxi import TAXI
from reprel.domains.taxi_planning import TAXI_OPERATORS

from .taxi import INSTANCE_DIR
from .taxi_exact import OUT, SUFFIX, TERMINAL_REWARD, task_q
from .taxi_exact import four_wall_layouts as _register

DEV_MAX = 0.05
# Nick, Dec 22: "features should not solve problem"
RULE = ("Features must not compute the optimal move or plan: no search, no repeating a route check "
        "from neighbouring cells, no loops that simulate moves. One fixed check from the taxi's "
        "own cell is allowed.")
SET = "four_walls_2p" + SUFFIX
ACTIONS_KEPT = {  # after pruning never-optimal abstract actions (stages.json, prune+refine)
    "pickup": lambda a, p: a.pred == "move" or (a.pred == "pickup" and a.args[0] == p),
    "drop": lambda a, p: a.pred == "move" or (a.pred == "drop" and a.args[0] == p),
    "task": lambda a, p: True,
}
SAFE_BUILTINS = {n: __builtins__[n] if isinstance(__builtins__, dict) else getattr(__builtins__, n)
                 for n in ("abs", "min", "max", "len", "sum", "sorted", "set", "frozenset",
                           "tuple", "list", "dict", "range", "any", "all", "int", "bool",
                           "str", "zip", "enumerate", "round", "None", "True", "False")
                 if n not in ("None", "True", "False")}

VIEW = """s = {
  # (r, c) = (ROW(l), COL(l)): the grid embedding declared as RDDL non-fluents
  "size": (rows, cols),                      # grid size
  "taxi": (r, c),                            # taxi's cell
  "free": set of (r, c),                     # cells the taxi can be on (others are walls)
  "passengers": {p: {"at": (r, c) or None,   # None while in the taxi
                     "dest": (r, c),
                     "in_taxi": bool,
                     "delivered": bool}},
}
a = {"name": "move", "to": (r, c)}           # an adjacent free cell
  | {"name": "pickup", "passenger": p} | {"name": "drop", "passenger": p}"""


_COORDS: dict[str, tuple[int, int]] = {}
_NF = re.compile(r"\b(ROW|COL)\((\w+)\)\s*=\s*(-?\d+)")


def coords() -> dict[str, tuple[int, int]]:
    """loc object -> (ROW, COL), read from the RDDL instances' non-fluents (the declared grid
    embedding). Object names are never parsed."""
    if not _COORDS:
        rc: dict[str, dict[str, int]] = defaultdict(dict)
        for f in sorted(INSTANCE_DIR.glob("*.rddl")):
            for kind, loc, v in _NF.findall(f.read_text()):
                if rc[loc].setdefault(kind, int(v)) != int(v):
                    raise ValueError(f"{loc}: {kind} differs between instances ({f.name})")
        _COORDS.update({loc: (d["ROW"], d["COL"]) for loc, d in rc.items()})
    return _COORDS


def cell(name: str) -> tuple[int, int]:
    try:
        return coords()[name]
    except KeyError:
        raise KeyError(f"{name}: no ROW/COL non-fluent in {INSTANCE_DIR}") from None


def view(state: State) -> dict:
    locs = [cell(o.name) for o in state.objects if o.type == "location"]
    h = max(r for r, _ in locs) + 1
    w = max(c for _, c in locs) + 1
    ps: dict[str, dict] = {}
    for p in state.objects_of_type("passenger"):
        ps[p] = {"at": None, "dest": None, "in_taxi": state.holds(Atom("in", (p, TAXI))),
                 "delivered": state.holds(Atom("delivered", (p,)))}
    taxi = None
    for a in state.atoms_with("at"):
        if a.args[0] == TAXI:
            taxi = cell(a.args[1])
        else:
            ps[a.args[0]]["at"] = cell(a.args[1])
    for a in state.atoms_with("dest"):
        ps[a.args[0]]["dest"] = cell(a.args[1])
    return {"size": (h, w), "taxi": taxi, "free": set(locs), "passengers": ps}


def action_view(action: str) -> dict:
    a = Atom.parse(action)
    if a.pred == "move":
        return {"name": "move", "to": cell(a.args[0])}
    return {"name": a.pred, "passenger": a.args[0]}


def compile_fn(code: str):  # noqa: ANN201
    env: dict[str, Any] = {"__builtins__": SAFE_BUILTINS}
    exec(code, env)  # noqa: S102 - proposer code, restricted builtins, read before use
    fns = [v for k, v in env.items() if callable(v) and k != "__builtins__"]
    if len(fns) != 1:
        raise ValueError("code must define exactly one function")
    return fns[0]


# ------------------------------------------------------------------ data
def load_rows(op: str) -> tuple[list[tuple], dict]:
    """Rows (state index, P, action) of op after pruning, and the exact Q* per grounding."""
    _register(3)
    with open(OUT / "models" / SET / "model.pkl", "rb") as f:
        saved = pickle.load(f)
    model, qs = saved["model"], saved["q"]
    if op == "task":
        qs = task_q(OUT / "models" / SET, model)
    keep = ACTIONS_KEPT[op]
    rows = []
    for key, oq in qs.items():
        if not key.startswith(op + "("):
            continue
        p = key[key.index("(") + 1:-1]
        for i in oq.states:
            for a, _j, _r, _d in model.moves[i]:
                if keep(Atom.parse(a), p):
                    rows.append((i, p, a, key))
    return rows, {"model": model, "q": qs}


def uncovered_share(rows: list[tuple], qs: dict, x_of: list, b_of: list) -> float:
    """Share of the (state, grounding) members outside the largest group of their abstract state
    with one optimal abstract action (all its ground actions optimal): planning_features.failing."""
    ok: dict[tuple, bool] = {}
    x_m = {}
    for (i, _p, a, key), x, b in zip(rows, x_of, b_of, strict=True):
        q = qs[key].q[i]
        x_m[key, i] = x
        ok[key, i, b] = ok.get((key, i, b), True) and q[a] >= max(q.values()) - 1e-6
    best = Counter()
    for (x, _b), n in Counter((x_m[k, i], b) for (k, i, b), good in ok.items() if good).items():
        best[x] = max(best[x], n)
    return 1 - sum(best.values()) / len(x_m)


def score(op: str, cand: dict, rows: list[tuple], data: dict) -> dict:
    model, qs = data["model"], data["q"]
    try:
        phis = [(f["name"], compile_fn(f["code"])) for f in cand.get("phi", [])]
        psis = [(f["name"], compile_fn(f["code"])) for f in cand.get("psi", [])]
    except Exception as e:  # noqa: BLE001
        return {"error": f"compile: {e}"}
    views: dict[int, dict] = {}
    x_of, b_of = [], []
    try:
        for i, p, a, _ in rows:
            v = views.setdefault(i, view(model.states[i]))
            x_of.append(tuple(f(v, p) for _, f in phis))
            av = action_view(a)
            b_of.append((av["name"],) + tuple(g(v, p, av) for _, g in psis))
            hash(x_of[-1]), hash(b_of[-1])
    except Exception as e:  # noqa: BLE001
        return {"error": f"runtime: {type(e).__name__}: {e}"}
    members: dict[tuple, set] = defaultdict(set)
    acts: dict[tuple, dict[tuple, list[int]]] = defaultdict(lambda: defaultdict(list))
    for k, (i, p, _a, key) in enumerate(rows):
        members[x_of[k]].add((key, i))
        acts[x_of[k]][b_of[k]].append(k)
    unsafe, losses, examples = 0, [], []
    for x, by_b in acts.items():
        best = None
        for b, ks in by_b.items():
            if {(rows[k][3], rows[k][0]) for k in ks} != members[x]:
                continue
            loss = max(max(qs[rows[k][3]].q[rows[k][0]].values())
                       - qs[rows[k][3]].q[rows[k][0]][rows[k][2]] for k in ks)
            best = loss if best is None else min(best, loss)
        if best is None or best > 1e-6:
            unsafe += 1
            losses.append(best if best is not None else float("inf"))
            if len(examples) < 3:
                examples.append(_example(op, x, phis, members[x], acts[x], rows, b_of, qs,
                                         views))
    # mean Q* deviation (Dec 14 rule): per state, max over actions of |Q*(s,a) - mean of (x,b)|
    group_q: dict[tuple, list[float]] = defaultdict(list)
    for k, (i, _p, a, key) in enumerate(rows):
        group_q[(x_of[k], b_of[k])].append(qs[key].q[i][a])
    mean = {g: statistics.fmean(v) for g, v in group_q.items()}
    per_state: dict[tuple, float] = defaultdict(float)
    for k, (i, _p, a, key) in enumerate(rows):
        d = abs(qs[key].q[i][a] - mean[(x_of[k], b_of[k])])
        per_state[(key, i)] = max(per_state[(key, i)], d)
    return {
        "abstract_states": len(members), "abstract_actions": len({b for b in b_of}),
        "unsafe": unsafe, "unsafe_share": unsafe / max(len(members), 1),
        "uncovered_share": uncovered_share(rows, qs, x_of, b_of),
        "max_loss": max(losses) if losses else 0.0,
        "mean_dev": statistics.fmean(per_state.values()), "examples": examples,
    }


def _example(op, x, phis, mem, by_b, rows, b_of, qs, views):  # noqa: ANN001, ANN202
    """Two member states of abstract state x with no optimal abstract action in common."""
    opt: dict[tuple, set] = defaultdict(set)
    ground_opt: dict[tuple, list] = defaultdict(list)
    for _b, ks in by_b.items():
        for k in ks:
            i, p, a, key = rows[k]
            q = qs[key].q[i]
            if q[a] >= max(q.values()) - 1e-6:
                opt[(key, i)].add(b_of[k])
                ground_opt[(key, i)].append(a)
    ms = sorted(mem)
    pair = next(((u, v) for n, u in enumerate(ms) for v in ms[n + 1:]
                 if not (opt[u] & opt[v])), (ms[0], ms[-1]))
    out = []
    for key, i in pair:
        v = views[i]
        walls = sorted({(r, c) for r in range(v["size"][0]) for c in range(v["size"][1])}
                       - v["free"])
        out.append({"P": key[key.index("(") + 1:-1], "taxi": v["taxi"],
                    "passengers": v["passengers"], "walls": walls,
                    "optimal": ground_opt[(key, i)]})
    return {"phi": dict(zip([n for n, _ in phis], x)), "states": out}


# ------------------------------------------------------------------ prompt
def baseline(op: str) -> dict:
    st = json.loads((OUT / "models" / SET / "stages.json").read_text())["operators"][op]["stages"]
    return st["prune+refine"]


def prompt_text(op: str, run: Path, rnd: int, k: int, rule: bool = False) -> str:
    spec = next(s for s in TAXI_OPERATORS if s.name == op)
    base = baseline(op)
    goal = ("pick up passenger P (it boards the taxi)" if op == "pickup"
            else "drop passenger P at its destination")
    kept = "move(to an adjacent free cell), pickup(P)" if op == "pickup" else \
        "move(to an adjacent free cell), drop(P)"
    lines = [
        f"You design a compact abstraction for one subtask of a grid Taxi domain: {op}(P), "
        f"{goal}.",
        f"Precondition: {', '.join(map(str, spec.preconditions))}. "
        f"Termination: {', '.join(map(str, spec.termination))}.",
        f"Reward per step -0.1; +{TERMINAL_REWARD:g} when the subtask terminates; "
        "discount 0.99.",
        f"Actions available to the learner: {kept}. Other actions were already removed "
        "(never optimal).",
        "",
        "Training data: 4 maps of 4x4 with 0 or 2 wall cells, 2 passengers. Test: larger "
        "maps, other walls, more passengers. So features must NOT name cells, passengers or "
        "maps, and must have a fixed number of values whatever the map size or the number of "
        "passengers.",
        f"Current abstraction (exact but map-specific): state = {base['phi']}, "
        f"{base['abstract_states']} abstract states; action = name + direction of the move.",
        "",
        "State view given to your code:",
        VIEW,
        "",
        "Write state features f(s, P) and action features g(s, P, a). The abstract state is the "
        "tuple of state features; the abstract action is (a['name'],) + the tuple of action "
        "features. Rules: no search or path planning (no BFS, no shortest paths, no loops "
        "over cells to find routes); only the given builtins (abs, min, max, len, sum, "
        "sorted, set, tuple, range, any, all, ...); no imports; small hashable return values."
        + (f" {RULE}" if rule else ""),
        "Goal: in every abstract state some abstract action must be optimal for all states "
        "in it (checked against exact Q*), with as few abstract states as possible.",
        "",
        f'Answer with JSON only: {{"candidates": [ ... {k} candidates ... ]}}, each '
        '{"phi": [{"name": ..., "code": "def f(s, P):\\n    ..."}], '
        '"psi": [{"name": ..., "code": "def g(s, P, a):\\n    ..."}]}.',
    ]
    hist = history(run, op, plain_rank if rule else rank_key)
    if hist:
        lines += ["", "Earlier candidates, best first (unsafe = abstract states with no "
                  "action optimal for all members):"]
        for h in hist[:8]:
            r = h["result"]
            if "error" in r:
                lines.append(f"- r{h['round']}c{h['index']}: ERROR {r['error']}")
                continue
            lines.append(
                f"- r{h['round']}c{h['index']}: state {[f['name'] for f in h['cand'].get('phi', [])]}, "
                f"action {[f['name'] for f in h['cand'].get('psi', [])]}: "
                f"{r['abstract_states']} states, unsafe {r['unsafe']} "
                f"({r['unsafe_share']:.0%}), {_left(r)}max loss {r['max_loss']:.3g}, mean dev "
                f"{r['mean_dev']:.3g}")
        top = next((h for h in hist if "error" not in h["result"] and h["result"]["unsafe"]), None)
        if top:
            lines += ["", "Failures of the best unsafe candidate (two states merged by its "
                      "state features, with their optimal actions):"]
            for ex in top["result"]["examples"]:
                lines.append(json.dumps(ex, default=list))
    return "\n".join(lines) + "\n"


def _left(r: dict) -> str:
    if "uncovered_share" not in r:
        return ""
    return f"{r['uncovered_share']:.1%} of the training states without a shared optimal action, "


def history(run: Path, op: str, key: Callable[[dict], tuple] | None = None) -> list[dict]:
    out = []
    for f in sorted(run.glob(f"r*/scores_{op}.json")):
        rnd = int(f.parent.name[1:])
        ans = json.loads((f.parent / f"answer_{op}.json").read_text())["candidates"]
        for i, r in enumerate(json.loads(f.read_text())):
            out.append({"round": rnd, "index": i, "cand": ans[i], "result": r})
    return sorted(out, key=key or rank_key)


def rank_key(h: dict) -> tuple:
    r = h["result"]
    if "error" in r:
        return (3, 0, 0, 0)
    test = r["unsafe"] == 0
    return (0 if test and r["mean_dev"] <= DEV_MAX else 1 if test else 2,
            r["abstract_states"] if test else r["unsafe_share"], r["abstract_actions"],
            r["mean_dev"])


def plain_rank(h: dict) -> tuple:
    """The rule of the other domains (``grid_propose.rank``): safe candidates by abstract states,
    then the others by the share of training states without a shared optimal action."""
    r = h["result"]
    if "error" in r:
        return (9,)
    return (0, r["abstract_states"]) if r["unsafe"] == 0 else (1, r["uncovered_share"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["prompt", "eval", "select"])
    ap.add_argument("--op", default="pickup", choices=["pickup", "drop"])
    ap.add_argument("--dir", required=True)
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--rule", action="store_true",
                    help="state RULE in the prompt and rank as the other domains do")
    a = ap.parse_args(argv)
    run = Path(a.dir)
    rd = run / f"r{a.round}"
    rd.mkdir(parents=True, exist_ok=True)
    if a.cmd == "prompt":
        (rd / f"prompt_{a.op}.txt").write_text(prompt_text(a.op, run, a.round, a.k, a.rule))
        print(rd / f"prompt_{a.op}.txt")
    elif a.cmd == "eval":
        rows, data = load_rows(a.op)
        cands = json.loads((rd / f"answer_{a.op}.json").read_text())["candidates"]
        res = [score(a.op, c, rows, data) for c in cands]
        (rd / f"scores_{a.op}.json").write_text(json.dumps(res, indent=1, default=list))
        for i, r in enumerate(res):
            print(i, {k: v for k, v in r.items() if k != "examples"})
    else:
        hist = history(run, a.op, plain_rank if a.rule else rank_key)
        best = hist[0] if hist else None
        (run / f"selected_{a.op}.json").write_text(json.dumps(best, indent=1, default=list))
        print(json.dumps({k: v for k, v in (best or {}).items() if k != "cand"}, default=list,
                         indent=1)[:2000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
