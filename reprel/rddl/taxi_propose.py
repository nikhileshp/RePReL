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
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from reprel.core.atoms import Atom
from reprel.core.state import State
from reprel.domains.taxi import TAXI
from reprel.domains.taxi_planning import TAXI_OPERATORS

from .taxi_exact import OUT, TERMINAL_REWARD
from .taxi_exact import four_wall_layouts as _register

DEV_MAX = 0.05
EPS_A_STAR = 0.4  # Generate passes if every abstract state is 0.4-a*-irrelevant (Dec 21: 0.2 picks a 153-state candidate that transfers worse)
WINDOW = 2  # maps come from M_2: blocks of wall cells (8-connected) have at most 2 cells
SET = "four_walls_2p"
ACTIONS_KEPT = {  # after pruning never-optimal abstract actions (stages.json, prune+refine)
    "pickup": lambda a, p: a.pred == "move" or (a.pred == "pickup" and a.args[0] == p),
    "drop": lambda a, p: a.pred == "move" or (a.pred == "drop" and a.args[0] == p),
}
SAFE_BUILTINS = {n: __builtins__[n] if isinstance(__builtins__, dict) else getattr(__builtins__, n)
                 for n in ("abs", "min", "max", "len", "sum", "sorted", "set", "frozenset",
                           "tuple", "list", "dict", "range", "any", "all", "int", "bool",
                           "str", "zip", "enumerate", "round", "None", "True", "False")
                 if n not in ("None", "True", "False")}

VIEW = """s = {
  "size": (rows, cols),                      # grid size
  "taxi": (r, c),                            # taxi's cell
  "window": {(dr, dc): bool},                # egocentric 5x5 patch, |dr|, |dc| <= WINDOW:
                                             # True = free cell at taxi + (dr, dc)
  "passengers": {p: {"at": (r, c) or None,   # None while in the taxi
                     "dest": (r, c),
                     "in_taxi": bool,
                     "delivered": bool}},
}
a = {"name": "move", "to": (r, c)}           # an adjacent free cell
  | {"name": "pickup", "passenger": p} | {"name": "drop", "passenger": p}"""


_COORDS: dict[str, tuple[int, int]] = {}


def cell(name: str) -> tuple[int, int]:
    """(ROW(l), COL(l)) from the RDDL instances' non-fluents (not from the object's name)."""
    if name not in _COORDS:
        _COORDS.update(instance_coords())
    return _COORDS[name]


def instance_coords() -> dict[str, tuple[int, int]]:
    import re

    from .taxi import INSTANCE_DIR

    rows: dict[str, int] = {}
    cols: dict[str, int] = {}
    out: dict[str, tuple[int, int]] = {}
    for f in sorted(INSTANCE_DIR.glob("*.rddl")):
        text = f.read_text()
        r = {m[1]: int(m[2]) for m in re.finditer(r"ROW\((\w+)\)\s*=\s*(-?\d+)", text)}
        c = {m[1]: int(m[2]) for m in re.finditer(r"COL\((\w+)\)\s*=\s*(-?\d+)", text)}
        for loc in r:
            rc = (r[loc], c[loc])
            if out.setdefault(loc, rc) != rc:
                raise ValueError(f"{loc} has different ROW/COL in {f.name}")
    return out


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
    free = set(locs)
    window = {(dr, dc): (taxi[0] + dr, taxi[1] + dc) in free
              for dr in range(-WINDOW, WINDOW + 1) for dc in range(-WINDOW, WINDOW + 1)}
    return {"size": (h, w), "taxi": taxi, "free": free, "window": window, "passengers": ps}


def code_view(v: dict) -> dict:
    """What proposer code sees: the view without the global free-cell set."""
    return {k: x for k, x in v.items() if k != "free"}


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
    with open(OUT / SET / "model.pkl", "rb") as f:
        saved = pickle.load(f)
    model, qs = saved["model"], saved["q"]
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


def score(op: str, cand: dict, rows: list[tuple], data: dict, full_view: bool = False) -> dict:
    """full_view (or cand["view"] == "full"): code also sees the global free-cell set, as in the
    candidates written before the radius-2 window view."""
    model, qs = data["model"], data["q"]
    cview = (lambda v: v) if full_view or cand.get("view") == "full" else code_view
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
            cv = cview(v)
            x_of.append(tuple(f(cv, p) for _, f in phis))
            av = action_view(a)
            b_of.append((av["name"],) + tuple(g(cv, p, av) for _, g in psis))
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
    # epsilon-a*-irrelevance (Nick, Dec 21): per abstract state, the best abstract action b
    # available in every member, scored by max(loss of b, spread of Q*(., b) over members);
    # Q*(s, b) = best ground action under b in s. eps_a_star = max over abstract states.
    eps_x = []
    for x, by_b in acts.items():
        best = None
        for b, ks in by_b.items():
            if {(rows[k][3], rows[k][0]) for k in ks} != members[x]:
                continue
            qb: dict[tuple, float] = {}
            loss = 0.0
            for k in ks:
                q = qs[rows[k][3]].q[rows[k][0]]
                m = (rows[k][3], rows[k][0])
                qb[m] = max(qb.get(m, -float("inf")), q[rows[k][2]])
                loss = max(loss, max(q.values()) - q[rows[k][2]])
            e = max(loss, max(qb.values()) - min(qb.values()))
            best = e if best is None else min(best, e)
        eps_x.append(best if best is not None else float("inf"))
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
        "max_loss": max(losses) if losses else 0.0,
        "mean_dev": statistics.fmean(per_state.values()), "examples": examples,
        "eps_a_star": max(eps_x), "mean_eps_a_star": statistics.fmean(eps_x),
        "a_star_states": sum(e <= 1e-6 for e in eps_x),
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
    st = json.loads((OUT / SET / "stages.json").read_text())["operators"][op]["stages"]
    return st["prune+refine"]


def prompt_text(op: str, run: Path, rnd: int, k: int) -> str:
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
        "maps, other walls, more passengers, all from the same map class: every block of "
        f"wall cells (8-connected) has at most {WINDOW} cells. So features must NOT name cells, "
        "passengers or maps, and must have a fixed number of values whatever the map size or "
        "the number of passengers.",
        f"Current abstraction (exact but map-specific): state = {base['phi']}, "
        f"{base['abstract_states']} abstract states; action = name + direction of the move.",
        "",
        "State view given to your code:",
        VIEW,
        "",
        "Write state features f(s, P) and action features g(s, P, a). The abstract state is the "
        "tuple of state features; the abstract action is (a['name'],) + the tuple of action "
        "features. Rules: no search or path planning (no BFS, no shortest paths, no loops "
        "over cells to find routes). Walls are visible only through s['window'], the "
        f"egocentric patch of radius {WINDOW} around the taxi; only "
        "the given builtins (abs, min, max, len, sum, "
        "sorted, set, tuple, range, any, all, ...); no imports; small hashable return values.",
        "Goal: in every abstract state some abstract action must be optimal for all states "
        "in it (checked against exact Q*), with as few abstract states as possible.",
        "",
        f'Answer with JSON only: {{"candidates": [ ... {k} candidates ... ]}}, each '
        '{"phi": [{"name": ..., "code": "def f(s, P):\\n    ..."}], '
        '"psi": [{"name": ..., "code": "def g(s, P, a):\\n    ..."}]}.',
    ]
    hist = history(run, op)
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
                f"({r['unsafe_share']:.0%}), max loss {r['max_loss']:.3g}, mean dev "
                f"{r['mean_dev']:.3g}")
        top = next((h for h in hist if "error" not in h["result"] and h["result"]["unsafe"]), None)
        if top:
            lines += ["", "Failures of the best unsafe candidate (two states merged by its "
                      "state features, with their optimal actions):"]
            for ex in top["result"]["examples"]:
                lines.append(json.dumps(ex, default=list))
    return "\n".join(lines) + "\n"


def history(run: Path, op: str) -> list[dict]:
    out = []
    for f in sorted(run.glob(f"r*/scores_{op}.json")):
        rnd = int(f.parent.name[1:])
        ans = json.loads((f.parent / f"answer_{op}.json").read_text())["candidates"]
        for i, r in enumerate(json.loads(f.read_text())):
            out.append({"round": rnd, "index": i, "cand": ans[i], "result": r})
    return sorted(out, key=rank_key)


def rank_key(h: dict) -> tuple:
    r = h["result"]
    if "error" in r:
        return (3, 0, 0, 0)
    if "eps_a_star" in r:  # Nick, Dec 21: Generate is tested by epsilon-a*-irrelevance
        test = r["eps_a_star"] <= EPS_A_STAR
        return (0 if test else 2, r["abstract_states"] if test else r["eps_a_star"],
                r["abstract_actions"], r["eps_a_star"])
    test = r["unsafe"] == 0
    return (0 if test and r["mean_dev"] <= DEV_MAX else 1 if test else 2,
            r["abstract_states"] if test else r["unsafe_share"], r["abstract_actions"],
            r["mean_dev"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["prompt", "eval", "select"])
    ap.add_argument("--op", default="pickup", choices=["pickup", "drop"])
    ap.add_argument("--dir", required=True)
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--full-view", action="store_true",
                    help="score old candidates that read the global free-cell set")
    a = ap.parse_args(argv)
    run = Path(a.dir)
    rd = run / f"r{a.round}"
    rd.mkdir(parents=True, exist_ok=True)
    if a.cmd == "prompt":
        (rd / f"prompt_{a.op}.txt").write_text(prompt_text(a.op, run, a.round, a.k))
        print(rd / f"prompt_{a.op}.txt")
    elif a.cmd == "eval":
        rows, data = load_rows(a.op)
        cands = json.loads((rd / f"answer_{a.op}.json").read_text())["candidates"]
        res = [score(a.op, c, rows, data, a.full_view) for c in cands]
        (rd / f"scores_{a.op}.json").write_text(json.dumps(res, indent=1, default=list))
        for i, r in enumerate(res):
            print(i, {k: v for k, v in r.items() if k != "examples"})
    else:
        hist = history(run, a.op)
        best = hist[0] if hist else None
        (run / f"selected_{a.op}.json").write_text(json.dumps(best, indent=1, default=list))
        print(json.dumps({k: v for k, v in (best or {}).items() if k != "cand"}, default=list,
                         indent=1)[:2000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
