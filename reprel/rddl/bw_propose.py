"""Stage 2 for RDDL Box World: an LLM proposes map-free state and action features as code.

Same loop and rules as ``taxi_propose`` (Generate): fixed-size features that name no cell,
layout or map; ROW/COL are the declared grid embedding; the agent sees an egocentric radius-2
window; no distance features and no search (Nick, Dec 21). Candidates are scored with
``taxi_v1_propose.score`` on every row of the training set against exact Q*; selection is the
Dec 14 rule (0 unsafe, mean Q* deviation <= 0.05, fewest abstract states).

    uv run python -m reprel.rddl.bw_propose prompt --op pick_key --dir DIR --round 1
    # the proposer writes DIR/r1/answer_pick_key.json  {"candidates": [...]}
    uv run python -m reprel.rddl.bw_propose eval --op pick_key --dir DIR --round 1
    uv run python -m reprel.rddl.bw_propose select --op pick_key --dir DIR

A feature is {"name", "code": "def f(s, P):"} (state) or {"name", "code": "def g(s, P, a):"}
(action); ``P`` is the operator's parameter: the key K of pick_key(K), the lock L of unlock(L).
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
from pathlib import Path

from reprel.core.atoms import Atom
from reprel.core.state import State
from reprel.domains.boxworld import AGENT
from reprel.domains.boxworld_planning import BOXWORLD_OPERATORS

from . import taxi_propose as new
from . import taxi_v1_propose as tp
from .boxworld import INSTANCE_DIR
from .bw_exact import OUT
from .taxi_exact import SUFFIX, TERMINAL_REWARD

SET = "train" + SUFFIX
# Nick, Dec 22: "features should not solve problem"
RULE = ("Features must not compute the optimal move or plan: no search, no repeating a route check "
        "from neighbouring cells, no loops that simulate moves. One fixed check from the agent's "
        "own cell is allowed.")
WINDOW = 2
_COORDS: dict[str, tuple[int, int]] = {}
_NF = re.compile(r"\b(ROW|COL)\((\w+)\)\s*=\s*(-?\d+)")

VIEW = """s = {
  "size": (rows, cols),                    # grid size
  "agent": (r, c),                         # agent's cell
  "owned": colour or None,                 # colour of the key the agent holds
  "keys":  {k: {"at": (r, c) or None,      # None once collected
                "locked": bool,            # still inside a closed box
                "own": bool, "colour": c, "gem": bool}},
  "locks": {l: {"at": (r, c) or None,      # None once opened
                "open": bool, "colour": c,
                "holds": k}},              # the key (or gem) inside this lock's box
  "window": {(dr, dc): tag},               # egocentric 5x5 patch, |dr|, |dc| <= 2; tag is
       # "off" (outside the grid), "empty", "key" (free key), "gem", "locked_key",
       # "lock_match" (lock the owned key opens) or "lock_other"
}
a = {"name": "move", "to": (r, c)}         # an adjacent cell (moving onto a locked key or a
                                           # lock the owned key does not open is a bump)"""


def coords() -> dict[str, tuple[int, int]]:
    """loc -> (ROW, COL) from the Box World instances' non-fluents (not the object names)."""
    if not _COORDS:
        rc: dict[str, dict[str, int]] = {}
        for f in sorted(INSTANCE_DIR.glob("*.rddl")):
            for kind, loc, v in _NF.findall(f.read_text()):
                if rc.setdefault(loc, {}).setdefault(kind, int(v)) != int(v):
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
    colour = {a.args[0]: a.args[1] for a in state.atoms_with("color")}
    holds = {a.args[0]: a.args[1] for a in state.atoms_with("inside")}
    keys = {k: {"at": None, "locked": state.holds(Atom("locked", (k,))),
                "own": state.holds(Atom("own", (k,))), "colour": colour.get(k),
                "gem": k == "gem"} for k in state.objects_of_type("key")}
    locks = {lk: {"at": None, "open": state.holds(Atom("open", (lk,))), "colour": colour.get(lk),
                  "holds": holds.get(lk)} for lk in state.objects_of_type("lock")}
    agent = None
    for a in state.atoms_with("at"):
        o, c = a.args[0], cell(a.args[1])
        if o == AGENT:
            agent = c
        elif o in keys:
            keys[o]["at"] = c
        elif o in locks:
            locks[o]["at"] = c
    owned = next((k["colour"] for k in keys.values() if k["own"]), None)
    at = {}
    for k, x in keys.items():
        if x["at"] is not None:
            at[x["at"]] = "gem" if x["gem"] else "locked_key" if x["locked"] else "key"
    for lk, x in locks.items():
        if x["at"] is not None:
            at[x["at"]] = "lock_match" if owned is not None and x["colour"] == owned \
                else "lock_other"
    window = {}
    for dr in range(-WINDOW, WINDOW + 1):
        for dc in range(-WINDOW, WINDOW + 1):
            r, c = agent[0] + dr, agent[1] + dc
            window[(dr, dc)] = "off" if not (0 <= r < h and 0 <= c < w) else at.get((r, c), "empty")
    # "free" is only for taxi_propose's failure examples; code_view hides it from proposer code
    return {"size": (h, w), "agent": agent, "owned": owned, "keys": keys, "locks": locks,
            "window": window, "free": set(locs)}


def action_view(action: str) -> dict:
    a = Atom.parse(action)
    return {"name": a.pred, "to": cell(a.args[0])}


def load_rows(op: str) -> tuple[list[tuple], dict]:
    """Rows (state, P, action, grounding) of op on the training set (no action is pruned)."""
    with open(OUT / "models" / SET / "model.pkl", "rb") as f:
        saved = pickle.load(f)
    model, qs = saved["model"], saved["q"]
    rows = []
    for key, oq in qs.items():
        if not key.startswith(op + "("):
            continue
        p = key[key.index("(") + 1:-1]
        for i in oq.states:
            for a, _j, _r, _d in model.moves[i]:
                rows.append((i, p, a, key))
    return rows, {"model": model, "q": qs}


def _example(op, x, phis, mem, by_b, rows, b_of, qs, views):  # noqa: ANN001, ANN202
    """Two member states of abstract state x with no optimal abstract action in common
    (taxi_propose._example with Box World's state fields)."""
    opt: dict[tuple, set] = {}
    ground_opt: dict[tuple, list] = {}
    for _b, ks in by_b.items():
        for k in ks:
            i, p, a, key = rows[k]
            q = qs[key].q[i]
            if q[a] >= max(q.values()) - 1e-6:
                opt.setdefault((key, i), set()).add(b_of[k])
                ground_opt.setdefault((key, i), []).append(a)
    ms = sorted(mem)
    pair = next(((u, v) for n, u in enumerate(ms) for v in ms[n + 1:]
                 if not (opt.get(u, set()) & opt.get(v, set()))), (ms[0], ms[-1]))
    out = []
    for key, i in pair:
        v = views[i]
        out.append({"P": key[key.index("(") + 1:-1], "agent": v["agent"], "owned": v["owned"],
                    "keys": v["keys"], "locks": v["locks"],
                    "optimal": ground_opt.get((key, i), [])})
    return {"phi": dict(zip([n for n, _ in phis], x)), "states": out}


class _boxworld_view:
    """Run taxi_propose.score with Box World's view, action view and failure examples."""

    def __enter__(self) -> None:
        self.saved = (tp.view, tp.action_view, tp._example)
        tp.view, tp.action_view, tp._example = view, action_view, _example

    def __exit__(self, *exc: object) -> None:
        tp.view, tp.action_view, tp._example = self.saved


def score(op: str, cand: dict, rows: list[tuple], data: dict) -> dict:
    with _boxworld_view():
        out = tp.score(op, cand, rows, data)
        if "error" not in out:
            fs = [tp.compile_fn(f["code"]) for f in cand.get("phi", [])]
            gs = [tp.compile_fn(f["code"]) for f in cand.get("psi", [])]
            views = {i: view(data["model"].states[i]) for i, *_ in rows}
            acts = {a: action_view(a) for _, _, a, _ in rows}
            out["uncovered_share"] = new.uncovered_share(
                rows, data["q"], [tuple(f(views[i], p) for f in fs) for i, p, *_ in rows],
                [(acts[a]["name"], *(g(views[i], p, acts[a]) for g in gs))
                 for i, p, a, _ in rows])
    return out


def baseline(op: str) -> dict:
    st = json.loads((OUT / "models" / SET / "stages.json").read_text())["operators"][op]["stages"]
    return st["prune+refine"]


def prompt_text(op: str, run: Path, rnd: int, k: int, code_feedback: bool = False,
                rule: bool = False, plain: bool = False) -> str:
    spec = next(s for s in BOXWORLD_OPERATORS if s.name == op)
    base = baseline(op)
    goal = ("collect key K (or the gem when K is the gem)" if op == "pick_key"
            else "open lock L with the key of its colour")
    lines = [
        f"You design a compact abstraction for one subtask of a grid Box World domain: "
        f"{op}({'K' if op == 'pick_key' else 'L'}), {goal}.",
        "Box World: a chain of boxes [content | lock] on an open grid. The free key opens lock 1, "
        "whose box holds key 2, ... and the last box holds the gem. Moving onto a free key "
        "collects it (replacing any owned key); moving onto a lock whose colour matches the owned "
        "key opens it; moving onto a locked key or a non-matching lock is a bump (no move). "
        "Moves off the grid do not exist.",
        f"Precondition: {', '.join(map(str, spec.preconditions))}. "
        f"Termination: {', '.join(map(str, spec.termination))}.",
        f"Reward per step -0.1, bump -0.2 extra; +{TERMINAL_REWARD:g} when the subtask "
        f"terminates, -{TERMINAL_REWARD:g} if its precondition is lost; discount 0.99.",
        "Actions available to the learner: move to one of the up to 4 adjacent cells.",
        "",
        "Training data: 4 layouts of 6x6 with 2 boxes. Test: other 6x6 layouts, 8x8 grids and "
        "3 boxes. So features must NOT name cells, objects other than the parameter, colours or "
        "layouts, and must have a fixed number of values whatever the grid size or the number "
        "of boxes.",
        f"Current abstraction (exact but layout-specific): state = {base['phi']}, "
        f"{base['abstract_states']} abstract states; action = name + direction of the move.",
        "",
        "State view given to your code (P is the operator's parameter):",
        VIEW,
        "",
        "Write state features f(s, P) and action features g(s, P, a). The abstract state is the "
        "tuple of state features; the abstract action is (a['name'],) + the tuple of action "
        "features. Rules: no search or path planning (no BFS, no shortest paths, no distance "
        "maps, no loops over cells to find routes); only the given builtins (abs, min, max, "
        "len, sum, sorted, set, tuple, range, any, all, ...); no imports; small hashable "
        "return values." + (f" {RULE}" if rule else ""),
        "Goal: in every abstract state some abstract action must be optimal for all states in "
        "it (checked against exact Q*), with as few abstract states as possible.",
        "",
        f'Answer with JSON only: {{"candidates": [ ... {k} candidates ... ]}}, each '
        '{"phi": [{"name": ..., "code": "def f(s, P):\\n    ..."}], '
        '"psi": [{"name": ..., "code": "def g(s, P, a):\\n    ..."}]}.',
    ]
    hist = new.history(run, op, new.plain_rank if plain else tp.rank_key)
    if hist:
        lines += ["", "Earlier candidates, best first (unsafe = abstract states with no action "
                  "optimal for all members):"]
        for h in hist[:8]:
            r = h["result"]
            if "error" in r:
                lines.append(f"- r{h['round']}c{h['index']}: ERROR {r['error']}")
                continue
            lines.append(
                f"- r{h['round']}c{h['index']}: state {[f['name'] for f in h['cand'].get('phi', [])]}, "
                f"action {[f['name'] for f in h['cand'].get('psi', [])]}: "
                f"{r['abstract_states']} states, unsafe {r['unsafe']} ({r['unsafe_share']:.0%}), "
                f"{new._left(r) if plain else ''}"
                f"max loss {r['max_loss']:.3g}, mean dev {r['mean_dev']:.3g}")
        if code_feedback:
            lines += ["", "Code of the 3 best candidates so far (build on them; keep what works, "
                      "fix what merges states with different optimal moves):"]
            for h in hist[:3]:
                lines.append(f"- r{h['round']}c{h['index']}:")
                lines.append(json.dumps({"phi": h["cand"].get("phi", []),
                                         "psi": h["cand"].get("psi", [])}, indent=1))
        top = next((h for h in hist if "error" not in h["result"] and h["result"]["unsafe"]), None)
        if top:
            lines += ["", "Failures of the best unsafe candidate (two states merged by its state "
                      "features, with their optimal actions):"]
            for ex in top["result"]["examples"]:
                lines.append(json.dumps(ex, default=list))
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["prompt", "eval", "select"])
    ap.add_argument("--op", default="pick_key", choices=["pick_key", "unlock"])
    ap.add_argument("--dir", required=True)
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--code-feedback", action="store_true",
                    help="also show the code of the 3 best candidates (rounds 6+, Dec 21)")
    ap.add_argument("--rule", action="store_true", help="state RULE in the prompt (Dec 22)")
    ap.add_argument("--plain", action="store_true", help="rank as the other domains do")
    a = ap.parse_args(argv)
    run = Path(a.dir)
    rd = run / f"r{a.round}"
    rd.mkdir(parents=True, exist_ok=True)
    if a.cmd == "prompt":
        (rd / f"prompt_{a.op}.txt").write_text(prompt_text(a.op, run, a.round, a.k,
                                                           a.code_feedback, a.rule, a.plain))
        print(rd / f"prompt_{a.op}.txt")
    elif a.cmd == "eval":
        rows, data = load_rows(a.op)
        cands = json.loads((rd / f"answer_{a.op}.json").read_text())["candidates"]
        res = [score(a.op, c, rows, data) for c in cands]
        (rd / f"scores_{a.op}.json").write_text(json.dumps(res, indent=1, default=list))
        for i, r in enumerate(res):
            print(i, {k: v for k, v in r.items() if k != "examples"})
    else:
        hist = new.history(run, a.op, new.plain_rank if a.plain else tp.rank_key)
        best = hist[0] if hist else None
        (run / f"selected_{a.op}.json").write_text(json.dumps(best, indent=1, default=list))
        print(json.dumps({k: v for k, v in (best or {}).items() if k != "cand"}, default=list,
                         indent=1)[:2000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
