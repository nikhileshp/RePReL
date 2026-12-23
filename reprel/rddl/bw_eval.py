"""Zero-shot and few-shot transfer of Box World operator abstractions (as taxi_generalize /
taxi_fewshot, on the exact RDDL Box World models).

Training set: ``train`` (four 6x6 layouts, 2 boxes). Held-out: ``new6`` (two new 6x6 layouts),
``eight`` (8x8), ``three`` (7x7, a chain of 3 boxes). Every method is a pair (phi, psi) over
the RDDL state; all methods use the same ground actions (the 4 moves; no move is pruned in Box
World because every direction is optimal somewhere).

Zero-shot (as taxi_generalize): each abstract state x gets the abstract action b available in
all its members with the least Q* loss; on a held-out map every state of op(X) is mapped to x
and b is executed. Reported: seen, optimal, success (reaches beta_o within MAX_STEPS).
Few-shot (as taxi_fewshot): tabular Q-learning on the held-out map, warm (Q from the training
maps) or cold, success of the greedy policy after every 1,000 environment steps.

    uv run python -m reprel.rddl.bw_eval --methods none,dfoci,pddl,refined
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from reprel.core.atoms import Atom
from reprel.domains.boxworld import AGENT, GEM, cell_of

from .bw_exact import OUT, SIG, operator_instances
from .taxi_exact import GAMMA, TERMINAL_REWARD

TRAIN = "train"
TESTS = ["new6", "eight", "three"]
MAX_STEPS = 100
TOL = 1e-6
CHECKPOINTS = list(range(0, 10_001, 1000))
EVAL_STATES = 400
ALPHA, EPS = 0.1, 0.1
OPS = ("pick_key", "unlock")
SENSOR_DIRS = {"n": (-1, 0), "ne": (-1, 1), "e": (0, 1), "se": (1, 1), "s": (1, 0),
               "sw": (1, -1), "w": (0, -1), "nw": (-1, -1)}


# ------------------------------------------------------------------ data
def view(state, size: int) -> dict:  # noqa: ANN001
    """Plain dict of a Box World state: agent cell, grid size, keys, locks, owned key."""
    at = {a.args[0]: cell_of(a.args[1]) for a in state.atoms_with("at")}
    col = {a.args[0]: a.args[1] for a in state.atoms_with("color")}
    inside = {a.args[0]: a.args[1] for a in state.atoms_with("inside")}
    keys = sorted(o.name for o in state.objects if o.type == "key")
    locks = sorted(o.name for o in state.objects if o.type == "lock")
    own = next((a.args[0] for a in state.atoms_with("own")), None)
    return {
        "size": size, "agent": at[AGENT], "own": own,
        "keys": {k: {"at": at.get(k), "locked": state.holds(Atom("locked", (k,))),
                     "colour": col.get(k), "gem": k == GEM} for k in keys},
        "locks": {lk: {"at": at.get(lk), "open": state.holds(Atom("open", (lk,))),
                       "colour": col.get(lk), "holds": inside.get(lk)} for lk in locks},
    }


@dataclass
class Data:
    name: str
    model: Any
    q: dict
    beta: dict[str, np.ndarray]
    size_of: dict[int, int]
    views: dict[int, dict] = field(default_factory=dict)

    def view(self, i: int) -> dict:
        v = self.views.get(i)
        if v is None:
            v = self.views[i] = view(self.model.states[i], self.size_of[i])
        return v


def load(name: str) -> Data:
    from .bw_exact import LAYOUTS
    with open(OUT / "models" / name / "model.pkl", "rb") as f:
        saved = pickle.load(f)
    model = saved["model"]
    beta = {str(op): np.array([op.is_terminated(s, signature=SIG) for s in model.states])
            for op in operator_instances(model)}
    size_of = {i: LAYOUTS[n][1] for lo, hi, n in model.bounds for i in range(lo, hi)}
    return Data(name, model, saved["q"], beta, size_of)


def rows_of(data: Data, op: str) -> list[tuple[str, str, int, str, int]]:
    out = []
    for key, oq in data.q.items():
        if not key.startswith(op + "("):
            continue
        x = key[key.index("(") + 1:-1]
        for i in oq.states:
            for a, j, _r, _d in data.model.moves[i]:
                out.append((key, x, i, a, j))
    return out


# ------------------------------------------------------------------ methods
@dataclass
class Method:
    name: str
    phi: Callable[[Data, int, str], tuple]
    psi: Callable[[Data, int, str, str, int], tuple]
    variables: str = ""


def _move(v: dict, a: str) -> tuple:
    r, c = v["agent"]
    r2, c2 = cell_of(a[a.index("(") + 1:-1])
    return (r2 - r, c2 - c)


def _occupant(v: dict, cell: tuple, target: str) -> str:
    """D-FOCI neighbour content, by role: edge, cell, target, free key, locked key, lock, gem."""
    n = v["size"]
    if not (0 <= cell[0] < n and 0 <= cell[1] < n):
        return "wall"
    for k, kv in v["keys"].items():
        if kv["at"] == cell:
            return "target" if k == target else "gem" if kv["gem"] else (
                "locked_key" if kv["locked"] else "key")
    for lk, lv in v["locks"].items():
        if lv["at"] == cell:
            return "target" if lk == target else "lock"
    return "cell"


def _direction(v: dict, cell: tuple | None) -> str:
    if cell is None:
        return "none"
    r, c = v["agent"]
    return ("n" if cell[0] < r else "s" if cell[0] > r else "") + (
        "w" if cell[1] < c else "e" if cell[1] > c else "")


def _where(v: dict, x: str) -> tuple | None:
    return (v["keys"].get(x) or v["locks"].get(x))["at"]


def _obstacles(v: dict) -> frozenset:
    out = set()
    for kv in v["keys"].values():
        if kv["at"] is not None and kv["locked"]:
            out.add(kv["at"])
    for lv in v["locks"].values():
        if lv["at"] is not None:
            out.add(lv["at"])
    return frozenset(out)


def builtin(name: str, op: str) -> Method:
    def psi(d, i, x, a, j):  # noqa: ANN001, ANN202
        return _move(d.view(i), a)

    if name == "none":
        # atoms, not the State: bw_exact's start states lack the dir objects of the simulator's
        # states, so every start position is in the model twice
        return Method(name, lambda d, i, x: (x, d.model.states[i].atoms), lambda d, i, x, a, j: (a,),
                      "whole ground state; ground action")
    if name == "dfoci":  # Kokel et al. 2021 Table 1 (reprel/dfoci/boxworld.yaml), roles
        def phi(d, i, x):  # noqa: ANN001, ANN202
            v = d.view(i)
            r, c = v["agent"]
            nb = tuple(_occupant(v, (r + dr, c + dc), x) for dr, dc in SENSOR_DIRS.values())
            done = v["own"] == x if op == "pick_key" else v["locks"][x]["open"]
            return (nb, _direction(v, _where(v, x)), done)
        return Method(name, phi, psi, "neighbor(Dir,C) for 8 cells (C by role), direction("
                      + ("K" if op == "pick_key" else "L") + ",Dir), "
                      + ("own(K)" if op == "pick_key" else "open(L)") + "; move(Dir)")
    if name == "pddl":  # stage 0: the operator's PDDL DBN columns
        if op == "pick_key":
            def phi(d, i, x):  # noqa: ANN001, ANN202
                kv = d.view(i)["keys"][x]
                return (kv["at"], kv["locked"], d.view(i)["own"] == x)
            vars_ = "at(K,Location), locked(K), own(K)"
        else:
            def phi(d, i, x):  # noqa: ANN001, ANN202
                v = d.view(i)
                lv = v["locks"][x]
                own_col = v["keys"][v["own"]]["colour"] if v["own"] else None
                return (lv["at"], own_col == lv["colour"], lv["holds"] is not None)
            vars_ = "at(L,Location), own(Key) with color(Key)=color(L), inside(L,Key)"
        return Method(name, phi, psi, vars_ + "; move(Dir)")
    if name == "refined":  # prune+refine/instance on train (stages.json, a*-tested)
        if op == "pick_key":
            def phi(d, i, x):  # noqa: ANN001, ANN202
                v = d.view(i)
                locks = frozenset(lv["at"] for lv in v["locks"].values() if lv["at"])
                return (v["agent"], v["keys"][x]["at"], locks)
            vars_ = "at(agent,Location), at(K,Location), at(Lock,Location)"
        else:
            def phi(d, i, x):  # noqa: ANN001, ANN202
                v = d.view(i)
                return (v["agent"], v["locks"][x]["at"], v["own"] is not None)
            vars_ = "at(agent,Location), at(L,Location), own(Key)"
        return Method(name, phi, psi, vars_ + "; rel(0,NBR,at(agent,Location))")
    raise ValueError(name)


# ------------------------------------------------------------------ zero-shot
def _loss(data: Data, key: str, i: int, a: str) -> float:
    q = data.q[key].q[i]
    return max(q.values()) - q[a]


def train(m: Method, data: Data, op: str) -> tuple[dict, dict]:
    members: dict[tuple, set] = defaultdict(set)
    groups: dict[tuple, dict[tuple, list]] = defaultdict(lambda: defaultdict(list))
    for key, x, i, a, j in rows_of(data, op):
        s = m.phi(data, i, x)
        members[s].add((key, i))
        groups[s][m.psi(data, i, x, a, j)].append((key, i, a))
    table, unsafe = {}, 0
    for s, by_b in groups.items():
        best = None
        for b, ks in by_b.items():
            avail = {(k, i) for k, i, _ in ks} == members[s]
            loss = max(_loss(data, k, i, a) for k, i, a in ks)
            meanq = float(np.mean([data.q[k].q[i][a] for k, i, a in ks]))
            score = (not avail, loss, -meanq)
            if best is None or score < best[0]:
                best = (score, b)
        table[s] = best[1]
        unsafe += bool(best[0][0] or best[0][1] > TOL)
    return table, {"abstract_states": len(members), "unsafe": unsafe}


def test(m: Method, table: dict, data: Data, op: str, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    by_state: dict[tuple, list] = defaultdict(list)
    for key, x, i, a, j in rows_of(data, op):
        by_state[(key, i)].append((x, a, j))
    act: dict[tuple, tuple | None] = {}
    seen = optimal = 0
    for (key, i), acts in by_state.items():
        x = acts[0][0]
        s = m.phi(data, i, x)
        if s not in table:
            act[(key, i)] = None
            continue
        seen += 1
        fit = [(a, j) for _, a, j in acts if m.psi(data, i, x, a, j) == table[s]]
        if not fit:
            act[(key, i)] = None
            continue
        a, j = fit[rng.integers(len(fit))]
        act[(key, i)] = (a, j)
        optimal += _loss(data, key, i, a) <= TOL
    succ, memo = 0, {}
    for (key, i) in by_state:
        path, cur, ok = [], (key, i), False
        for _ in range(MAX_STEPS):
            if cur in memo:
                ok = memo[cur]
                break
            path.append(cur)
            step = act.get(cur)
            if step is None:
                break
            j = step[1]
            if data.beta[key][j]:
                ok = True
                break
            if (key, j) not in by_state:
                break
            cur = (key, j)
        for s in path:
            memo.setdefault(s, ok)
        succ += ok
    n = len(by_state)
    return {"states": n, "seen": seen / n, "optimal": optimal / n, "success": succ / n}


# ------------------------------------------------------------------ few-shot
def q_init(m: Method, data: Data, op: str) -> dict:
    acc: dict[tuple, list] = defaultdict(list)
    for key, x, i, a, j in rows_of(data, op):
        acc[(m.phi(data, i, x), m.psi(data, i, x, a, j))].append(data.q[key].q[i][a])
    return {k: float(np.mean(v)) for k, v in acc.items()}


def env_of(m: Method, data: Data, op: str) -> dict:
    rows = rows_of(data, op)
    dom = {(key, i) for key, _x, i, _a, _j in rows}
    out: dict[tuple, tuple] = {}
    for key, x, i, a, j in rows:
        if (key, i) not in out:
            out[(key, i)] = (m.phi(data, i, x), [])
        r = next(r for a2, j2, r, _d in data.model.moves[i] if a2 == a and j2 == j)
        beta = bool(data.beta[key][j])
        broken = not beta and (key, j) not in dom
        rew = r + (TERMINAL_REWARD if beta else 0.0) - (TERMINAL_REWARD if broken else 0.0)
        out[(key, i)][1].append((m.psi(data, i, x, a, j), j, rew, beta or broken))
    return out


def _greedy(Q: dict, q0: float, s, acts: list, rng=None) -> tuple:  # noqa: ANN001
    vals = [Q.get((s, b), q0) for b, *_ in acts]
    best = max(vals)
    pick = [k for k, v in enumerate(vals) if v >= best - 1e-9]
    return acts[pick[0] if rng is None else pick[rng.integers(len(pick))]]


def _success(Q: dict, q0: float, env: dict, starts: list) -> float:
    ok = 0
    for key, i in starts:
        cur = (key, i)
        for _ in range(MAX_STEPS):
            s, acts = env[cur]
            _b, j, r, term = _greedy(Q, q0, s, acts)
            if term:
                ok += r > 0
                break
            cur = (key, j)
    return ok / len(starts)


def fewshot(init: dict, env: dict, seed: int, q0: float) -> list[float]:
    rng = np.random.default_rng(seed)
    states = list(env)
    starts = [states[k] for k in rng.choice(len(states), min(EVAL_STATES, len(states)),
                                            replace=False)]
    Q = dict(init)
    curve, steps = [], 0
    for cp in CHECKPOINTS:
        while steps < cp:
            key, i = states[rng.integers(len(states))]
            cur = (key, i)
            for _ in range(MAX_STEPS):
                s, acts = env[cur]
                if rng.random() < EPS:
                    b, j, r, term = acts[rng.integers(len(acts))]
                else:
                    b, j, r, term = _greedy(Q, q0, s, acts, rng)
                target = r
                if not term:
                    s2, acts2 = env[(key, j)]
                    target += GAMMA * max(Q.get((s2, b2), q0) for b2, *_ in acts2)
                q = Q.get((s, b), q0)
                Q[(s, b)] = q + ALPHA * (target - q)
                steps += 1
                if term or steps >= cp:
                    break
                cur = (key, j)
        curve.append(_success(Q, q0, env, starts))
    return curve


# ------------------------------------------------------------------ main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--methods", default="none,dfoci,pddl,refined")
    ap.add_argument("--tests", default=",".join(TESTS))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=str(OUT / "runs/few_shot/eval"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tr = load(TRAIN)
    tests = {n: load(n) for n in a.tests.split(",")}
    f = out / "results.json"
    res = json.loads(f.read_text()) if f.exists() else {"checkpoints": CHECKPOINTS,
                                                         "seeds": a.seeds, "methods": {}}
    for name in [x for x in a.methods.split(",") if x]:
        for op in OPS:
            m = builtin(name, op)
            table, st = train(m, tr, op)
            st["variables"] = m.variables
            st["train"] = test(m, table, tr, op)
            init = q_init(m, tr, op)
            q0 = float(np.mean(list(init.values()))) if init else 0.0
            st["fewshot"] = {}
            for tn, td in tests.items():
                st[tn] = test(m, table, td, op)
                env = env_of(m, td, op)
                st["fewshot"][tn] = {
                    mode: [fewshot(init if mode == "warm" else {}, env, s, q0)
                           for s in range(a.seeds)] for mode in ("warm", "cold")}
                print(name, op, tn, {k: round(v, 3) for k, v in st[tn].items()},
                      "warm", np.round(np.mean(st["fewshot"][tn]["warm"], 0), 2).tolist(),
                      "cold", np.round(np.mean(st["fewshot"][tn]["cold"], 0), 2).tolist(),
                      f"{time.time() - t0:.0f}s", flush=True)
            res["methods"].setdefault(name, {})[op] = st
            f.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
