"""Zero-shot generalization of Taxi operator abstractions.

Every method is a pair (phi, psi): phi(state, P) gives the abstract state and psi(state, P, a,
next state) the abstract action. Training: on the 4 x 4 wall maps (four_walls_2p) each abstract
state x gets the abstract action b that is available in every member state and loses least
exact Q* (ties: higher mean Q*). Test: on held-out maps, never trained on, every state of
op(P) is mapped to x, and the trained b is executed (a ground action with psi = b, chosen at
random when several fit).

Reported per map and operator:
  seen     share of states whose x occurs in training (an unseen x has no action: failure)
  optimal  share of states where the executed action is optimal under exact Q*
  success  share of states from which the policy reaches beta_o within MAX_STEPS

All methods use the same pruned ground actions (moves and op(P); stages.json prune+refine), so
the table compares state abstractions and how actions are grouped.

    uv run python -m reprel.rddl.taxi_v1_generalize --methods none,dfoci,refined,d2l \
        [--candidate haiku=results/taxi/proposals/main/selected.json]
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
from reprel.domains.taxi import TaxiDomain

from .taxi_exact import OUT, four_wall_layouts, operator_instances, register_test_layouts
from .taxi_v1_propose import ACTIONS_KEPT, action_view, code_view, compile_fn, view

TRAIN = "four_walls_2p"
TESTS = ["five_2p", "six_open_2p", "six_walls_2p"]
MAX_STEPS = 100
TOL = 1e-6


# ------------------------------------------------------------------ data
@dataclass
class Data:
    name: str
    model: Any
    q: dict  # key -> OperatorQ
    beta: dict[str, np.ndarray]
    views: dict[int, dict] = field(default_factory=dict)

    def view(self, i: int) -> dict:
        v = self.views.get(i)
        if v is None:
            v = self.views[i] = view(self.model.states[i])
        return v


def load(name: str) -> Data:
    four_wall_layouts(8)
    register_test_layouts()
    with open(OUT / "models" / name / "model.pkl", "rb") as f:
        saved = pickle.load(f)
    model = saved["model"]
    sig = TaxiDomain.predicates
    beta = {str(op): np.array([op.is_terminated(s, signature=sig) for s in model.states])
            for op in operator_instances(model)}
    return Data(name, model, saved["q"], beta)


def rows_of(data: Data, op: str) -> list[tuple[str, str, int, str, int]]:
    """(key, P, state, action, next state) for every state of op(P), pruned actions only."""
    keep = ACTIONS_KEPT[op]
    out = []
    for key, oq in data.q.items():
        if not key.startswith(op + "("):
            continue
        p = key[key.index("(") + 1:-1]
        for i in oq.states:
            for a, j, _r, _d in data.model.moves[i]:
                if keep(Atom.parse(a), p):
                    out.append((key, p, i, a, j))
    return out


# ------------------------------------------------------------------ methods
@dataclass
class Method:
    name: str
    phi: Callable[[Data, int, str], tuple]
    psi: Callable[[Data, int, str, str, int], tuple]
    variables: str = ""


def _dir(v: dict, av: dict) -> tuple:
    if av["name"] != "move":
        return (av["name"],)
    (r, c), (r2, c2) = v["taxi"], av["to"]
    return ("move", r2 - r, c2 - c)


def _local_walls(v: dict) -> tuple:
    r, c = v["taxi"]
    return tuple((r + dr, c + dc) not in v["free"] for dr, dc in ((-1, 0), (1, 0), (0, 1), (0, -1)))


def _walls(v: dict) -> frozenset:
    return frozenset(v["free"])


def builtin(name: str, op: str) -> Method:
    def psi_dir(d, i, p, a, j):  # noqa: ANN001, ANN202
        return _dir(d.view(i), action_view(a))

    if name == "none":  # the ground state and ground action
        def phi(d, i, p):  # noqa: ANN001, ANN202
            return (p, d.model.states[i])

        def psi(d, i, p, a, j):  # noqa: ANN001, ANN202
            return (a,)
        return Method(name, phi, psi, "whole ground state; ground action")
    if name == "dfoci":  # Kokel et al. 2021 Table 1 (reprel/dfoci/taxi.yaml)
        if op == "pickup":
            def phi(d, i, p):  # noqa: ANN001, ANN202
                v = d.view(i)
                ps = v["passengers"][p]
                return (v["taxi"], ps["at"], ps["in_taxi"], _local_walls(v))
            vars_ = "at(taxi,L1), at(P,L), in(P,taxi), wall(L1,Dir)"
        else:
            def phi(d, i, p):  # noqa: ANN001, ANN202
                v = d.view(i)
                ps = v["passengers"][p]
                return (v["taxi"], ps["in_taxi"], ps["dest"], ps["delivered"], _local_walls(v))
            vars_ = "at(taxi,L1), in(P,taxi), dest(P,L), delivered(P), wall(L1,Dir)"
        return Method(name, phi, psi_dir, vars_ + "; move(Dir), " + op + "(P)")
    if name == "refined":  # prune+refine on four_walls_2p (stages.json)
        if op == "pickup":
            def phi(d, i, p):  # noqa: ANN001, ANN202
                v = d.view(i)
                return (v["taxi"], v["passengers"][p]["at"], _walls(v))
            vars_ = "at(P,Location), at(taxi,Location), wall(Location,Dir)"
        else:
            def phi(d, i, p):  # noqa: ANN001, ANN202
                v = d.view(i)
                return (v["taxi"], v["passengers"][p]["dest"], _walls(v))
            vars_ = "at(taxi,Location), dest(P,Location), wall(Location,Dir)"
        return Method(name, phi, psi_dir, vars_ + "; name + rel(0,NBR,at(taxi,Location))")
    raise ValueError(name)


def from_candidate(name: str, cand: dict) -> Method:
    """A proposer candidate {"phi": [{name, code}], "psi": [...]} (taxi_v1_propose format)."""
    phis = [compile_fn(f["code"]) for f in cand.get("phi", [])]
    psis = [compile_fn(f["code"]) for f in cand.get("psi", [])]
    # candidates proposed before the window view (Haiku rounds of Dec 21) read s["free"]
    cv = (lambda v: v) if cand.get("view") == "full" else code_view

    def phi(d, i, p):  # noqa: ANN001, ANN202
        v = cv(d.view(i))
        return tuple(f(v, p) for f in phis)

    def psi(d, i, p, a, j):  # noqa: ANN001, ANN202
        v, av = cv(d.view(i)), action_view(a)
        return (av["name"],) + tuple(g(v, p, av) for g in psis)
    vars_ = ", ".join(f["name"] for f in cand.get("phi", [])) + "; name + " + ", ".join(
        f["name"] for f in cand.get("psi", []))
    return Method(name, phi, psi, vars_)


# ------------------------------------------------------------------ train / test
def _loss(data: Data, key: str, i: int, a: str) -> float:
    q = data.q[key].q[i]
    return max(q.values()) - q[a]


def train(m: Method, data: Data, op: str) -> tuple[dict, dict]:
    rows = rows_of(data, op)
    members: dict[tuple, set] = defaultdict(set)
    groups: dict[tuple, dict[tuple, list]] = defaultdict(lambda: defaultdict(list))
    for key, p, i, a, j in rows:
        x = m.phi(data, i, p)
        members[x].add((key, i))
        groups[x][m.psi(data, i, p, a, j)].append((key, i, a))
    table, unsafe = {}, 0
    for x, by_b in groups.items():
        best = None
        for b, ks in by_b.items():
            avail = {(k, i) for k, i, _ in ks} == members[x]
            loss = max(_loss(data, k, i, a) for k, i, a in ks)
            meanq = float(np.mean([data.q[k].q[i][a] for k, i, a in ks]))
            score = (not avail, loss, -meanq)
            if best is None or score < best[0]:
                best = (score, b)
        table[x] = best[1]
        if best[0][0] or best[0][1] > TOL:
            unsafe += 1
    return table, {"abstract_states": len(members), "unsafe": unsafe,
                   "abstract_actions": len({b for g in groups.values() for b in g})}


def test(m: Method, table: dict, data: Data, op: str, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    rows = rows_of(data, op)
    by_state: dict[tuple, list] = defaultdict(list)
    for key, p, i, a, j in rows:
        by_state[(key, i)].append((p, a, j))
    act: dict[tuple, tuple | None] = {}  # (key, i) -> (a, j) executed, None if no action
    seen = optimal = 0
    for (key, i), acts in by_state.items():
        p = acts[0][0]
        x = m.phi(data, i, p)
        if x not in table:
            act[(key, i)] = None
            continue
        seen += 1
        fit = [(a, j) for _, a, j in acts if m.psi(data, i, p, a, j) == table[x]]
        if not fit:
            act[(key, i)] = None
            continue
        a, j = fit[rng.integers(len(fit))]
        act[(key, i)] = (a, j)
        optimal += _loss(data, key, i, a) <= TOL
    # rollouts: follow the policy until beta_o, leaving the operator's states, or MAX_STEPS
    succ = 0
    memo: dict[tuple, bool] = {}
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


# ------------------------------------------------------------------ main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--methods", default="none,dfoci,refined,d2l")
    ap.add_argument("--candidate", action="append", default=[],
                    help="NAME=path to a proposer JSON ({'pickup': cand, 'drop': cand} or a "
                    "taxi_v1_propose selected_<op>.json with {op} in the path)")
    ap.add_argument("--tests", default=",".join(TESTS))
    ap.add_argument("--out", default=str(OUT / "runs/zero_shot/generalize"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tr = load(TRAIN)
    tests = {n: load(n) for n in a.tests.split(",") if (OUT / "models" / n / "model.pkl").exists()}
    print(f"loaded {list(tests)} in {time.time() - t0:.0f}s", flush=True)
    results: dict = {"train": TRAIN, "tests": list(tests), "max_steps": MAX_STEPS,
                     "methods": {}}
    if (out / "results.json").exists():  # keep methods from earlier runs on the same tests
        old = json.loads((out / "results.json").read_text())
        if old.get("tests") == results["tests"]:
            results["methods"] = old["methods"]
    for name in [x for x in a.methods.split(",") if x] + [c.split("=")[0] for c in a.candidate]:
        results["methods"][name] = {}
        for op in ("pickup", "drop"):
            if name in ("d2l", "d2l_tc", "d2l_k5", "d2l_ms", "d2l_k5_ms"):
                from .taxi_v1_d2l import d2l_method
                m = d2l_method(tr, list(tests.values()), op, out / "d2l", tc=name == "d2l_tc",
                               k=5 if name.startswith("d2l_k5") else 9,
                               maxsat=name.endswith("_ms"))
            elif name in ("none", "dfoci", "refined"):
                m = builtin(name, op)
            else:
                path = dict(c.split("=", 1) for c in a.candidate)[name].format(op=op)
                cand = json.loads(Path(path).read_text())
                cand = cand.get(op, cand.get("cand", cand))
                m = from_candidate(name, cand)
            table, st = train(m, tr, op)
            st["train"] = test(m, table, tr, op)
            for tn, td in tests.items():
                st[tn] = test(m, table, td, op)
            st["variables"] = m.variables
            results["methods"][name][op] = st
            print(name, op, json.dumps(st), f"{time.time() - t0:.0f}s", flush=True)
            (out / "results.json").write_text(json.dumps(results, indent=1))
    (out / "table.md").write_text(table_md(results))
    print(table_md(results))
    return 0


def table_md(res: dict) -> str:
    cols = ["train"] + res["tests"]
    lines = []
    for op in ("pickup", "drop"):
        lines += [f"\n### {op}(P): success (optimal action, seen)\n",
                  "| method | abstract states | unsafe | " + " | ".join(cols) + " |",
                  "|---" * (3 + len(cols)) + "|"]
        for name, r in res["methods"].items():
            if op not in r:
                continue
            s = r[op]
            cells = [f"{s[c]['success']:.2f} ({s[c]['optimal']:.2f}, {s[c]['seen']:.2f})"
                     for c in cols]
            lines.append(f"| {name} | {s['abstract_states']} | {s['unsafe']} | "
                         + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    from reprel.rddl import taxi_v1_generalize as _module

    raise SystemExit(_module.main())
