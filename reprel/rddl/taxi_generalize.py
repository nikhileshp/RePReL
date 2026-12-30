"""Generalization of stage-2 abstractions: train on four_walls_2p, apply zero-shot on unseen maps.

No learning: everything is checked against exact Q*. For each abstraction (phi, psi):

  1. Training (four_walls_2p, rows as in ``taxi_propose.load_rows``): in each abstract state x
     pick the abstract action b with the smallest worst-case Q* loss over x's members (an optimal
     one when x is safe). This is the abstract policy pi(x).
  2. Test (a set the abstraction never saw): for each ground state s of each operator grounding,
     x = phi(s). If x was never seen in training, s is not covered. Otherwise the agent takes
     the ground actions a with psi(s, a) = pi(x); loss(s) = V*(s) - min over those Q*(s, a)
     (worst ground action in b; no such action available counts as not covered).
  3. Report: coverage, optimal share (loss 0, over all test states; uncovered = not optimal),
     mean and max loss over covered states, and the test set's own unsafe count (score()).

Test sets (Nick, Dec 21: 3 or 4 instantiations, no more):
  walls_new_2p   three 4x4 wall layouts not in training, 2 passengers
  five_2p        the 5x5 map, 2 passengers
  four_open_3p   the open 4x4 map, 3 passengers

    uv run python -m reprel.rddl.taxi_generalize build --set walls_new_2p
    uv run python -m reprel.rddl.taxi_generalize eval --out results/taxi/runs/zero_shot/generalize
"""

from __future__ import annotations

import argparse
import json
import pickle
from collections import defaultdict
from pathlib import Path

from . import taxi_exact as tx
from .taxi_baselines import CANDIDATES
from .taxi_propose import ACTIONS_KEPT, action_view, compile_fn, load_rows, score, view

TEST_SETS = {
    "walls_new_2p": (lambda: tx.four_wall_layouts(6)[3:], 2),
    "five_2p": (lambda: ["five"], 2),
    "four_open_3p": (lambda: ["four_open"], 3),
    "six_open_2p": (lambda: tx.register_test_layouts()[:1], 2),
    "six_walls_2p": (lambda: tx.register_test_layouts()[1:], 2),
}
TASKS: dict[str, int] = {}  # map -> choices of passengers in its model; all of them if absent
TOL = 1e-6


def build_set(name: str) -> Path:
    layouts_fn, passengers = TEST_SETS[name]
    layouts = layouts_fn()
    fast = "_h" in name  # maps larger than 6 x 6 (``taxi_new_maps.HARD``)
    models = [tx.build(n, passengers, log_every=0, fast=fast, tasks=TASKS.get(n)) for n in layouts]
    model = models[0] if len(models) == 1 else tx.merge(models, name)
    model.layouts = layouts  # type: ignore[attr-defined]
    qs = {}
    for op in tx.operator_instances(model):
        oq = tx.q_star(model, op)
        qs[oq.op] = oq
    out = tx.OUT / f"models/gen_{name}"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "model.pkl", "wb") as f:
        pickle.dump({"model": model, "q": qs}, f)
    summary = {"set": name, "layouts": layouts, "passengers": passengers,
               "states": len(model.states),
               "operators": {k: {"states": len(v.states)} for k, v in qs.items()}}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return out


def test_rows(op: str, name: str) -> tuple[list[tuple], dict]:
    """Rows of op on a test set, built the same way as ``taxi_propose.load_rows``."""
    TEST_SETS[name][0]()  # register the layouts before unpickling
    with open(tx.OUT / f"models/gen_{name}" / "model.pkl", "rb") as f:
        saved = pickle.load(f)
    model, qs = saved["model"], saved["q"]
    if op == "task":
        qs = tx.task_q(tx.OUT / f"models/gen_{name}", model)
    keep = ACTIONS_KEPT[op]
    from reprel.core.atoms import Atom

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


def keys_of(cand: dict, rows: list[tuple], model) -> tuple[list, list]:  # noqa: ANN001
    phis = [compile_fn(f["code"]) for f in cand.get("phi", [])]
    psis = [compile_fn(f["code"]) for f in cand.get("psi", [])]
    views: dict[int, dict] = {}
    xs, bs = [], []
    for i, p, a, _ in rows:
        v = views.setdefault(i, view(model.states[i]))
        xs.append(tuple(f(v, p) for f in phis))
        av = action_view(a)
        bs.append((av["name"],) + tuple(g(v, p, av) for g in psis))
    return xs, bs


def policy(cand: dict, rows: list[tuple], data: dict) -> dict:
    """pi(x): the abstract action with the smallest worst-case loss in x (training rows)."""
    qs = data["q"]
    xs, bs = keys_of(cand, rows, data["model"])
    members: dict[tuple, set] = defaultdict(set)
    by: dict[tuple, dict[tuple, list[int]]] = defaultdict(lambda: defaultdict(list))
    for k, (i, _p, _a, key) in enumerate(rows):
        members[xs[k]].add((key, i))
        by[xs[k]][bs[k]].append(k)
    pi = {}
    for x, acts in by.items():
        best = None
        for b, ks in acts.items():
            if {(rows[k][3], rows[k][0]) for k in ks} != members[x]:
                continue  # b not available in every member of x
            loss = max(max(qs[rows[k][3]].q[rows[k][0]].values()) - qs[rows[k][3]].q[rows[k][0]][rows[k][2]]
                       for k in ks)
            if best is None or loss < best[0]:
                best = (loss, b)
        if best is not None:
            pi[x] = best[1]
    return pi


def transfer(cand: dict, pi: dict, rows: list[tuple], data: dict) -> dict:
    qs = data["q"]
    xs, bs = keys_of(cand, rows, data["model"])
    per_state: dict[tuple, dict] = {}
    for k, (i, _p, a, key) in enumerate(rows):
        st = per_state.setdefault((key, i), {"x": xs[k], "qs": []})
        if pi.get(xs[k]) == bs[k]:
            st["qs"].append(qs[key].q[i][a])
    n = len(per_state)
    covered, optimal, losses = 0, 0, []
    for (key, i), st in per_state.items():
        if st["x"] not in pi or not st["qs"]:
            continue
        covered += 1
        loss = max(qs[key].q[i].values()) - min(st["qs"])
        losses.append(loss)
        optimal += loss <= TOL
    return {"test_states": n, "coverage": covered / n, "optimal_share": optimal / n,
            "mean_loss_covered": sum(losses) / len(losses) if losses else None,
            "max_loss_covered": max(losses) if losses else None}


def candidates(op: str) -> dict[str, dict]:
    out = dict(CANDIDATES[op])
    sel = json.loads((tx.OUT / "proposals/main" / op / f"selected_{op}.json").read_text())
    out[f"Haiku selected (r{sel['round']} #{sel['index']})"] = sel["cand"]
    extra = tx.OUT / "abstractions/d2l_k9" / op / "candidate.json"  # D2L as phi code, when present
    if extra.exists():
        out.update(json.loads(extra.read_text()))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["build", "eval"])
    ap.add_argument("--set", choices=list(TEST_SETS))
    ap.add_argument("--out", default=str(tx.OUT / "runs/zero_shot/generalize"))
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build_set(a.set)
        return 0
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sets = [s for s in TEST_SETS if (tx.OUT / f"models/gen_{s}" / "model.pkl").exists()]
    for op in ("pickup", "drop"):
        rows, data = load_rows(op)
        report: dict[str, dict] = {}
        for name, cand in candidates(op).items():
            pi = policy(cand, rows, data)
            report[name] = {"train_abstract_states": len({x for x in keys_of(cand, rows, data["model"])[0]}),
                            "policy_states": len(pi), "tests": {}}
        for s in sets:
            trows, tdata = test_rows(op, s)
            for name, cand in candidates(op).items():
                pi = policy(cand, rows, data)
                t = transfer(cand, pi, trows, tdata)
                sc = score(op, cand, trows, tdata)
                t.update({"test_abstract_states": sc.get("abstract_states"),
                          "test_unsafe": sc.get("unsafe")})
                report[name]["tests"][s] = t
                print(op, s, name, {k: (round(v, 4) if isinstance(v, float) else v)
                                    for k, v in t.items()}, flush=True)
        (out / f"generalize_{op}.json").write_text(json.dumps(report, indent=1, default=list))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
