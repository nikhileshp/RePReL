"""Policies and episodes of the whole Taxi and Box World tasks, learned on their exact models.

    PYTHONHASHSEED=0 python -m reprel.viz.exact taxi <set> [jobs] [method ...]
    PYTHONHASHSEED=0 python -m reprel.viz.exact boxworld <set> [jobs] [method ...]

Learns every policy of ``taxi_overall`` and ``bw_overall`` again and compares the zero-shot
successes and the few-shot curves with the saved ones; keeps the policies and the episodes of
``record.EPISODES`` starts. Methods are named as in the saved results, "<name> / operators" or
"<name> / no operators". GRL is in ``exact_grl``.
"""

from __future__ import annotations

import functools
import json
import multiprocessing as mp
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from reprel.rddl import bw_eval as be
from reprel.rddl import bw_eval_ours as bo
from reprel.rddl import bw_exact as bx
from reprel.rddl import bw_larger as bl
from reprel.rddl import bw_overall as bw
from reprel.rddl import taxi_cells as tc
from reprel.rddl import taxi_overall as to
from reprel.rddl.bw_d2l import feature_names
from reprel.rddl.proposal_picks import ROUNDS, picks
from reprel.rddl.taxi_d2l_select import OUT as TAXI_CHG
from reprel.rddl.zeroshot_ties import fewest_steps

from . import record as rc

WAY = {(-1, 0): "north", (1, 0): "south", (0, -1): "west", (0, 1): "east", (0, 0): "stay"}
TAXI_SETS, BW_SETS = tc.ALL_SETS, ("new6", "eight", "three", "four", "five", "ten", "twelve")


@dataclass
class Policy:
    """One method on one test set, the same way for both domains."""

    model: object
    goal: set[int]
    starts: list[int]
    horizon: int
    operator: Callable[[int], tuple[str, str | None]]  # table's operator, its name with arguments
    # abstract state and (ground action, abstract action, next state) in the few-shot greedy
    # policy's order of preference among equal values
    node: Callable[[int], tuple[object, list[tuple[str, object, int]]]]
    choice: dict[int, list[tuple[int, bool, bool]]]  # the strict zero-shot moves
    init: dict[str, dict]  # training values per operator
    q0: dict[str, float]
    learn: Callable[[int], tuple[list[float], dict]]  # seed -> curve, Q per operator
    features: dict[str, dict[str, list[str]]]
    show: Callable[[str, object], tuple[str, ...] | None]  # operator, abstract state -> values
    show_action: Callable[[str, object], tuple[str, ...]]

    def decision(self, i: int) -> tuple[rc.Decision, list[tuple]]:
        op, name = self.operator(i)
        x, rows = self.node(i)
        q = self.init[op]
        known = [(x, b) in q for _a, b, _j in rows]
        shown = self.show(op, x)
        acts = [(a, (a,) if shown is None else self.show_action(op, b), k)
                for (a, b, _j), k in zip(rows, known, strict=True)]
        s = self.model.states[i]
        return rc.Decision(name, layout(self.model, i), tuple(sorted(map(str, s.atoms))), shown,
                           any(known), tuple(acts)), rows


def layout(model, i: int) -> str:  # noqa: ANN001
    if hasattr(model, "bounds"):
        return next(n for lo, hi, n in model.bounds if lo <= i < hi)
    walls = sorted(str(a) for a in model.states[i].atoms_with("wall"))
    cells = sorted(str(o) for o in model.states[i].objects_of_type("location"))
    return _taxi_layouts(id(model)).setdefault((tuple(walls), tuple(cells)), str(len(
        _taxi_layouts(id(model)))))


@functools.cache
def _taxi_layouts(_model: int) -> dict:
    return {}


# --------------------------------------------------------------------------------------- Taxi
def _txt(f: Path) -> list[str]:
    return [line.split("\t")[0] for line in f.read_text().splitlines() if line.strip()]


def taxi_features(op: str, method: str) -> dict[str, list[str]]:
    if method == "none":
        return {"phi": ["ground state"], "psi": ["ground action"]}
    if method.startswith("maxsat"):
        k = method.rpartition("_")[2]
        f = (tc.OUT / "abstractions/d2l_maxsat_nobfs" / op / "selected_chg.txt"
             if method == "maxsat_qual" else TAXI_CHG / op / f"maxsat_{k}.txt")
        return {"phi": _txt(f), "psi": ["name", "sign of each change"]}
    c = tc.table_candidate(op, method)
    return {"phi": [f["name"] for f in c.get("phi", [])],
            "psi": ["name", *(f["name"] for f in c.get("psi", []))]}


def taxi(s: str, only: list[str]) -> Iterator[tuple[str, dict, Policy]]:
    """The two loaders are kept in memory: every method reads the same rows."""
    tc.tp.load_rows = functools.cache(tc.tp.load_rows)
    tc.test_rows = functools.cache(tc.test_rows)
    model = tc.test_rows("task", s)[1]["model"]
    if only and all(n.startswith("haiku_") for n in only):
        for name in only:
            yield name, {}, taxi_policy(("pickup", "drop"), name.split(" / ")[0], s, model)
        return
    for part, ops in (("with", ("pickup", "drop")), ("without", ("task",))):
        saved = json.loads((to.OUT / f"{s}_{part}.json").read_text())["methods"]
        for name, old in saved.items():
            if only and name not in only:
                continue
            method = name.split(" / ")[0]
            yield name, {"zero": old["zero_shot"]["success_random_per_seed"],
                         "warm": old["success"]}, taxi_policy(ops, method, s, model)


def taxi_policy(ops: tuple[str, ...], method: str, s: str, model) -> Policy:  # noqa: ANN001
    run = to.Run(ops, method, s, model)

    def node(i: int) -> tuple:
        op, x, _ = run.env[i]
        acts = run.mdp[op].acts[(run.key[i], i)]
        return x, [(a, b, j) for b in sorted(acts) for a, (_k, j), _r, _t in sorted(acts[b])]

    def learn(seed: int) -> tuple:
        q: dict = {}
        return to.fewshot(run, seed, q), q

    def show(op: str, x: object) -> tuple | None:
        v = run.mdp[op].names[x]
        if method == "none":
            return None
        return tuple(map(rc.text, v[0] if method.startswith("maxsat") else v))

    def show_action(_op: str, b: tuple) -> tuple:
        rest = b[1] if method.startswith("maxsat") else [WAY.get(v, v) for v in b[1:]]
        return (b[0], *map(rc.text, rest))

    return Policy(model, run.goal, run.starts, run.horizon,
                  lambda i: (run.env[i][0], None if ops == ("task",) else run.key[i]),
                  node, run.choice, run.init, run.q0, learn,
                  {op: taxi_features(op, method) for op in ops}, show, show_action)


# ---------------------------------------------------------------------------------- Box World
SIDES = "cells around the agent (n, ne, e, se, s, sw, w, nw)"
BW_NAMES = {
    ("dfoci", "pick_key"): [SIDES, "direction(K)", "own(K)"],
    ("dfoci", "unlock"): [SIDES, "direction(L)", "open(L)"],
    ("pddl", "pick_key"): ["at(K)", "locked(K)", "own(K)"],
    ("pddl", "unlock"): ["at(L)", "own(Key), color(Key) = color(L)", "inside(L,Key)"],
    ("refined", "pick_key"): ["at(agent)", "at(K)", "at(Lock)"],
    ("refined", "unlock"): ["at(agent)", "at(L)", "own(Key)"]}


def bw_features(op: str, method: str) -> dict[str, list[str]]:
    if method == "none":
        return {"phi": ["ground state"], "psi": ["ground action"]}
    if method.startswith("haiku_"):
        c = picks("boxworld")[ROUNDS][op][int(method[6:])]
    elif method.startswith("ours"):
        c = bo.select(op) if method == "ours" else next(
            h for h in bo.candidates(op) if (h["round"], h["index"]) == bl.PICKS[method][op])
    if method.startswith(("haiku_", "ours")):
        return {"phi": [f["name"] for f in c["cand"].get("phi", [])],
                "psi": ["name", *(f["name"] for f in c["cand"].get("psi", []))]}
    if (method, op) in BW_NAMES:
        return {"phi": BW_NAMES[method, op], "psi": ["move direction"]}
    if method.startswith("d2l_k"):
        k = int(method[5])
        names = feature_names(Path(bl.GHN_BW).with_name(f"bw_k{k}") / op / bl.FEATURES)
        if method.endswith("greedy"):
            names = [names[c] for c in bl.greedy_columns(op, k, names, None)]
        return {"phi": names, "psi": ["move direction"]}
    if method in ("maxsat_qual", "maxsat_num"):
        names = _txt(be.OUT / "abstractions/d2l_maxsat_nobfs" / op / "selected.txt")
    else:
        rule, _, k = method.split("_")
        names = _txt(be.OUT / "abstractions/d2l_chg" / op / f"{rule}_{k}.txt")
    return {"phi": names, "psi": ["sign of each change"]}


def boxworld(s: str, only: list[str]) -> Iterator[tuple[str, dict, Policy]]:
    be.TESTS = [s]
    train, test = be.load(be.TRAIN), be.load(s)
    saved = json.loads((bw.OUT / f"{s}.json").read_text())["methods"]
    if only and all(n.startswith("haiku_") for n in only):
        for name, ms in bw.proposal_runs().items():
            if name in only:
                yield name, {}, bw_policy(name, ms, train, test)
        return
    for name, ms in bw.methods(s).items():
        if name in saved and (not only or name in only):
            yield name, {"zero": saved[name]["zero_shot"]["success_random_per_seed"],
                         "warm": saved[name]["success"]["warm"]}, bw_policy(name, ms, train, test)


def bw_policy(name: str, ms: dict[str, be.Method], train: be.Data, test: be.Data) -> Policy:
    run, method = bw.Run(ms, train, test), name.split(" / ")[0]
    whole = "task" in ms

    def node(i: int) -> tuple:
        _op, x, acts = run.env[i]
        names = [a for a, *_ in test.model.moves[i]]
        return x, [(a, b, j) for a, (b, j, *_) in zip(names, acts, strict=True)]

    def learn(seed: int) -> tuple:
        q: dict = {}
        return bw.fewshot(run, True, seed, q), q

    def show(op: str, x: tuple) -> tuple | None:
        if method == "none":
            return None
        if (method, op) in BW_NAMES and len(BW_NAMES[method, op]) != len(x):
            raise ValueError(f"{method} {op}: {x}")
        return tuple(map(rc.text, x))

    def show_action(_op: str, b: tuple) -> tuple:
        if "chg" in method or method.startswith("maxsat"):
            return tuple(map(rc.text, b))
        return (WAY[b],) if b in WAY else tuple(rc.text(WAY.get(v, v)) for v in b)

    return Policy(test.model, {i for i, g in enumerate(run.goal) if g}, run.starts, run.horizon,
                  lambda i: (run.env[i][0], None if whole else run.key[i]), node, run.choice,
                  run.init, run.q0, learn, {op: bw_features(op, method) for op in ms}, show,
                  show_action)


# ----------------------------------------------------------------------------------- episodes
P: Policy  # set before every fork
FEWEST: dict[int, int]


def fewest(model, goal: set[int]) -> dict[int, int]:  # noqa: ANN001
    """Fewest steps to the goal from every state, any action allowed."""
    return fewest_steps({i: [(j, j in goal, j in goal) for _a, j, *_ in ms]
                         for i, ms in enumerate(model.moves) if i not in goal})


def zero_shot(seed: int) -> tuple[float, list[rc.Episode]]:
    """``zeroshot_ties.tie_success`` of one seed, with the picked episodes."""
    rng, keep = np.random.default_rng(seed), set(rc.picked(len(P.starts)))
    ok, out = 0, []
    for k, i in enumerate(P.starts):
        first, how, steps = i, "slow", []
        for _ in range(P.horizon):
            moves = P.choice.get(i)
            j = None if not moves else (
                moves[rng.integers(len(moves))] if len(moves) > 1 else moves[0])[0]
            if k in keep:
                d, rows = P.decision(i)
                q = P.init[P.operator(i)[0]]
                x = P.node(i)[0]
                vals = [q.get((x, b)) for _a, b, _j in rows]
                steps.append((d, _taken(rows, vals, j), _round(vals)))
            if j is None:
                how = "unseen"
                break
            i = j
            if i in P.goal:
                how = "done"
                break
        ok += how == "done"
        if k in keep:
            out.append(rc.Episode("zero", seed, k, FEWEST.get(first), steps, how, _atoms(i)))
    return ok / len(P.starts), out


def few_shot(seed: int) -> tuple[list[float], list[rc.Episode], dict]:
    curve, Q = P.learn(seed)
    out = []
    for k in rc.picked(len(P.starts)):
        i, how, steps = P.starts[k], "slow", []
        for _ in range(P.horizon):
            op, _ = P.operator(i)
            d, rows = P.decision(i)
            x = P.node(i)[0]
            vals = [Q[op].get((x, b), P.q0[op]) for _a, b, _j in rows]
            r = greedy(vals)
            steps.append((d, r, _round(vals)))
            i = rows[r][2]
            if i in P.goal:
                how = "done"
                break
        out.append(rc.Episode("warm", seed, k, FEWEST.get(P.starts[k]), steps, how, _atoms(i)))
    return curve, out, Q


def greedy(vals: list[float]) -> int:
    """``bw_eval._greedy`` and ``taxi_overall.best``: the first of the highest values."""
    top = max(vals)
    return next(r for r, v in enumerate(vals) if v >= top - GAP)


GAP = 1e-9  # Box World treats closer values as equal; 0 in Taxi


def _taken(rows: list[tuple], vals: list, j: int | None) -> int:
    if j is None:
        return -1
    top = max(v for v in vals if v is not None)
    return next(r for r, (row, v) in enumerate(zip(rows, vals, strict=True))
                if row[2] == j and v == top)


def _round(vals: list) -> list:
    return [None if v is None else round(float(v), 3) for v in vals]


def _atoms(i: int) -> tuple[str, ...]:
    return tuple(sorted(map(str, P.model.states[i].atoms)))


def _job(j: tuple) -> tuple:
    mode, seed, path = j
    if mode == "zero":
        return j, *zero_shot(seed)
    curve, eps, Q = few_shot(seed)
    rc.save({op: {"default": P.q0[op], "q": [
        (P.show(op, x) or repr(x), P.show_action(op, b) if P.show(op, x) else repr(b), v)
        for (x, b), v in q.items()]} for op, q in Q.items()}, *path)
    return j, curve, eps


def main(argv: list[str]) -> int:
    global P, FEWEST, GAP
    domain, s = argv[:2]
    jobs, only = int(argv[2]) if len(argv) > 2 else 4, argv[3:]
    GAP = 0 if domain == "taxi" else GAP
    FEWEST = {}
    for name, saved, P in (taxi if domain == "taxi" else boxworld)(s, only):
        if rc.recorded(domain, s, name):
            continue
        FEWEST = FEWEST or fewest(P.model, P.goal)
        r = rc.Recording(domain, s, name, P.features)
        r.maps = {}
        for i in P.starts:
            n = layout(P.model, i)
            if n not in r.maps:
                r.maps[n] = rc.layout_map([P.model.states[i]])
                if domain == "boxworld":
                    r.maps[n]["size"] = bx.LAYOUTS[n][1]
        todo = [(m, sd, ("policies", domain, rc.slug(s, name, f"s{sd}") + ".pkl.gz"))
                for m in ("zero", "warm") for sd in to.SEEDS]
        curves: dict = {}
        with mp.get_context("fork").Pool(jobs) as pool:
            for (m, sd, _), got, eps in pool.imap_unordered(_job, todo, chunksize=1):
                same = not saved or got == saved[m][sd]  # new runs have no saved numbers
                r.success.setdefault(m, {})[sd] = got if m == "zero" else got[-1]
                r.episodes += eps
                curves.setdefault(rc.MODES[m], {})[sd] = got
                if not same:
                    r.note += f"{rc.MODES[m]} seed {sd} differs from the saved numbers. "
                    print("DIFFERENT", s, name, m, sd, got, saved[m][sd], flush=True)
        rc.save_recording(r)
        if not saved:  # the only copy of these numbers
            to_file = (tc.OUT if domain == "taxi" else be.OUT) / "runs/whole_task/proposal_runs"
            to_file /= f"{ROUNDS[0]}_rounds{ROUNDS[1:]}"
            to_file.mkdir(parents=True, exist_ok=True)
            (to_file / f"{rc.slug(s, name)}.json").write_text(json.dumps(
                {"rounds": ROUNDS, "checkpoints": list(to.STEPS), **curves}, sort_keys=True))
        print(domain, s, name, r.note or ("identical" if saved else "new"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
