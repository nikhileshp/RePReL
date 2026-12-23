"""D2L feature SELECTION as published (Frances, Bonet & Geffner AAAI-21 "D2L"; Bonet, Frances &
Geffner AAAI-19): a weighted Max-SAT picks the subset of D2L description-logic features of least
total complexity that separates good from bad transitions, on the 4 x 4 RDDL Taxi operators
pickup(P) and drop(P), feature complexity bound k = 40.

    D=/home/nick/Projects/third_party/taxi_ghn/rddl4x4_maxsat
    # 1. all exact states (as taxi_d2l), then a stratified subsample + successors for featuregen
    uv run python -m reprel.rddl.taxi_d2l export --op pickup --dir $D
    uv run python -m reprel.rddl.taxi_d2l_maxsat pool --op pickup --roots 100
    GHN/grl_env/bin/python $D/run_d2l.py --dir $D/pickup/pool --max-concept-size 40 \
        --dist-bound 40 --timeout 7200
    # 2. Max-SAT (python-sat RC2; not a project dependency)
    uv run --with python-sat python -m reprel.rddl.taxi_d2l_maxsat select --op pickup
    # 3. selected features on all training / test states (GHN evaluator), then score
    GHN/grl_env/bin/python $D/eval_features.py --dir $D/pickup --features F --out sel_V
    uv run python -m reprel.rddl.taxi_d2l_maxsat score --op pickup

Encoding (D2L's cnf/transition_classification.cxx with the Good labels FIXED to exact Q*):
transitions are the rows of ``taxi_propose.load_rows`` (s, a, s'), Good = a optimal under exact
Q*. A feature f distinguishes (s, s') from (t, t') when [f(s) = 0] != [f(t) = 0] or
sign(f(s') - f(s)) != sign(f(t') - f(t)) (are_transitions_d1d2_distinguished).
  hard (6, 7): for every Good (s, s') and non-Good (t, t'): OR_{f distinguishes} Select(f)
  hard (8):    for every goal state g and non-goal state u: OR_{[f(g)=0] != [f(u)=0]} Select(f)
  soft:        not Select(f), weight = complexity(f)
Variants of the abstract action psi:
  chg  D2L's own: the vector of qualitative changes of the selected features (above).
  dir  action name + move offset (the psi of the other rows): a Good and a bad transition with
       a different (name, offset) are separated by psi already; with the same one they need a
       feature with [f(s) = 0] != [f(t) = 0] (D2L's d1).
  dir_num  diagnostic (not D2L): as dir, but f(s) != f(t) on the exact value separates.
The pairs are generated lazily (D2L's incremental refinement): solve, find the Good / bad
pairs on the sample that no selected feature separates, add one clause per conflicting
equivalence class, re-solve, until none is left; the optimum of the last round is optimal for
all pairs of the sample.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from reprel.core.atoms import Atom

from . import taxi_d2l as td
from . import taxi_generalize as tg
from . import taxi_propose as tp
from .d2l_ilp import is_bfs
from .taxi_exact import OUT

ROOT = td.GHN_TAXI / "rddl4x4_maxsat"
RES = OUT / "abstractions/d2l_maxsat"
INF = td.INF
TOL = 1e-6
SEED = 0
# Nick, Dec 21: no distance features for any method. --no-dist drops every Dist[...] feature
# from the pool before selection; --sel names the evaluated-values files (default "sel").
OPTS = {"no_dist": False, "no_bfs": False, "sel": "sel",
        # anytime cap (Dec 21): stop lazy refinement once this unix time has passed and keep the
        # last round's optimum (optimal for the pairs added so far, not for the whole sample)
        "deadline": None, "progress": None, "variants": None, "ilp": False}


def pool_matrix(pool_dir: Path) -> tuple[list[str], list[int], np.ndarray]:
    """read_raw, without the Dist[...] features when OPTS["no_dist"]."""
    names, comp, mat = read_raw(pool_dir)
    if not (OPTS["no_dist"] or OPTS["no_bfs"]):
        return names, comp, mat
    keep = [k for k, n in enumerate(names)
            if not (n.startswith("Dist[") if OPTS["no_dist"] else is_bfs(n))]
    return [names[k] for k in keep], [comp[k] for k in keep], mat[:, keep]


# ------------------------------------------------------------------ pool sample
def _read_sampled(path: Path) -> tuple[list[str], list[tuple[int, int]]]:
    nodes, edges = [], []
    for line in path.read_text().splitlines():
        if line.startswith("(N)"):
            nodes.append(line)
        elif line.startswith("(E)"):
            a, b = line[4:].split()
            edges.append((int(a), int(b)))
    return nodes, edges


def stages(states: list[int], live: list[int]) -> list[list[int]]:
    """The live nodes of the whole task by the operator the plan asks for in them: as many
    sampled states per stage as in the operators' pools."""
    from .taxi_overall import next_operator

    model = tp.load_rows("task")[1]["model"]
    out: dict[str, list[int]] = defaultdict(list)
    for n in live:
        out[next_operator(model.states[states[n]])].append(n)
    return [out[k] for k in sorted(out)]


def pool(op: str, root: Path, roots: int, seed: int = SEED) -> None:
    """Stratified subsample for featuregen: per instance (layout x grounding) ``roots`` live
    states uniformly at random, plus all their successors (live or goal). Written to
    root/op/pool in the export format, so state_table works on it."""
    src = root / op
    dst = src / "pool"
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "taxi.domain.pddl").write_text((src / "taxi.domain.pddl").read_text())
    meta = json.loads((src / "instances.json").read_text())
    rng = np.random.default_rng(seed)
    out = []
    for it in meta["instances"]:
        nodes, edges = _read_sampled(src / f"{it['name']}.sampled")
        goals = {n for n, i in enumerate(it["states"]) if i in set(it["goals"])}
        live = [n for n in range(len(nodes)) if n not in goals]
        parts = [live] if op != "task" else stages(it["states"], live)
        pick = sorted(x for part in parts for x in rng.choice(
            part, size=min(roots, len(part)), replace=False).tolist())
        succ = defaultdict(list)
        for a, b in edges:
            succ[a].append(b)
        keep = sorted(set(pick) | {b for a in pick for b in succ[a]})
        new = {n: k for k, n in enumerate(keep)}
        (dst / f"{it['name']}.problem.pddl").write_text(
            (src / f"{it['name']}.problem.pddl").read_text())
        with open(dst / f"{it['name']}.sampled", "w") as f:
            for n in keep:
                _, _, rest = nodes[n].split(" ", 2)
                f.write(f"(N) {new[n]} {rest}\n")
            for a, b in edges:
                if a in new and b in new and a in set(pick):
                    f.write(f"(E) {new[a]} {new[b]}\n")
        out.append({**it, "states": [it["states"][n] for n in keep],
                    "goals": [it["states"][n] for n in keep if n in goals],
                    "roots": [it["states"][n] for n in pick]})
        print(it["name"], len(pick), "roots", len(keep), "states", flush=True)
    (dst / "instances.json").write_text(json.dumps({**meta, "instances": out,
                                                    "roots_per_instance": roots, "seed": seed}))


# ------------------------------------------------------------------ D2L matrix
def read_raw(d: Path) -> tuple[list[str], list[int], np.ndarray]:
    """featuregen's names, complexities and values, raw (an infinite distance stays INF, which
    D2L's encoding treats as non-zero)."""
    lines = (d / "feature-info.io").read_text().splitlines()
    names = [n.replace(" ", "") for n in lines[0].split("\t")]
    comp = [int(x) for x in lines[1].split("\t")]
    mat = np.loadtxt(d / "feature-matrix.io", dtype=np.int64, ndmin=2)
    if mat.shape[1] != len(names):
        raise ValueError(f"matrix has {mat.shape[1]} columns, feature-info {len(names)}")
    return names, comp, mat


def transitions(op: str, inst_dir: Path, rows: list, data: dict, table: dict,
                only_roots: bool) -> dict:
    """Transitions of the rows whose source (and successor) has values in ``table``.
    Self-loops (an inapplicable pickup / drop: the RDDL state does not change) are kept as bad
    transitions with s' = s."""
    model, qs = data["model"], data["q"]
    roots = None
    if only_roots:
        inst = json.loads((inst_dir / "instances.json").read_text())["instances"]
        roots = {(it["key"], i) for it in inst for i in it["roots"]}
    succ = {}
    for i, _p, a, key in rows:
        succ[(i, a)] = next(j for aa, j, _r, _d in model.moves[i] if aa == a)
    src, dst, good, sid, psi, idx = [], [], [], [], [], []
    states: dict[tuple, int] = {}
    views: dict[int, dict] = {}
    for k, (i, p, a, key) in enumerate(rows):
        if roots is not None and (key, i) not in roots:
            continue
        j = succ[(i, a)]
        if (key, i) not in table or (key, j) not in table:
            raise ValueError(f"no values for {(key, i)} or its successor {j}")
        q = qs[key].q[i]
        src.append(table[(key, i)])
        dst.append(table[(key, j)])
        good.append(max(q.values()) - q[a] <= TOL)
        sid.append(states.setdefault((key, i), len(states)))
        av = tp.action_view(a)
        v = views.setdefault(i, tp.view(model.states[i]))
        psi.append((av["name"],) + td.psi_dir(v, p, av))
        idx.append(k)
    return {"s": np.stack(src), "sp": np.stack(dst), "good": np.array(good),
            "state": np.array(sid), "psi": psi, "row": idx, "n_states": len(states)}


def qual_codes(tr: dict, variant: str) -> np.ndarray:
    """Per transition and feature the code two transitions must differ in to be separated:
    chg: 3 * [f(s) != 0] + sign(f(s') - f(s)) + 1;  dir: [f(s) != 0]."""
    nz = (tr["s"] != 0).astype(np.int8)
    if variant == "dir":
        return nz
    if variant == "dir_num":  # diagnostic, not D2L: d1 on the exact value instead of [f != 0]
        return np.stack([td._codes(tr["s"][:, j]) for j in range(tr["s"].shape[1])], axis=1)
    return (3 * nz + np.sign(tr["sp"] - tr["s"]).astype(np.int8) + 1).astype(np.int8)


def psi_codes(tr: dict, variant: str) -> np.ndarray:
    if variant == "chg":  # the action name is part of the abstract action
        return td._codes(np.array([b[0] for b in tr["psi"]]))
    return td._codes(np.array([str(b) for b in tr["psi"]]))


def goal_rows(d: Path, table_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[f != 0] of the goal and the non-goal states of the sample (constraint (8))."""
    inst = json.loads((d / "instances.json").read_text())["instances"]
    is_goal, off = np.zeros(table_mat.shape[0], dtype=bool), 0
    for it in inst:
        gs = set(it["goals"])
        for n, i in enumerate(it["states"]):
            is_goal[off + n] = i in gs
        off += len(it["states"])
    nz = (table_mat != 0).astype(np.int8)
    return nz[is_goal], nz[~is_goal]


# ------------------------------------------------------------------ Max-SAT
def conflicts(codes: np.ndarray, pcode: np.ndarray, good: np.ndarray,
              cols: list[int]) -> list[tuple[int, int]]:
    """One (good, bad) transition pair per class of transitions with equal psi code and equal
    codes on ``cols`` that holds both a good and a bad transition."""
    key = pcode.copy()
    for c in cols:
        key = td._refine(key, codes[:, c].astype(np.int64))
    out = []
    first_good: dict[int, int] = {}
    first_bad: dict[int, int] = {}
    for k in np.flatnonzero(good):
        first_good.setdefault(int(key[k]), int(k))
    for k in np.flatnonzero(~good):
        first_bad.setdefault(int(key[k]), int(k))
    for g, k in first_good.items():
        if g in first_bad:
            out.append((k, first_bad[g]))
    return out


def goal_conflicts(gnz: np.ndarray, unz: np.ndarray, cols: list[int]) -> list[tuple[int, int]]:
    if not len(gnz) or not len(unz):
        return []
    allz = np.concatenate([gnz, unz])
    key = np.zeros(len(allz), dtype=np.int64)
    for c in cols:
        key = td._refine(key, allz[:, c].astype(np.int64))
    kg, ku = key[:len(gnz)], key[len(gnz):]
    common = np.intersect1d(kg, ku)
    out = []
    for c in common:
        out.append((int(np.flatnonzero(kg == c)[0]), int(np.flatnonzero(ku == c)[0])))
    return out


def solve(op: str, variant: str, pool_dir: Path, log=print) -> dict:  # noqa: ANN001
    names, comp, mat = pool_matrix(pool_dir)
    table = td.state_table(pool_dir, mat)
    rows, data = tp.load_rows(op)
    tr = transitions(op, pool_dir, rows, data, table, only_roots=True)
    codes = qual_codes(tr, variant)
    pcode = psi_codes(tr, variant)
    good = tr["good"]
    gnz, unz = goal_rows(pool_dir, mat)
    nf = len(names)
    log(f"{op}/{variant}: {nf} pool features, {len(good)} transitions ({int(good.sum())} good) "
        f"from {tr['n_states']} sampled states, {len(gnz)} goal / {len(unz)} non-goal states")
    # infeasible iff some conflict survives with every feature selected
    allc = list(range(nf))
    left = conflicts(codes, pcode, good, allc)
    gleft = goal_conflicts(gnz, unz, allc)
    stats = {"pool_features": nf, "transitions": int(len(good)), "good": int(good.sum()),
             "sampled_states": tr["n_states"], "goal_states": int(len(gnz)),
             "nongoal_states": int(len(unz))}
    if (left or gleft) and not OPTS["ilp"]:
        ex = left[:3]
        stats.update({"status": "UNSAT", "undistinguishable_pairs": len(left),
                      "undistinguishable_goal_pairs": len(gleft),
                      "examples": [{"good": _tx_info(tr, rows, a), "bad": _tx_info(tr, rows, b)}
                                   for a, b in ex]})
        log(f"UNSAT: {len(left)} good/bad transition classes and {len(gleft)} goal/non-goal "
            f"pairs not separated by any pool feature")
        return stats
    if OPTS["ilp"]:  # the same problem solved as an integer program (d2l_ilp)
        from .d2l_ilp import select

        def write(rounds: int, cols: list[int]) -> None:
            Path(OPTS["progress"]).write_text(json.dumps(
                {"op": op, "variant": variant, "round": rounds, "cost": sum(comp[c] for c in cols),
                 "selected": [{"feature": names[c], "complexity": comp[c]} for c in cols]}, indent=1))

        r = select(codes, pcode, good, gnz, unz, comp, OPTS["deadline"], True, log, write,
                   Path(OPTS["progress"]).with_name(f"clauses_{variant}.npz"))
        r.pop("left_out", None)
        return {**stats, **r, "selected": [{"feature": names[c], "complexity": comp[c]}
                                           for c in r.pop("chosen")]}
    from pysat.examples.rc2 import RC2
    from pysat.formula import WCNF

    w = WCNF()
    for f in range(nf):
        w.append([-(f + 1)], weight=comp[f])
    chosen: list[int] = []
    n_pairs = n_goal = 0
    t0 = time.time()
    rounds = 0
    stopped = None
    while True:
        new = conflicts(codes, pcode, good, chosen)
        gnew = goal_conflicts(gnz, unz, chosen)
        if not new and not gnew:
            break
        if OPTS["deadline"] and rounds and time.time() > OPTS["deadline"]:
            stopped = {"unseparated_transition_classes": len(new),
                       "unseparated_goal_pairs": len(gnew)}
            log(f"  deadline: stop after round {rounds}; {len(new)} transition classes and "
                f"{len(gnew)} goal pairs of the sample still unseparated")
            break
        rounds += 1
        for a, b in new:
            w.append([int(f) + 1 for f in np.flatnonzero(codes[a] != codes[b])])
        for a, b in gnew:
            w.append([int(f) + 1 for f in np.flatnonzero(gnz[a] != unz[b])])
        n_pairs += len(new)
        n_goal += len(gnew)
        with RC2(w) as rc2:
            model = rc2.compute()
            cost = rc2.cost
        chosen = [lit - 1 for lit in model if 0 < lit <= nf]
        log(f"  round {rounds}: +{len(new)} transition pairs, +{len(gnew)} goal pairs "
            f"(total {n_pairs}, {n_goal}) -> {len(chosen)} features, cost {cost} "
            f"({time.time() - t0:.0f}s)")
        if OPTS["progress"]:
            Path(OPTS["progress"]).write_text(json.dumps(
                {"op": op, "variant": variant, "round": rounds, "cost": int(cost),
                 "selected": [{"feature": names[c], "complexity": comp[c]}
                              for c in sorted(chosen)]}, indent=1))
    chosen.sort()
    stats.update({"status": "OPTIMUM" if stopped is None else "STOPPED_AT_DEADLINE",
                  **({"stopped": stopped} if stopped else {}), "rounds": rounds, "transition_pair_clauses": n_pairs,
                  "goal_pair_clauses": n_goal, "cost": int(sum(comp[c] for c in chosen)),
                  "solve_seconds": round(time.time() - t0, 1),
                  "selected": [{"feature": names[c], "complexity": comp[c]} for c in chosen]})
    return stats


def _tx_info(tr: dict, rows: list, k: int) -> dict:
    i, p, a, key = rows[tr["row"][k]]
    return {"grounding": key, "state": int(i), "action": a, "psi": tr["psi"][k],
            "good": bool(tr["good"][k])}


VARIANTS = ("chg", "dir", "dir_num")
# statuses whose selection is evaluated: the optimum, or the last completed round of an anytime
# run (deadline, or a run ended early, e.g. no-BFS Dec 21: reboot after round 6, progress.json)
USABLE = ("OPTIMUM", "STOPPED_AT_DEADLINE", "STOPPED_EARLY")


def _usable(sel: dict, v: str) -> bool:
    return sel["variants"].get(v, {}).get("status") in USABLE


def run_select(op: str, pool_dir: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    names, comp, _mat = pool_matrix(pool_dir)
    lines = (pool_dir / "run.log").read_text() if (pool_dir / "run.log").exists() else ""
    res = {"op": op, "pool_dir": str(pool_dir), "pool_features": len(names),
           "no_dist": OPTS["no_dist"], "no_bfs": OPTS["no_bfs"],
           "pool_max_complexity": max(comp),
           "pool_features_by_complexity": {str(c): comp.count(c) for c in sorted(set(comp))},
           "featuregen_log_tail": [x for x in lines.splitlines()
                                   if "iteration" in x or "FEATURES" in x or "Timeout" in x],
           "solver": "python-sat RC2 (pysat.examples.rc2), weighted partial Max-SAT",
           "variants": {}}
    for v in OPTS["variants"] or VARIANTS:
        st = solve(op, v, pool_dir)
        res["variants"][v] = st
        if st["status"] in ("OPTIMUM", "STOPPED_AT_DEADLINE"):
            complete = "Timeout" not in lines and "#concepts-in-layer=0" in lines
            st["certificate_k40"] = (
                f"pool complete up to complexity {max(comp)} (featuregen fixpoint, no timeout) "
                f"and optimum cost {st['cost']} <= {max(comp)}: any selection using a feature of "
                f"complexity > {max(comp)} costs more, so this is also the optimum of the k = 40 "
                f"pool" if complete and st["cost"] <= max(comp) and st["status"] == "OPTIMUM"
                else "NOT certified")
            (out / f"selected_{v}.txt").write_text(
                "".join(f"{x['feature']}\t{x['complexity']}\n" for x in st["selected"]))
        print(op, v, json.dumps({k: x for k, x in st.items() if k != "examples"}, default=str),
              flush=True)
    (out / "selection.json").write_text(json.dumps(res, indent=1, default=str))
    return res


# ------------------------------------------------------------------ selected features
def load_values(d: Path, variant: str) -> np.ndarray:
    """eval_features.py output for the selected features; -1 (infinite distance) back to INF."""
    vals = np.load(d / f"{OPTS['sel']}_{variant}.npy")
    vals[vals == -1] = INF
    return vals


def change_table(rows: list, data: dict, table: dict) -> dict:
    """(state view key, P, action) -> sign of the change of every selected feature."""
    model = data["model"]
    out, views = {}, {}
    for i, p, a, key in rows:
        j = next(jj for aa, jj, _r, _d in model.moves[i] if aa == a)
        v = views.setdefault(i, td.view_key(tp.view(model.states[i])))
        av = tp.action_view(a)
        out[(v, p, av["name"], av.get("to"), av.get("passenger"))] = tuple(
            int(x) for x in np.sign(table[(key, j)] - table[(key, i)]))
    return out


class SelLookup:
    """phi = selected feature values (``num``) or their zero / non-zero pattern (``qual``, the
    Boolean conditions of D2L policy rules); psi = ``chg`` (signs of change, D2L's effects) or
    ``dir`` (move offset). Lookups keyed by state view, over training and test sets."""

    def __init__(self) -> None:
        self.vals: dict[tuple, np.ndarray] = {}
        self.chg: dict[tuple, tuple] = {}

    def add(self, rows: list, data: dict, table: dict) -> None:
        model = data["model"]
        for (key, i), v in table.items():
            self.vals[(td.view_key(tp.view(model.states[i])), key[key.index("(") + 1:-1])] = v
        self.chg.update(change_table(rows, data, table))

    def cand(self, phi: str, psi: str) -> tuple[dict, dict]:
        def f_num(s: dict, P: str) -> tuple:
            return tuple(int(x) for x in self.vals[(td.view_key(s), P)])

        def f_qual(s: dict, P: str) -> tuple:
            return tuple(int(x != 0) for x in self.vals[(td.view_key(s), P)])

        def g_chg(s: dict, P: str, a: dict) -> tuple:
            return self.chg[(td.view_key(s), P, a["name"], a.get("to"), a.get("passenger"))]

        fns = {"#num": f_num, "#qual": f_qual, "#chg": g_chg, "#dir": td.psi_dir}
        return ({"phi": [{"name": f"d2l_{phi}", "code": "#" + phi}],
                 "psi": [{"name": psi, "code": "#" + psi}]}, fns)


def unsafe_ground(cand: dict, rows: list, data: dict) -> dict:
    """score()'s unsafe test, also counting the ground states inside unsafe abstract states."""
    qs = data["q"]
    xs, bs = tg.keys_of(cand, rows, data["model"])
    members: dict[tuple, set] = defaultdict(set)
    acts: dict[tuple, dict[tuple, list[int]]] = defaultdict(lambda: defaultdict(list))
    for k, (i, _p, _a, key) in enumerate(rows):
        members[xs[k]].add((key, i))
        acts[xs[k]][bs[k]].append(k)
    unsafe, ground = 0, 0
    for x, by_b in acts.items():
        ok = False
        for _b, ks in by_b.items():
            if {(rows[k][3], rows[k][0]) for k in ks} != members[x]:
                continue
            q = [qs[rows[k][3]].q[rows[k][0]] for k in ks]
            if all(max(qq.values()) - qq[rows[k][2]] <= TOL for qq, k in zip(q, ks, strict=True)):
                ok = True
                break
        if not ok:
            unsafe += 1
            ground += len(members[x])
    n = len({(key, i) for i, _p, _a, key in rows})
    return {"unsafe": unsafe, "unsafe_ground_states": ground, "ground_states": n,
            "unsafe_ground_share": ground / n}


PAIRS = {"chg": ("num", "chg"), "dir": ("num", "dir"), "dir_num": ("num", "dir")}  # variant -> (phi, psi) scored
PHIS = ("num", "qual")


def run_score(op: str, root: Path, out: Path) -> dict:
    sel = json.loads((out / "selection.json").read_text())
    rows, data = tp.load_rows(op)
    res: dict = {"op": op, "set": tp.SET, "phi": {"num": "values of the selected features",
                                                  "qual": "[f != 0] per selected feature"},
                 "psi": {"chg": "signs of change of the selected features (D2L effects)",
                         "dir": "action name + move offset"}, "variants": {}}
    for v in VARIANTS:
        if not _usable(sel, v):
            res["variants"][v] = {"status": sel["variants"].get(v, {}).get("status")}
            continue
        vals = load_values(root / op, v)
        table = td.state_table(root / op, vals)
        tr = transitions(op, root / op, rows, data, table, only_roots=False)
        codes = qual_codes(tr, v)
        cols = list(range(vals.shape[1]))
        left = conflicts(codes, psi_codes(tr, v), tr["good"], cols)
        gnz, unz = goal_rows(root / op, vals)
        gleft = goal_conflicts(gnz, unz, cols)
        r = {"features": sel["variants"][v]["selected"],
             "validation_all_training_states": {
                 "transitions": int(len(tr["good"])), "states": tr["n_states"],
                 "unseparated_good_bad_classes": len(left),
                 "unseparated_goal_nongoal_pairs": len(gleft),
                 "examples": [{"good": _tx_info(tr, rows, a), "bad": _tx_info(tr, rows, b)}
                              for a, b in left[:3]]},
             "scores": {}}
        look = SelLookup()
        look.add(rows, data, table)
        for phi in PHIS:
            for psi in ("chg", "dir"):
                cand, fns = look.cand(phi, psi)
                with td._patched(fns):
                    s = tp.score(op, cand, rows, data)
                    u = unsafe_ground(cand, rows, data)
                if s["unsafe"] != u["unsafe"]:
                    raise RuntimeError(f"unsafe count mismatch {s['unsafe']} vs {u['unsafe']}")
                s.pop("examples", None)
                r["scores"][f"{phi}/{psi}"] = {**s, **u}
                print(op, v, f"{phi}/{psi}", {k: (round(x, 4) if isinstance(x, float) else x)
                                              for k, x in {**s, **u}.items()}, flush=True)
        res["variants"][v] = r
    (out / "scores.json").write_text(json.dumps(res, indent=1, default=str))
    return res


def _setup(op: str, root: Path, v: str, sets: list[str]) -> tuple:
    rows, data = tp.load_rows(op)
    look = SelLookup()
    look.add(rows, data, td.state_table(root / op, load_values(root / op, v)))
    tests = {}
    for s in sets:
        td_ = root / f"test_{s}" / op
        sel_file = (td_ / f"{OPTS['sel']}_{v}.txt").read_text().strip()
        if Path(sel_file).name != f"selected_{v}.txt":
            raise ValueError(f"{td_} values not computed from selected_{v}.txt")
        trows, tdata = tg.test_rows(op, s)
        look.add(trows, tdata, td.state_table(td_, load_values(td_, v)))
        tests[s] = (trows, tdata)
    return rows, data, look, tests


def run_generalize(op: str, root: Path, out: Path, sets: list[str]) -> dict:
    sel = json.loads((out / "selection.json").read_text())
    report: dict = {}
    for v in VARIANTS:
        if not _usable(sel, v):
            continue
        rows, data, look, tests = _setup(op, root, v, sets)
        for phi in PHIS:
            psi = PAIRS[v][1]
            cand, fns = look.cand(phi, psi)
            with td._patched(fns):
                pi = tg.policy(cand, rows, data)
                for s, (trows, tdata) in tests.items():
                    t = tg.transfer(cand, pi, trows, tdata)
                    sc = tp.score(op, cand, trows, tdata)
                    from . import taxi_fewshot as tf
                    from .taxi_zeroshot_success import strict_success

                    mdp = tf.TestMDP(cand, trows, tdata)
                    init = tf.train_values(cand, rows, data)
                    mdp.default = float(np.mean(list(init.values())))
                    t.update({"features": len(sel["variants"][v]["selected"]),
                              "train_policy_states": len(pi),
                              "test_abstract_states": sc.get("abstract_states"),
                              "test_unsafe": sc.get("unsafe"),
                              "zero_shot_success": mdp.success(init),
                              # strict (taxi_zeroshot_success): unseen abstract state fails
                              **dict(zip(("strict_zero_shot_success", "strict_coverage"),
                                         strict_success(tf.TestMDP(cand, trows, tdata), init))),
                              "zero_shot_optimal_share_fewshot_def": mdp.optimal_share(init)})
                    report.setdefault(f"maxsat_{v}/{phi}/{psi}", {})[s] = t
                    print(op, s, f"maxsat_{v}/{phi}/{psi}",
                          {k: (round(x, 4) if isinstance(x, float) else x) for k, x in t.items()},
                          flush=True)
    (out / "generalize.json").write_text(json.dumps(report, indent=1, default=str))
    return report


def run_fewshot(op: str, root: Path, out: Path, sets: list[str], seeds: list[int]) -> dict:
    """taxi_fewshot (TestMDP, train_values, run) unchanged on the selected D2L abstractions."""
    from . import taxi_fewshot as tf

    sel = json.loads((out / "selection.json").read_text())
    report: dict = {"checkpoints": list(tf.CHECKPOINTS), "unit": "environment steps",
                    "alpha": tf.ALPHA, "epsilon": tf.EPSILON, "max_steps": tf.MAX_STEPS,
                    "seeds": seeds, "runs": {}}
    path = out / "fewshot_steps.json"
    for v in VARIANTS:
        if not _usable(sel, v):
            continue
        rows, data, look, tests = _setup(op, root, v, sets)
        nf = len(sel["variants"][v]["selected"])
        for phi in PHIS:
            psi = PAIRS[v][1]
            name = f"D2L Max-SAT k<=40 psi={v} phi={phi} ({nf} features)"
            cand, fns = look.cand(phi, psi)
            for s, (trows, tdata) in tests.items():
                with td._patched(fns):
                    mdp = tf.TestMDP(cand, trows, tdata)
                    init = tf.train_values(cand, rows, data)
                mdp.default = float(np.mean(list(init.values())))
                res = {}
                for mode, q0 in (("transfer", init), ("scratch", {})):
                    succs: list[list[float]] = [[] for _ in seeds]
                    curves = [tf.run(cand, q0, mdp, sd, sc)
                              for sd, sc in zip(seeds, succs, strict=True)]
                    res[mode] = {"mean": np.mean(curves, axis=0).round(4).tolist(),
                                 "per_seed": curves,
                                 "success_mean": np.mean(succs, axis=0).round(4).tolist(),
                                 "success_per_seed": succs}
                    print(op, s, name, mode, "opt", res[mode]["mean"], "succ",
                          res[mode]["success_mean"], flush=True)
                report["runs"].setdefault(s, {})[name] = res
                path.write_text(json.dumps(report, indent=1))
    return report


def _grid_syms(n: int) -> list:
    rot = [lambda r, c: (r, c), lambda r, c: (c, n - 1 - r), lambda r, c: (n - 1 - r, n - 1 - c),
           lambda r, c: (n - 1 - c, r)]
    return rot + [lambda r, c, f=f: f(r, n - 1 - c) for f in rot]


def _image(v: dict, f, P: str) -> tuple:  # noqa: ANN001
    def o(x):  # noqa: ANN001, ANN202
        return None if x is None else f(*x)

    def pv(q: str) -> tuple:
        x = v["passengers"][q]
        return (o(x["at"]), o(x["dest"]), x["in_taxi"], x["delivered"])

    other = sorted(q for q in v["passengers"] if q != P)
    return (frozenset(f(*c) for c in v["free"]), o(v["taxi"]), pv(P), tuple(pv(q) for q in other))


def run_symcheck(op: str, pool_dir: Path, out: Path) -> dict:
    """For psi = dir: is every good / bad class that no pool feature separates explained by a
    symmetry of the grid (one of the 8 rotations / reflections maps the good transition's
    state, with P and the other passenger, onto the bad one's)? DL features see only adj, so
    they are invariant under such maps while the move offset is not: then no complexity bound
    makes the variant satisfiable."""
    names, _comp, mat = read_raw(pool_dir)
    table = td.state_table(pool_dir, mat)
    rows, data = tp.load_rows(op)
    model = data["model"]
    tr = transitions(op, pool_dir, rows, data, table, only_roots=True)
    res = {}
    for v in ("dir", "dir_num"):
        codes, key = qual_codes(tr, v), psi_codes(tr, v)
        for c in range(codes.shape[1]):
            key = td._refine(key, codes[:, c].astype(np.int64))
        cls: dict[int, list[list[int]]] = defaultdict(lambda: [[], []])
        for k in range(len(key)):
            cls[int(key[k])][0 if tr["good"][k] else 1].append(k)
        n = sym = 0
        for gs, bs in cls.values():
            if not gs or not bs:
                continue
            n += 1
            ra, rb = rows[tr["row"][gs[0]]], rows[tr["row"][bs[0]]]
            va, vb = tp.view(model.states[ra[0]]), tp.view(model.states[rb[0]])
            if any(_image(va, f, ra[1]) == _image(vb, lambda r, c: (r, c), rb[1])
                   for f in _grid_syms(va["size"][0])):
                sym += 1
        res[v] = {"conflicting_classes": n, "first_pair_grid_symmetric": sym}
        print(op, v, res[v], flush=True)
    (out / "dir_unsat_symmetry.json").write_text(json.dumps(
        {"pool_dir": str(pool_dir), "pool_features": len(names), **res}, indent=1))
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["pool", "select", "score", "generalize", "fewshot", "symcheck"])
    ap.add_argument("--op", default="pickup", choices=["pickup", "drop", "task"])
    ap.add_argument("--dir", default=str(ROOT))
    ap.add_argument("--out", default=str(RES))
    ap.add_argument("--roots", type=int, default=100)
    ap.add_argument("--pool", default="pool", help="featuregen workspace under DIR/op")
    ap.add_argument("--sets", default="walls_new_2p,five_2p")
    ap.add_argument("--no-dist", action="store_true", help="drop Dist[...] features (Nick, Dec 21)")
    ap.add_argument("--no-bfs", action="store_true",
                    help="drop Dist[...] features over adj (shortest paths; Nick, Dec 21)")
    ap.add_argument("--deadline", type=float, default=None, help="unix time to stop refining")
    ap.add_argument("--variants", default=None, help="comma list (default chg,dir,dir_num)")
    ap.add_argument("--sel", default="sel", help="name of the evaluated selected-feature values")
    ap.add_argument("--ilp", action="store_true", help="solve with d2l_ilp (needs scipy)")
    a = ap.parse_args(argv)
    OPTS["ilp"] = a.ilp
    OPTS["no_dist"], OPTS["no_bfs"], OPTS["sel"] = a.no_dist, a.no_bfs, a.sel
    OPTS["deadline"], OPTS["variants"] = a.deadline, (a.variants.split(",") if a.variants else None)
    if a.cmd == "select":
        OPTS["progress"] = str(Path(a.out) / a.op / "progress.json")
        (Path(a.out) / a.op).mkdir(parents=True, exist_ok=True)
    root, out = Path(a.dir), Path(a.out) / a.op
    sets = a.sets.split(",")
    if a.cmd == "pool":
        pool(a.op, root, a.roots)
    elif a.cmd == "select":
        run_select(a.op, root / a.op / a.pool, out)
    elif a.cmd == "symcheck":
        run_symcheck(a.op, root / a.op / a.pool, out)
    elif a.cmd == "score":
        run_score(a.op, root, out)
    elif a.cmd == "generalize":
        run_generalize(a.op, root, out, sets)
    else:
        run_fewshot(a.op, root, out, sets, [0, 1, 2])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
