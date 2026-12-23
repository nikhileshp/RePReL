"""D2L description-logic features (GRL, Karia & Srivastava IJCAI-22) as a state abstraction of
the 4 x 4 RDDL Taxi set, scored against exact Q* with ``taxi_propose.score``.

D2L features are goal-relative, so each operator grounding is one PDDL instance per layout:
pickup(P) has goal (in P t), drop(P) has goal (delivered P). The D2L sample given to the C++
feature generator is every exact state of the operator (pre_o holds, beta_o does not) plus the
goal states one step away, with the model's legal transitions among them, so the feature values
come out on every exact row (no random sampling).

    # 1. PDDL problems + D2L sample files for all exact states
    uv run python -m reprel.rddl.taxi_d2l export --op pickup --dir D
    # 2. D2L feature generation (GHN venv, Python 3.8)
    GHN/grl_env/bin/python D/run_d2l.py --dir D/pickup --max-concept-size 9
    # 3. score (a) all features, (b) greedy subset with no unsafe abstract state
    uv run python -m reprel.rddl.taxi_d2l score --op pickup --dir D --out OUT

The abstract state of a row is the tuple of D2L feature values of its state in its instance.
Abstract actions: ``ground`` = the ground RDDL action (psi = identity), ``grl`` = GRL's own
action input (action name + for every parameter object its membership in each feature's
concept; DescriptionLogicMLP._encode_action_params).
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from reprel.domains.taxi import TAXI
from reprel.domains.taxi_layouts import DIRECTIONS

from . import taxi_exact as tx
from . import taxi_generalize as tg
from . import taxi_propose as tp
from .taxi_exact import OUT

T = "t"  # the taxi object in the PDDL domain
GHN_TAXI = Path("/home/nick/Projects/third_party/taxi_ghn")
GOAL = {"pickup": lambda p: f"(in {p} {T})", "drop": lambda p: f"(delivered {p})"}


# ------------------------------------------------------------------ RDDL state -> PDDL atoms
def _cell(name: str) -> tuple[int, int]:
    _, r, c = name.split("_")
    return int(r), int(c)


COORDS = {"on": False}  # variant 2: the RDDL grid embedding ROW(loc), COL(loc) as PDDL atoms
COORD_PREDICATES = "(row ?l ?r) (col ?l ?c) (succ-row ?r1 ?r2) (succ-col ?c1 ?c2)"


def grid_size(state) -> tuple[int, int]:  # noqa: ANN001
    cells = [_cell(o.name) for o in state.objects if o.type == "location"]
    return max(r for r, _ in cells) + 1, max(c for _, c in cells) + 1


def coord_objects(state) -> list[str]:  # noqa: ANN001
    if not COORDS["on"]:
        return []
    h, w = grid_size(state)
    return [f"r{i}" for i in range(h)] + [f"c{j}" for j in range(w)]


def domain_text() -> str:
    text = (GHN_TAXI / "taxi.domain.pddl").read_text()
    if not COORDS["on"]:
        return text
    old = "(in ?p ?t) (empty ?t) (delivered ?p))"
    if old not in text:
        raise ValueError("unexpected taxi.domain.pddl predicates block")
    return text.replace(old, f"(in ?p ?t) (empty ?t) (delivered ?p)\n                "
                             f"{COORD_PREDICATES})")


def statics(state) -> list[str]:  # noqa: ANN001
    """cell, adj (no wall atom between two free cells), taxi, passenger; with COORDS also
    row(l, r_i), col(l, c_j) (= ROW(l), COL(l) of the RDDL instance) and succ-row / succ-col."""
    locs = sorted(o.name for o in state.objects if o.type == "location")
    walls = {(a.args[0], a.args[1]) for a in state.atoms if a.pred == "wall"}
    out = [f"cell({x})" for x in locs] + [f"taxi({T})"]
    out += [f"passenger({p})" for p in sorted(state.objects_of_type("passenger"))]
    for x in locs:
        r, c = _cell(x)
        for d, (dr, dc) in DIRECTIONS.items():
            n = f"l_{r + dr}_{c + dc}"
            if (x, d) not in walls and n in locs:
                out.append(f"adj({x},{n})")
    if COORDS["on"]:
        h, w = grid_size(state)
        out += [f"row({x},r{_cell(x)[0]})" for x in locs]
        out += [f"col({x},c{_cell(x)[1]})" for x in locs]
        out += [f"succ-row(r{i},r{i + 1})" for i in range(h - 1)]
        out += [f"succ-col(c{j},c{j + 1})" for j in range(w - 1)]
    return out


def fluents(state) -> list[str]:  # noqa: ANN001
    out, carried = [], False
    for a in sorted(state.atoms, key=str):
        args = [T if x == TAXI else x for x in a.args]
        if a.pred in ("at", "in", "dest", "delivered"):
            out.append(f"{a.pred}({','.join(args)})")
            carried |= a.pred == "in"
    if not carried:
        out.append(f"empty({T})")
    return out


def layout_key(state) -> str:  # noqa: ANN001
    return "|".join(sorted(f"{a.args[0]}:{a.args[1]}" for a in state.atoms if a.pred == "wall"))


def problem_text(name: str, state, goal: str) -> str:  # noqa: ANN001
    objs = sorted(o.name for o in state.objects if o.type in ("location", "passenger")) + [T]
    objs += coord_objects(state)
    init = [f"({x.replace('(', ' ').replace(',', ' ').rstrip(')')})"
            for x in statics(state) + fluents(state)]
    return (f"(define (problem {name})\n(:domain taxi)\n(:objects {' '.join(objs)})\n(:init\n"
            + "\n".join(init) + f"\n)\n(:goal (and {goal}))\n)\n")


def export(op: str, root: Path, test_set: str | None = None) -> None:
    """One PDDL instance per (layout, P): problem file, D2L sample file, row index. With
    ``test_set``: the exact states of that taxi_generalize test set, into root/test_<set>/op."""
    d = root / op if test_set is None else root / f"test_{test_set}" / op
    d.mkdir(parents=True, exist_ok=True)
    (d / "taxi.domain.pddl").write_text(domain_text())
    rows, data = tp.load_rows(op) if test_set is None else tg.test_rows(op, test_set)
    model, qs = data["model"], data["q"]
    layouts: dict[str, int] = {}
    for i in range(len(model.states)):
        layouts.setdefault(layout_key(model.states[i]), len(layouts))
    instances = []
    for key in sorted(k for k in qs if k.startswith(op + "(")):
        p = key[key.index("(") + 1:-1]
        live = set(qs[key].states)
        opi = next(o for o in tx.operator_instances(model) if str(o) == key)
        goal = GOAL[op](p) if op != "task" else " ".join(
            GOAL["drop"](x) for x in sorted(model.states[0].objects_of_type("passenger")))
        by_layout: dict[int, list[int]] = defaultdict(list)
        for i in sorted(live):
            by_layout[layouts[layout_key(model.states[i])]].append(i)
        for lay, members in sorted(by_layout.items()):
            ids = {i: n for n, i in enumerate(members)}
            goals = []
            edges = set()
            for i in members:
                for _a, j, _r, _d in model.moves[i]:
                    if j == i:
                        continue  # illegal pickup/drop: no change in RDDL, inapplicable in PDDL
                    if j not in ids and opi.is_terminated(model.states[j], signature=_sig()):
                        ids[j] = len(ids)
                        goals.append(j)
                    if j in ids:
                        edges.add((ids[i], ids[j]))
            name = f"{op}_{p}_L{lay}"
            (d / f"{name}.problem.pddl").write_text(
                problem_text(name.replace("_", "-"), model.states[members[0]], goal))
            with open(d / f"{name}.sampled", "w") as f:
                goal_set = set(goals)
                for i, n in sorted(ids.items(), key=lambda kv: kv[1]):
                    s = model.states[i]
                    f.write(f"(N) {n} {int(i in goal_set)} 0 "
                            + " ".join(statics(s) + fluents(s)) + "\n")
                for a, b in sorted(edges):
                    f.write(f"(E) {a} {b}\n")
            instances.append({"name": name, "key": key, "P": p, "layout": lay,
                              "states": [i for i, _ in sorted(ids.items(), key=lambda kv: kv[1])],
                              "goals": goals})
            print(name, len(members), "states", len(goals), "goal states", len(edges), "edges",
                  flush=True)
    (d / "instances.json").write_text(json.dumps(
        {"op": op, "layouts": {v: k for k, v in layouts.items()}, "instances": instances}))


def _sig():  # noqa: ANN202
    from reprel.domains.taxi import TaxiDomain

    return TaxiDomain.predicates


# ------------------------------------------------------------------ D2L output
INF = 2147483647  # featuregen's value for an infinite distance


def read_matrix(d: Path) -> tuple[list[str], list[int], np.ndarray]:
    """Feature names, complexities, and the value matrix (sample states x features) written by
    the C++ featuregen. An infinite distance becomes 0, as GRL encodes it
    (DescriptionLogicMLP._encode_state_vector maps sys.maxsize to 0)."""
    lines = (d / "feature-info.io").read_text().splitlines()
    names = [n.replace(" ", "") for n in lines[0].split("\t")]
    comp = [int(x) for x in lines[1].split("\t")]
    mat = np.loadtxt(d / "feature-matrix.io", dtype=np.int64, ndmin=2)
    if mat.shape[1] != len(names):
        raise ValueError(f"matrix has {mat.shape[1]} columns, feature-info {len(names)}")
    mat[mat == INF] = 0
    return names, comp, mat


def grl_features(d: Path, names: list[str]) -> list[int]:
    """Columns of the features GRL feeds its network: features.io (D2L's list without Star)."""
    kept = [line.split("\t")[0].replace(" ", "") for line in (d / "features.io").read_text()
            .splitlines() if line.strip()]
    col = {n: k for k, n in enumerate(names)}
    missing = [k for k in kept if k not in col]
    if missing:
        raise ValueError(f"{len(missing)} features.io entries not in the matrix: {missing[:3]}")
    return [col[k] for k in kept]


NO_BFS = {"on": False}  # Nick, Dec 21: "Remove bfs related features and re run" (--no-bfs)


def kept_positions(names: list[str], gcols: list[int]) -> list[int]:
    """Positions (features.io order) of the features in use: all of them, or with NO_BFS every
    one except the Dist[C1;R;C2] whose relation walks the grid (taxi_d2l_maxsat.is_bfs).
    Training and test value matrices keep the full features.io columns; callers select these
    positions, so training and test columns stay aligned."""
    if not NO_BFS["on"]:
        return list(range(len(gcols)))
    from .taxi_d2l_maxsat import is_bfs

    return [k for k, c in enumerate(gcols) if not is_bfs(names[c])]


def state_table(d: Path, mat: np.ndarray) -> dict[tuple[str, int], np.ndarray]:
    """(operator grounding, model state index) -> row of D2L values."""
    inst = json.loads((d / "instances.json").read_text())["instances"]
    out, off = {}, 0
    for it in inst:
        for n, i in enumerate(it["states"]):
            out[(it["key"], i)] = mat[off + n]
        off += len(it["states"])
    if off != mat.shape[0]:
        raise ValueError(f"matrix has {mat.shape[0]} states, instances list {off}")
    return out


# ------------------------------------------------------------------ scoring
def view_key(v: dict) -> tuple:
    ps = tuple(sorted((p, x["at"], x["dest"], x["in_taxi"], x["delivered"])
                      for p, x in v["passengers"].items()))
    return (frozenset(v["free"]), v["taxi"], ps)


def pddl_params(v: dict, a: dict) -> tuple[str, list[str]]:
    """The PDDL action doing RDDL action ``a`` (move(t, from, to), pickup / dropoff(t, p, l))."""
    here = "l_{}_{}".format(*v["taxi"])
    if a["name"] == "move":
        return "move", [T, here, "l_{}_{}".format(*a["to"])]
    return ("pickup" if a["name"] == "pickup" else "dropoff"), [T, a["passenger"], here]


class GRLParams:
    """Per (exact state, P): each object's membership in each feature's concept, from
    membership.py (GHN's DL evaluator). GRL's action input is the action name plus, for every
    parameter, this membership vector over the features in use."""

    def __init__(self, d: Path, data: dict, n_feat: int) -> None:
        packed = np.load(d / "grl_membership.npy")
        objs = json.loads((d / "grl_objects.json").read_text())
        inst = json.loads((d / "instances.json").read_text())["instances"]
        model = data["model"]
        self.index: dict[tuple, tuple[dict, int]] = {}
        self.packed, self.n_feat, off = packed, n_feat, 0
        for it, ob in zip(inst, objs, strict=True):
            oi = {o: k for k, o in enumerate(ob)}
            for n, i in enumerate(it["states"]):
                self.index[(view_key(tp.view(model.states[i])), it["P"])] = (oi, off + n)
            off += len(it["states"])

    def bits(self, v: dict, P: str, a: dict, pos: list[int]) -> tuple[str, bytes]:
        oi, r = self.index[(view_key(v), P)]
        name, params = pddl_params(v, a)
        m = np.unpackbits(self.packed[r], axis=1, count=self.n_feat)
        return name, np.packbits(m[[oi[o] for o in params]][:, pos]).tobytes()

    def row_bits(self, rows: list, data: dict) -> np.ndarray:
        """rows x features: 3-bit code of the three parameters' memberships (for the search)."""
        model = data["model"]
        out = np.zeros((len(rows), self.n_feat), dtype=np.uint8)
        views: dict[int, dict] = {}
        for k, (i, p, a, _key) in enumerate(rows):
            v = views.setdefault(i, tp.view(model.states[i]))
            oi, r = self.index[(view_key(v), p)]
            _, params = pddl_params(v, tp.action_view(a))
            m = np.unpackbits(self.packed[r], axis=1, count=self.n_feat)[[oi[o] for o in params]]
            out[k] = m[0] * 4 + m[1] * 2 + m[2]
        return out


def psi_cell(s: dict, P: str, a: dict) -> tuple:
    """The ground RDDL action: target cell of a move (absolute, map-specific) or passenger."""
    return (a.get("to"), a.get("passenger"))


def psi_dir(s: dict, P: str, a: dict) -> tuple:
    """Move offset, as MOVE_DIR in taxi_baselines (the psi of the other rows)."""
    if a["name"] != "move":
        return (0, 0)
    r, c = s["taxi"]
    return (a["to"][0] - r, a["to"][1] - c)


PSIS = ("dir", "grl", "cell")


def score_columns(op: str, cols: list[int], table: dict, rows: list, data: dict,
                  psi: str = "dir", grl: GRLParams | None = None,
                  pos: list[int] | None = None) -> dict:
    """taxi_propose.score on the abstraction state -> D2L values[cols], with psi = ``dir`` (move
    offset), ``cell`` (the RDDL action itself) or ``grl`` (GRL's action input over the features
    at ``pos`` in features.io order).

    The candidate's single phi/psi functions are table lookups keyed by the state view, so the
    scoring code is taxi_propose.score unchanged."""
    look = Lookup()
    look.add({k: v[cols] for k, v in table.items()}, data, grl)
    cand, fns = look.cand(list(range(len(cols))), psi, pos)
    with _patched(fns):
        return tp.score(op, cand, rows, data)


def _codes(a: np.ndarray) -> np.ndarray:
    return np.unique(a, return_inverse=True)[1].reshape(-1).astype(np.int64)


def _refine(cur: np.ndarray, code: np.ndarray) -> np.ndarray:
    return _codes(cur * (int(code.max()) + 1) + code)


class FastUnsafe:
    """The unsafe test of taxi_propose.score, vectorised for the greedy search. Abstract action
    = action name + move offset (dir) or + parameter memberships (``abits``, grl); features
    are added incrementally (ids refined column by column)."""

    def __init__(self, rows: list, data: dict, table: dict, psi: str,
                 abits: np.ndarray | None = None) -> None:
        qs, model = data["q"], data["model"]
        sid: dict[tuple, int] = {}
        self.state = np.array([sid.setdefault((key, i), len(sid)) for i, _p, _a, key in rows])
        names = [a.split("(")[0] for _i, _p, a, _k in rows]
        if psi == "dir":
            base = [(n,) + psi_dir(tp.view(model.states[i]), p, tp.action_view(a))
                    for n, (i, p, a, _k) in zip(names, rows, strict=True)]
        elif psi == "cell":
            base = [a for _i, _p, a, _k in rows]
        else:
            base = names
        self.b0 = _codes(np.array([str(b) for b in base]))
        loss = np.array([max(qs[key].q[i].values()) - qs[key].q[i][a] for i, _p, a, key in rows])
        self.bad = (loss > 1e-6).astype(np.int64)
        order = sorted(sid, key=sid.get)
        vals = np.stack([table[k] for k in order])  # states x features
        self.xcode = np.stack([_codes(vals[:, j]) for j in range(vals.shape[1])], axis=1)
        self.abits = abits
        self.n = len(order)

    def ids(self, cols: list[int], pos: list[int] | None) -> tuple[np.ndarray, np.ndarray]:
        x = np.zeros(self.n, dtype=np.int64)
        b = self.b0
        for c in cols:
            x = _refine(x, self.xcode[:, c])
        if self.abits is not None:
            for k in pos or []:
                b = _refine(b, self.abits[:, k].astype(np.int64))
        return x, b

    def evaluate_ids(self, xs: np.ndarray, b: np.ndarray) -> tuple[int, int, int]:
        """(#unsafe abstract states, #ground states in them, #abstract states)."""
        nx = int(xs.max()) + 1
        size = np.bincount(xs, minlength=nx)
        x_row = xs[self.state]
        g = _codes(x_row * (int(b.max()) + 1) + b)
        ng = int(g.max()) + 1
        # a group (x, b) is safe when every member state of x has it and all its rows are optimal
        pairs = np.unique(g * self.n + self.state)
        n_mem = np.bincount(pairs // self.n, minlength=ng)
        bad = np.bincount(g, weights=self.bad, minlength=ng)
        gx = np.zeros(ng, dtype=np.int64)
        gx[g] = x_row
        ok = (n_mem == size[gx]) & (bad == 0)
        safe = np.zeros(nx, dtype=bool)
        safe[gx[ok]] = True
        return int((~safe).sum()), int(size[~safe].sum()), nx

    def evaluate(self, cols: list[int], pos: list[int] | None = None) -> tuple[int, int, int]:
        return self.evaluate_ids(*self.ids(cols, pos))


def greedy(fu: FastUnsafe, cand: list[int], pos_of: dict[int, int] | None = None,
           log=print) -> list[int]:  # noqa: ANN001
    """Forward greedy: add the feature leaving the fewest ground states in unsafe abstract
    states (ties: fewer abstract states, lower column = lower D2L complexity) until none is
    unsafe or no feature helps; then (if 0 unsafe) drop features whose removal keeps 0 unsafe."""
    chosen: list[int] = []
    x, b = fu.ids([], None)
    cur = fu.evaluate_ids(x, b)
    while cur[0]:
        best = None
        for c in cand:
            if c in chosen:
                continue
            x2 = _refine(x, fu.xcode[:, c])
            b2 = _refine(b, fu.abits[:, pos_of[c]].astype(np.int64)) if pos_of else b
            u, us, nx = fu.evaluate_ids(x2, b2)
            k = (us, nx, c)
            if best is None or k < best[0]:
                best = (k, c, (u, us, nx), x2, b2)
        if best is None or best[2][1] >= cur[1]:
            log("greedy: no feature reduces the unsafe states; stop")
            break
        chosen.append(best[1])
        cur, x, b = best[2], best[3], best[4]
        log(f"  +col {best[1]}: unsafe {cur[0]} ({cur[1]} states), {cur[2]} abstract states")
    if cur[0] == 0:
        for c in list(reversed(chosen)):
            rest = [y for y in chosen if y != c]
            if fu.evaluate(rest, [pos_of[y] for y in rest] if pos_of else None)[0] == 0:
                chosen = rest
                log(f"  -col {c}: still 0 unsafe")
    return chosen


def all_label(root: Path) -> str:
    """'all_d2l_k9' for root .../rddl4x4_k9, 'all_d2l_k5' for .../rddl4x4_k5."""
    return "all_d2l_" + root.name.split("_")[1]


def ten_by_ten_size() -> int:
    return sum(1 for line in (GHN_TAXI / "feat_k9" / "features.io").read_text().splitlines()
               if line.strip())


def run_score(op: str, root: Path, out: Path, psis: tuple[str, ...] = PSIS) -> None:
    d = root / op
    out.mkdir(parents=True, exist_ok=True)
    names, comp, mat = read_matrix(d)
    gcols = grl_features(d, names)
    pos_of = {c: k for k, c in enumerate(gcols)}
    n_io = len(gcols)
    gcols = [gcols[k] for k in kept_positions(names, gcols)]
    print(f"features.io {n_io}, in use {len(gcols)} (no_bfs={NO_BFS['on']})", flush=True)
    table = state_table(d, mat)
    rows, data = tp.load_rows(op)
    missing = {(key, i) for i, _p, _a, key in rows} - set(table)
    if missing:
        raise ValueError(f"{len(missing)} exact states without D2L values")
    grl = GRLParams(d, data, n_io)
    res: dict = {"op": op, "set": tp.SET, "d2l_features_generated": len(names),
                 "grl_features": len(gcols), "features_io": n_io, "no_bfs": NO_BFS["on"], "ten_by_ten_k9_features": ten_by_ten_size(),
                 "exact_states": len({(k, i) for i, _p, _a, k in rows}), "rows": len(rows),
                 "psi": {"dir": "name + move offset (taxi_baselines MOVE_DIR)",
                         "grl": "name + per-parameter concept membership (GRL)",
                         "cell": "the ground RDDL action (absolute target cell)"},
                 "results": {}}

    def put(label: str, cols: list[int], psi: str) -> None:
        t0 = time.time()
        r = score_columns(op, cols, table, rows, data, psi, grl, [pos_of[c] for c in cols])
        res["results"][f"{label}/{psi}"] = {"features": len(cols), **r}
        print(f"{label:>14} psi={psi:5} #f={len(cols):4} states={r['abstract_states']:6} "
              f"actions={r['abstract_actions']:6} unsafe={r['unsafe']:5} "
              f"max_loss={r['max_loss']:.4g} mean_dev={r['mean_dev']:.4g} "
              f"({time.time() - t0:.0f}s)", flush=True)

    subsets = {}
    for psi in psis:
        abits = grl.row_bits(rows, data) if psi == "grl" else None
        fu = FastUnsafe(rows, data, table, psi, abits)
        pos = pos_of if psi == "grl" else None
        put(all_label(root), gcols, psi)
        fast_all = fu.evaluate(gcols, [pos_of[c] for c in gcols] if pos else None)
        if fast_all[0] != res["results"][f"{all_label(root)}/{psi}"]["unsafe"]:
            raise RuntimeError(f"fast scorer disagrees with score(): {fast_all}")
        if psi == "cell":
            continue  # map-specific actions; no subset search
        print(f"greedy, psi={psi}:", flush=True)
        sub = greedy(fu, gcols, pos)
        put("greedy", sub, psi)
        fast_sub = fu.evaluate(sub, [pos_of[c] for c in sub] if pos else None)
        if fast_sub[0] != res["results"][f"greedy/{psi}"]["unsafe"]:
            raise RuntimeError(f"fast scorer disagrees with score(): {fast_sub}")
        subsets[psi] = sub
        (out / f"features_greedy_{psi}.txt").write_text(
            "".join(f"{names[c]}\t{comp[c]}\n" for c in sub))
    (out / "features_all.txt").write_text("".join(f"{names[c]}\t{comp[c]}\n" for c in gcols))
    res["greedy_subsets"] = {k: [names[c] for c in v] for k, v in subsets.items()}
    (out / "scores.json").write_text(json.dumps(res, indent=1, default=list))


class Lookup:
    """phi / psi as table lookups over several state sets (training + test), keyed by view."""

    def __init__(self) -> None:
        self.vals: dict[tuple, np.ndarray] = {}
        self.grl: list[GRLParams] = []

    def add(self, table: dict, data: dict, grl: GRLParams) -> None:
        model = data["model"]
        for (key, i), v in table.items():
            self.vals[(view_key(tp.view(model.states[i])), key[key.index("(") + 1:-1])] = v
        self.grl.append(grl)

    def cand(self, pos: list[int], psi: str,
             gpos: list[int] | None = None) -> tuple[dict, dict]:
        """phi = values at ``pos``; psi_grl uses features.io positions ``gpos`` (default pos)."""
        gpos = pos if gpos is None else gpos

        def phi(s: dict, P: str) -> tuple:
            return tuple(int(x) for x in self.vals[(view_key(s), P)][pos])

        def psi_grl(s: dict, P: str, a: dict) -> tuple:
            k = (view_key(s), P)
            g = next(g for g in self.grl if k in g.index)
            return g.bits(s, P, a, gpos)

        fns = {"#phi": phi, "#cell": psi_cell, "#dir": psi_dir, "#grl": psi_grl}
        return ({"phi": [{"name": "d2l", "code": "#phi"}],
                 "psi": [{"name": psi, "code": "#" + psi}]}, fns)


def run_generalize(op: str, root: Path, out: Path, sets: list[str]) -> dict:
    """Zero-shot transfer of the D2L abstractions with taxi_generalize.policy / transfer: the
    test values are the TRAINING features.io evaluated on the test states (membership.py)."""
    d = root / op
    names, _comp, mat = read_matrix(d)
    gcols = grl_features(d, names)
    fnames = [names[c] for c in gcols]
    rows, data = tp.load_rows(op)
    look = Lookup()
    look.add(state_table(d, mat[:, gcols]), data, GRLParams(d, data, len(gcols)))
    sc = json.loads((out / "scores.json").read_text())
    reps = {all_label(root): kept_positions(names, gcols)}
    for psi, sub in sc["greedy_subsets"].items():
        reps[f"greedy_{psi}"] = [fnames.index(n) for n in sub]
    path = out / "generalize.json"
    report = json.loads(path.read_text()) if path.exists() else {}
    pis = {}
    for rep, pos in reps.items():
        for psi in ("dir", "grl"):
            cand, fns = look.cand(pos, psi)
            with _patched(fns):
                pis[(rep, psi)] = tg.policy(cand, rows, data)
    for s in sets:
        td = root / f"test_{s}" / op
        if (td / "grl_features.txt").read_text().strip() != (d / "features.io").as_posix():
            raise ValueError(f"{td} was not evaluated with the training features.io")
        trows, tdata = tg.test_rows(op, s)
        tvals = np.load(td / "grl_values.npy")
        look.add(state_table(td, tvals), tdata, GRLParams(td, tdata, len(gcols)))
        for rep, pos in reps.items():
            for psi in ("dir", "grl"):
                cand, fns = look.cand(pos, psi)
                with _patched(fns):
                    t = tg.transfer(cand, pis[(rep, psi)], trows, tdata)
                    r = tp.score(op, cand, trows, tdata)
                t.update({"features": len(pos), "train_policy_states": len(pis[(rep, psi)]),
                          "test_abstract_states": r.get("abstract_states"),
                          "test_unsafe": r.get("unsafe")})
                report.setdefault(f"{rep}/{psi}", {})[s] = t
                print(op, s, f"{rep}/{psi}", {k: (round(v, 4) if isinstance(v, float) else v)
                                              for k, v in t.items()}, flush=True)
        path.write_text(json.dumps(report, indent=1, default=list))
    return report


class _patched:
    """Route taxi_propose / taxi_generalize compile_fn to the lookup functions."""

    def __init__(self, fns: dict) -> None:
        self.fns = fns

    def __enter__(self) -> None:
        self.saved = (tp.compile_fn, tg.compile_fn)
        tp.compile_fn = tg.compile_fn = lambda code: self.fns[code]

    def __exit__(self, *exc: object) -> None:
        tp.compile_fn, tg.compile_fn = self.saved


def run_fewshot(op: str, root: Path, out: Path, sets: list[str], seeds: list[int],
                psi: str = "dir") -> dict:
    """Few-shot as taxi_fewshot (TestMDP, train_values, run unchanged; phi/psi are the D2L
    lookups): (a) all k=9 features, (b) the greedy subset searched with the same psi."""
    from . import taxi_fewshot as tf

    d = root / op
    names, _comp, mat = read_matrix(d)
    gcols = grl_features(d, names)
    fnames = [names[c] for c in gcols]
    rows, data = tp.load_rows(op)
    look = Lookup()
    look.add(state_table(d, mat[:, gcols]), data, GRLParams(d, data, len(gcols)))
    sc = json.loads((out / "scores.json").read_text())
    reps = {all_label(root): kept_positions(names, gcols),
            f"greedy_{psi}": [fnames.index(n) for n in sc["greedy_subsets"][psi]]}
    report: dict = {"checkpoints": list(tf.CHECKPOINTS), "unit": "environment steps",
                    "alpha": tf.ALPHA,
                    "epsilon": tf.EPSILON, "max_steps": tf.MAX_STEPS, "seeds": seeds,
                    "psi": psi, "no_bfs": NO_BFS["on"], "runs": {}}
    path = out / "fewshot_steps.json"  # fewshot.json = the earlier run in episodes
    for s in sets:
        td = root / f"test_{s}" / op
        trows, tdata = tg.test_rows(op, s)
        look.add(state_table(td, np.load(td / "grl_values.npy")), tdata,
                 GRLParams(td, tdata, len(gcols)))
        for rep, pos in reps.items():
            name = f"D2L {rep} ({len(pos)} features)"
            cand, fns = look.cand(pos, psi)
            with _patched(fns):
                mdp = tf.TestMDP(cand, trows, tdata)
                init = tf.train_values(cand, rows, data)
            mdp.default = float(np.mean(list(init.values())))
            res = {}
            for mode, q0 in (("transfer", init), ("scratch", {})):
                succs: list[list[float]] = [[] for _ in seeds]
                curves = [tf.run(cand, q0, mdp, sd, sc) for sd, sc in zip(seeds, succs,
                                                                         strict=True)]
                res[mode] = {"mean": np.mean(curves, axis=0).round(4).tolist(),
                             "per_seed": curves,
                             "success_mean": np.mean(succs, axis=0).round(4).tolist(),
                             "success_per_seed": succs}
                print(op, s, name, mode, "opt", res[mode]["mean"], "succ",
                      res[mode]["success_mean"], flush=True)
            report["runs"].setdefault(s, {})[name] = res
            path.write_text(json.dumps(report, indent=1))
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["export", "score", "generalize", "fewshot"])
    ap.add_argument("--op", default="pickup", choices=["pickup", "drop", "task"])
    ap.add_argument("--dir", default=str(GHN_TAXI / "rddl4x4_k9"))
    ap.add_argument("--out", default=str(OUT / "abstractions/d2l_k9"))
    ap.add_argument("--set", default=None,
                    help="export: a taxi_generalize test set; generalize: comma list")
    ap.add_argument("--coords", action="store_true",
                    help="variant 2: grid coordinates as PDDL atoms (default dirs get _coords)")
    ap.add_argument("--no-bfs", action="store_true",
                    help="drop the Dist features over adj (BFS through the map); default out "
                         "gets _nobfs")
    a = ap.parse_args(argv)
    if a.no_bfs:
        NO_BFS["on"] = True
        a.out = a.out.rstrip("/") + "_nobfs" if a.out == str(OUT / "abstractions/d2l_k9") else a.out
    if a.coords:
        COORDS["on"] = True
        a.dir = a.dir.rstrip("/") + "_coords" if a.dir == str(GHN_TAXI / "rddl4x4_k9") else a.dir
        a.out = a.out.rstrip("/") + "_coords" if a.out == str(OUT / "abstractions/d2l_k9") else a.out
    if a.cmd == "export":
        export(a.op, Path(a.dir), a.set)
    elif a.cmd == "score":
        run_score(a.op, Path(a.dir), Path(a.out) / a.op)
    elif a.cmd == "generalize":
        run_generalize(a.op, Path(a.dir), Path(a.out) / a.op, a.set.split(","))
    else:
        run_fewshot(a.op, Path(a.dir), Path(a.out) / a.op,
                    (a.set or "walls_new_2p,five_2p").split(","), [0, 1, 2])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
