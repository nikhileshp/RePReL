"""D2L on the operators of Blocksworld, Hanoi and Logistics: description-logic features and their
selection (Frances, Bonet & Geffner, AAAI 2021), scored like every other abstraction.

Features come from DLPlan (Drexler, Frances & Seipp), not a project dependency:
    uv run --with dlplan --with python-sat python -m reprel.rddl.planning_d2l hanoi move_disk
Vocabulary: the domain's predicates, one unary static predicate p_X per operator parameter (D2L's
goal concept), one per object type, the truck as a constant. Complexity limit k. Transitive
closures and distances over the domain's own relations (blocks above X, smaller disks) are
allowed: they follow a relation, they do not simulate moves.

As in D2L policies a state feature enters the abstract state as zero / non-zero, and the abstract
action is the action's name plus the sign of the change it makes to every selected feature.

Selection on the training instances:
  greedy   add the feature that leaves the fewest training states without a shared optimal
           abstract action (ties: fewer abstract states, then lower complexity); at the end drop
           features that are not needed
  maxsat   D2L's weighted Max-SAT with Good fixed to "optimal under exact Q*": the features of
           least total complexity that separate every optimal transition from every other one and
           every goal state from every other state; clauses are added lazily
D2L's abstract action reads the next state, which the LLM's features may not. The control without
it (third argument "static") uses "argument i of the action is in concept C" instead.
"""

from __future__ import annotations

import json
import sys
import time
from functools import cache

import numpy as np

from . import planning_eval as pe
from . import planning_features as pf
from .paths import ABSTRACTIONS, place
from .planning_domains import DOMS, TRUCK
from .planning_exact import moves_of, reachable

D2L = f"{ABSTRACTIONS}/d2l"
INF = 2147483647
SAMPLE = 4000  # states given to the feature generator (all training states if fewer)


class Encoder:
    """States of a domain as DLPlan states, one DLPlan instance per (instance, grounding)."""

    def __init__(self, dom_name: str, op_name: str) -> None:
        import dlplan.core as dc

        self.dc, self.dom = dc, DOMS[dom_name]
        self.spec = next(o for o in self.dom.operators if o.name == op_name)
        s0 = self.dom.starts(self.dom.sets["train"][0])[0]
        self.types = sorted({o.type for o in s0.objects if o.name != TRUCK})
        # static: the same atoms in every state of an instance (Logistics' dest differs by start)
        self.static = {p for p in self.dom.static_predicates if all(
            len({frozenset(s.atoms_with(p)) for s in reachable(self.dom, i)}) == 1
            for i in self.dom.sets["train"])}
        self.vocab = dc.VocabularyInfo()
        for p, slots in self.dom.predicates.items():
            self.vocab.add_predicate(p, len(slots), p in self.static)
        if len(self.types) > 1:
            for t in self.types:
                self.vocab.add_predicate(f"t_{t}", 1, True)
        for r in self.spec.roles:
            self.vocab.add_predicate(f"p_{r}", 1, True)
        if any(o.name == TRUCK for o in s0.objects):
            self.vocab.add_constant(TRUCK)
        self.factory = dc.SyntacticElementFactory(self.vocab)
        self.n_inst = self.n_state = 0

    def states(self, inst: str, args: tuple[str, ...]) -> tuple[list, list[str]]:
        """DLPlan states of every reachable state of ``inst``, and the object names by index."""
        all_states = reachable(self.dom, inst)
        s0 = all_states[0]
        info = self.dc.InstanceInfo(self.n_inst, self.vocab)
        self.n_inst += 1
        objs = [o.name for o in s0.objects]
        for o in objs:
            info.add_object(o)
        if len(self.types) > 1:
            for o in s0.objects:
                if o.name != TRUCK:
                    info.add_static_atom(f"t_{o.type}", [o.name])
        for r, a in zip(self.spec.roles, args, strict=True):
            info.add_static_atom(f"p_{r}", [a])
        static = self.static
        for a in s0.atoms:
            if a.pred in static:
                info.add_static_atom(a.pred, list(a.args))
        atoms: dict = {}
        out = []
        for s in all_states:
            row = []
            for a in s.atoms:
                if a.pred not in static:
                    if a not in atoms:
                        atoms[a] = info.add_atom(a.pred, list(a.args))
                    row.append(atoms[a])
            out.append(self.dc.State(self.n_state, info, row))
            self.n_state += 1
        return out, objs


@cache
def encoder(dom_name: str, op_name: str) -> Encoder:
    return Encoder(dom_name, op_name)


@cache
def dl_states(dom_name: str, op_name: str, inst: str, args: tuple[str, ...]) -> tuple[list, list]:
    return encoder(dom_name, op_name).states(inst, args)


def generate(train: pf.Data, k: int) -> list:
    """All DLPlan features up to complexity k that are not constant on the training states,
    by complexity."""
    import dlplan.generator as dg

    enc = encoder(train.dom.name, train.members[0][0].spec.name)
    states = [dl_states(enc.dom.name, enc.spec.name, i, op.args)[0][s]
              for op, i, s in train.members]
    if len(states) > SAMPLE:
        pick = np.random.default_rng(0).choice(len(states), SAMPLE, replace=False)
        states = [states[i] for i in sorted(pick)]
    bools, nums, _, _ = dg.generate_features(
        enc.factory, states, concept_complexity_limit=k, role_complexity_limit=k,
        boolean_complexity_limit=k, count_numerical_complexity_limit=k,
        distance_numerical_complexity_limit=k, time_limit=600, feature_limit=20000)
    return sorted([*bools, *nums], key=lambda f: (f.compute_complexity(), str(f)))


def parse(dom_name: str, op_name: str, names: list[str]) -> list:
    f = encoder(dom_name, op_name).factory
    return [f.parse_boolean(n) if n.startswith("b_") else f.parse_numerical(n) for n in names]


class Values:
    """Feature values at a data set's members (``src``) and after each row's action (``dst``)."""

    def __init__(self, data: pf.Data, feats: list) -> None:
        enc = encoder(data.dom.name, data.members[0][0].spec.name)
        cache_ = enc.dc.DenotationsCaches()
        first = np.searchsorted(data.row_m, np.arange(data.n + 1))
        self.src = np.zeros((data.n, len(feats)), np.int32)
        self.dst = np.zeros((len(data.row_m), len(feats)), np.int32)
        groups: dict[tuple, list[int]] = {}
        for m, (op, inst, _) in enumerate(data.members):
            groups.setdefault((inst, op.args), []).append(m)
        for (inst, args), ms in groups.items():
            states, _ = dl_states(enc.dom.name, enc.spec.name, inst, args)
            moves = moves_of(data.dom, inst)
            rows, nxt = [], []
            for m in ms:
                i = data.members[m][2]
                succ = dict(moves[i])
                for r in range(first[m], first[m + 1]):
                    rows.append(r)
                    nxt.append(succ[data.actions[r]])
            here = [data.members[m][2] for m in ms]
            need = sorted({*here, *nxt})
            val = np.zeros((len(states), len(feats)), np.int32)
            for f, feat in enumerate(feats):
                val[need, f] = [int(feat.evaluate(states[i], cache_)) for i in need]
            self.src[ms] = val[here]
            self.dst[rows] = val[nxt]
        self.nz = (self.src != 0).astype(np.int8)
        self.chg = (np.sign(self.dst.astype(np.int64) - self.src[data.row_m]) + 1).astype(np.int8)

    def codes(self, cols: list[int]) -> tuple[list[np.ndarray], list[np.ndarray]]:
        return [self.nz[:, c] for c in cols], [self.chg[:, c] for c in cols]


# ------------------------------------------------------------------ action features without s'
def concept_of(name: str) -> str | None:
    """The concept a feature counts or tests; None for roles, distances and nullary atoms."""
    for head in ("b_empty(", "n_count("):
        if name.startswith(head) and name[len(head):].startswith("c_"):
            return name[len(head):-1]
    return None


def arg_inputs(data: pf.Data, concepts: list) -> np.ndarray:
    """[row, slot, concept]: argument ``slot`` of the row's action is in the concept."""
    enc = encoder(data.dom.name, data.members[0][0].spec.name)
    cache = enc.dc.DenotationsCaches()
    out = np.zeros((len(data.row_m), 2, len(concepts)), bool)
    first = np.searchsorted(data.row_m, np.arange(data.n + 1))
    args = [a[a.index("(") + 1:-1].split(",") for a in data.actions]
    for m, (op, inst, i) in enumerate(data.members):
        states, objs = dl_states(enc.dom.name, enc.spec.name, inst, op.args)
        index = {o: k for k, o in enumerate(objs)}
        has = np.zeros((len(objs), len(concepts)), bool)
        for c, con in enumerate(concepts):
            has[con.evaluate(states[i], cache).to_sorted_vector(), c] = True
        for r in range(first[m], first[m + 1]):
            for slot, o in enumerate(args[r]):
                out[r, slot] = has[index[o]]
    return out


def distinct(a: np.ndarray) -> np.ndarray:
    """Columns that are neither constant nor a copy of an earlier one."""
    _, first = np.unique(a, axis=1, return_index=True)
    return np.array([c for c in sorted(first) if a[:, c].min() != a[:, c].max()], dtype=int)


class Static:
    """The same features without the next state: a state feature is zero / non-zero, an action
    feature is "argument i is in concept C" for the concepts of the pool. Selected with the search
    of the rule list (``planning_features.search``)."""

    def __init__(self, train: pf.Data, feats: list) -> None:
        self.dom, self.op = train.dom.name, train.members[0][0].spec.name
        self.train, self.feats = train, feats

    def select(self) -> tuple[list[str], list[str], tuple[int, int, int]]:
        nz = Values(self.train, self.feats).nz
        phi = {str(self.feats[c]): nz[:, c].astype(np.int64) for c in distinct(nz)}
        names = list(dict.fromkeys(c for f in self.feats if (c := concept_of(str(f)))))
        fac = encoder(self.dom, self.op).factory
        mem = arg_inputs(self.train, [fac.parse_concept(n) for n in names])
        psi = {f"arg{s}:{names[c]}": mem[:, s, c].astype(np.int64)
               for s in range(2) for c in distinct(mem[:, s])}
        return pf.search(self.train, phi, psi, log=lambda s: print("   ", s, flush=True))


def static_codes(train: pf.Data, data: pf.Data, phi: list[str], psi: list[str]
                 ) -> tuple[tuple, tuple]:
    dom, op = train.dom.name, train.members[0][0].spec.name
    feats = parse(dom, op, phi)
    fac = encoder(dom, op).factory
    concepts = [fac.parse_concept(n.split(":", 1)[1]) for n in psi]
    x, b = [], []
    for d in (train, data):
        nz = Values(d, feats).nz
        mem = arg_inputs(d, concepts)
        x.append([nz[:, c] for c in range(len(phi))])
        b.append([d.row_name, *(mem[:, int(n[3]), c].astype(np.int64)
                                for c, n in enumerate(psi))])
    return (pf.codes(*x, train.n, data.n), pf.codes(*b, len(train.row_m), len(data.row_m)))


def add_static(dom_name: str, op_name: str, ks: tuple[int, ...] = (5, 9)) -> None:
    path = place(dom_name, D2L, f"{dom_name}_{op_name}.json")
    out = json.loads(path.read_text())
    train, tests = load(dom_name, op_name)
    for k in ks:
        f, g, cur = Static(train, generate(train, k)).select()
        r = {"k": k, "phi": f, "psi": g, "abstract_states": cur[1], "unsafe": cur[2],
             "uncovered": cur[0], "test": {n: pe.evaluate(train, d, *static_codes(train, d, f, g))
                                           for n, d in tests.items()}}
        out["methods"][f"dl_static_k{k}"] = r
        print("static", k, json.dumps(r), flush=True)
    path.write_text(json.dumps(out, indent=1))


def _score(data: pf.Data, v: Values, cols: list[int]) -> tuple[int, int, int]:
    x, b = v.codes(cols)
    return pf.failing(pf.ids(x, data.n),
                      pf.pairs(data, pf.ids([data.row_name, *b], len(data.row_m))))


def greedy(data: pf.Data, v: Values, max_steps: int = 40, log=print) -> list[int]:  # noqa: ANN001
    chosen: list[int] = []
    x, b = np.zeros(data.n, np.int64), pf.ids([data.row_name], len(data.row_m))
    cur = pf.failing(x, pf.pairs(data, b))
    while cur[0] and len(chosen) < max_steps:
        best = None
        for c in range(v.nz.shape[1]):
            r = pf.failing(np.unique(x * 2 + v.nz[:, c], return_inverse=True)[1],
                           pf.pairs(data, np.unique(b * 3 + v.chg[:, c], return_inverse=True)[1]))
            if best is None or (r[0], r[1]) < best[0]:
                best = ((r[0], r[1]), c, r)
        if best[2][0] >= cur[0]:
            break
        cur = best[2]
        chosen.append(best[1])
        x = np.unique(x * 2 + v.nz[:, best[1]], return_inverse=True)[1]
        b = np.unique(b * 3 + v.chg[:, best[1]], return_inverse=True)[1]
        log(f"    + feature {best[1]}: uncovered {cur[0]}, states {cur[1]}, unsafe {cur[2]}")
    return chosen


def _conflicts(key: np.ndarray, good: np.ndarray) -> list[tuple[int, int]]:
    """One (good, bad) pair of rows per class of ``key`` that holds both."""
    kg, ig = np.unique(key[good], return_index=True)
    kb, ib = np.unique(key[~good], return_index=True)
    _, a, b = np.intersect1d(kg, kb, return_indices=True)
    return list(zip(np.flatnonzero(good)[ig[a]], np.flatnonzero(~good)[ib[b]], strict=True))


def unique_rows(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``np.unique(a, axis=0, return_inverse=True)``, through a hash of each row."""
    w = np.random.default_rng(1).integers(1, 2**60, a.shape[1], dtype=np.int64)
    h = np.concatenate([a[i:i + 4096].astype(np.int64) @ w for i in range(0, len(a), 4096)])
    _, first, inv = np.unique(h, return_index=True, return_inverse=True)
    u, back = np.unique(a[first], axis=0, return_inverse=True)
    return u, back.reshape(-1)[inv]


def maxsat(data: pf.Data, v: Values, cost: list[int], seconds: float, log=print) -> dict:  # noqa: ANN001
    from pysat.examples.rc2 import RC2
    from pysat.formula import WCNF

    n = len(cost)
    # a transition's code per feature: zero / non-zero before it and the sign of its change
    code, cls = unique_rows(3 * v.nz[data.row_m] + v.chg)
    # rows that agree on every feature and the name are one transition
    key = cls * (data.row_name.max() + 1) + data.row_name
    u, inv = np.unique(key, return_inverse=True)
    has_good, has_bad = (np.bincount(inv, weights=w) > 0 for w in (data.row_opt, ~data.row_opt))
    goal = np.unique(v.dst[data.row_next == -1] != 0, axis=0)
    live = np.unique(v.nz, axis=0).astype(bool)
    both = {tuple(g) for g in goal} & {tuple(s) for s in live}
    stats = {"pool": n, "transitions": len(key), "transition_classes": len(u)}
    mixed = has_good & has_bad
    if mixed.any() or both:  # no exact solution: leave out what no feature separates
        stats |= {"exact": False, "goal_pairs": len(both), "left_out_classes": int(mixed.sum()),
                  "left_out_rows": int(mixed[inv].sum()),
                  "share_of_rows": float(mixed[inv].mean())}
    if mixed.all():
        return {**stats, "status": "UNSAT"}
    u, has_good = u[~mixed], has_good[~mixed]
    goal = np.array([g for g in goal if tuple(g) not in both], bool).reshape(-1, n)
    code, name, good = code[u // (data.row_name.max() + 1)], u % (data.row_name.max() + 1), has_good
    states = np.concatenate([goal, live])
    is_goal = np.arange(len(states)) < len(goal)
    w = WCNF()
    for f in range(n):
        w.append([-(f + 1)], weight=cost[f])
    chosen: list[int] = []
    t0, rounds, clauses = time.time(), 0, 0
    with RC2(w) as rc:
        while True:
            new = [np.flatnonzero(code[a] != code[b]) + 1 for a, b in _conflicts(
                pf.ids([name, *(code[:, c] for c in chosen)], len(code)), good)]
            new += [np.flatnonzero(states[a] != states[b]) + 1 for a, b in _conflicts(
                pf.ids([states[:, c] for c in chosen], len(states)), is_goal)]
            if not new or time.time() - t0 > seconds:
                break
            for c in new:
                rc.add_clause([int(x) for x in c])
            clauses += len(new)
            rounds += 1
            chosen = sorted(x - 1 for x in rc.compute() if 0 < x <= n)
            log(f"    round {rounds}: {clauses} clauses, {len(chosen)} features, cost "
                f"{sum(cost[c] for c in chosen)} ({time.time() - t0:.0f}s)")
    return {**stats, "status": "OPTIMUM" if not new else "STOPPED", "rounds": rounds,
            "clauses": clauses, "unseparated": len(new), "cost": sum(cost[c] for c in chosen),
            "seconds": round(time.time() - t0, 1), "selected": chosen}


def evaluate(train: pf.Data, v: Values, tests: dict[str, pf.Data], feats: list) -> dict:
    """``feats`` as an abstraction: its training scores and zero-shot result on every test set."""
    cols = list(range(len(feats)))
    bad = _score(train, v, cols)
    out = {"features": [str(f) for f in feats], "complexity": [f.compute_complexity()
                                                               for f in feats],
           "abstract_states": bad[1], "unsafe": bad[2], "uncovered": bad[0], "test": {}}
    x, b = v.codes(cols)
    for name, data in tests.items():
        xt, bt = Values(data, feats).codes(cols)
        out["test"][name] = pe.evaluate(
            train, data, pf.codes(x, xt, train.n, data.n),
            pf.codes([train.row_name, *b], [data.row_name, *bt], len(train.row_m),
                     len(data.row_m)))
    return out


def add_maxsat(dom_name: str, op_name: str, ks: tuple[int, ...] = (5, 9),
               seconds: float = 1500) -> None:
    """MaxSAT again where no exact solution exists, without the inseparable transitions."""
    path = place(dom_name, D2L, f"{dom_name}_{op_name}.json")
    out = json.loads(path.read_text())
    train, tests = load(dom_name, op_name)
    for k in ks:
        name = f"d2l_maxsat_k{k}"
        if "features" in out["methods"][name] and "exact" not in out["methods"][name]["maxsat"]:
            continue
        feats = generate(train, k)
        v = Values(train, feats)
        keep = distinct(np.concatenate([v.nz, v.chg, (v.dst != 0).astype(np.int8)]))
        feats = [feats[f] for f in keep]
        v.src, v.dst, v.nz, v.chg = (a[:, keep] for a in (v.src, v.dst, v.nz, v.chg))
        sat = maxsat(train, v, [f.compute_complexity() for f in feats], seconds)
        r = {"k": k, "pool": len(feats)}
        if "selected" in sat:
            sub = [feats[c] for c in sat.pop("selected")]
            r |= evaluate(train, Values(train, sub), tests, sub)
        out["methods"][name] = {**r, "maxsat": sat}
        print("RES", op_name, k, json.dumps(out["methods"][name]), flush=True)
    path.write_text(json.dumps(out, indent=1))


def load(dom_name: str, op_name: str) -> tuple[pf.Data, dict[str, pf.Data]]:
    keep = pe.FIRST.get(dom_name, lambda op: True)
    sets = DOMS[dom_name].sets
    return (pf.load(dom_name, op_name, sets["train"], keep),
            {n: pf.load(dom_name, op_name, i, keep) for n, i in sets.items() if n != "train"})


def run(dom_name: str, op_name: str, ks: tuple[int, ...] = (5, 9), seconds: float = 600) -> dict:
    train, tests = load(dom_name, op_name)
    out: dict = {"domain": dom_name, "operator": op_name, "train_states": train.n, "methods": {}}
    for k in ks:
        t0 = time.time()
        feats = generate(train, k)
        v = Values(train, feats)
        keep = [f for f in range(len(feats)) if len(np.unique(v.nz[:, f])) > 1
                or len(np.unique(v.chg[:, f])) > 1]
        feats = [feats[f] for f in keep]
        v.src, v.dst, v.nz, v.chg = (a[:, keep] for a in (v.src, v.dst, v.nz, v.chg))
        cost = [f.compute_complexity() for f in feats]
        full = _score(train, v, list(range(len(feats))))
        print(f"k={k}: {len(feats)} features ({time.time() - t0:.0f}s); all of them: states "
              f"{full[1]}, unsafe {full[2]}", flush=True)
        pick = {"greedy": greedy(train, v)}
        sat = maxsat(train, v, cost, seconds)
        if "selected" in sat:
            pick["maxsat"] = sat.pop("selected")
        for name, cols in pick.items():
            sub = [feats[c] for c in cols]
            r = {"k": k, "pool": len(feats), "all_features": full,
                 **evaluate(train, Values(train, sub), tests, sub)}
            if name == "maxsat":
                r["maxsat"] = sat
            out["methods"][f"d2l_{name}_k{k}"] = r
        if "maxsat" not in pick:
            out["methods"][f"d2l_maxsat_k{k}"] = {"k": k, "pool": len(feats), "maxsat": sat}
        for name in ("greedy", "maxsat"):
            print(f"[{time.time() - t0:.0f}s]", name, k,
                  json.dumps(out["methods"][f"d2l_{name}_k{k}"]), flush=True)
        place(dom_name, D2L, f"{dom_name}_{op_name}.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    if sys.argv[3:] == ["static"]:
        add_static(*sys.argv[1:3])
    elif sys.argv[3:] == ["maxsat"]:
        add_maxsat(*sys.argv[1:3])
    else:
        run(*sys.argv[1:3])
