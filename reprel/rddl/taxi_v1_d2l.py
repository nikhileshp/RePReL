"""D2L description-logic features (DLPlan) for the Taxi operators, complexity limit k = 9.

The DLPlan vocabulary is the Taxi signature: at/2, in/2, dest/2, delivered/1 (dynamic) and
north/2, south/2, east/2, west/2 (static adjacency between free cells, from the wall atoms) and
param/1 (the operator's passenger P, static per instance). `taxi` is a constant. Distance
features are switched off (no planning inside a feature). Transitive closure roles are off
by default; the d2l_tc variant allows them (e.g. north+ = any cell straight north, stopped by a
wall), which is reachability along one direction.

As in D2L policies (Frances, Bonet and Geffner 2021), a feature enters the abstract state as a
qualitative value (boolean p / not p, numerical n = 0 / n > 0), and an action enters the
abstract action as the change it makes to each selected feature (+, -, none). The features
are selected greedily on the training maps: each step adds the feature that leaves the fewest
ground states not served by their abstract state's best abstract action (exact Q*); ties go
to fewer abstract states. Selection stops when no ground state is unsafe, nothing improves, or
MAX_FEATURES features are selected.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

import dlplan.core as dc
import dlplan.generator as dg

from reprel.domains.taxi import TAXI

from .taxi_v1_propose import cell

K = 9
MAX_FEATURES = 40
GEN_STATES = 4000
DIRS = {"north": (-1, 0), "south": (1, 0), "east": (0, 1), "west": (0, -1)}


class Encoder:
    def __init__(self) -> None:
        self.vocab = dc.VocabularyInfo()
        for n, k in (("at", 2), ("in", 2), ("dest", 2), ("delivered", 1)):
            self.vocab.add_predicate(n, k)
        for n in DIRS:
            self.vocab.add_predicate(n, 2, True)
        self.vocab.add_predicate("param", 1, True)
        self.vocab.add_constant(TAXI)
        self.instances: dict[tuple, dc.InstanceInfo] = {}
        self.cache: dict[tuple, dc.State] = {}
        self.n_states = 0

    def _instance(self, state, p: str) -> dc.InstanceInfo:  # noqa: ANN001
        walls = frozenset(a for a in state.atoms if a.pred == "wall")
        objs = frozenset(o.name for o in state.objects if o.type in ("location", "passenger"))
        key = (walls, objs, p)
        inst = self.instances.get(key)
        if inst is not None:
            return inst
        inst = dc.InstanceInfo(len(self.instances), self.vocab)
        inst.add_object(TAXI)
        locs = {cell(o): o for o in objs if o.startswith("l_")}
        for o in sorted(objs):
            inst.add_object(o)
        for (r, c), o in locs.items():
            for d, (dr, dc_) in DIRS.items():
                nb = locs.get((r + dr, c + dc_))
                if nb is not None and not any(a.args == (o, d) for a in walls):
                    inst.add_static_atom(d, [o, nb])
        inst.add_static_atom("param", [p])
        self.instances[key] = inst
        return inst

    def state(self, data, i: int, p: str) -> dc.State:  # noqa: ANN001
        key = (data.name, i, p)
        st = self.cache.get(key)
        if st is not None:
            return st
        s = data.model.states[i]
        inst = self._instance(s, p)
        atoms = [inst.add_atom(a.pred, list(a.args)) for a in s.atoms
                 if a.pred in ("at", "in", "dest", "delivered")]
        st = self.cache[key] = dc.State(self.n_states, inst, atoms)
        self.n_states += 1
        return st


def generate(enc: Encoder, states: list, tc: bool = False, k: int = K) -> list:  # noqa: ANN001
    factory = dc.SyntacticElementFactory(enc.vocab)
    bools, nums, _c, _r = dg.generate_features(
        factory, states, concept_complexity_limit=k, role_complexity_limit=k,
        boolean_complexity_limit=k, count_numerical_complexity_limit=k,
        distance_numerical_complexity_limit=0, time_limit=900, feature_limit=20000,
        generate_concept_distance_numerical=False, generate_transitive_closure_role=tc)
    return list(bools) + list(nums)


def valuate(feats: list, states: list) -> np.ndarray:  # noqa: ANN001
    caches = dc.DenotationsCaches()
    out = np.zeros((len(states), len(feats)), dtype=np.int16)
    for f, feat in enumerate(feats):
        for s, st in enumerate(states):
            out[s, f] = int(feat.evaluate(st, caches))
    return out


def _compress(codes: np.ndarray) -> np.ndarray:
    return np.unique(codes, return_inverse=True)[1].astype(np.int64)


def select(rows: list, data, val: dict, n_feat: int) -> list[int]:  # noqa: ANN001
    """Greedy selection on training rows; val[(i, p)] = raw feature vector."""
    from .taxi_v1_generalize import _loss

    mem_key = {}
    m_idx, src, dst, name, loss = [], [], [], [], []
    for key, p, i, a, j in rows:
        m_idx.append(mem_key.setdefault((key, i), len(mem_key)))
        src.append(val[(i, p)])
        dst.append(val[(j, p)])
        name.append(0 if a.startswith("move") else 1)
        loss.append(_loss(data, key, i, a))
    m_idx = np.array(m_idx)
    src, dst = np.array(src), np.array(dst)
    qual = (src > 0).astype(np.int8)
    delta = (np.sign(dst.astype(np.int32) - src) + 1).astype(np.int8)
    del src, dst
    name = np.array(name, dtype=np.int64)
    loss = np.array(loss)
    n_mem = len(mem_key)
    # features with the same (qualitative value, change) on every row are one candidate
    first: dict[bytes, int] = {}
    for f in range(n_feat):
        first.setdefault(qual[:, f].tobytes() + delta[:, f].tobytes(), f)
    pool = sorted(first.values())
    print(f"  d2l: {len(pool)} distinct candidates of {n_feat}", flush=True)

    def score(x: np.ndarray, b: np.ndarray) -> tuple[int, int]:
        """(ground states not served by their abstract state's best abstract action,
        abstract states). An abstract action serves a member state if it is available there
        and all its ground actions there are optimal; this credits partial splits, unlike
        counting whole unsafe abstract states."""
        mx = np.zeros(n_mem, dtype=np.int64)
        mx[m_idx] = x
        nx = np.bincount(mx, minlength=x.max() + 1)
        xb = _compress(x * (b.max() + 1) + b)
        pair = xb * n_mem + m_idx
        uniq, inv = np.unique(pair, return_inverse=True)
        worst = np.full(uniq.size, -np.inf)
        np.maximum.at(worst, inv, loss)
        served = np.bincount(uniq // n_mem, weights=(worst <= 1e-6), minlength=xb.max() + 1)
        x_of_xb = np.zeros(xb.max() + 1, dtype=np.int64)
        x_of_xb[xb] = x
        best = np.zeros(nx.size)
        np.maximum.at(best, x_of_xb, served)
        return int(round((nx - best).sum())), int((nx > 0).sum())

    chosen: list[int] = []
    x = np.zeros(len(rows), dtype=np.int64)
    b = name.copy()
    best = score(x, b)
    while best[0] > 0 and len(chosen) < MAX_FEATURES:
        cand = None
        for f in pool:
            if f in chosen:
                continue
            x2 = _compress(x * 2 + qual[:, f])
            b2 = _compress(b * 3 + delta[:, f].astype(np.int64))
            sc = score(x2, b2)
            if cand is None or sc < cand[0]:
                cand = (sc, f, x2, b2)
        if cand is None or cand[0] >= best:
            break
        best, f, x, b = cand
        chosen.append(f)
        print(f"  d2l add {f}: ground states not served {best[0]}, abstract states {best[1]}",
              flush=True)
    return chosen


def select_maxsat(rows: list, data, val: dict, n_feat: int, cost: list[int],  # noqa: ANN001
                  max_features: int = MAX_FEATURES) -> tuple[list[int], dict]:
    """Weighted MaxSAT selection as in D2L (Frances, Bonet and Geffner 2021), labels from exact Q*.

    A transition is good if its ground action is optimal (zero Q* loss), bad otherwise. Hard
    clauses: every (good transition from s, bad transition from t) pair whose abstract actions
    could coincide must be told apart by a selected feature, either by its qualitative value in
    s vs t or by its change along the two transitions. Soft clauses: not x_f with weight =
    complexity of f (minimise total complexity). Hard cardinality: at most max_features
    features. The pairs are added lazily (constraint generation): solve, find abstract
    (state, action) groups that still mix good and bad transitions on ALL training rows, add one
    clause per such group, repeat. Pairs that no feature in the pool separates are counted and
    left out (no subset can fix them). Needs python-sat (RC2).
    """
    from pysat.card import CardEnc, EncType
    from pysat.examples.rc2 import RC2
    from pysat.formula import WCNF

    from .taxi_v1_generalize import _loss

    src, dst, name, good = [], [], [], []
    for key, p, i, a, j in rows:
        src.append(val[(i, p)])
        dst.append(val[(j, p)])
        name.append(0 if a.startswith("move") else 1)
        good.append(_loss(data, key, i, a) <= 1e-6)
    src, dst = np.array(src), np.array(dst)
    qual = (src > 0).astype(np.int8)
    delta = (np.sign(dst.astype(np.int32) - src) + 1).astype(np.int8)
    del src, dst
    name = np.array(name, dtype=np.int64)
    good = np.array(good)
    first: dict[bytes, int] = {}
    for f in range(n_feat):
        first.setdefault(qual[:, f].tobytes() + delta[:, f].tobytes(), f)
    pool = sorted(first.values(), key=lambda f: (cost[f], f))
    var = {f: n + 1 for n, f in enumerate(pool)}
    print(f"  d2l maxsat: {len(pool)} distinct candidates of {n_feat}, rows {len(rows)}, "
          f"good {int(good.sum())}", flush=True)
    Q, D = qual[:, pool], delta[:, pool]
    rid = np.unique(np.concatenate([Q, D], axis=1), axis=0, return_inverse=True)[1].ravel()

    wcnf = WCNF()
    card = CardEnc.atmost(lits=list(var.values()), bound=max_features, top_id=len(pool),
                          encoding=EncType.seqcounter)
    for cl in card.clauses:
        wcnf.append(cl)
    for f in pool:
        wcnf.append([-var[f]], weight=int(cost[f]))
    seen: set = set()
    unfixable = 0
    chosen: list[int] = []
    info = {"rounds": 0, "clauses": 0}
    while True:
        info["rounds"] += 1
        with RC2(wcnf) as rc2:
            model = rc2.compute()
        if model is None:
            info["status"] = "UNSAT"
            print("  d2l maxsat: UNSAT", flush=True)
            break
        on = {v for v in model if v > 0}
        chosen = [f for f in pool if var[f] in on]
        cols = [n for n, f in enumerate(pool) if var[f] in on]
        x = _compress(np.zeros(len(rows), dtype=np.int64) if not cols else
                      np.unique(Q[:, cols], axis=0, return_inverse=True)[1].ravel())
        b = name.copy()
        if cols:
            u = np.unique(D[:, cols], axis=0, return_inverse=True)[1].ravel()
            b = _compress(b * (u.max() + 1) + u)
        grp = _compress(x * (b.max() + 1) + b)
        ng = grp.max() + 1
        has_g = np.bincount(grp, weights=good, minlength=ng) > 0
        has_b = np.bincount(grp, weights=~good, minlength=ng) > 0
        mixed = np.flatnonzero(has_g & has_b)
        added = 0
        rng = np.random.default_rng(info["rounds"])
        for g_ in mixed:
            members = np.flatnonzero(grp == g_)
            gs, bs = members[good[members]], members[~good[members]]
            # rows equal on the whole pool can never be separated: pair only differing ids
            for _try in range(3):
                r1 = int(rng.choice(gs))
                cand = bs[rid[bs] != rid[r1]]
                if cand.size == 0:
                    r2b = bs[np.isin(rid[bs], rid[gs], invert=True)]
                    if r2b.size == 0:
                        continue
                    r2 = int(rng.choice(r2b))
                    r1 = int(rng.choice(gs))
                else:
                    r2 = int(rng.choice(cand))
                if (r1, r2) in seen:
                    continue
                seen.add((r1, r2))
                sep = np.flatnonzero((Q[r1] != Q[r2]) | (D[r1] != D[r2]))
                wcnf.append([var[pool[n]] for n in sep])
                added += 1
        info["clauses"] += added
        print(f"  d2l maxsat round {info['rounds']}: {len(chosen)} features "
              f"(cost {sum(cost[f] for f in chosen)}), mixed groups {mixed.size}, "
              f"+{added} clauses", flush=True)
        if added == 0:
            # mixed groups left contain only pairs that no feature in the pool separates
            info["status"] = "SAFE" if mixed.size == 0 else "POOL-LIMITED"
            unfixable = int(mixed.size)
            break
    info.update({"mixed_groups": int(mixed.size) if model is not None else None,
                 "pool_limited_groups": unfixable, "features": len(chosen),
                 "cost": int(sum(cost[f] for f in chosen))})
    return chosen, info


def d2l_method(train, tests: list, op: str, out: Path, tc: bool = False,  # noqa: ANN001, ANN201
               k: int = K, maxsat: bool = False):
    from .taxi_v1_generalize import Method, rows_of

    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    enc = Encoder()
    rows = rows_of(train, op)
    pairs = sorted({(i, p) for _k, p, i, _a, _j in rows} | {(j, p) for _k, p, _i, _a, j in rows})
    states = [enc.state(train, i, p) for i, p in pairs]
    rng = np.random.default_rng(0)
    sample = [states[k] for k in rng.choice(len(states), min(GEN_STATES, len(states)),
                                            replace=False)]
    feats = generate(enc, sample, tc, k)
    tag = ("_tc" if tc else "") + ("" if k == K else f"_k{k}") + ("_ms" if maxsat else "")
    print(f"  d2l {op}: {len(feats)} features (k={k}) from {len(sample)} states, "
          f"{time.time() - t0:.0f}s", flush=True)
    cache = out / f"raw_{op}{tag.replace('_ms', '')}.npy"
    raw = np.load(cache) if cache.exists() else None
    if raw is None or raw.shape != (len(states), len(feats)):
        raw = valuate(feats, states)
        np.save(cache, raw)
    val = {pr: raw[n] for n, pr in enumerate(pairs)}
    print(f"  d2l {op}: valuated {raw.shape}, {time.time() - t0:.0f}s", flush=True)
    extra = {}
    if maxsat:
        chosen, extra = select_maxsat(rows, train, val, len(feats),
                                      [f.compute_complexity() for f in feats])
    else:
        chosen = select(rows, train, val, len(feats))
    sel = [feats[f] for f in chosen]
    desc = [str(f) for f in sel]
    (out / f"selected_{op}{tag}.json").write_text(json.dumps(
        {"k": k, "pool": len(feats), "selected": desc, **extra}, indent=1))
    caches = dc.DenotationsCaches()

    def vec(d, i, p):  # noqa: ANN001, ANN202
        st = enc.state(d, i, p)
        return tuple(int(f.evaluate(st, caches)) for f in sel)

    def phi(d, i, p):  # noqa: ANN001, ANN202
        return tuple(v > 0 for v in vec(d, i, p))

    def psi(d, i, p, a, j):  # noqa: ANN001, ANN202
        u, w = vec(d, i, p), vec(d, j, p)
        return ("move" if a.startswith("move") else a.split("(")[0],) + tuple(
            int(np.sign(y - x)) for x, y in zip(u, w))

    return Method("d2l" + tag, phi, psi, "; ".join(desc) + " (qualitative values; psi = changes)")
