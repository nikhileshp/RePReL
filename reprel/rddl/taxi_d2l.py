"""D2L description-logic features (DLPlan) for the Taxi operators, complexity limit k = 9.

The DLPlan vocabulary is the Taxi signature: at/2, in/2, dest/2, delivered/1 (dynamic) and
north/2, south/2, east/2, west/2 (static adjacency between free cells, from the wall atoms) and
param/1 (the operator's passenger P, static per instance). `taxi` is a constant. Distance
features and transitive closure roles are switched off (no planning or reachability inside a
feature).

As in D2L policies (Frances, Bonet and Geffner 2021), a feature enters the abstract state as a
qualitative value (boolean p / not p, numerical n = 0 / n > 0), and an action enters the
abstract action as the change it makes to each selected feature (+, -, none). The features
are selected greedily on the training maps: each step adds the feature that leaves the fewest
ground states in abstract states with no action optimal for all members (exact Q*); ties go to
fewer abstract states. Selection stops when no ground state is unsafe, nothing improves, or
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

from .taxi_propose import cell

K = 9
MAX_FEATURES = 12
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


def generate(enc: Encoder, states: list) -> list:  # noqa: ANN001
    factory = dc.SyntacticElementFactory(enc.vocab)
    bools, nums, _c, _r = dg.generate_features(
        factory, states, concept_complexity_limit=K, role_complexity_limit=K,
        boolean_complexity_limit=K, count_numerical_complexity_limit=K,
        distance_numerical_complexity_limit=0, time_limit=900, feature_limit=20000,
        generate_concept_distance_numerical=False, generate_transitive_closure_role=False)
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
    from .taxi_generalize import _loss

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
        mx = np.zeros(n_mem, dtype=np.int64)
        mx[m_idx] = x
        nx = np.bincount(mx, minlength=x.max() + 1)
        xb = _compress(x * (b.max() + 1) + b)
        trip = np.unique(xb * n_mem + m_idx) // n_mem
        n_xb = np.bincount(trip, minlength=xb.max() + 1)
        worst = np.full(xb.max() + 1, -np.inf)
        np.maximum.at(worst, xb, loss)
        x_of_xb = np.zeros(xb.max() + 1, dtype=np.int64)
        x_of_xb[xb] = x
        safe_xb = (n_xb == nx[x_of_xb]) & (worst <= 1e-6)
        safe_x = np.zeros(nx.size, dtype=bool)
        safe_x[x_of_xb[safe_xb]] = True
        return int(nx[~safe_x].sum()), int((nx > 0).sum())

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
        print(f"  d2l add {f}: unsafe ground states {best[0]}, abstract states {best[1]}",
              flush=True)
    return chosen


def d2l_method(train, tests: list, op: str, out: Path):  # noqa: ANN001, ANN201
    from .taxi_generalize import Method, rows_of

    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    enc = Encoder()
    rows = rows_of(train, op)
    pairs = sorted({(i, p) for _k, p, i, _a, _j in rows} | {(j, p) for _k, p, _i, _a, j in rows})
    states = [enc.state(train, i, p) for i, p in pairs]
    rng = np.random.default_rng(0)
    sample = [states[k] for k in rng.choice(len(states), min(GEN_STATES, len(states)),
                                            replace=False)]
    feats = generate(enc, sample)
    print(f"  d2l {op}: {len(feats)} features (k={K}) from {len(sample)} states, "
          f"{time.time() - t0:.0f}s", flush=True)
    cache = out / f"raw_{op}.npy"
    raw = np.load(cache) if cache.exists() else None
    if raw is None or raw.shape != (len(states), len(feats)):
        raw = valuate(feats, states)
        np.save(cache, raw)
    val = {pr: raw[n] for n, pr in enumerate(pairs)}
    print(f"  d2l {op}: valuated {raw.shape}, {time.time() - t0:.0f}s", flush=True)
    chosen = select(rows, train, val, len(feats))
    sel = [feats[f] for f in chosen]
    desc = [str(f) for f in sel]
    (out / f"selected_{op}.json").write_text(json.dumps(
        {"k": K, "pool": len(feats), "selected": desc}, indent=1))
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

    return Method("d2l", phi, psi, "; ".join(desc) + " (qualitative values; psi = changes)")
