"""A feature list built by rule, with no LLM, for operators of any RDDL domain with predicates.

The list is generated from the predicate signature and the operator's parameters by one rule,
the same for every domain. It was fixed and committed before any LLM proposal was made for
Blocksworld, Hanoi or Logistics, so it cannot borrow from one.

Object sets (each over one type, in a state s and a grounding theta):
  level 0   every object of the type; {X} for each parameter X; {x : p(x)} per unary predicate
  level 1   {x : some y in A with r(x, y)} for A in level 0 and r a binary predicate, its inverse,
            or, when both arguments have one type, its transitive closure (or the inverse of it)
  level 2   A and B, A and not B, for A, B in levels 0 and 1
(An argument whose type has a single object, e.g. the truck, is dropped from the predicate.)

State features:  p() per nullary predicate, "A is not empty", min(|A|, 2).
Action features: "argument i of a is in A".
Features equal on all training rows are listed once (the first, i.e. the simplest).

``search`` picks (phi, psi) from the list greedily against exact Q* on the training instances;
psi always contains the action's name.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from reprel.core.atoms import Atom
from reprel.planning.operators import OperatorInstance

from .planning_domains import DOMS, Dom
from .planning_exact import groundings, reachable, solve

TOL = 1e-6


@dataclass
class Data:
    """Every (grounding, live state) pair of an operator (a "member") and its rows (one per
    applicable action)."""

    dom: Dom
    members: list[tuple[OperatorInstance, str, int]]  # grounding, instance, state index
    unary: dict[str, tuple[str, np.ndarray]]  # name -> (type, [M, n] bool)
    binary: dict[str, tuple[str, str, np.ndarray]]  # name -> (type, type, [M, n, n] bool)
    nullary: dict[str, np.ndarray]
    exists: dict[str, np.ndarray]  # type -> [M, n]
    row_m: np.ndarray  # member per row
    row_name: np.ndarray  # action name code per row
    row_arg: list[tuple[np.ndarray, np.ndarray]]  # slot i -> (object index or -1, type code)
    row_q: np.ndarray
    row_opt: np.ndarray
    row_next: np.ndarray  # member index; -1 success, -2 failure
    actions: list[str]
    types: list[str]
    names: list[str]
    part: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.members)

    def binding(self, m: int) -> dict[str, str]:
        op = self.members[m][0]
        return dict(zip(op.spec.roles, op.args, strict=True))


def load(dom_name: str, op_name: str, insts: Sequence[str],
         keep: Callable[[OperatorInstance], bool] = lambda op: True) -> Data:
    dom = DOMS[dom_name]
    obj_types = sorted({o.type for i in insts for o in dom.starts(i)[0].objects})
    single = {t for t in obj_types
              if all(len(dom.starts(i)[0].objects_of_type(t)) == 1 for i in insts)}
    types = [t for t in obj_types if t not in single]
    width = max(len(dom.starts(i)[0].objects_of_type(t)) for i in insts for t in types)
    names = sorted({a.split("(")[0] for i in insts for s in reachable(dom, i)[:50]
                    for a, _ in dom.successors(s)})
    # predicate -> per slot-type combination, with single-object slots dropped
    unary: dict[str, tuple[str, list]] = {}
    binary: dict[str, tuple[str, str, list]] = {}
    nullary: dict[str, list] = {}
    exists: dict[str, list] = {t: [] for t in types}
    members, row = [], {k: [] for k in ("m", "name", "q", "opt", "next", "act")}
    args: list[list] = [[], []]
    spec = next(o for o in dom.operators if o.name == op_name)

    def kinds(pred: str) -> list[tuple[str, tuple[str, ...]]]:
        out = [()]
        for t in dom.predicates[pred]:
            opts = [t] if t != "object" else ["truck", "box"]
            out = [(*o, x) for o in out for x in opts]
        return [(pred if len(out) == 1 else f"{next((t for t in o if t in single), o[0])}-{pred}",
                 o) for o in out]

    sig = {}
    for pred in dom.predicates:
        for name, slots in kinds(pred):
            sig[pred, slots] = (name, [i for i, t in enumerate(slots) if t not in single])
    for inst in insts:
        states = reachable(dom, inst)
        s0 = states[0]
        tmap = s0.types()
        index = {t: {o: k for k, o in enumerate(s0.objects_of_type(t))} for t in types}
        s_un = {n: np.zeros((len(states), width), bool) for (p, sl), (n, k) in sig.items()
                if len(k) == 1}
        s_bi = {n: np.zeros((len(states), width, width), bool) for (p, sl), (n, k) in sig.items()
                if len(k) == 2}
        s_nu = {n: np.zeros(len(states), bool) for (p, sl), (n, k) in sig.items() if not k}
        for i, s in enumerate(states):
            for a in s.atoms:
                sl = tuple(tmap[x] for x in a.args)
                n, k = sig[a.pred, sl]
                ix = [index[sl[j]][a.args[j]] for j in k]
                if len(k) == 1:
                    s_un[n][i, ix[0]] = True
                elif len(k) == 2:
                    s_bi[n][i, ix[0], ix[1]] = True
                else:
                    s_nu[n][i] = True
        parsed: dict[str, tuple] = {}
        for op in groundings(dom, op_name, inst):
            if not keep(op):
                continue
            live, beta, rows = solve(dom_name, inst, op)
            base = len(members)
            where = {int(i): base + k for k, i in enumerate(live)}
            members += [(op, inst, int(i)) for i in live]
            for (_p, sl), (n, k) in sig.items():
                if len(k) == 1:
                    unary.setdefault(n, (sl[k[0]], []))[1].append(s_un[n][live])
                elif len(k) == 2:
                    binary.setdefault(n, (sl[k[0]], sl[k[1]], []))[2].append(s_bi[n][live])
                else:
                    nullary.setdefault(n, []).append(s_nu[n][live])
            for t in types:
                e = np.zeros((len(live), width), bool)
                e[:, :len(index[t])] = True
                exists[t].append(e)
            for (role, t), x in zip(spec.params, op.args, strict=True):
                e = np.zeros((len(live), width), bool)
                e[:, index[t][x]] = True
                unary.setdefault("{" + role + "}", (t, []))[1].append(e)
            for k, acts in enumerate(rows):
                best = max(q for _, _, q in acts)
                for a, j, q in acts:
                    if a not in parsed:
                        at = Atom.parse(a)
                        parsed[a] = (names.index(at.pred),
                                     [(index[tmap[x]][x], types.index(tmap[x])) for x in at.args])
                    nm, ar = parsed[a]
                    row["m"].append(base + k)
                    row["name"].append(nm)
                    row["q"].append(q)
                    row["opt"].append(q >= best - TOL)
                    row["next"].append(-1 if beta[j] else where.get(j, -2))
                    row["act"].append(a)
                    for slot in range(2):
                        args[slot].append(ar[slot] if slot < len(ar) else (-1, -1))
    return Data(
        dom, members, {n: (t, np.concatenate(v)) for n, (t, v) in unary.items()},
        {n: (t, u, np.concatenate(v)) for n, (t, u, v) in binary.items()},
        {n: np.concatenate(v) for n, v in nullary.items()},
        {t: np.concatenate(v) for t, v in exists.items()},
        np.array(row["m"]), np.array(row["name"]),
        [(np.array([x[0] for x in a]), np.array([x[1] for x in a])) for a in args],
        np.array(row["q"]), np.array(row["opt"]), np.array(row["next"]), row["act"], types, names)


# ------------------------------------------------------------------ the feature list
def closure(r: np.ndarray) -> np.ndarray:
    out = r.copy()
    for _ in range(r.shape[1]):
        new = out | (np.matmul(out.astype(np.uint8), r.astype(np.uint8)) > 0)
        if (new == out).all():
            break
        out = new
    return out


class Concepts:
    """Object sets of ``data`` by name, computed on demand (names are the definitions)."""

    def __init__(self, data: Data) -> None:
        self.data = data
        self.l0: dict[str, tuple[str, np.ndarray]] = {
            **{t: (t, e) for t, e in data.exists.items()}, **data.unary}
        self.rel: dict[str, tuple[str, str, np.ndarray]] = {}
        for n, (t, u, r) in data.binary.items():
            self.rel[n] = (t, u, r)
            self.rel[n + "^-1"] = (u, t, r.transpose(0, 2, 1))
            if t == u:
                c = closure(r)
                self.rel[n + "+"] = (t, u, c)
                self.rel[n + "+^-1"] = (u, t, c.transpose(0, 2, 1))
        self.l1: dict[str, tuple[str, np.ndarray]] = {}
        for rn, (t, u, r) in self.rel.items():
            for an, (at, a) in self.l0.items():
                if at == u:
                    self.l1[f"some {rn}.{an}"] = (t, (r & a[:, None, :]).any(2))

    def all(self) -> dict[str, tuple[str, np.ndarray]]:
        base = {**self.l0, **self.l1}
        out = dict(base)
        items = list(base.items())
        for i, (an, (at, a)) in enumerate(items):
            for j, (bn, (bt, b)) in enumerate(items):
                if at != bt or i == j:
                    continue
                if i < j:
                    out[f"({an} & {bn})"] = (at, a & b)
                out[f"({an} & not {bn})"] = (at, a & ~b)
        return out


def state_feature(data: Data, name: str, sets: dict) -> np.ndarray:
    kind, _, arg = name.partition(":")
    if kind == "is":
        return data.nullary[arg].astype(np.int64)
    c = sets[arg][1].sum(1)
    return np.minimum(c, 1 if kind == "any" else 2).astype(np.int64)


def action_feature(data: Data, name: str, sets: dict) -> np.ndarray:
    kind, _, arg = name.partition(":")
    t, c = sets[arg]
    obj, typ = data.row_arg[int(kind[3:])]
    ok = typ == data.types.index(t)
    out = np.full(len(obj), -1, np.int64)
    out[ok] = c[data.row_m[ok], obj[ok]]
    return out


def feature_list(data: Data) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Every distinct state feature and action feature, with its value per member / per row."""
    sets = Concepts(data).all()
    phi: dict[str, np.ndarray] = {}
    psi: dict[str, np.ndarray] = {}
    seen: set[bytes] = set()

    def add(out: dict, name: str, v: np.ndarray) -> None:
        key = np.unique(v, return_inverse=True)[1].astype(np.int8).tobytes()
        if v.min() != v.max() and key not in seen:
            seen.add(key)
            out[name] = v

    for n in data.nullary:
        add(phi, f"is:{n}", state_feature(data, f"is:{n}", sets))
    for k in ("any", "count"):
        for n in sets:
            add(phi, f"{k}:{n}", state_feature(data, f"{k}:{n}", sets))
    seen = set()
    for slot in range(2):
        for n in sets:
            add(psi, f"arg{slot}:{n}", action_feature(data, f"arg{slot}:{n}", sets))
    return phi, psi


# ------------------------------------------------------------------ tests against exact Q*
def ids(cols: Sequence[np.ndarray], n: int) -> np.ndarray:
    out = np.zeros(n, np.int64)
    for c in cols:
        c = np.unique(c, return_inverse=True)[1]
        out = np.unique(out * (c.max() + 1) + c, return_inverse=True)[1]
    return out


def pairs(data: Data, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per (member, available abstract action): member, id, all its ground actions optimal."""
    nb = int(b.max()) + 1
    u, inv = np.unique(data.row_m * nb + b, return_inverse=True)
    bad = np.bincount(inv, weights=~data.row_opt)
    return u // nb, u % nb, bad == 0


def failing(x: np.ndarray, p: tuple[np.ndarray, np.ndarray, np.ndarray]) -> tuple[int, int, int]:
    """(training states not covered by one shared optimal abstract action of their abstract
    state, abstract states, unsafe abstract states)."""
    m, b, good = p
    size = np.bincount(x)
    nb = int(b.max()) + 1
    k, inv = np.unique(x[m[good]] * nb + b[good], return_inverse=True)
    cover = np.zeros(len(size), np.int64)
    np.maximum.at(cover, k // nb, np.bincount(inv, minlength=len(k)))
    return int((size - cover).sum()), len(size), int((cover < size).sum())


def _codes_of(data: Data, phi: dict, psi: dict, f: Sequence[str], g: Sequence[str]
              ) -> tuple[np.ndarray, np.ndarray]:
    return (ids([phi[n] for n in f], data.n),
            ids([data.row_name, *(psi[n] for n in g)], len(data.row_m)))


def _mixed(data: Data, p: tuple[np.ndarray, np.ndarray, np.ndarray]) -> int:
    """States in which no abstract action has only optimal ground actions (no phi can help)."""
    ok = np.zeros(data.n, bool)
    ok[p[0][p[2]]] = True
    return int((~ok).sum())


def search(data: Data, phi: dict[str, np.ndarray], psi: dict[str, np.ndarray],
           max_steps: int = 14, log: Callable[[str], None] = print
           ) -> tuple[list[str], list[str], tuple[int, int, int]]:
    """Two greedy searches, the better result kept (fewest uncovered training states, then fewest
    abstract states):
      joint      each step adds the state or action feature that leaves the fewest uncovered;
      psi first  action features until every state has an abstract action whose ground actions
                 are all optimal, then state features until none is uncovered.
    Both end by removing features that are not needed."""
    def score(f: Sequence[str], g: Sequence[str]) -> tuple[int, int, int]:
        x, b = _codes_of(data, phi, psi, f, g)
        return failing(x, pairs(data, b))

    def grow(f: list[str], g: list[str], use_phi: bool, use_psi: bool,
             by_mixed: bool) -> tuple[list[str], list[str]]:
        for _ in range(max_steps):
            x, b = _codes_of(data, phi, psi, f, g)
            p = pairs(data, b)
            cur = _mixed(data, p) if by_mixed else failing(x, p)[0]
            if cur == 0:
                break
            best: tuple = ((cur,), None, None)
            if use_phi:
                for n, v in phi.items():
                    r = failing(np.unique(x * 4 + v, return_inverse=True)[1], p)
                    best = min(best, (r[:2], "phi", n), key=lambda t: t[0])
            if use_psi:
                for n, v in psi.items():
                    q = pairs(data, np.unique(b * 4 + v + 1, return_inverse=True)[1])
                    r = failing(x, q)
                    key = (_mixed(data, q), r[0]) if by_mixed else r[:2]
                    best = min(best, (key, "psi", n), key=lambda t: t[0])
            if best[1] is None or best[0][0] >= cur:
                break
            f, g = (f + [best[2]], g) if best[1] == "phi" else (f, g + [best[2]])
            log(f"  + {best[1]} {best[2]}: {best[0]}")
        return f, g

    def shrink(f: list[str], g: list[str]) -> tuple[tuple[int, int, int], list[str], list[str]]:
        cur = score(f, g)
        for n in [*g, *f]:
            f2, g2 = [x for x in f if x != n], [x for x in g if x != n]
            r = score(f2, g2)
            if r[0] <= cur[0]:
                f, g, cur = f2, g2, r
        return cur, f, g

    found = []
    log(" joint")
    found.append(shrink(*grow([], [], True, True, False)))
    log(" psi first")
    f, g = grow([], [], False, True, True)
    found.append(shrink(*grow(f, g, True, False, False)))
    cur, f, g = min(found, key=lambda t: (t[0][0], t[0][1], len(t[1]) + len(t[2])))
    return f, g, cur


# ------------------------------------------------------------------ zero-shot on larger instances
MAX_STEPS = {"blocksworld": 100, "logistics": 100, "hanoi": 400}  # longest optimal: 14, 5, 128


def optimal_steps(d: Data) -> np.ndarray:
    """Fewest steps to beta from every member (the domains are deterministic)."""
    n = np.full(d.n, np.inf)
    while True:
        nxt = np.where(d.row_next >= 0, n[np.maximum(d.row_next, 0)], np.inf)
        nxt[d.row_next == -1] = 0
        new = np.full(d.n, np.inf)
        np.minimum.at(new, d.row_m, nxt + 1)
        if (new == n).all():
            return n
        n = new


def zero_shot(train: Data, test: Data, x_tr: np.ndarray, b_tr: np.ndarray, x_te: np.ndarray,
              b_te: np.ndarray, seeds: int = 5, starts: np.ndarray | None = None
              ) -> dict[str, np.ndarray]:
    """Rollouts from ``starts`` (every test state): ``success`` reaches beta within MAX_STEPS,
    ``twice`` within twice the fewest possible steps, ``optimal`` in the fewest possible steps,
    ``unseen`` stops in an abstract state (or with abstract actions) not seen in training. The rule
    of the Taxi and Box World evaluations: take the available abstract action with the best mean
    training Q*, ties between ground actions at random. Random actions alone often reach beta within
    MAX_STEPS (see ``planning_practice``), so read ``success`` next to ``twice``. Codes must be
    shared between train and test (``codes``)."""
    nb = int(max(b_tr.max(), b_te.max())) + 1
    k, inv = np.unique(x_tr[train.row_m] * nb + b_tr, return_inverse=True)
    mean = np.bincount(inv, weights=train.row_q) / np.bincount(inv)
    kt = x_te[test.row_m] * nb + b_te
    pos = np.minimum(np.searchsorted(k, kt), len(k) - 1)
    val = np.round(np.where(k[pos] == kt, mean[pos], -np.inf), 9)
    return rollouts(test, val, seeds, starts)


def rollouts(test: Data, val: np.ndarray, seeds: int = 5, starts: np.ndarray | None = None
             ) -> dict[str, np.ndarray]:
    """Greedy policy of the row values ``val`` (-inf: not usable) from ``starts`` (every state)."""
    top = np.full(test.n, -np.inf)
    np.maximum.at(top, test.row_m, val)
    use = np.flatnonzero((val == top[test.row_m]) & np.isfinite(val))
    first = np.searchsorted(test.row_m[use], np.arange(test.n))  # rows are sorted by member
    count = np.bincount(test.row_m[use], minlength=test.n)
    fewest = optimal_steps(test)
    init = np.arange(test.n) if starts is None else starts
    out = {k: np.zeros((seeds, len(init)), bool) for k in ("success", "twice", "optimal", "unseen")}
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        start, cur = np.arange(len(init)), init.copy()
        for t in range(1, MAX_STEPS[test.dom.name] + 1):
            stuck = count[cur] == 0
            out["unseen"][seed, start[stuck]] = True
            start, cur = start[~stuck], cur[~stuck]
            if not len(cur):
                break
            r = use[first[cur] + (rng.random(len(cur)) * count[cur]).astype(int)]
            nxt = test.row_next[r]
            won = start[nxt == -1]
            out["success"][seed, won] = True
            out["twice"][seed, won] = t <= 2 * fewest[init[won]]
            out["optimal"][seed, won] = fewest[init[won]] == t
            start, cur = start[nxt >= 0], nxt[nxt >= 0]
    return {k: v.mean(0) for k, v in out.items()}


def codes(train_cols: Sequence[np.ndarray], test_cols: Sequence[np.ndarray], n: int, m: int
          ) -> tuple[np.ndarray, np.ndarray]:
    """Shared integer codes of the tuples of train and test columns."""
    both = ids([np.concatenate([a, b]) for a, b in zip(train_cols, test_cols, strict=True)], n + m)
    return both[:n], both[n:]
