"""The abstractions compared on the grid domains (``grid_domains``), all with one interface.

A method maps a member (state and operator grounding) to an abstract state and each of its actions
to an abstract action, computed when the member is first met. All are chosen on the training set:

  none       ground states and actions
  initial    the lifted atoms of the operator's PDDL start
  refined    Refine and Prune as for Taxi: counterexamples within an instance, then a*-irrelevance
             across instances (``abstraction.refine``, ``pi_refine``)
  expert     published D-FOCI statements (Office: Kokel et al., ICAPS 2021, Table 1; CraftWorld:
             Kokel et al., FUSION 2022, Eq. 3); the other two domains have none
  rules      no-LLM feature list: ``planning_features``' rule on the domain's predicates
  d2l_*      D2L: DLPlan features up to complexity k, chosen by weighted MaxSAT or greedily; a state
             feature is zero / non-zero, an action its name and the sign of each feature's change

An action's fixed-size description without object names (``Env.lifted``): its name, its object as
the operator's role or "other", and the direction or side of its cell or direction argument. The
rules, the published abstractions and GRL use all three. Refine starts from the name and the
object, which together are the action predicates pickup(P), pickup(Q), ... (P the operator's
object, Q any other), never merges them, and adds the direction if its counterexamples need it.

The predicates of rules, D2L and GRL: an argument that is the agent or a constant (a direction, a
shape, "wall") becomes part of the predicate's name, a cell's neighbour in each direction is a
relation (to-<direction>). Transitive closures and distances are left out, as in Taxi and Box World:
on a grid they are path searches.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace

import numpy as np

from reprel.abstraction.nodes import NodeSet, build_node_sets
from reprel.core.atoms import Obj
from reprel.core.state import State
from reprel.llm_start.pddl_start import pddl_start

from . import abstraction as ab
from . import planning_features as pf
from .grid_domains import AGENT, FAILURE, SUCCESS, Env, Grid, cell, solve
from .taxi_exact import TERMINAL_REWARD

Code = tuple[Hashable, list[Hashable]]  # abstract state, abstract action per row
CodeFn = Callable[[Env, int], Code]
LIFTED = ["name", "object", "way"]  # ``Env.lifted``
ACTION_PREDICATE = ("name", "object")  # pickup(P), pickup(Q), ...
SAMPLE = 1000  # states given to the feature generator (it drops features equal on them)


class Train:
    """The explored training instances with exact Q*, in the arrays of ``planning_features``."""

    visited: tuple = ()  # sampled data: members met while collecting that show further predicates

    def __init__(self, env: Env, row_q: np.ndarray | None = None) -> None:
        """``row_q``: Q-values learned for the rows of the members that ``env`` has now
        (``grid_sampled``); without them every reachable state is explored and solved."""
        if row_q is None:
            env.explore()
        self.env, self.n = env, len(env.members)
        size = [len(env.rows(m)) for m in range(self.n)]
        self.first = np.concatenate([[0], np.cumsum(size)])  # a member's first row
        self.row_m = np.repeat(np.arange(self.n), size)
        self.actions, self.row_name = np.unique(
            [a.name for m in range(self.n) for a, _, _ in env.rows(m)], return_inverse=True)
        self.row_next = np.array([j for m in range(self.n) for _, j, _ in env.rows(m)])
        self.row_q = solve(env) if row_q is None else row_q
        best = np.full(self.n, -np.inf)
        np.maximum.at(best, self.row_m, self.row_q)
        self.row_opt = self.row_q >= best[self.row_m] - pf.TOL

    def episodes(self) -> list[int]:
        """The members in which GRL's training episodes start: where the plan started the operator
        if the data were sampled, else every state."""
        return getattr(self, "starts", None) or list(range(self.n))

    def score(self, code: CodeFn) -> tuple[int, int, int]:
        """(uncovered states, abstract states, unsafe abstract states)."""
        cs = [code(self.env, m) for m in range(self.n)]
        ids: dict = {}
        x = np.array([ids.setdefault(c[0], len(ids)) for c in cs])
        ids = {}
        b = np.array([ids.setdefault(k, len(ids)) for c in cs for k in c[1]])
        return pf.failing(x, pf.pairs(self, b))


# ------------------------------------------------------------------ predicates for D2L and rules
class Facts:
    """Compiled atoms of a state, fixed vocabulary from the training instances."""

    def __init__(self, train: Train) -> None:
        self.dom: Grid = train.env.dom
        self.types = sorted({o.type for i in train.env.instances for o in i.starts[0].objects
                             if o.type not in {*self.dom.constants, "agent", "location", "color"}})
        self.roles = train.env.dom.operators[train.env.op].roles
        self.arity: dict[str, tuple[str, ...]] = {}
        self._cache: dict = {}
        for i, s in [*train.env.members[:train.n], *train.visited]:
            for p, args in self.of(train.env, i, s):
                kinds = s.types()
                self.arity.setdefault(p, tuple(_sort(kinds[a]) for a in args))

    def of(self, env: Env, i: int, s: State) -> list[tuple[str, tuple[str, ...]]]:
        kinds, const = s.types(), self.dom.constants
        out = []
        for a in s.atoms:
            hit = self._cache.get(a)
            if hit is None:
                head = "agent-" if AGENT in a.args else ""
                tail = "".join(f"-{x}" for x in a.args if kinds[x] in const)
                hit = self._cache[a] = (head + a.pred + tail, tuple(
                    x for x in a.args if x != AGENT and kinds[x] not in const))
            out.append(hit)
        return out

    def static(self, env: Env, i: int) -> list[tuple[str, tuple[str, ...]]]:
        """Types, the operator's objects and the neighbours of every cell of instance ``i``."""
        inst = env.instances[i]
        s = inst.starts[0]
        out = [(f"t-{o.type}", (o.name,)) for o in s.objects if o.type in self.types]
        out += [(f"p-{r}", (x,)) for r, x in zip(inst.op.spec.roles, inst.op.args, strict=True)]
        locs = {cell(x): x for x in s.objects_of_type("location")}
        for d, (u, v) in self.dom.moves.items():
            out += [(f"to-{d}", (x, locs[a + u, b + v])) for (a, b), x in locs.items()
                    if (a + u, b + v) in locs]
        return out

    def static_arity(self) -> dict[str, tuple[str, ...]]:
        return {**{f"t-{t}": ("thing",) for t in self.types},
                **{f"p-{r}": ("thing",) for r in self.roles},
                **{f"to-{d}": ("location", "location") for d in self.dom.moves}}


def _sort(kind: str) -> str:
    return kind if kind in ("location", "color") else "thing"


# ------------------------------------------------------------------ the rule list
class Rules:
    """Object sets by the rule of ``planning_features`` (levels 0, 1, 2; no closures) over the three
    sorts thing, location and color; a feature is "A is not empty" or min(|A|, 2)."""

    def __init__(self, facts: Facts) -> None:
        self.facts = facts
        self._inst: dict = {}
        self.arity = {**facts.arity, **facts.static_arity()}
        self.base: list[tuple[str, str]] = []  # (name, sort)
        l0 = [(s, s) for s in ("thing", "location", "color")]
        l0 += sorted((p, k[0]) for p, k in self.arity.items() if len(k) == 1)
        self.l1 = []  # (relation, inverse, level-0 set)
        for p, k in sorted(self.arity.items()):
            if len(k) == 2:
                self.l1 += [(p, inv, n) for inv in ((False,) if p.startswith("to-")
                                                    else (False, True))
                            for n, t in l0 if t == k[0 if inv else 1]]
        self.base = l0 + [(f"some {p}{'^-1' if inv else ''}.{n}", self.arity[p][1 if inv else 0])
                          for p, inv, n in self.l1]
        self.n0 = len(l0)
        self.nullary = sorted(p for p, k in self.arity.items() if not k)

    def _static(self, env: Env, i: int):  # noqa: ANN202
        key = (id(env), i)
        if key not in self._inst:
            s = env.instances[i].starts[0]
            index: dict[str, int] = {}
            size = dict.fromkeys(("thing", "location", "color"), 0)
            for o in sorted(s.objects, key=lambda o: o.name):
                if o.type in self.facts.dom.constants or o.type == "agent":
                    continue
                index[o.name] = size[_sort(o.type)]
                size[_sort(o.type)] += 1
            self._inst[key] = (index, size, self.facts.static(env, i))
        return self._inst[key]

    def sets(self, env: Env, i: int, states: Sequence[State]) -> tuple[dict, np.ndarray]:
        """sort -> [state, base set of the sort, object] and [state, nullary] of one instance."""
        index, size, static = self._static(env, i)
        un = {p: np.zeros((len(states), size[k[0]]), np.float32)
              for p, k in self.arity.items() if len(k) == 1}
        bi = {p: np.zeros((len(states) if p in self.facts.arity else 1, size[k[0]], size[k[1]]),
                          np.float32) for p, k in self.arity.items() if len(k) == 2}
        nu = np.zeros((len(states), len(self.nullary)), bool)
        for p, a in static:
            if len(a) == 1:
                un[p][:, index[a[0]]] = 1
            else:
                bi[p][:, index[a[0]], index[a[1]]] = 1
        for j, s in enumerate(states):
            for p, a in self.facts.of(env, i, s):
                if p not in self.arity:
                    continue
                if not a:
                    nu[j, self.nullary.index(p)] = True
                elif len(a) == 1:
                    un[p][j, index[a[0]]] = 1
                else:
                    bi[p][j, index[a[0]], index[a[1]]] = 1
        val = {**{t: np.ones((len(states), size[t]), np.float32) for t in size}, **un}
        out = [val[n] for n, _ in self.base[: self.n0]]
        for p, inv, n in self.l1:
            r = bi[p].transpose(0, 2, 1) if inv else bi[p]
            out.append((np.matmul(r, val[n][:, :, None])[:, :, 0] > 0).astype(np.float32))
        by = {t: np.stack([v for v, (_, k) in zip(out, self.base, strict=True) if k == t], 1)
              for t in size}
        return by, nu

    def names(self) -> list[str]:
        """Every feature, in the order of ``table``."""
        out = [f"is:{n}" for n in self.nullary]
        for t in ("thing", "location", "color"):
            ns = [n for n, k in self.base if k == t]
            out += ns + [f"({a} & {b})" for a in ns for b in ns]
            out += [f"({a} & not {b})" for a in ns for b in ns]
        return out

    def table(self, env: Env, i: int, states: Sequence[State], pick: np.ndarray | None = None
              ) -> np.ndarray:
        """min(size, 2) of every set (or the picked ones), [state, set] (nullary: 0 or 1)."""
        by, nu = self.sets(env, i, states)
        cols = [nu.astype(np.int8)]
        for t in ("thing", "location", "color"):
            both = np.matmul(by[t], by[t].transpose(0, 2, 1))
            one = by[t].sum(2)
            only = one[:, :, None] - both
            for v in (one, both.reshape(len(states), -1), only.reshape(len(states), -1)):
                cols.append(np.minimum(v, 2).astype(np.int8))
        out = np.concatenate(cols, axis=1)
        return out if pick is None else out[:, pick]


def rule_method(train: Train, log=print) -> tuple[dict, CodeFn]:  # noqa: ANN001
    rules = Rules(Facts(train))
    env = train.env
    names = rules.names()
    by_inst: dict[int, list[int]] = {}
    for m, (i, _) in enumerate(env.members[:train.n]):
        by_inst.setdefault(i, []).append(m)
    val = np.zeros((train.n, len(names)), np.int8)
    for i, ms in by_inst.items():
        for lo in range(0, len(ms), 256):
            part = ms[lo:lo + 256]
            val[part] = rules.table(env, i, [env.members[m][1] for m in part])
    n0 = len(rules.nullary)
    order = [*range(n0)]  # simplest first: nullary, single sets, pairs
    order += sorted(range(n0, len(names)), key=lambda c: (names[c].startswith("("), c))
    phi: dict[str, np.ndarray] = {}
    where_: dict[str, tuple[int, int]] = {}
    seen: set[int] = set()
    w = np.random.default_rng(0).integers(1, 2**62, train.n, dtype=np.int64)
    for kind, top in (("any", 1), ("count", 2)):
        v = np.minimum(val, top)
        lo = v.min(0)
        hi = v.max(0)
        # a copy of an earlier feature up to renaming of its values: relabel by first use
        for c in order:
            if lo[c] == hi[c]:
                continue
            u = np.unique(v[:, c], return_inverse=True)[1]
            h = int((w * u).sum())
            if h in seen or int((w * (u.max() - u)).sum()) in seen:
                continue
            seen.add(h)
            n = names[c] if c < n0 else f"{kind}:{names[c]}"
            phi[n], where_[n] = u.astype(np.int64), (c, top)
    log(f"rule list: {len(names)} sets, {len(phi)} distinct features on {train.n} states")
    f, _, cur = pf.search(train, phi, {}, log=log)
    pick = np.array([where_[n][0] for n in f], int)
    top = np.array([where_[n][1] for n in f], int)

    def code(e: Env, m: int) -> Code:
        i, s = e.members[m]
        v = np.minimum(rules.table(e, i, [s], pick)[0], top) if len(pick) else ()
        return tuple(int(x) for x in v), e.lifted_rows(m)

    return {"phi": f, "psi": LIFTED, "offered": len(phi), "uncovered": cur[0]}, code


# ------------------------------------------------------------------ description logic features
class DL:
    """DLPlan states of the grid domains."""

    def __init__(self, train: Train) -> None:
        import dlplan.core as dc

        self.dc, self.facts = dc, Facts(train)
        self.vocab = dc.VocabularyInfo()
        for p, k in sorted(self.facts.arity.items()):
            self.vocab.add_predicate(p, len(k))
        for p, k in self.facts.static_arity().items():
            self.vocab.add_predicate(p, len(k), True)
        self.factory = dc.SyntacticElementFactory(self.vocab)
        self._inst: dict = {}
        self._state: dict = {}
        self.cache = dc.DenotationsCaches()

    def state(self, env: Env, i: int, s: State):  # noqa: ANN201
        key = (id(env), i, s)
        if key in self._state:
            return self._state[key]
        if (id(env), i) not in self._inst:
            info = self.dc.InstanceInfo(len(self._inst), self.vocab)
            for o in sorted(s.objects, key=lambda o: o.name):
                if o.type not in self.facts.dom.constants and o.type != "agent":
                    info.add_object(o.name)
            for p, a in self.facts.static(env, i):
                info.add_static_atom(p, list(a))
            self._inst[id(env), i] = (info, {})
        info, atoms = self._inst[id(env), i]
        row = []
        for f in self.facts.of(env, i, s):
            if f[0] in self.facts.arity:
                if f not in atoms:
                    atoms[f] = info.add_atom(f[0], list(f[1]))
                row.append(atoms[f])
        out = self._state[key] = self.dc.State(len(self._state), info, row)
        return out

    def generate(self, train: Train, k: int, sample: int = SAMPLE, limit: int = 20_000,
                 seconds: int = 1800) -> list:
        import dlplan.generator as dg

        pick = np.arange(train.n)
        if train.n > sample:
            pick = np.sort(np.random.default_rng(0).choice(train.n, sample, replace=False))
        states = [self.state(train.env, *train.env.members[m]) for m in pick]
        bools, nums, _, _ = dg.generate_features(
            self.factory, states, concept_complexity_limit=k, role_complexity_limit=k,
            boolean_complexity_limit=k, count_numerical_complexity_limit=k,
            distance_numerical_complexity_limit=0, time_limit=seconds, feature_limit=limit,
            generate_concept_distance_numerical=False, generate_transitive_closure_role=False,
            generate_transitive_reflexive_closure_role=False)
        return sorted([*bools, *nums], key=lambda f: (f.compute_complexity(), str(f)))


class _Dst:
    """Values after each row's action, read from the values per state."""

    def __init__(self, val: np.ndarray, index: np.ndarray) -> None:
        self.val, self.index = val, index

    def __getitem__(self, rows: np.ndarray) -> np.ndarray:
        return self.val[self.index[rows]]


@dataclass
class Pool:
    """A feature pool's values on the training rows (the arrays ``planning_d2l`` selects from)."""

    feats: list
    nz: np.ndarray  # [member, feature] non-zero
    chg: np.ndarray  # [row, feature] sign of the change + 1
    dst: _Dst

    def codes(self, cols: list[int]) -> tuple[list[np.ndarray], list[np.ndarray]]:
        return [self.nz[:, c] for c in cols], [self.chg[:, c] for c in cols]


def pool(dl: DL, train: Train, k: int, log=print) -> Pool:  # noqa: ANN001
    t0 = time.time()
    feats = dl.generate(train, k)
    env = train.env
    index: dict = {}
    states = []

    def add(i: int, s: State) -> int:
        j = index.setdefault((i, s), len(states))
        if j == len(states):
            states.append(dl.state(env, i, s))
        return j

    src = np.array([add(*env.members[m]) for m in range(train.n)])
    dst = np.array([add(env.members[m][0], t) for m in range(train.n) for _, _, t in env.rows(m)])
    log(f"  k={k}: {len(feats)} features generated, {len(states)} states, {time.time() - t0:.0f}s")
    # one of the features that agree on zero / non-zero and on the sign of every change
    w1, w2, w3 = np.random.default_rng(2).integers(1, 2**60, (3, len(dst)), dtype=np.int64)
    here = src[train.row_m]
    seen: set[int] = set()
    keep, cols, nz, chg = [], [], [], []
    vals = np.empty((len(states), len(feats)), np.int16, order="F")
    for lo in range(0, len(states), 1000):  # a new cache per block: a full one takes gigabytes
        cache = dl.dc.DenotationsCaches()
        for r in range(lo, min(lo + 1000, len(states))):
            vals[r] = [int(f.evaluate(states[r], cache)) for f in feats]
    for f, v in zip(feats, vals.T, strict=True):
        z = (v[src] != 0).astype(np.int8)
        c = (np.sign(v[dst] - v[here]) + 1).astype(np.int8)
        h = int((z * w1[: len(z)]).sum() + (c * w2).sum() + ((v[dst] != 0) * w3).sum())
        if h in seen or (z.min() == z.max() and c.min() == c.max()):
            continue
        seen.add(h)
        for a, x in zip((keep, cols, nz, chg), (f, v.copy(), z, c), strict=True):
            a.append(x)
    log(f"  k={k}: {len(keep)} distinct features, {time.time() - t0:.0f}s")
    return Pool(keep, np.stack(nz, 1), np.stack(chg, 1), _Dst(np.stack(cols, 1), dst))


def dl_code(dl: DL, names: list[str]) -> CodeFn:
    feats = [dl.factory.parse_boolean(n) if n.startswith("b_") else dl.factory.parse_numerical(n)
             for n in names]
    memo: dict = {}

    def val(e: Env, i: int, s: State) -> tuple[int, ...]:
        key = (id(e), i, s)
        if key not in memo:
            st = dl.state(e, i, s)
            memo[key] = tuple(int(f.evaluate(st, dl.cache)) for f in feats)
        return memo[key]

    def code(e: Env, m: int) -> Code:
        i, s = e.members[m]
        v = val(e, i, s)
        x = tuple(a != 0 for a in v)
        return x, [(a.name, *((n > o) - (n < o) for n, o in zip(val(e, i, t), v, strict=True)))
                   for a, _, t in e.rows(m)]

    return code


# ------------------------------------------------------------------ PDDL start and refinement
def lifted_nodes(env: Env, states: list[State]) -> tuple[NodeSet, frozenset[Obj]]:
    """The operator's DBN nodes, and the objects of every instance. Only the agent, the door and the
    like are written as constants, never an object of a type in ``Grid.things``."""
    spec = env.dom.operators[env.op]
    sig = SimpleNamespace(predicates=env.dom.predicates,
                          static_predicates=env.dom.static_predicates)
    objects = frozenset(o for inst in env.instances for o in inst.starts[0].objects)
    every = State(frozenset(), objects)
    constant = {o.type for o in objects} - env.dom.things
    return build_node_sets(sig, [spec], states=[every, *states],
                           constant_types=constant)[spec.name], objects


def lifted_table(train: Train) -> SimpleNamespace:
    """What Refine works on: the training ``rows`` with every candidate column (``cols``), the
    Q-values ``qs`` with their ``key``, the state predicates ``phi0`` of the PDDL start, and
    ``method``, which turns a pair (phi, psi) into a method."""
    env = train.env
    spec = env.dom.operators[env.op]
    rng = np.random.default_rng(0)
    some = [env.members[m][1] for m in rng.choice(train.n, min(400, train.n), replace=False)]
    # a predicate can hold only where the operator ends, as holding(P) does for pick(P)
    ends = {t: None for m in range(train.n) for _, j, t in env.rows(m) if j == SUCCESS}
    some += list(ends)[:400]
    ns, objects = lifted_nodes(env, some)
    types = lambda s: s.types()  # noqa: E731
    cols = [ab.Col(n.name, "state", ab.node_column(n, types, env.dom.things),
                   other=n.kind == "other", static=n.static)
            for n in (*ns.state_nodes(), *ns.static_nodes())]
    cols = [c for c in cols if len({c.fn(s, env.binding(0)) for s in some}) > 1
            or not c.static]
    start = pddl_start(spec, ns, {o.name: o.type for o in objects})
    names = {c.name for c in cols}
    phi0 = sorted({a for a, _ in start.dbn.edges() if a in names})

    # one group per instance; terminal states are appended after the members
    states = [s for _, s in env.members]
    moves, groups, qs, end = [], [], {}, {}
    for m in range(train.n):
        row = []
        for a, j, t in env.rows(m):
            if j < 0:
                k = len(states)
                states.append(t)
                end[k] = j
                j = k
            row.append((str(a), j, -0.1, False))
        moves.append(row)
    for i, inst in enumerate(env.instances):
        ms = [m for m in range(train.n) if env.members[m][0] == i]
        if not ms:  # sampled data: no state of this instance was kept
            continue
        q = {m: {str(a): float(train.row_q[train.first[m] + k])
                 for k, (a, _, _) in enumerate(env.rows(m))} for m in ms}
        qs[inst.key] = SimpleNamespace(op=inst.key, states=ms, q=q)
        groups.append((qs[inst.key], {**env.binding(ms[0]), "_inst": inst.key}))
    strip = lambda b: {k: v for k, v in b.items() if k != "_inst"}  # noqa: E731
    clean = [ab.Col(c.name, c.kind, (lambda s, b, c=c: c.fn(s, strip(b))) if c.kind == "state"
                    else c.fn, c.other, c.static) for c in cols]
    rows = ab.build_rows(
        spec.name, groups, SimpleNamespace(states=states, moves=moves),
        # sampled data: the next state can be one that was not kept, in which the operator goes on
        lambda oq, j: (ab.CONTINUES if j not in end else
                       ab.COMPLETES if end[j] == SUCCESS else ab.FAILS),
        lambda oq, i, r, j: r + TERMINAL_REWARD * (
            (end.get(j) == SUCCESS) - (end.get(j) == FAILURE)),
        clean)
    rows.instance = [b["_inst"] for b in rows.bindings]
    parts = [env.lifted_rows(m) for m in range(train.n)]
    which = {m: iter(p) for m, p in enumerate(parts)}  # build_rows keeps a state's action order
    rows.values |= dict(zip(LIFTED, map(list, zip(*(next(which[m]) for m in rows.states),
                                                  strict=True)), strict=True))
    clean += [ab.Col(n, "action", None) for n in LIFTED]
    key = lambda b: b["_inst"]  # noqa: E731
    fn = {c.name: c.fn for c in cols}

    def method(phi: list[str], psi: list[str], extra: dict) -> tuple[dict, CodeFn]:
        parts = [LIFTED.index(n) for n in psi]

        def code(e: Env, m: int) -> Code:
            _, s = e.members[m]
            b = e.binding(m)
            return (tuple(fn[c](s, b) for c in phi),
                    [tuple(a[k] for k in parts) for a in e.lifted_rows(m)])
        return {"phi": phi, "psi": psi, **extra}, code

    return SimpleNamespace(rows=rows, qs=qs, cols=clean, phi0=phi0, key=key, method=method)


def refine_and_prune(t: SimpleNamespace, log=print, prune: bool = True,  # noqa: ANN001
                     criterion: str = "a_star") -> tuple:
    """Refine, then Prune, on ``lifted_table``: (rows without the removed actions, Q-values, their
    key, phi, psi, removed abstract actions, conflicting rows left within an instance, phi0).
    Without ``prune`` no action is removed and every other step is the same. ``criterion``: what the
    last step asks of merged states, "pi_star" for a shared optimal abstract action (the check of
    the LLM's candidates), "a_star" for equal Q-values of it as well."""
    refine = partial(ab.refine, max_steps=12, log=log, by_instance=True)
    rows = t.rows
    phi, psi, _ = refine(rows, t.cols, t.phi0, list(ACTION_PREDICATE), fixed=ACTION_PREDICATE)
    pruned = ab.never_optimal(rows, t.qs, psi, t.key) if prune else {}
    if pruned:
        bs = ab.keys(rows, psi)
        rows = ab.restrict(rows, [k for k in range(len(rows)) if bs[k] not in pruned])
        phi, psi, _ = refine(rows, t.cols, t.phi0, psi, fixed=psi)  # psi names the removed
    conflicts = ab.n_conflicting(rows, phi, psi, by_instance=True)
    phi, _ = ab.pi_refine(rows, t.qs, t.cols, phi, psi, t.key, log=log, criterion=criterion)
    return rows, t.qs, t.key, phi, psi, list(pruned), conflicts, t.phi0


def lifted_methods(train: Train, log=print,  # noqa: ANN001
                   unpruned: bool = False) -> dict[str, tuple[dict, CodeFn]]:
    """The pairs "initial" and "refined" (Refine, then Prune); with ``unpruned`` only the pair with
    no action removed."""
    t = lifted_table(train)
    psi0 = list(ACTION_PREDICATE)
    *_, phi, psi, pruned, conflicts, _ = refine_and_prune(t, log, not unpruned)
    pair = t.method(phi, psi, {"pruned": [str(b) for b in pruned], "conflicts": conflicts})
    if unpruned:
        return {"unpruned": pair}
    return {"initial": t.method(t.phi0, psi0, {
        "conflicts": ab.n_conflicting(t.rows, t.phi0, psi0, by_instance=True)}), "refined": pair}


# ------------------------------------------------------------------ published abstractions
def expert_phi(op: str) -> dict[str, Callable[[State, dict], Hashable]] | None:
    """State variables of ``reprel/dfoci/{office,craftworld}.yaml`` (walls and plants are functions
    of the agent's cell on Office's one map)."""
    def at(kinds: Callable[[State, str, dict], bool]):  # noqa: ANN202
        return lambda s, b: tuple(sorted(a.args[1] for a in s.atoms_with("at")
                                         if kinds(s, a.args[0], b)))

    agent = at(lambda s, o, b: o == AGENT)
    held = lambda s, b: tuple(sorted(  # noqa: E731
        s.type_of(a.args[0]) for a in s.atoms_with("holding")))
    office = {"pickup": {"at(agent,L)": agent, "at(X,L)": at(lambda s, o, b: o == b["X"])},
              "deliver": {"at(agent,L)": agent,
                          "office(L)": lambda s, b: tuple(sorted(
                              a.args[0] for a in s.atoms_with("office")))}}
    crafts = {"at(agent,L)": agent, "holding(Y)": held,
              "at(R,L)": at(lambda s, o, b: s.type_of(o) == "rock"),
              "at(T,L)": at(lambda s, o, b: s.type_of(o) == "tree"),
              "at(P,L)": at(lambda s, o, b: o == b["P"])}
    return {**office, "pick": crafts, "go_to": crafts}.get(op)


def expert_method(train: Train) -> tuple[dict, CodeFn] | None:
    if train.env.dom.name not in ("office", "craftworld"):
        return None
    phi = expert_phi(train.env.op)

    def code(e: Env, m: int) -> Code:
        b = e.binding(m)
        return tuple(f(e.members[m][1], b) for f in phi.values()), e.lifted_rows(m)

    return {"phi": list(phi), "psi": LIFTED}, code


def ground_method() -> tuple[dict, CodeFn]:
    return ({"phi": ["ground state"], "psi": ["ground action"]},
            lambda e, m: ((e.instances[e.members[m][0]].op.args, e.members[m][1].atoms),
                          [str(a) for a, _, _ in e.rows(m)]))
