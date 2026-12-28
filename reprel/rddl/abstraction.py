"""State and action abstraction (phi_o, psi_o) of one operator, refined on an exact model.

Everything here is offline: the rows are every (state, grounding, legal ground action) of an
instance type, with the HTN wrapper's reward and outcome, and the evaluation uses exact Q*.

Rows. For operator o and grounding theta (P -> p), every state s with pre_o and not beta_o and
every a in Â(s) gives a row (s, theta, a) with targets r_o, outcome (continue / complete /
fail) and the next state s'.

Columns.
* State columns: the operator's lifted atoms (``reprel.abstraction.nodes``), e.g.
  ``at(taxi,Location)``, ``at(P,Location)``, ``at(Q,Location)`` (Q: other passengers).
  Value = sorted tuple of the free arguments of the matching atoms.
* Action columns, functions of (s, theta, a):
  - ``name``: the action's name (always in psi);
  - ``role(i)``: for an object argument i, the role it is bound to (``P``) or ``other``;
  - ``eq(i,c)``: argument i equals the value of location column c (e.g. move to P's cell);
  - ``rel(i,R,c)``: the object k with R(value of c, k, argument i) for a static relation R
    of the RDDL instance (``NBR(?l, ?d, ?c)`` gives the direction of a move from the taxi).
  psi^0 = {name} + role(i) of every object argument (the "role or other" lifting).

Abstract key of a row = (phi values of s, psi values of a). The pair (phi, psi) is
model-irrelevant on the rows if equal keys always give the same (r_o, outcome, phi(s')).

Refinement (deterministic counterexamples, as reprel/largo/deterministic.py): while two
rows share a key and differ in their targets, add a candidate column that separates them
(a singleton difference first; else the column that leaves the fewest conflicting rows,
fewest values on ties), then try to remove columns that are no longer needed.

Evaluation against exact Q*: an abstract action b is safe in abstract state x if every ground
action mapped to b in every member state of x is optimal there; (phi, psi) is pi*-irrelevant
if every abstract state has a safe abstract action.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Collection, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from reprel.abstraction.nodes import NodeSet
from reprel.core.atoms import Atom
from reprel.core.state import State
from reprel.largo.table import node_column

COMPLETES, CONTINUES, FAILS = "completes", "continues", "fails"

StateFn = Callable[[State, Mapping[str, str]], Hashable]
ActionFn = Callable[[State, Mapping[str, str], Atom], Hashable]


@dataclass(frozen=True)
class Col:
    name: str
    kind: str  # "state" or "action"
    fn: Any
    other: bool = False  # a state column about other objects (multiple groundings)
    static: bool = False  # never changes within an episode


@dataclass
class Rows:
    """All rows of one operator, columns evaluated once."""

    op: str
    states: list[int]  # model state index per row
    bindings: list[dict[str, str]]
    actions: list[str]
    reward: list[float]
    outcome: list[str]
    next_states: list[int]
    values: dict[str, list[Hashable]] = field(default_factory=dict)  # col -> per row
    next_values: dict[str, list[Hashable]] = field(default_factory=dict)  # state col -> per row
    instance: list[Hashable] = field(default_factory=list)  # instance (non-fluents) per row

    def __len__(self) -> int:
        return len(self.actions)


# ------------------------------------------------------------------ columns
def state_columns(nodes: NodeSet, nameless: Collection[str] = ()) -> list[Col]:
    """``nameless``: types whose objects are never named in a value (``node_column``)."""
    types_of = lambda s: s.types()  # noqa: E731
    cols = []
    for node in nodes.now:
        if node.pattern is None or node.static:
            continue
        cols.append(Col(node.name, "state", node_column(node, types_of, nameless),
                        other=node.kind == "other"))
    return cols


def static_columns(
    nodes: NodeSet, location_cols: Sequence[Col], location_type: str = "location",
    nameless: Collection[str] = (),
) -> list[Col]:
    """Static candidate columns: each static node as a whole (e.g. the whole wall layout),
    and each static node read at a location column's value: ``wall(at(taxi,Location),Dir)``
    = the D with wall(L0, D) where at(taxi, L0)."""
    cols: list[Col] = []
    for node in nodes.now:
        if node.pattern is None or not node.static:
            continue
        cols.append(Col(node.name, "state", node_column(node, lambda s: s.types(), nameless)))
        pred, slots = node.pattern.pred, node.pattern.args
        for i, var in enumerate(slots):
            if dict(node.var_types).get(var) != location_type:
                continue
            for c in location_cols:
                def f(s, b, pred=pred, i=i, c=c):  # noqa: ANN001, ANN202
                    vals = {v[0] if isinstance(v, tuple) else v for v in c.fn(s, b)}
                    return tuple(sorted(
                        tuple(x for j, x in enumerate(a.args) if j != i)
                        for a in s.atoms_with(pred) if a.args[i] in vals))
                name = pred + "(" + ",".join(
                    c.name if j == i else x for j, x in enumerate(slots)) + ")"
                cols.append(Col(name, "state", f, static=True))
    return cols


def action_columns(
    action_names: Iterable[str],
    arity: Mapping[str, int],
    location_cols: Sequence[Col],
    relations: Mapping[str, set[tuple[str, str, str]]],
    location_type: str = "location",
) -> list[Col]:
    """Candidate action columns. ``relations``: static R -> {(l, k, c)} triples (R(l,k,c))."""
    cols = [Col("name", "action", lambda s, b, a: a.pred)]

    def role(i: int):
        def f(s, b, a):
            if len(a.args) <= i:
                return None
            x = a.args[i]
            if s.type_of(x) == location_type:
                return "loc"
            return next((r for r, o in b.items() if o == x), "other")
        return f

    def eq(i: int, c: Col):
        def f(s, b, a):
            if len(a.args) <= i or s.type_of(a.args[i]) != location_type:
                return None
            return a.args[i] in [v[0] if isinstance(v, tuple) else v for v in c.fn(s, b)]
        return f

    def rel(i: int, rname: str, c: Col):
        triples = relations[rname]
        by_ends: dict[tuple[str, str], str] = {(l, x): k for l, k, x in triples}

        def f(s, b, a):
            if len(a.args) <= i or s.type_of(a.args[i]) != location_type:
                return None
            vals = [v[0] if isinstance(v, tuple) else v for v in c.fn(s, b)]
            return tuple(sorted(by_ends.get((v, a.args[i]), "-") for v in vals))
        return f

    max_arity = max(arity.values(), default=0)
    for i in range(max_arity):
        cols.append(Col(f"role({i})", "action", role(i)))
        for c in location_cols:
            cols.append(Col(f"eq({i},{c.name})", "action", eq(i, c)))
            for rname in relations:
                cols.append(Col(f"rel({i},{rname},{c.name})", "action", rel(i, rname, c)))
    return cols


# ------------------------------------------------------------------ rows
def build_rows(
    op_name: str,
    groundings: Sequence[tuple[Any, dict[str, str]]],  # (OperatorQ-like, binding)
    model: Any,
    outcome_of: Callable[[Any, int], str],
    reward_of: Callable[[Any, int, float, int], float],
    cols: Sequence[Col],
    instance_of: Callable[[Any], Hashable] | None = None,
) -> Rows:
    rows = Rows(op_name, [], [], [], [], [], [])
    for oq, binding in groundings:
        live = set(oq.states)
        for i in oq.states:
            for a, j, r, _done in model.moves[i]:
                rows.states.append(i)
                rows.bindings.append(binding)
                rows.actions.append(a)
                rows.reward.append(reward_of(oq, i, r, j))
                rows.outcome.append(outcome_of(oq, j) if j not in live else CONTINUES)
                rows.next_states.append(j)
    if instance_of is not None:
        inst: dict[int, Hashable] = {}
        rows.instance = [inst.setdefault(i, instance_of(model.states[i])) for i in rows.states]
    for c in cols:
        if c.kind == "state":
            cache: dict[tuple[int, tuple], Hashable] = {}

            def val(i: int, b: Mapping[str, str], c: Col = c) -> Hashable:
                key = (i, tuple(sorted(b.items())))
                if key not in cache:
                    cache[key] = c.fn(model.states[i], b)
                return cache[key]

            rows.values[c.name] = [val(i, b) for i, b in zip(rows.states, rows.bindings)]
            rows.next_values[c.name] = [val(j, b) for j, b in zip(rows.next_states, rows.bindings)]
        else:
            atoms = [Atom.parse(a) for a in rows.actions]
            rows.values[c.name] = [
                c.fn(model.states[i], b, a) for i, b, a in zip(rows.states, rows.bindings, atoms)
            ]
    return rows


# ------------------------------------------------------------------ model-irrelevance
def keys(rows: Rows, names: Sequence[str]) -> list[tuple]:
    cols = [rows.values[n] for n in names]
    return list(zip(*cols)) if cols else [()] * len(rows)


def available(rows: Rows, psi: Sequence[str]) -> list[frozenset]:
    """Per row: the abstract actions psi(Â(s)) available in the row's state."""
    bs = keys(rows, psi)
    by_state: dict[tuple, set] = defaultdict(set)
    sk = [(rows.states[k], tuple(sorted(rows.bindings[k].items()))) for k in range(len(rows))]
    for k in range(len(rows)):
        by_state[sk[k]].add(bs[k])
    frozen = {key: frozenset(v) for key, v in by_state.items()}
    return [frozen[sk[k]] for k in range(len(rows))]


def targets(rows: Rows, phi: Sequence[str], psi: Sequence[str] = ()) -> list[tuple]:
    """r_o, outcome, phi(s') and, when psi is given, the abstract actions available in s."""
    nxt = [rows.next_values[n] for n in phi]
    avail = available(rows, psi) if psi else [None] * len(rows)
    return [
        (round(rows.reward[k], 6), rows.outcome[k],
         tuple(col[k] for col in nxt) if rows.outcome[k] == CONTINUES else None, avail[k])
        for k in range(len(rows))
    ]


def conflicts(rows: Rows, phi: Sequence[str], psi: Sequence[str],
              target_phi: Sequence[str] | None = None,
              by_instance: bool = False) -> list[list[int]]:
    """Groups of rows with one key and more than one target (only the conflicting groups).

    Targets are r_o, the outcome and the next values of ``target_phi`` (default ``phi``).
    With ``by_instance`` two rows can conflict only if they come from the same instance (same
    non-fluents): model-irrelevance is a property of each MDP of the family.
    """
    by_key: dict[tuple, dict[tuple, list[int]]] = defaultdict(lambda: defaultdict(list))
    tg = targets(rows, phi if target_phi is None else target_phi, psi)
    for k, key in enumerate(keys(rows, [*phi, *psi])):
        if by_instance:
            key = (rows.instance[k], *key)
        by_key[key][tg[k]].append(k)
    return [sum(g.values(), []) for g in by_key.values() if len(g) > 1]


def n_conflicting(rows: Rows, phi: Sequence[str], psi: Sequence[str],
                  target_phi: Sequence[str] | None = None, by_instance: bool = False) -> int:
    return sum(len(g) for g in conflicts(rows, phi, psi, target_phi, by_instance))


@dataclass
class Step:
    action: str  # "add" / "remove"
    column: str
    reason: str
    conflicting_rows_after: int
    example: dict | None = None


def _describe(rows: Rows, model: Any, k: int, phi: Sequence[str], psi: Sequence[str]) -> dict:
    return {
        "binding": rows.bindings[k], "action": rows.actions[k],
        "phi": {n: rows.values[n][k] for n in phi}, "psi": {n: rows.values[n][k] for n in psi},
        "reward": rows.reward[k], "outcome": rows.outcome[k],
    }


def refine(
    rows: Rows,
    cols: Sequence[Col],
    phi0: Sequence[str],
    psi0: Sequence[str],
    model: Any = None,
    max_steps: int = 50,
    log: Callable[[str], None] = print,
    by_instance: bool = False,
    fixed: Collection[str] = ("name",),
) -> tuple[list[str], list[str], list[Step]]:
    """Counterexample refinement of (phi, psi) until no two rows conflict. Columns in ``fixed`` are
    never removed: the action's name and, where the action predicates tell the operator's object P
    from another object Q, its role."""
    from functools import partial

    conflicts_ = partial(conflicts, by_instance=by_instance)
    n_conflicting_ = partial(n_conflicting, by_instance=by_instance)
    kind = {c.name: c.kind for c in cols}
    phi, psi = list(phi0), list(psi0)
    steps: list[Step] = []
    n_vals = {c.name: len(set(rows.values[c.name])) for c in cols}
    for _ in range(max_steps):
        groups = conflicts_(rows, phi, psi)
        if not groups:
            break
        candidates = [c.name for c in cols if c.name not in phi and c.name not in psi]
        tg = targets(rows, phi, psi)
        # singleton differences between two rows of a group with different targets
        single: dict[str, int] = defaultdict(int)
        example: dict[str, tuple[int, int]] = {}
        for g in groups:
            by_t: dict[tuple, int] = {}
            for k in g:
                by_t.setdefault(tg[k], k)
            reps = list(by_t.values())
            for x in range(len(reps)):
                for y in range(x + 1, len(reps)):
                    a, b = reps[x], reps[y]
                    delta = [n for n in candidates if rows.values[n][a] != rows.values[n][b]]
                    if len(delta) == 1:
                        single[delta[0]] += 1
                        example.setdefault(delta[0], (a, b))
        before = sum(len(g) for g in groups)

        def score(n: str) -> tuple:
            ph, ps = (phi + [n], psi) if kind[n] == "state" else (phi, psi + [n])
            return (n_conflicting_(rows, ph, ps), n_vals[n])

        if single:
            pick = max(single, key=lambda n: (single[n], -n_vals[n]))
            reason = f"only difference in {single[pick]} counterexample pairs"
        else:
            pick = min(candidates, key=score)
            reason = "leaves the fewest conflicting rows"
            if score(pick)[0] >= before:
                log(f"  stop: no candidate reduces the {before} conflicting rows")
                break
        (phi if kind[pick] == "state" else psi).append(pick)
        ex = None
        if pick in example:
            a, b = example[pick]
            ex = {"row_a": _describe(rows, model, a, phi, psi),
                  "row_b": _describe(rows, model, b, phi, psi)}
        after = n_conflicting_(rows, phi, psi)
        steps.append(Step("add", pick, reason, after, ex))
        log(f"  add {pick:40s} ({reason}); conflicting rows left {after}")
        # remove columns that are no longer needed (largest value count first). A removed
        # state column stays a target, so it can go only if no target needs it as an input.
        for n in sorted([*phi, *psi], key=lambda n: -n_vals[n]):
            if n in fixed or n == pick:
                continue
            ph = [x for x in phi if x != n]
            ps = [x for x in psi if x != n]
            if n_conflicting_(rows, ph, ps, target_phi=phi) <= after:
                phi, psi = ph, ps
                steps.append(Step("remove", n, "not needed", n_conflicting_(rows, phi, psi)))
                log(f"  remove {n}")
    # final pass: remove every column the targets do not need (e.g. one fixed by pre_o)
    for n in sorted([*phi, *psi], key=lambda n: -n_vals[n]):
        if n in fixed:
            continue
        ph = [x for x in phi if x != n]
        ps = [x for x in psi if x != n]
        if n_conflicting_(rows, ph, ps, target_phi=phi) <= n_conflicting_(rows, phi, psi):
            phi, psi = ph, ps
            steps.append(Step("remove", n, "not needed", n_conflicting_(rows, phi, psi)))
            log(f"  remove {n}")
    return phi, psi, steps


# ------------------------------------------------------------------ evaluation vs Q*
@dataclass
class Evaluation:
    abstract_states: int
    abstract_actions: int
    ground_states: int
    unsafe_abstract_states: int  # no safe abstract action
    unsafe_ground_states: int
    max_loss: float  # max over unsafe x of min over b of max_s (V*(s) - Q*(s, a)), a ~ b
    examples: list[dict]

    @property
    def pi_star(self) -> bool:
        return self.unsafe_abstract_states == 0


def evaluate(
    rows: Rows, qs: Mapping[str, Any], phi: Sequence[str], psi: Sequence[str],
    op_key: Callable[[dict[str, str]], str], tol: float = 1e-6,
) -> Evaluation:
    """pi*-irrelevance of (phi, psi) against exact Q* of every grounding."""
    xs = keys(rows, phi)
    bs = keys(rows, psi)
    members: dict[tuple, set[tuple[str, int]]] = defaultdict(set)
    acts: dict[tuple, dict[tuple, list[tuple[str, int, str]]]] = defaultdict(lambda: defaultdict(list))
    for k in range(len(rows)):
        g = op_key(rows.bindings[k])
        members[xs[k]].add((g, rows.states[k]))
        acts[xs[k]][bs[k]].append((g, rows.states[k], rows.actions[k]))
    unsafe, unsafe_ground, max_loss, examples = 0, 0, 0.0, []
    for x, by_b in acts.items():
        best_loss = None
        for b, triples in by_b.items():
            loss = 0.0
            covered = {(g, s) for g, s, _ in triples}
            if covered != members[x]:  # b is not available in every member state
                continue
            for g, s, a in triples:
                q = qs[g].q[s]
                loss = max(loss, max(q.values()) - q[a])
            best_loss = loss if best_loss is None else min(best_loss, loss)
        if best_loss is None or best_loss > tol:
            unsafe += 1
            unsafe_ground += len(members[x])
            max_loss = max(max_loss, best_loss if best_loss is not None else float("inf"))
            if len(examples) < 5:
                examples.append({"phi": dict(zip(phi, x)), "members": len(members[x]),
                                 "loss": best_loss})
    n_b = len({b for by_b in acts.values() for b in by_b})
    return Evaluation(len(members), n_b, sum(len(m) for m in members.values()), unsafe,
                      unsafe_ground, max_loss, examples)


def evaluate_astar(
    rows: Rows, qs: Mapping[str, Any], phi: Sequence[str], psi: Sequence[str],
    op_key: Callable[[dict[str, str]], str], tol: float = 1e-6,
) -> dict:
    """a*-irrelevance (Li, Walsh and Littman 2006) of (phi, psi) against exact Q*.

    An abstract state x passes if some abstract action b is available in every member state,
    every ground action under b is optimal there, AND Q*(s, b) is the same for every member
    (so V* is equal across the merged states). Reports the abstract states that fail, the ones
    that are only pi*-safe, and the largest spread of Q*(., b) (or of V*) within one abstract
    state.
    """
    xs = keys(rows, phi)
    bs = keys(rows, psi)
    members: dict[tuple, set[tuple[str, int]]] = defaultdict(set)
    acts: dict[tuple, dict[tuple, list[tuple[str, int, str]]]] = defaultdict(lambda: defaultdict(list))
    for k in range(len(rows)):
        g = op_key(rows.bindings[k])
        members[xs[k]].add((g, rows.states[k]))
        acts[xs[k]][bs[k]].append((g, rows.states[k], rows.actions[k]))
    n_astar, n_pi_only, n_unsafe, ground_fail = 0, 0, 0, 0
    max_spread, mean_spread, examples = 0.0, [], []
    for x, by_b in acts.items():
        best = None  # (spread of Q*(., b)) over safe b
        for b, triples in by_b.items():
            if {(g, s) for g, s, _ in triples} != members[x]:
                continue
            qb: dict[tuple[str, int], float] = {}
            ok = True
            for g, s, a in triples:
                q = qs[g].q[s]
                if max(q.values()) - q[a] > tol:
                    ok = False
                    break
                qb[(g, s)] = max(qb.get((g, s), -np.inf), q[a])
            if not ok:
                continue
            spread = max(qb.values()) - min(qb.values())
            best = spread if best is None else min(best, spread)
        if best is None:
            n_unsafe += 1
            ground_fail += len(members[x])
            continue
        mean_spread.append(best)
        max_spread = max(max_spread, best)
        if best <= tol:
            n_astar += 1
        else:
            n_pi_only += 1
            ground_fail += len(members[x])
            if len(examples) < 5:
                examples.append({"phi": dict(zip(phi, x)), "members": len(members[x]),
                                 "q_spread": best})
    return {"abstract_states": len(members), "a_star_states": n_astar,
            "pi_star_only_states": n_pi_only, "unsafe_states": n_unsafe,
            "ground_states_failing_a_star": ground_fail,
            "ground_states": sum(len(m) for m in members.values()),
            "max_q_spread": max_spread,
            "mean_q_spread": float(np.mean(mean_spread)) if mean_spread else 0.0,
            "a_star": n_pi_only == 0 and n_unsafe == 0, "examples": examples}


# ------------------------------------------------------------------ action pruning
def never_optimal(
    rows: Rows, qs: Mapping[str, Any], psi: Sequence[str],
    op_key: Callable[[dict[str, str]], str], tol: float = 1e-6,
) -> dict[tuple, int]:
    """Abstract actions (psi values) none of whose ground actions is optimal in any row.

    Returns each such abstract action with the number of rows it covers. Removing them from
    the action set loses no optimal action, so pi* is unchanged.
    """
    bs = keys(rows, psi)
    seen: dict[tuple, int] = defaultdict(int)
    optimal: set[tuple] = set()
    for k in range(len(rows)):
        seen[bs[k]] += 1
        q = qs[op_key(rows.bindings[k])].q[rows.states[k]]
        if q[rows.actions[k]] >= max(q.values()) - tol:
            optimal.add(bs[k])
    return {b: n for b, n in seen.items() if b not in optimal}


def restrict(rows: Rows, keep: Sequence[int]) -> Rows:
    """The rows with the given indices (same columns)."""
    pick = lambda xs: [xs[k] for k in keep]  # noqa: E731
    out = Rows(rows.op, pick(rows.states), pick(rows.bindings), pick(rows.actions),
               pick(rows.reward), pick(rows.outcome), pick(rows.next_states))
    out.values = {n: pick(v) for n, v in rows.values.items()}
    out.next_values = {n: pick(v) for n, v in rows.next_values.items()}
    out.instance = pick(rows.instance) if rows.instance else []
    return out


def pi_refine(
    rows: Rows, qs: Mapping[str, Any], cols: Sequence[Col], phi: Sequence[str],
    psi: Sequence[str], op_key: Callable[[dict[str, str]], str], max_steps: int = 10,
    log: Callable[[str], None] = print, criterion: str = "a_star",
) -> tuple[list[str], list[Step]]:
    """Across instances: add state columns until every abstract state passes the test, each
    member judged by its own instance's exact Q*. criterion "a_star" (default, Nick Dec 21):
    a shared optimal abstract action with equal Q* across members (evaluate_astar);
    "pi_star": a shared optimal abstract action only. Each step adds the column leaving the
    fewest failing ground states (ties: fewest abstract states, i.e. the coarsest, then fewest
    values)."""
    phi = list(phi)
    steps: list[Step] = []
    n_vals = {c.name: len(set(rows.values[c.name])) for c in cols if c.kind == "state"}

    def fails(ph: Sequence[str]) -> tuple[int, int]:
        if criterion == "a_star":
            e = evaluate_astar(rows, qs, ph, psi, op_key)
            return e["ground_states_failing_a_star"], e["abstract_states"]
        e = evaluate(rows, qs, ph, psi, op_key)
        return e.unsafe_ground_states, e.abstract_states

    cur = fails(phi)
    for _ in range(max_steps):
        if cur[0] == 0:
            break
        best = None
        for c in cols:
            if c.kind != "state" or c.name in phi:
                continue
            f = fails(phi + [c.name])
            sc = (f[0], f[1], n_vals[c.name])
            if best is None or sc < best[0]:
                best = (sc, c.name, f)
        if best is None or best[0][0] >= cur[0]:
            log(f"  {criterion}-stop: nothing reduces {cur[0]} failing ground states")
            break
        _, name, cur = best
        phi.append(name)
        steps.append(Step("add", name, f"{criterion}: fewest failing ground states", cur[0]))
        log(f"  {criterion}-add {name}: failing ground states {cur[0]}")
    return phi, steps
