"""Abstractions of the planning-domain operators and their zero-shot transfer.

Methods (each a pair (phi, psi), chosen on the training instances only):
  initial   phi = the lifted atoms of the operator's PDDL start; psi = action name + role of each
            argument (the operator's parameter it is, or "other")
  refined   Refine then Prune, as for Taxi: counterexample refinement over lifted atoms and action
            descriptors, abstract actions never optimal under exact Q* removed, refined again
  rules     the feature list of ``planning_features`` (no LLM), selected against exact Q*

Lifted atoms that range over other objects of a parameter's type are counts, so a refinement can
get stuck: "conflicts" is the number of training rows that still disagree when it stops.

    python -m reprel.rddl.planning_eval blocksworld clear     # one operator -> results/
    python -m reprel.rddl.planning_eval table                 # all results as a table
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from reprel.abstraction.nodes import build_node_sets
from reprel.llm_start.pddl_start import pddl_start

from . import abstraction as ab
from . import planning_features as pf
from .paths import RESULTS, ZERO_SHOT, place
from .planning_domains import DOMS
from .planning_exact import groundings, moves_of, reachable, solve
from .taxi_exact import TERMINAL_REWARD

# groundings used on the held-out instances: Blocksworld is symmetric in the block names
FIRST = {"blocksworld": lambda op: op.args in (("b1",), ("b1", "b2"))}
FAST = {"blocks6", "disks6", "disks7", "c4b3", "c6b4"}  # sets for the name- and
# count-based methods


def columns(dom, op_name: str, insts: list[str]):  # noqa: ANN001, ANN201
    """Candidate columns of the refinement and the PDDL start of the operator."""
    spec = next(o for o in dom.operators if o.name == op_name)
    sig = SimpleNamespace(predicates=dom.predicates, static_predicates=dom.static_predicates)
    states = [s for i in insts for s in reachable(dom, i)[:200]]
    ns = build_node_sets(sig, [spec], states=states)[op_name]
    cols = ab.state_columns(ns)
    cols += [ab.Col(n.name, "state", ab.node_column(n, lambda s: s.types()), static=True)
             for n in ns.static_nodes()]
    cols.append(ab.Col("name", "action", lambda s, b, a: a.pred))
    slots = max(len(a.split(",")) for s in states for a, _ in dom.successors(s))
    objs = [n for n in ns.now if n.pattern is not None and n.kind != "other" and n.free_vars]
    for i in range(slots):
        def role(s, b, a, i=i):  # noqa: ANN001, ANN202
            return None if len(a.args) <= i else \
                next((r for r, o in b.items() if o == a.args[i]), "other")

        def obj(s, b, a, i=i):  # noqa: ANN001, ANN202 - names the object: only old results use it
            return None if len(a.args) <= i else \
                next((r for r, o in b.items() if o == a.args[i]), a.args[i])

        cols += [ab.Col(f"role({i})", "action", role), ab.Col(f"object({i})", "action", obj)]
        for n in objs:
            fn = ab.node_column(n, lambda s: s.types())

            def eq(s, b, a, i=i, fn=fn):  # noqa: ANN001, ANN202
                return None if len(a.args) <= i else a.args[i] in {v[0] for v in fn(s, b)}

            cols.append(ab.Col(f"eq({i},{n.name})", "action", eq))
    kinds = dict(states[0].types())
    start = pddl_start(spec, ns, kinds)
    names = {c.name for c in cols}
    phi0 = sorted({a for a, _ in start.dbn.edges() if a in names})
    return cols, phi0, ["name", *(f"role({i})" for i in range(slots))]


def ab_rows(dom, op_name: str, insts: list[str], cols, keep=lambda op: True):  # noqa: ANN001, ANN201
    states, moves, qs, groups = [], [], {}, []
    flags = {}
    spec = next(o for o in dom.operators if o.name == op_name)
    for inst in insts:
        off = len(states)
        states += reachable(dom, inst)
        moves += [[(a, j + off, -0.1, False) for a, j in m] for m in moves_of(dom, inst)]
        for op in groundings(dom, op_name, inst):
            if not keep(op):
                continue
            live, beta, rows = solve(dom.name, inst, op)
            key = f"{inst}:{op}"
            q = {int(i) + off: {a: v for a, _, v in r} for i, r in zip(live, rows, strict=True)}
            qs[key] = SimpleNamespace(op=key, states=list(q), q=q)
            flags[key] = (off, beta)
            groups.append((qs[key], {**dict(zip(spec.roles, op.args, strict=True)),
                                     "_inst": inst}))
    model = SimpleNamespace(states=states, moves=moves)

    def outcome(oq, j):  # noqa: ANN001, ANN202
        off, beta = flags[oq.op]
        return ab.COMPLETES if beta[j - off] else ab.FAILS

    def reward(oq, i, r, j):  # noqa: ANN001, ANN202
        off, beta = flags[oq.op]
        return r + (TERMINAL_REWARD if beta[j - off] else 0 if j in oq.q else -TERMINAL_REWARD)

    clean = [ab.Col(c.name, c.kind, _strip(c), c.other, c.static) for c in cols]
    return ab.build_rows(op_name, groups, model, outcome, reward, clean), qs


def refine(rows, cols, phi, psi, log, fixed=("name",)):  # noqa: ANN001, ANN201
    """``ab.refine``, then state columns until the states of an abstract state offer the same
    abstract actions, repeated until neither changes. ``ab.refine`` compares rows with the same
    abstract action, so it cannot separate states that share none (e.g. truck docked or not)."""
    state_cols = [c.name for c in cols if c.kind == "state"]

    def mixed(ph: list[str], ps: list[str]) -> int:
        seen: dict = {}
        for x, a in zip(ab.keys(rows, ph), ab.available(rows, ps), strict=True):
            seen.setdefault(x, {}).setdefault(a, 0)
            seen[x][a] += 1
        return sum(sum(v.values()) - max(v.values()) for v in seen.values())

    for _ in range(4):
        phi, psi, steps = ab.refine(rows, cols, phi, psi, log=log, max_steps=12, fixed=fixed)
        changed = False
        while (now := mixed(phi, psi)) > 0:
            best = min((mixed([*phi, n], psi), len(set(rows.values[n])), n)
                       for n in state_cols if n not in phi)
            if best[0] >= now:
                break
            phi, changed = [*phi, best[2]], True
            log(f"  add {best[2]} (available actions differ); rows left {best[0]}")
        if not changed or ab.n_conflicting(rows, phi, psi) == 0:
            break
    return phi, psi, steps


def refined_table(dom, op_name: str, log=print, prune: bool = True) -> tuple:  # noqa: ANN001
    """Refine, then Prune, as ``grid_methods.refine_and_prune`` returns it. The action predicates
    (name and role of each argument) are never merged, and no predicate names an object."""
    insts = dom.sets["train"]
    keep = FIRST.get(dom.name, lambda op: True)
    cols, phi0, psi0 = columns(dom, op_name, insts)
    cols = [c for c in cols if not c.name.startswith("object(")]
    rows, qs = ab_rows(dom, op_name, insts, cols, keep)

    def key(b: dict) -> str:
        return f"{b['_inst']}:{op_name}(" + ",".join(
            v for r, v in b.items() if r != "_inst") + ")"

    phi, psi, _ = refine(rows, cols, phi0, psi0, log, fixed=psi0)
    pruned = ab.never_optimal(rows, qs, psi, key) if prune else {}
    if pruned:
        bs = ab.keys(rows, psi)
        rows = ab.restrict(rows, [k for k in range(len(rows)) if bs[k] not in pruned])
        phi, psi, _ = refine(rows, cols, phi0, psi, log, fixed=psi)  # psi names the removed
    return rows, qs, key, phi, psi, list(pruned), ab.n_conflicting(rows, phi, psi), phi0


def _strip(c: ab.Col):  # noqa: ANN202
    """The column without the bookkeeping key ``_inst`` of the binding."""
    def drop(b):  # noqa: ANN001, ANN202
        return {k: v for k, v in b.items() if k != "_inst"}
    if c.kind == "state":
        return lambda s, b: c.fn(s, drop(b))
    return lambda s, b, a: c.fn(s, drop(b), a)


def evaluate(train: pf.Data, test: pf.Data, x: tuple, b: tuple) -> dict:
    r = pf.zero_shot(train, test, x[0], b[0], x[1], b[1])
    bad = pf.failing(pf.ids([x[1]], test.n), pf.pairs(test, pf.ids([b[1]], len(test.row_m))))
    return {"states": test.n, **{k: round(float(v.mean()), 4) for k, v in r.items()},
            "abstract_states": bad[1], "unsafe": bad[2]}


def run(dom_name: str, op_name: str,
        on_codes: Callable[[str, str, tuple, tuple], None] | None = None) -> dict:
    """All methods of one operator. ``on_codes(method, test set, x, b)`` receives the shared
    (train, test) codes of the abstract states and actions."""
    t0 = time.time()
    dom = DOMS[dom_name]
    insts = dom.sets["train"]
    keep = FIRST.get(dom_name, lambda op: True)
    train = pf.load(dom_name, op_name, insts)
    tests = {n: pf.load(dom_name, op_name, i, keep) for n, i in dom.sets.items() if n != "train"}
    out: dict = {"domain": dom_name, "operator": op_name, "train": insts,
                 "train_states": train.n, "methods": {}}

    cols, phi0, psi0 = columns(dom, op_name, insts)
    # Blocksworld: every grounding is the same up to block names, so one per instance is enough
    full, train = train, pf.load(dom_name, op_name, insts, keep) if dom_name in FIRST else train
    rows, qs = ab_rows(dom, op_name, insts, cols, keep)
    m_id = {}
    for k in range(len(rows)):
        m_id.setdefault((rows.bindings[k]["_inst"], *rows.bindings[k].values(), rows.states[k]),
                        len(m_id))
    assert len(m_id) == train.n and len(rows) == len(train.row_m)

    def add(name: str, phi: list[str], psi: list[str], extra: dict) -> None:
        def cd(rs, names):  # noqa: ANN001, ANN202
            return [np.array([hash(v) for v in rs.values[n]]) for n in names]

        def first(v, data):  # noqa: ANN001, ANN202
            return v[np.searchsorted(data.row_m, np.arange(data.n))]

        res = {"phi": phi, "psi": psi, **extra, "test": {}}
        bad = None
        for t, data in tests.items():
            if t not in FAST:
                continue
            te, _ = ab_rows(dom, op_name, dom.sets[t],
                            [c for c in cols if c.name in {*phi, *psi}], keep)
            x = pf.codes([first(v, train) for v in cd(rows, phi)],
                         [first(v, data) for v in cd(te, phi)], train.n, data.n)
            b = pf.codes(cd(rows, psi), cd(te, psi), len(rows), len(te))
            if on_codes:
                on_codes(name, t, x, b)
            res["test"][t] = evaluate(train, data, x, b)
            bad = pf.failing(pf.ids([x[0]], train.n),
                             pf.pairs(train, pf.ids([b[0]], len(train.row_m))))
        res |= {"abstract_states": bad[1], "unsafe": bad[2], "uncovered": bad[0]}
        out["methods"][name] = res
        print(f"[{time.time() - t0:.0f}s] {name}: phi={phi} psi={psi} "
              f"{ {k: v for k, v in res.items() if k not in ('phi', 'psi')} }", flush=True)

    add("initial", phi0, psi0, {"conflicts": ab.n_conflicting(rows, phi0, psi0)})
    quiet = lambda s: print("   ", s.strip(), flush=True)  # noqa: E731
    _, _, _, phi2, psi2, pruned, conflicts, _ = refined_table(dom, op_name, quiet)
    add("refined", phi2, psi2, {"conflicts": conflicts,
                                "pruned": [str(b) for b in pruned]})

    train = full
    f_all, g_all = pf.feature_list(train)
    f, g, cur = pf.search(train, f_all, g_all, log=quiet)
    res = {"phi": f, "psi": ["name", *g], "features_offered": [len(f_all), len(g_all)],
           "uncovered": cur[0], "abstract_states": cur[1], "unsafe": cur[2], "test": {}}
    for t, data in tests.items():
        sets = pf.Concepts(data).all()
        x = pf.codes([f_all[n] for n in f], [pf.state_feature(data, n, sets) for n in f],
                     train.n, data.n)
        b = pf.codes([train.row_name, *(g_all[n] for n in g)],
                     [data.row_name, *(pf.action_feature(data, n, sets) for n in g)],
                     len(train.row_m), len(data.row_m))
        res["test"][t] = evaluate(train, data, x, b)
        if dom_name == "hanoi":  # by the number of disks smaller than D
            small = np.array([int(op.args[0][1:]) - 1 for op, _, _ in data.members])
            z = pf.zero_shot(train, data, x[0], b[0], x[1], b[1])["success"]
            res["test"][t]["success_by_smaller_disks"] = {
                int(k): float(z[small == k].mean()) for k in np.unique(small)}
    out["methods"]["rules"] = res
    print(f"[{time.time() - t0:.0f}s] rules: {res}", flush=True)
    place(dom_name, ZERO_SHOT, f"{dom_name}_{op_name}.json").write_text(json.dumps(out, indent=1))
    return out


def result_files(kind: str) -> list[Path]:
    """The per-operator result files of the three domains."""
    return [f for d in sorted(DOMS) for f in sorted((RESULTS / d / kind).glob(f"{d}_*.json"))]


def table() -> str:
    lines = ["| Operator | Abstraction | Abstract states | Unsafe "
             "| Held-out: success / optimal length (unseen) |",
             "|---|---|---|---|---|"]
    for f in result_files(ZERO_SHOT):
        d = json.loads(f.read_text())
        for m, r in d["methods"].items():
            t = "; ".join(f"{n} {v['success']:.2f} / {v['optimal']:.2f} ({v['unseen']:.2f})"
                          for n, v in r["test"].items())
            lines.append(f"| {d['operator']} | {m} | {r['abstract_states']} | {r['unsafe']} "
                         f"| {t} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    if argv == ["table"]:
        (RESULTS / "studies/planning/zero_shot_table.md").write_text(table())
        print(table())
    else:
        run(*argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
