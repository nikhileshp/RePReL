"""Step 2: refine a proposed state's DBN on the same exploration data D_o.

Nodes: the proposed state (kept nodes + new nodes computed by the proposer's code), the
action, R and beta. Held back (added only when no proposed node resolves a
counterexample): the operator's lifted atoms, including ones over other objects.
Targets: R, beta and the next value of every node in the state (a held-back node that is
added joins the state, so its next value becomes a target too).

Counterexample for target T with parents pa: two rows with the same values of pa and the
same action but a different value of T. Its conflict set Delta = candidate nodes whose
now-values differ between the two rows. Add: a proposed node that is a singleton Delta
of some counterexample, else the proposed node in most Deltas (fewest values on ties),
else the same over held-back nodes. Prune each parent whose removal makes no
counterexample. Targets in --exempt are reported but not refined (observed each step).

Run from the RePReL repo root:
  uv run python reprel/forge/proposer/refine_proposal.py --domain boxworld \
      --operator pick_key --spec SPEC.json --rows 15000 [--exempt "neighbor(Dir,Sensed)"]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from propose import spec_columns  # noqa: E402

R, B = "R", "beta"


class _Coder:
    def __init__(self, vals):  # noqa: ANN001
        self._v = vals

    def values(self):  # noqa: ANN202
        return self._v


def cached_table(problem, a, collect):  # noqa: ANN001, ANN201
    """The operator's exploration table D_o. With FORGE_STEP2_CACHE=DIR set, the fields
    step 2 reads are stored once per (domain, n, rows, seed, operator) and reused, so the
    candidates of a batch share one collection (same data, same result, faster)."""
    import os
    import pickle
    from types import SimpleNamespace

    from reprel.largo.table import ACTION, REWARD, TERMINATED

    d = os.environ.get("FORGE_STEP2_CACHE")
    path = (Path(d) / f"{a.domain}_{a.n}_{a.rows}_{a.seed}_{a.operator}.pkl") if d else None
    if path is not None and path.exists():
        return pickle.loads(path.read_bytes())
    t = collect(problem, a.rows, a.seed, cap=True)[a.operator]
    if path is None:
        return t

    lite = SimpleNamespace(
        in_scope=list(t.in_scope), states=list(t.states), next_states=list(t.next_states),
        bindings=list(t.bindings), actions=list(t.actions), rewards=list(t.rewards),
        outcomes=list(t.outcomes),
        _coders={k: _Coder(list(t._coders[k].values())) for k in (ACTION, REWARD, TERMINATED)})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(lite))
    tmp.rename(path)
    return lite


def main(argv=None) -> int:  # noqa: ANN001
    p = argparse.ArgumentParser()
    p.add_argument("--domain", default="boxworld")
    p.add_argument("--operator", required=True)
    p.add_argument("--spec", required=True)
    p.add_argument("--n", type=int, default=2)
    p.add_argument("--rows", type=int, default=15000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--exempt", default="")
    p.add_argument("--max-adds", type=int, default=12)
    p.add_argument("--local-check", default="",
                   help="';'-separated invented variables: exempt those that are local observations")
    p.add_argument("--out", default="")
    a = p.parse_args(argv)

    from reprel.largo.table import scope_columns
    from reprel.scripts.largo_learn import build_node_sets, make_instance
    from reprel.scripts.largo_run import collect

    problem = make_instance(a.domain, a.n)
    table = cached_table(problem, a, collect)
    rows = [i for i, ok in enumerate(table.in_scope) if ok]
    spec = json.loads(Path(a.spec).read_text())[a.operator]
    proposed = spec_columns(problem, a.operator, spec)
    pnames = [c.name for c in proposed]
    nodes = build_node_sets(problem.domain, problem.planner.operator_specs)[a.operator]
    held = [c for c in scope_columns(nodes) if c.name not in pnames and not c.static]
    cols = {c.name: c for c in proposed + held}
    is_prop = {n: n in pnames for n in cols}

    now, nxt, errs = {}, {}, defaultdict(int)

    def val(c, s, b):  # noqa: ANN001, ANN202
        try:
            return c.fn(s, b)
        except Exception as e:  # noqa: BLE001  proposer code error: counted, kept as a value
            errs[f"{c.name}: {type(e).__name__}: {e}"] += 1
            return "<error>"

    for n, c in cols.items():
        now[n] = [val(c, table.states[i], table.bindings[i]) for i in rows]
        nxt[n] = [val(c, table.next_states[i], table.bindings[i]) for i in rows]
    if errs:
        print("code errors (row count):", dict(errs), flush=True)
    from reprel.largo.table import ACTION, REWARD, TERMINATED

    def dec(key, codes):  # noqa: ANN001, ANN202
        vals = table._coders[key].values()
        return [vals[c] for c in codes]

    act = dec(ACTION, [table.actions[i] for i in rows])
    tval = {R: dec(REWARD, [table.rewards[i] for i in rows]),
            B: dec(TERMINATED, [table.outcomes[i] for i in rows])}
    nvals = {n: len(set(v)) for n, v in now.items()}
    N = len(rows)
    print(f"{a.operator}: {N} rows; proposed {pnames}; held back {[c.name for c in held]}",
          flush=True)

    def conflicts(target_vals, pa, limit=400):
        groups = {}
        out = []
        for i in range(N):
            k = (act[i], *(now[n][i] for n in pa))
            j = groups.setdefault(k, i)
            if j != i and target_vals[j] != target_vals[i]:
                out.append((j, i))
                groups[k] = j
                if len(out) >= limit:
                    break
        return out

    def n_conflict_groups(target_vals, pa):
        seen = defaultdict(set)
        for i in range(N):
            seen[(act[i], *(now[n][i] for n in pa))].add(target_vals[i])
        return sum(1 for v in seen.values() if len(v) > 1), len(seen)

    exempt = {x.strip() for x in a.exempt.split(";") if x.strip()}
    local = {}
    lc = [x.strip() for x in a.local_check.split(";") if x.strip() in cols]
    if lc:
        from local import local_variables
        local = local_variables(cols, [table.states[i] for i in rows] +
                                [table.next_states[i] for i in rows],
                                [table.bindings[i] for i in rows] * 2, lc)
        exempt |= {n for n, r in local.items() if r["local"]}
        print("local observation check:", local, flush=True)
    state = list(pnames)
    parents: dict[str, list[str]] = {}
    added_held: list[str] = []
    todo = [R, B] + [n for n in state]
    done = set()
    report = {}
    examples = []
    while todo:
        t = todo.pop(0)
        if t in done:
            continue
        done.add(t)
        tv = tval[t] if t in (R, B) else nxt[t]
        if t in exempt:
            g, tot = n_conflict_groups(tv, state)
            report[t] = {"exempt": True, "conflict groups given whole state": g, "of": tot}
            continue
        pa: list[str] = []
        stuck = []
        for _ in range(a.max_adds):
            pairs = conflicts(tv, pa)
            if not pairs:
                break
            deltas = [{n for n in cols if n not in pa and now[n][i] != now[n][j]}
                      for i, j in pairs]
            pick = None
            for pool_prop in (True, False):
                ds = [d & {n for n in cols if is_prop[n] == pool_prop} for d in deltas]
                singles = sorted({next(iter(d)) for d in ds if len(d) == 1},
                                 key=lambda n: nvals[n])
                if singles:
                    pick = singles[0]
                    break
                cnt = defaultdict(int)
                for d in ds:
                    for n in d:
                        cnt[n] += 1
                if cnt:
                    pick = max(cnt, key=lambda n: (cnt[n], -nvals[n]))
                    break
            if pick is None:
                stuck = pairs[:3]
                break
            if not is_prop[pick]:
                for (i, j), d in zip(pairs, deltas):
                    if pick in d and not (d & set(pnames)):
                        examples.append({"target": t, "needs": pick, "action": act[i],
                            "proposed values (same in both)": {n: now[n][i] for n in pnames},
                            "target next value": [tv[i], tv[j]],
                            "needed atom values": [now[pick][i], now[pick][j]]})
                        break
            pa.append(pick)
            if not is_prop[pick] and pick not in state:
                state.append(pick)
                added_held.append(pick)
                todo.append(pick)
        for n in list(pa):  # prune
            rest = [x for x in pa if x != n]
            if not conflicts(tv, rest, limit=1):
                pa = rest
        parents[t] = pa
        g, tot = n_conflict_groups(tv, pa)
        report[t] = {"parents": pa, "conflict groups left": g, "of": tot,
                     "irreducible example rows": [list(x) for x in stuck]}
        for n in pa:
            if n not in done and n in state:
                todo.append(n)
    keyset = {tuple(now[n][i] for n in state) for i in range(N)}
    pairs_seen = {(act[i], *(now[n][i] for n in state)) for i in range(N)}
    summary = {"operator": a.operator, "rows": N, "proposed": pnames,
               "held back added": added_held, "final state": state,
               "abstract states seen": len(keyset),
               "coverage (seen state-action / states x actions)":
                   round(len(pairs_seen) / (len(keyset) * problem.domain.n_actions), 3),
               "targets": report, "code errors": dict(errs), "examples": examples,
               "local observations": local}
    print(json.dumps(summary, indent=1, default=str))
    if a.out:
        Path(a.out).write_text(json.dumps(summary, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
