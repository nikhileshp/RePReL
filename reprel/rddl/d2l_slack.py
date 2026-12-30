"""D2L's selection with its slack (Frances, Bonet & Geffner, AAAI 2021, arXiv 2101.00692): which
transitions are good is chosen together with the features.

Their theory, with delta = 2 as in all their experiments:
  every state that is not a goal has a good transition;
  Good(s, s') implies V(s') < V(s), where V*(s) <= V(s) <= delta V*(s), so good transitions never
  loop and reach the goal within delta times the fewest steps;
  a transition into a dead end is never good;
  a good and a not good transition differ in a selected feature (or in the action's name, which our
  abstract actions keep), and so does a goal state from any other state.
The selected features have the least total complexity.

``d2l_ilp`` fixes Good to "optimal" instead (delta = 1), which is stricter.

Transitions with the same action name and the same values of every feature are one class with one
Good variable. Two kinds of constraints are added only when a solution breaks them: "this good
class and that one differ", and the constraints of a state. Every round solves a relaxation, so
its lower bound holds for the full problem, and a solution that breaks nothing on ALL training
states is a solution of the full problem. If the pool admits none, states may stay without a good
transition at a cost far above any feature's.

The policy is D2L's: take any transition whose class under the selected features is good.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

DEAD = 10**6  # distance of a state from which the goal cannot be reached
SKIP = 10_000  # cost of a state without a good transition, if that is allowed
MOST = 1000  # constraints added per round


@dataclass
class Problem:
    """Transitions of the training states. ``to``: node after the row, -1 for the goal, -2 for a
    dead end; nodes >= n are states without rows. ``dist``: fewest steps to the goal per node."""

    n: int
    state: np.ndarray  # [row]
    to: np.ndarray  # [row]
    dist: np.ndarray  # [node]
    codes: np.ndarray  # [row, feature]: 3 * (feature is not 0 before) + sign of its change + 1
    name: np.ndarray  # [row] action name
    goal: np.ndarray  # [goal state, feature] not 0
    live: np.ndarray  # [other state, feature] not 0
    cost: np.ndarray  # [feature]


def distances(n: int, state: np.ndarray, to: np.ndarray, start: np.ndarray) -> np.ndarray:
    """Fewest steps to the goal. ``start``: known distances of the nodes (DEAD if unknown)."""
    d = start.astype(np.int64).copy()
    while True:
        after = np.where(to >= 0, d[to], np.where(to == -1, 0, DEAD))
        new = d.copy()
        np.minimum.at(new, state, np.minimum(after + 1, DEAD))
        if (new == d).all():
            return d
        d = new


def _classes(a: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(a)
    view = a.view(np.dtype((np.void, a.dtype.itemsize * a.shape[1])))[:, 0]
    return np.unique(view, return_inverse=True)[1].reshape(-1)


def _group(codes: np.ndarray, name: np.ndarray, cols: list[int]) -> np.ndarray:
    if not cols:
        return np.unique(name, return_inverse=True)[1].reshape(-1)
    k = _classes(codes[:, cols])
    return np.unique(k * (int(name.max()) + 1) + name, return_inverse=True)[1].reshape(-1)


def check(p: Problem, good: np.ndarray, delta: int) -> dict:
    """What the policy "take any good row" does from every state. ``worst``: its longest way to the
    goal (DEAD if it can loop, die or stop)."""
    has = np.zeros(p.n, bool)
    has[p.state[good]] = True
    alive = p.dist[:p.n] < DEAD
    worst = np.full(len(p.dist), DEAD, np.int64)
    worst[p.n:] = p.dist[p.n:]  # beyond the training states nothing is known but the distance
    left = np.bincount(p.state[good], minlength=p.n)
    rows = np.flatnonzero(good)
    order = rows[np.argsort(p.to[rows], kind="stable")]
    ends = p.to[order]
    into = lambda j: order[np.searchsorted(ends, j):np.searchsorted(ends, j, "right")]  # noqa: E731
    top = np.zeros(p.n, np.int64)
    todo = [-1, *(j for j in np.unique(ends).tolist() if j >= p.n and p.dist[j] < DEAD)]
    while todo:
        j = todo.pop()
        w = 0 if j == -1 else worst[j]
        for r in into(j):
            s = p.state[r]
            top[s] = max(top[s], w + 1)
            left[s] -= 1
            if left[s] == 0:
                worst[s] = top[s]
                todo.append(int(s))
    stuck = alive & ~has
    late = alive & has & (worst[:p.n] < DEAD) & (worst[:p.n] > delta * p.dist[:p.n])
    never = alive & has & (worst[:p.n] >= DEAD)
    return {"stuck": stuck, "late": late, "never": never, "worst": worst}


def _to_blame(p: Problem, good: np.ndarray, c: dict, rng: np.random.Generator, most: int
              ) -> set[int]:
    """States whose constraints rule out what went wrong: the states without a good row, a loop,
    and the whole longest way of a state that takes too long."""
    out: set[int] = set()
    first = np.searchsorted(p.state, np.arange(p.n + 1))
    worst = c["worst"]
    bad = [np.flatnonzero(c[k]) for k in ("stuck", "never", "late")]
    for k, ms in zip(("stuck", "never", "late"), bad, strict=True):
        for s in rng.permutation(ms)[:most]:
            s = int(s)
            if k == "stuck":
                out.add(s)
                continue
            path: dict[int, int] = {}
            while 0 <= s < p.n and s not in path:
                path[s] = len(path)
                rows = [r for r in range(first[s], first[s + 1]) if good[r]]
                if not rows:
                    break
                w = [worst[p.to[r]] if p.to[r] >= 0 else 0 if p.to[r] == -1 else DEAD
                     for r in rows]
                s = int(p.to[rows[int(np.argmax(w))]])
            out |= set(path)
    return out


def select(p: Problem, delta: int = 2, seconds: float = 600, workers: int = 4, seed: int = 0,
           log: Callable = print, first: int = 200, upper: int | None = None) -> dict:
    """The features and the good classes. ``upper``: only solutions of at most this cost that solve
    every state, the first one that is found; status INFEASIBLE if there is none. ``status``:
    OPTIMUM (proven for all training states),
    FEASIBLE (nothing is broken, a cheaper solution may exist) or STOPPED (the policy of the last
    round that leaves the fewest states unsolved)."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    cls = _group(p.codes, p.name, list(range(p.codes.shape[1])))
    n_cls = int(cls.max()) + 1
    rep = np.zeros(n_cls, np.int64)
    rep[cls[::-1]] = np.arange(len(cls))[::-1]
    ccode, cname = p.codes[rep], p.name[rep]
    after = np.where(p.to >= 0, p.dist[p.to], np.where(p.to == -1, 0, DEAD))
    # never good: a dead end, or no V fits (V(s') >= V*(s') and V(s) <= delta V*(s))
    here = p.dist[p.state]
    never = (here < DEAD) & ((after >= DEAD) | (after + 1 > delta * here))
    cannot = np.bincount(cls, weights=never, minlength=n_cls) > 0
    alive = np.flatnonzero(p.dist[:p.n] < DEAD)
    rows_of = np.searchsorted(p.state, np.arange(p.n + 1))
    can = np.zeros(p.n, bool)
    can[p.state[~cannot[cls]]] = True
    lost = [int(s) for s in alive if not can[s]]
    base = {"classes": n_cls, "states": int(p.n), "states_no_policy_can_solve": len(lost)}
    log(f"  {n_cls} classes of {len(cls)} transitions, {int(cannot.sum())} can never be good; "
        f"{len(lost)} of {len(alive)} states have no other")
    sample = set(rng.choice(alive, min(first, len(alive)), replace=False).tolist())
    pairs: set[tuple[int, int]] = set()  # (good, not good)
    ends: set[tuple[int, int]] = set()  # (goal state, other state)
    if upper is not None and lost:
        return {**base, "status": "INFEASIBLE"}
    soft = bool(lost)
    best: dict | None = None
    bound = 0
    hint: dict = {}
    rounds = tested = followed = 0  # policies tested, transitions followed in the tests
    status = "STOPPED"
    allowed = np.ones(len(p.live), bool)
    if len(p.goal):  # goal states that no feature tells from another state cannot be separated
        both = _classes(np.concatenate([p.goal, p.live]))
        allowed = ~np.isin(both[len(p.goal):], both[:len(p.goal)])
        base["states_like_a_goal"] = int((~allowed).sum())
    live = p.live[allowed]
    while (left := seconds - (time.time() - t0)) > 1:
        rounds += 1
        got = _solve(p, delta, sample, pairs, ends, live, ccode, cannot, cls, rows_of, soft, hint,
                     min(left, max(30.0, seconds / 8)), workers, seed, upper)
        if got["status"] == "INFEASIBLE" and upper is not None:
            return {**base, "status": "INFEASIBLE", "seconds": round(time.time() - t0, 1)}
        if got["status"] == "INFEASIBLE" and not soft:
            soft = True
            log(f"  round {rounds}: no features solve every state; states may now be left out")
            continue
        if "chosen" not in got:
            log(f"  round {rounds}: no solution in time")
            break
        bound = max(bound, got["bound"])
        cols, is_good = got["chosen"], got["good"]
        hint = got
        # classes that the selected features do not tell apart
        g = _group(ccode, cname, cols)
        of: dict[int, int] = {}
        for c in is_good:
            of.setdefault(int(g[c]), c)
        in_good = np.isin(g, np.fromiter(of, np.int64, len(of)))
        known = got["known"]
        clash = [c for c in np.flatnonzero(in_good).tolist()
                 if cannot[c] or (c in known and c not in is_good)]
        # every clash with the good class of its group that differs from it in the fewest features
        new_pairs = set()
        members: dict[int, list[int]] = {}
        for c in is_good:
            members.setdefault(int(g[c]), []).append(c)
        for c in rng.permutation(clash)[:MOST].tolist():
            mine = np.array(members[int(g[c])])
            if len(mine) > 50:
                mine = rng.choice(mine, 50, replace=False)
            new_pairs.add((int(mine[np.argmin((ccode[mine] != ccode[c]).sum(1))]), c))
        new_ends = set()
        if len(p.goal) and len(live):
            k = _classes(np.concatenate([p.goal[:, cols], live[:, cols]]).astype(np.int8)
                         if cols else np.zeros((len(p.goal) + len(live), 1), np.int8))
            at = {int(c): i for i, c in enumerate(k[:len(p.goal)])}
            hit = [i for i, c in enumerate(k[len(p.goal):].tolist()) if c in at]
            for i in rng.permutation(hit)[:20].tolist():
                new_ends.add((at[int(k[len(p.goal) + i])], i))
        good = in_good[cls]
        c = check(p, good, delta)
        tested, followed = tested + 1, followed + int(good.sum())
        base.update(policies_tested=tested, transitions_followed=followed)
        broken = int((c["stuck"] | c["late"] | c["never"]).sum())
        price = int(p.cost[cols].sum())
        if best is None or (broken + 10**6 * bool(new_ends), price) < best["key"]:
            best = {"key": (broken + 10**6 * bool(new_ends), price), "chosen": cols,
                    "good": sorted(of.values()), "cost": price,
                    **{k: int(c[k].sum()) for k in ("stuck", "late", "never")}}
        blame = _to_blame(p, good, c, rng, 100) - sample
        log(f"  round {rounds} [{time.time() - t0:.0f}s]: {len(sample)} states, {len(pairs)} "
            f"pairs -> {len(cols)} features, cost {price} (bound {got['bound']}, "
            f"{got['status']}); stuck {int(c['stuck'].sum())}, too long {int(c['late'].sum())}, "
            f"loop or dead end {int(c['never'].sum())}, clashes {len(clash)}")
        if not new_pairs and not new_ends and not blame:
            if got["status"] == "OPTIMAL":
                status = "OPTIMUM"
                break
            if not soft and broken == 0:
                status = "FEASIBLE"
                if upper is not None:
                    break
            # the same relaxation again, with more time to prove its optimum
            seed += 1
        pairs |= new_pairs
        ends |= new_ends
        sample |= blame
    if best is None:
        return {**base, "status": "NO_SOLUTION", "seconds": round(time.time() - t0, 1)}
    best.pop("key")
    good_rows = rep[best.pop("good")]
    return {**base, "status": status, "delta": delta, "soft": soft, "rounds": rounds,
            "lower_bound": bound, "states_in_the_program": len(sample), **best,
            "good": sorted({(int(p.name[r]), *p.codes[r, best["chosen"]].tolist())
                            for r in good_rows}), "seconds": round(time.time() - t0, 1)}


def unsolvable(p: Problem) -> np.ndarray:
    """States that the optimal transitions do not solve even with every feature, because one looks
    like a transition that is not optimal."""
    cls = _group(p.codes, p.name, list(range(p.codes.shape[1])))
    dist = p.dist.copy()
    while True:
        after = np.where(p.to >= 0, dist[p.to], np.where(p.to == -1, 0, DEAD))
        wrong = (after != p.dist[p.state] - 1) & (dist[p.state] < DEAD)
        bad = np.bincount(cls, weights=wrong) > 0
        has = np.zeros(p.n, bool)
        has[p.state[~bad[cls]]] = True
        new = (dist[:p.n] < DEAD) & ~has
        if not new.any():
            return np.flatnonzero((dist[:p.n] >= DEAD) & (p.dist[:p.n] < DEAD))
        dist[:p.n][new] = DEAD


def told_apart(p: Problem) -> np.ndarray:
    """[row] optimal, and with every feature different from each row that is not."""
    after = np.where(p.to >= 0, p.dist[p.to], np.where(p.to == -1, 0, DEAD))
    alive = p.dist[p.state] < DEAD
    good = (after == p.dist[p.state] - 1) & alive
    cls = _group(p.codes, p.name, list(range(p.codes.shape[1])))
    return good & (np.bincount(cls, weights=alive & ~good) == 0)[cls]


def optimal_policy(p: Problem, cols: list[int], delta: int) -> dict | None:
    """The optimal transitions as the policy of these features, if it solves every state."""
    after = np.where(p.to >= 0, p.dist[p.to], np.where(p.to == -1, 0, DEAD))
    good = told_apart(p)
    g = _group(p.codes, p.name, cols)
    good = (np.bincount(g, weights=good) > 0)[g]
    c = check(p, good, delta)
    dead = good & (after >= DEAD) & (p.dist[p.state] < DEAD)
    if dead.any() or any(c[k].any() for k in ("stuck", "late", "never")):
        return None
    if len(p.goal):
        k = _classes(np.concatenate([p.goal[:, cols], p.live[:, cols]]))
        if np.isin(k[:len(p.goal)], k[len(p.goal):]).any():
            return None
    return {"chosen": sorted(cols), "cost": int(p.cost[cols].sum()),
            "good": sorted({(int(a), *c) for a, c in zip(
                p.name[good], p.codes[good][:, sorted(cols)].tolist(), strict=True)})}


def exists(p: Problem, group: np.ndarray, delta: int = 2, seconds: float = 60, workers: int = 1,
           seed: int = 0) -> dict:
    """Is there a policy that takes the rows of the same ``group`` in the same way, and solves every
    state within ``delta`` times the fewest steps? ``found``: True, False (proven) or None (not
    decided in time), with the good groups if True."""
    none = np.zeros((0, 0), np.int8)
    q = Problem(p.n, p.state, p.to, p.dist, np.zeros((len(p.state), 0), np.int8), group, none,
                none, np.zeros(0, int))
    r = select(q, delta, seconds, workers, seed, lambda _: None, upper=0)
    found = {"OPTIMUM": True, "FEASIBLE": True, "INFEASIBLE": False}.get(r["status"])
    return {"found": found, "good": [g[0] for g in r.get("good", [])] if found else [],
            "policies_tested": r.get("policies_tested", 0),
            "transitions_followed": r.get("transitions_followed", 0)}


def search(p: Problem, starts: list[list[int]], delta: int = 2, seconds: float = 600,
           workers: int = 4, seed: int = 0, log: Callable = print) -> dict:
    """``select`` on the whole pool for a quarter of the time, for the lower bound. Then, from the
    cheapest of ``starts`` (feature sets) and of its own cover of the optimal transitions, repeated
    ``select`` on the current features and a random part of the pool, asking for a lower cost.
    States that no features can solve are treated as dead ends and counted."""
    from . import d2l_ilp as ilp

    t0, rng = time.time(), np.random.default_rng(seed)
    every = list(range(len(p.cost)))
    out_of_reach = unsolvable(p)
    all_features = None
    if len(out_of_reach):  # perhaps not with optimal transitions, but with the slack
        cls = _group(p.codes, p.name, every)
        e = exists(p, cls, delta, seconds / 8, workers, seed)
        if e["found"]:
            out_of_reach = out_of_reach[:0]
            good = np.isin(cls, e["good"])
            all_features = {"chosen": every, "cost": int(p.cost.sum()), "good": sorted(
                {(int(a), *c) for a, c in zip(p.name[good], p.codes[good].tolist(),
                                              strict=True)})}
    dist = p.dist.copy()
    dist[out_of_reach] = DEAD
    p = Problem(**{**vars(p), "dist": dist})
    if len(p.goal):
        both = _classes(np.concatenate([p.goal, p.live]))
        p.live = p.live[~np.isin(both[len(p.goal):], both[:len(p.goal)])]
    base = {"delta": delta, "states": p.n, "states_left_out": len(out_of_reach)}
    whole = select(p, delta, seconds / 4, workers, seed, log)
    if whole["status"] == "OPTIMUM" and not whole["soft"]:
        return {**whole, **base}
    bound = whole.get("lower_bound", 0) if not whole.get("soft") else 0
    use = p.dist[p.state] < DEAD
    cover = ilp.select(p.codes[use], p.name[use], told_apart(p)[use], p.goal,
                       p.live, p.cost.tolist(), deadline=1.0, skip_inseparable=True,
                       log=lambda _: None, warm_seconds=seconds / 8)
    found = [x for c in [*starts, cover["chosen"]] if (x := optimal_policy(p, list(c), delta))]
    if all_features:
        found.append(all_features)
    if whole["status"] == "FEASIBLE":
        found.append({k: whole[k] for k in ("chosen", "good", "cost")})
    if not found:
        return {**whole, **base, "status": "STOPPED"}
    best = min(found, key=lambda x: x["cost"])
    log(f"start: cost {best['cost']} with {len(best['chosen'])} features, bound {bound} "
        f"({time.time() - t0:.0f}s)")
    size, tries, better = 60, 0, 0
    prefer = 1.0 / p.cost
    n = len(p.cost)
    while (left := seconds - (time.time() - t0)) > 2 and best["cost"] > bound:
        rest = np.setdiff1d(np.arange(n), best["chosen"])
        more = rng.choice(rest, min(size, len(rest)), replace=False,
                          p=prefer[rest] / prefer[rest].sum()) if len(rest) else rest
        at = np.sort(np.concatenate([best["chosen"], more])).astype(int)
        part = Problem(**{**vars(p), "codes": p.codes[:, at], "goal": p.goal[:, at],
                          "live": p.live[:, at], "cost": p.cost[at]})
        limit = left if len(at) == n else min(left, max(20.0, seconds / 15))
        r = select(part, delta, limit, workers, seed + tries, lambda _: None,
                   upper=best["cost"] - 1)
        tries += 1
        if r["status"] in ("OPTIMUM", "FEASIBLE"):
            better += 1
            best = {"chosen": at[r["chosen"]].tolist(), "good": r["good"], "cost": r["cost"]}
            log(f"  [{time.time() - t0:.0f}s] try {tries}, {len(at)} features: cost "
                f"{best['cost']}, {len(best['chosen'])} selected")
        elif r["status"] == "INFEASIBLE":
            if len(at) == n:
                bound = best["cost"]
            size = min(n, int(size * 1.3) + 1)
        else:
            size = max(20, int(size * .7))
    log(f"{tries} tries, {better} better, last size {size}")
    return {**base, "status": "OPTIMUM" if best["cost"] <= bound else "FEASIBLE",
            "lower_bound": bound, "tries": tries, **best, "stuck": 0, "late": 0, "never": 0,
            "seconds": round(time.time() - t0, 1)}


def _solve(p: Problem, delta: int, sample: set[int], pairs: set, ends: set, live: np.ndarray,
           ccode: np.ndarray, cannot: np.ndarray, cls: np.ndarray, rows_of: np.ndarray,
           soft: bool, hint: dict, seconds: float, workers: int, seed: int,
           upper: int | None = None) -> dict:
    from ortools.sat.python import cp_model

    m = cp_model.CpModel()
    sel = [m.new_bool_var("") for _ in p.cost]
    good: dict[int, object] = {}
    value: dict[int, object] = {}
    skipped = []

    def is_good(c: int):  # noqa: ANN202
        if c not in good:
            good[c] = m.new_bool_var("")
        return good[c]

    def v(s: int):  # noqa: ANN202
        if s not in value:
            d = int(p.dist[s])
            value[s] = m.new_int_var(d, delta * d, "")
        return value[s]

    for s in sorted(sample):
        some = []
        for r in range(rows_of[s], rows_of[s + 1]):
            c = int(cls[r])
            if cannot[c]:
                continue
            some.append(is_good(c))
            if p.to[r] >= 0:
                m.add(v(int(p.to[r])) < v(s)).only_enforce_if(good[c])
        if soft:
            skipped.append(m.new_bool_var(""))
            some.append(skipped[-1])
        m.add_bool_or(some)
    for a, b in sorted(pairs):
        differ = [sel[f] for f in np.flatnonzero(ccode[a] != ccode[b])]
        m.add_bool_or([*differ, is_good(a).negated(), *([] if cannot[b] else [is_good(b)])])
    for a, b in sorted(ends):
        m.add_bool_or([sel[f] for f in np.flatnonzero(p.goal[a] != live[b])])
    if upper is not None and len(p.cost):
        m.add(sum(int(w) * x for w, x in zip(p.cost, sel, strict=True)) <= upper)
    m.minimize(sum(int(w) * x for w, x in zip(p.cost, sel, strict=True)) + SKIP * sum(skipped))
    if hint:
        chosen = set(hint["chosen"])
        for f, x in enumerate(sel):
            m.add_hint(x, f in chosen)
        for c, x in good.items():
            m.add_hint(x, c in hint["good"])
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = seconds
    s.parameters.num_workers = workers
    s.parameters.random_seed = seed
    st = s.solve(m)
    name = s.status_name(st)
    if name not in ("OPTIMAL", "FEASIBLE"):
        return {"status": name}
    return {"status": name, "chosen": [f for f, x in enumerate(sel) if s.value(x)],
            "good": {c for c, x in good.items() if s.value(x)}, "known": set(good),
            "bound": int(np.ceil(s.best_objective_bound - 1e-6))}
