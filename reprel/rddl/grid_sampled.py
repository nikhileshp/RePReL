"""Q*_o of the grid domains learned from sampled transitions: act and reset only.

    python -m reprel.rddl.grid_sampled craftworld go_to [steps] [seed]   # collect, learn, compare
    python -m reprel.rddl.grid_sampled check craftworld go_to [seed]     # do the picks change?

The rules are those of the shared collector for Taxi and Box World (``sampled_q``, PR #7). An
episode starts from a normal reset of a training layout. The planner picks the next operator, the
agent acts in the current state until the operator ends, and so on until the task ends or HORIZON
steps passed. Nothing is ever set to a stored state, so an operator such as unlock is only
practised from where the plan starts it.

* Acting: Q-learning per operator grounding with alpha = 1 (the domains are deterministic), epsilon
  = 0.1, untried actions at 11, ties at random. The agent sees which actions apply in its state.
* Learning: after collection, Q-learning sweeps over the logged transitions until nothing changes.
  The value of a next state is the maximum over the actions tried there.
* Kept for refinement and selection: the states in which every applicable action was tried, and no
  state within 3 steps along tried actions has an untried action. This is the shared rule. Here
  a state without a logged path to the operator's success counts as one with an untried action: in
  Office the agent can have tried every action in one room without having found the way out.

The exact solver only scores the result (``compare``): the exact Q* of every state kept.
"""

from __future__ import annotations

import json
import pickle
import random
import sys
import time
from collections.abc import Callable
from dataclasses import replace

import numpy as np

from reprel.core.atoms import Atom
from reprel.core.state import State

from . import grid_domains as gd
from . import grid_methods as gm
from . import grid_propose as gp
from . import grid_run as gr
from . import grid_task as gt
from .paths import LEARNED_Q, place
from .taxi_exact import GAMMA, TERMINAL_REWARD

STEPS, HORIZON, EPSILON, Q0, NEAR = 1_000_000, 300, 0.1, TERMINAL_REWARD, 3
ENDS = {gd.SUCCESS: gd.STEP_REWARD + TERMINAL_REWARD, gd.FAILURE: gd.STEP_REWARD - TERMINAL_REWARD}


def hammer_only(plan: Callable[[State], list]) -> Callable[[State], list]:
    """CraftWorld's plan, on boards without sticks (some boards that train pick): nothing can be
    built there, so the task is only to fetch the hammer."""
    pick = gd.grid("craftworld").operators["pick"].instantiate((gd.cw.HAMMER,))

    def out(s: State) -> list:
        if s.objects_of_type("sticks"):
            return plan(s)
        return [] if s.holds(Atom("holding", (gd.cw.HAMMER,))) else [pick]

    return out


def collect(name: str, op: str, steps: int, seed: int, log: Callable = print
            ) -> tuple[gd.Env, dict[tuple[int, int], int], list[int]]:
    """(the operator's environment as far as it was visited; the observed outcome of every
    (member, row) that was tried; the member of every start of the operator)."""
    task = gt.Task(name, "train", gd.resets(name, op))
    if name == "craftworld":
        task.plan = hammer_only(task.plan)
    rng = random.Random(seed)
    q: dict[str, dict[int, list[float]]] = {o: {} for o in task.ops}
    seen: dict[tuple[int, int], int] = {}
    starts: list[int] = []

    def values(o: str, m: int) -> list[float]:
        if m not in q[o]:
            q[o][m] = [Q0] * len(task.envs[o].rows(m))
        return q[o][m]

    def reset() -> gt.Node | str:
        k = rng.randrange(len(task.layouts))
        return task.enter(k, rng.choice(task.layouts[k]))

    node, left, t0 = reset(), HORIZON, time.time()
    if node[0] == op:
        starts.append(node[1])
    for t in range(1, steps + 1):
        while node in (gt.DONE, gt.FAILED) or not left:
            node, left = reset(), HORIZON
            if node[0] == op:
                starts.append(node[1])
        o, m = node
        v = values(o, m)
        if rng.random() < EPSILON:
            r = rng.randrange(len(v))
        else:
            top = max(v)
            r = rng.choice([i for i, x in enumerate(v) if x >= top - 1e-12])
        j, node = task.step(node, r)
        if o == op:
            seen[m, r] = j
        v[r] = ENDS[j] if j < 0 else task.envs[o].reward(m, r) + GAMMA * max(values(o, j))
        left -= 1
        if j == gd.SUCCESS and node[0] == op:
            starts.append(node[1])
        if t % (steps // 5) == 0:
            log(f"[{time.time() - t0:.0f}s] {t} steps: {len(seen)} state-action pairs of {op}, "
                f"{len(starts)} starts")
    return task.envs[op], seen, starts


def replay(seen: dict[tuple[int, int], int], reward: Callable[[int, int], float] | None = None
           ) -> dict[tuple[int, int], float]:
    """Q-learning over the logged transitions until nothing changes. ``reward``: that of a (member,
    row), the step's if not given."""
    keys = list(seen)
    ids = {m: i for i, m in enumerate(dict.fromkeys(m for m, _ in keys))}
    src = np.array([ids[m] for m, _ in keys])
    out = np.array([seen[k] for k in keys])
    known = np.array([ids.get(j, -1) if j >= 0 else -1 for j in out.tolist()])
    r = np.array([ENDS[j] if j < 0 else reward(*k) if reward else gd.STEP_REWARD
                  for k, j in zip(keys, out.tolist(), strict=True)])
    v = np.zeros(len(ids))
    while True:
        q = r + GAMMA * np.where(known >= 0, v[known], 0.0)
        new = np.full(len(ids), -np.inf)
        np.maximum.at(new, src, q)
        if np.abs(new - v).max() < 1e-10:
            return dict(zip(keys, q.tolist(), strict=True))
        v = new


def trusted(seen: dict[tuple[int, int], int], actions: Callable[[int], int], near: int = NEAR
            ) -> list[int]:
    """The states with no state within ``near`` steps that has an untried action or no logged path
    to the operator's success. ``actions``: how many actions apply in a state."""
    visited = dict.fromkeys(m for m, _ in seen)
    reached = visited | dict.fromkeys(j for j in seen.values() if j >= 0)
    before: dict[int, list[int]] = {}
    for (m, _), j in seen.items():
        before.setdefault(j, []).append(m)
    good, todo = set(), [gd.SUCCESS]
    while todo:
        new = [m for m in before.get(todo.pop(), ()) if m not in good]
        good.update(new)
        todo += new
    bad = {m for m in reached
           if m not in good or any((m, r) not in seen for r in range(actions(m)))}
    for _ in range(near):
        bad |= {m for (m, _), j in seen.items() if j in bad}
    return [m for m in visited if m not in bad]


def train(env: gd.Env, seen: dict, keep: list[int], starts: list[int]) -> gm.Train:
    """The kept states as training data, with ``train.starts`` the operator's starts among them."""
    q = replay(seen, env.reward)
    small = gd.Env(env.dom, env.op, [])
    small.instances = [replace(i) for i in env.instances]
    new = {m: small._add(*env.members[m]) for m in keep}
    out = gm.Train(small, np.array([q[m, r] for m in keep for r in range(len(env.rows(m)))]))
    out.starts = [new[m] for m in starts if m in new]
    return out


def compare(t: gm.Train) -> dict:
    """The learned Q against the exact one, in the kept states."""
    full = gd.Env(t.env.dom, t.env.op, [])
    full.instances = t.env.instances
    for m in range(t.n):
        full._add(*t.env.members[m])
    exact = gm.Train(full)  # the kept states come first, in the same order
    n = len(t.row_q)
    wrong = np.unique(t.row_m[t.row_opt != exact.row_opt[:n]])
    err = np.abs(t.row_q - exact.row_q[:n])
    return {"states_kept": t.n, "states_reachable_from_them": exact.n,
            "same_optimal_actions": round(1 - len(wrong) / t.n, 5),
            "q_error_mean": round(float(err.mean()), 5), "q_error_max": round(float(err.max()), 4)}


def more_predicates(env: gd.Env, seen: dict, out: gm.Train) -> tuple:
    """Members met while collecting that show predicates which no kept state shows."""
    known = {a.pred for _, s in out.env.members[:out.n] for a in s.atoms}
    more = []
    for m in {m for m, _ in seen}:
        if new := {a.pred for a in env.members[m][1].atoms} - known:
            known |= new
            more.append(env.members[m])
    return tuple(more)


def saved(name: str, op: str, seed: int = 0) -> gm.Train:
    """The training data that ``main`` collected."""
    load = lambda f: pickle.loads(place(name, f"{LEARNED_Q}/data", f).read_bytes())  # noqa: E731, S301
    out = load(f"{name}_{op}_s{seed}.pkl")
    env, seen, _ = load(f"{name}_{op}_s{seed}_log.pkl")
    out.visited = more_predicates(env, seen, out)
    return out


def check(name: str, op: str, seed: int = 0) -> int:
    """Scores every Haiku candidate and every other abstraction on the exact and on the sampled
    training data, and picks each proposer run's candidate from both."""
    data = {"exact": gr.training(name, op), "sampled": saved(name, op, seed)}
    out: dict = {"states": {k: t.n for k, t in data.items()}, "runs": {}, "methods": {}}
    old_runs = sorted((gr.OUT_PYTHON / "haiku").glob("run*"))
    for folders, old in ((old_runs, True), (gr.proposer_runs(name), False)):
        for d in folders:
            hist = [h for h in gp.history(d, f"{name}_{op}") if "error" not in h["result"]]
            if not hist:
                continue
            for h in hist:
                h["cand"].update({"actions": "python"} if old else {})
                h["score"] = {k: gp.score(t, h["cand"]) for k, t in data.items()}
            hist = [h for h in hist if not any("error" in x for x in h["score"].values())]
            pick = {k: min(hist, key=lambda h, k=k: gp.rank(h["score"][k])) for k in data}
            row = {k: {"candidate": f"r{h['round']}c{h['index']}", **{
                on: [h["score"][on]["abstract_states"], h["score"][on]["unsafe"]] for on in data}}
                for k, h in pick.items()}
            row["candidates"] = len(hist)
            row["safe_verdict_differs"] = sum(
                (h["score"]["exact"]["unsafe"] == 0) != (h["score"]["sampled"]["unsafe"] == 0)
                for h in hist)
            out["runs"][("old " if old else "") + d.name] = row
            print(name, op, d.name, json.dumps(row), flush=True)
    haiku = set(gr.haiku_runs(name, op))
    skip = haiku | {"none", "initial", "refined", "rules"}  # the last two are fitted, not scored
    for n, _, code in gr.methods(name, op, data["exact"], skip, print):
        out["methods"][n] = {k: t.score(code) for k, t in data.items()}
        print(name, op, n, out["methods"][n], flush=True)
    place(name, LEARNED_Q, f"check_{name}_{op}_s{seed}.json").write_text(json.dumps(out, indent=1))
    return 0


def main(name: str, op: str, steps: int = STEPS, seed: int = 0) -> int:
    log = lambda s: print(s, flush=True)  # noqa: E731
    env, seen, starts = collect(name, op, steps, seed, log)
    keep = trusted(seen, lambda m: len(env.rows(m)))
    visited = len({m for m, _ in seen})
    t = train(env, seen, keep, starts)
    res = {"domain": name, "operator": op, "seed": seed, "steps": steps, "states_visited": visited,
           "operator_starts": len(starts), "distinct_starts": len(set(starts))}
    f = place(name, f"{LEARNED_Q}/data", f"{name}_{op}_s{seed}.pkl")
    f.write_bytes(pickle.dumps(t))
    (f.parent / f"{f.stem}_log.pkl").write_bytes(pickle.dumps((env, seen, starts)))
    log(json.dumps(res | {"states_kept": len(keep)}))
    res |= compare(t)
    log(json.dumps(res))
    place(name, LEARNED_Q, f"{name}_{op}_s{seed}.json").write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    from reprel.rddl import grid_sampled as _m  # pickles name the module, not __main__

    a = sys.argv[1:]
    if a[0] == "check":
        raise SystemExit(_m.check(a[1], a[2], *map(int, a[3:])))
    raise SystemExit(_m.main(a[0], a[1], *map(int, a[2:])))
