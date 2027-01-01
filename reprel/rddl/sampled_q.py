"""Q*_o learned from sampled transitions only: act and reset, no simulator that can be set.

The agent sees only what it experiences: from a reset (a start state drawn uniformly), the
planner picks the next operator grounding o, the agent acts in the current state, observes
(s, a, r, s'), and the HTN wrapper adds +tR when s' satisfies beta_o and -tR when the
precondition breaks (RePReL subtask_step). One tabular Q-learner per grounding learns from
these transitions (alpha = 1 is exact in a deterministic domain; unseen pairs start
optimistic so that exploration reaches them). Nothing is ever set to a stored state.

D_o = the (s, a) pairs the agent actually took while o was active. Refine, Prune and
candidate selection read D_o and the learned Q instead of the exact model; the exact model is
used only to drive the environment step from the CURRENT state (equivalent to acting in the
deterministic RDDL environment, verified step-for-step in tests/test_rddl_taxi.py) and to
report how far the learned Q is from the exact one.

Usage:
    python -m reprel.rddl.sampled_q --steps 2000000 --checkpoints 20
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from reprel.domains.taxi import TaxiDomain

from .taxi_exact import GAMMA, OUT, TERMINAL_REWARD, OperatorQ, operator_instances

SIG = TaxiDomain.predicates


class ActResetEnv:
    """reset() and step(a) from the current state only; legal() = actions applicable now."""

    def __init__(self, model, starts: list[int], rng: np.random.Generator):  # noqa: ANN001
        self.model, self.starts, self.rng = model, starts, rng
        self.cur = -1
        self._succ = [{a: (j, r, d) for a, j, r, d in mv} for mv in model.moves]

    def reset(self) -> int:
        self.cur = int(self.starts[self.rng.integers(len(self.starts))])
        return self.cur

    def legal(self) -> list[str]:
        return list(self._succ[self.cur])

    def step(self, a: str) -> tuple[int, float, bool]:
        j, r, d = self._succ[self.cur][a]
        self.cur = j
        return j, r, d


def taxi_starts(model) -> list[int]:  # noqa: ANN001
    """States a normal reset can produce: every passenger waiting at a depot that is not its
    destination, nobody aboard or delivered (taxi_exact.start_states)."""
    out = []
    for i, s in enumerate(model.states):
        if s.atoms_with("in") or s.atoms_with("delivered"):
            continue
        at = {a.args[0]: a.args[1] for a in s.atoms_with("at")}
        dest = {a.args[0]: a.args[1] for a in s.atoms_with("dest")}
        if all(at[p] != d for p, d in dest.items()):
            out.append(i)
    return out


def taxi_planner(state, ops):  # noqa: ANN001, ANN201
    """RePReL's Taxi method m_achieve: drop whoever is aboard, else pick up the lowest-index
    passenger not yet delivered."""
    aboard = [a.args[0] for a in state.atoms_with("in")]
    if aboard:
        return ops[f"drop({aboard[0]})"]
    done = {a.args[0] for a in state.atoms_with("delivered")}
    pend = sorted(p for p in state.objects_of_type("passenger") if p not in done)
    return ops[f"pickup({pend[0]})"] if pend else None


@dataclass
class Learner:
    q: dict[str, dict[int, dict[str, float]]] = field(
        default_factory=lambda: defaultdict(dict))
    legal: dict[int, tuple[str, ...]] = field(default_factory=dict)  # actions seen applicable
    visits: dict[str, dict[int, dict[str, int]]] = field(
        default_factory=lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(int))))
    # D_o: the observed outcome of each (s, a) the agent took while o was active
    data: dict[str, dict[tuple[int, str], tuple[int, float, bool]]] = field(
        default_factory=lambda: defaultdict(dict))


def collect(model, steps: int, seed: int = 0, eps: float = 0.1, q0: float = TERMINAL_REWARD,  # noqa: ANN001, PLR0913
            per_passenger: int = 100, checkpoints: int = 20, exact=None, log=print,  # noqa: ANN001
            domain: "Domain | None" = None, reset_on_failure: bool = False) -> tuple:
    """Act and reset only. ``reset_on_failure``: an operator that fails ends the episode, as in
    ``grid_sampled``; otherwise the planner goes on. ``domain`` gives the start states (a normal reset), the planner's next
    operator grounding, the operator objects, the predicate signature and the horizon."""
    dom = domain or taxi_domain(model, per_passenger)
    rng = np.random.default_rng(seed)
    env = ActResetEnv(model, dom.starts, rng)
    ops, sig = dom.ops, dom.sig
    L = Learner()
    t, ep, curve = 0, 0, []
    marks = set(np.linspace(steps / checkpoints, steps, checkpoints).astype(int))
    t0 = time.time()
    while t < steps:
        s = env.reset()
        ep += 1
        left = dom.horizon
        while left > 0 and t < steps:
            key = dom.next_op(model.states[s])
            if key is None:
                break
            o = ops[key]
            Q = L.q[key]
            done = broken = False
            while left > 0 and t < steps:
                acts = env.legal()
                if not acts:
                    left = 0
                    break
                qs = Q.setdefault(s, {})
                for a in acts:
                    qs.setdefault(a, q0)
                if rng.random() < eps:
                    a = acts[rng.integers(len(acts))]
                else:
                    best = max(qs.values())
                    tied = [b for b in acts if qs[b] >= best - 1e-12]
                    a = tied[rng.integers(len(tied))]
                j, r, done = env.step(a)
                t += 1
                left -= 1
                L.visits[key][s][a] += 1
                nxt = model.states[j]
                beta = o.is_terminated(nxt, signature=sig)
                broken = not beta and not o.precondition_holds(nxt, signature=sig)
                rew = r + (TERMINAL_REWARD if beta else 0.0) - (TERMINAL_REWARD if broken else 0.0)
                term = beta or broken or done
                L.data[key][(s, a)] = (j, rew, term)
                L.legal.setdefault(s, tuple(acts))
                L.legal.setdefault(j, tuple(env._succ[j]))
                if term:
                    target = rew
                else:
                    nq = Q.setdefault(j, {})
                    for b in env._succ[j]:  # the agent observes the legal actions of s'
                        nq.setdefault(b, q0)
                    target = rew + GAMMA * max(nq.values())
                qs[a] = target  # alpha = 1, deterministic
                s = j
                if t in marks:
                    row = {"steps": t, "episodes": ep, "secs": round(time.time() - t0, 1)}
                    if exact is not None:
                        row.update(compare(model, L, exact))
                    curve.append(row)
                    log(json.dumps(row))
                if term:
                    break
            if done or (broken and reset_on_failure):
                break
    return L, curve


@dataclass
class Domain:
    starts: list[int]
    next_op: object  # state -> operator grounding key, or None when the task is done
    ops: dict
    sig: object
    horizon: int


def taxi_domain(model, per_passenger: int = 100) -> Domain:  # noqa: ANN001
    ops = {str(o): o for o in operator_instances(model) if str(o) != "task(all)"}
    nxt = lambda st: (lambda o: None if o is None else str(o))(taxi_planner(st, ops))  # noqa: E731
    return Domain(taxi_starts(model), nxt, ops, SIG, per_passenger * model.passengers)


def boxworld_domain(model) -> Domain:  # noqa: ANN001
    from reprel.core.atoms import Atom

    from . import bw_exact
    from .bw_overall import is_start, next_operator, task_horizon
    ops = {str(o): o for o in bw_exact.operator_instances(model) if not str(o).startswith("task")}
    starts = [i for i, s in enumerate(model.states) if is_start(s)]

    def nxt(st):  # noqa: ANN001, ANN202
        return None if st.holds(Atom("own", ("gem",))) else next_operator(st)
    return Domain(starts, nxt, ops, bw_exact.SIG, task_horizon(model))


def learned_q(L: Learner, exact: dict[str, OperatorQ], replay: bool = False,
              tol: float = 1e-10, q0: float = TERMINAL_REWARD,
              untried: str = "ignore") -> dict[str, OperatorQ]:
    """OperatorQ over the states of D_o, with only the actions actually taken there.

    replay=False: the online Q-learner's table as it stands.
    replay=True: Q-learning sweeps over the logged transitions D_o until nothing changes
    (experience replay; still only observed transitions, no model queries). A successor's
    value is the max over its applicable actions, where an action not yet tried there keeps the
    learner's optimistic start value q0 (the same assumption the online learner explores with).
    """
    out = {}
    for key, Q in L.q.items():
        vis = L.visits[key]
        states = sorted(i for i in vis if i in exact[key].q)
        if not replay:
            q = {i: {a: Q[i][a] for a in vis[i]} for i in states}
        else:
            D = L.data[key]
            q: dict[int, dict[str, float]] = defaultdict(dict)
            for (i, a) in D:
                q[i][a] = 0.0
            tried_at: dict[int, set] = defaultdict(set)
            for (i, a) in D:
                tried_at[i].add(a)
            succ = {j for (j, _r, term) in D.values() if not term}
            # a successor with an applicable action never tried there keeps the optimistic q0
            opt = {j: any(b not in tried_at[j] for b in L.legal.get(j, ())) for j in succ}
            for _ in range(100_000):
                delta = 0.0
                for (i, a), (j, rew, term) in D.items():
                    if term:
                        v = rew
                    else:
                        best = max(q[j].values()) if q.get(j) else (
                            q0 if untried == "optimistic" else 0.0)
                        if opt[j] and untried == "optimistic":
                            best = max(best, q0)
                        v = rew + GAMMA * best
                    delta = max(delta, abs(v - q[i][a]))
                    q[i][a] = v
                if delta < tol:
                    break
            q = {i: dict(q[i]) for i in states}
        out[key] = OperatorQ(key, states, q)
    return out


def compare_q(learned: dict[str, OperatorQ], exact: dict[str, OperatorQ]) -> dict:
    """On states where every action was tried: does the learned optimal set equal the exact one."""
    n = agree = 0
    err = []
    for key, lq in learned.items():
        ex = exact[key]
        for i in lq.states:
            if len(lq.q[i]) != len(ex.q[i]):
                continue
            n += 1
            agree += lq.optimal(i) == ex.optimal(i)
            err.append(max(abs(lq.q[i][a] - ex.q[i][a]) for a in lq.q[i]))
    return {"states_all_actions": n, "optimal_set_agrees": round(agree / max(n, 1), 4),
            "max_abs_q_err": round(max(err), 5), "mean_abs_q_err": round(float(np.mean(err)), 6)}


def compare(model, L: Learner, exact: dict[str, OperatorQ]) -> dict:  # noqa: ANN001
    pairs = seen = states = seen_states = agree = 0
    err = []
    for key, ex in exact.items():
        if key not in ops_keys(exact):
            continue
        vis = L.visits.get(key, {})
        for i in ex.states:
            n_a = len(ex.q[i])
            pairs += n_a
            states += 1
            if i not in vis:
                continue
            tried = vis[i]
            seen += len(tried)
            if len(tried) == n_a:
                seen_states += 1
                lq = L.q[key][i]
                best = max(lq.values())
                lopt = {a for a, x in lq.items() if x >= best - 1e-6}
                agree += lopt == ex.optimal(i)
                err.append(max(abs(lq[a] - ex.q[i][a]) for a in lq))
    return {"pair_cover": round(seen / pairs, 4), "states_all_actions": round(seen_states / states, 4),
            "optimal_set_agrees": round(agree / max(seen_states, 1), 4),
            "max_abs_q_err": round(max(err), 4) if err else None,
            "mean_abs_q_err": round(float(np.mean(err)), 5) if err else None}


def ops_keys(exact: dict) -> set[str]:
    return {k for k in exact if not k.startswith("task")}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--domain", default="taxi", choices=("taxi", "boxworld"))
    ap.add_argument("--set", default=None)
    ap.add_argument("--steps", type=int, default=2_000_000)
    ap.add_argument("--checkpoints", type=int, default=20)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    root = OUT if a.domain == "taxi" else Path("results/boxworld")
    a.set = a.set or ("four_walls_2p" if a.domain == "taxi" else "train")
    with open(root / "models" / a.set / "model.pkl", "rb") as f:
        saved = pickle.load(f)
    model, exact = saved["model"], saved["q"]
    exact = {k: v for k, v in exact.items() if not k.startswith("task")}
    dom = taxi_domain(model) if a.domain == "taxi" else boxworld_domain(model)
    L, curve = collect(model, a.steps, a.seed, a.eps, checkpoints=a.checkpoints, exact=exact,
                       domain=dom)
    out = root / "models" / a.set / "sampled"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"learned_s{a.seed}.pkl", "wb") as f:
        pickle.dump({"q": learned_q(L, exact), "q_replay": learned_q(L, exact, replay=True),
                     "q_replay_opt": learned_q(L, exact, replay=True, untried="optimistic"),
                     "legal": L.legal,
                     "data": {k: dict(v) for k, v in L.data.items()}, "visits": {k: {i: dict(v) for i, v in d.items()}
                                                        for k, d in L.visits.items()},
                     "curve": curve, "args": vars(a)}, f)
    (out / f"curve_s{a.seed}.json").write_text(json.dumps(curve, indent=1))
    saved2 = pickle.load(open(out / f"learned_s{a.seed}.pkl", "rb"))
    print("online", json.dumps(compare_q(saved2["q"], exact)))
    print("replay", json.dumps(compare_q(saved2["q_replay"], exact)))
    print("replay_opt", json.dumps(compare_q(saved2["q_replay_opt"], exact)))
    return 0


if __name__ == "__main__":
    from reprel.rddl import sampled_q as _m

    raise SystemExit(_m.main())
