"""Exact model of RDDL Box World instance types and exact Q* of each operator grounding.

An instance type is a layout: grid size, number of boxes and the box cells, drawn by the Python
reset (fixed colours) from a seed. Its start states are every agent cell times every cell of the
free key k1 (both on cells no box uses). Every state reachable from them under the applicable
moves is enumerated with the RDDL simulator, so the model is exact (the domain is
deterministic).

Operators (reprel.domains.boxworld_planning): pick_key(K) for every key and the gem, unlock(L)
for every lock. The HTN wrapper's reward is the one used for Taxi:
    r_o(s, a, s') = r_env(s, a) + tR [s' |= beta_o] - tR [s' |/= beta_o and s' |/= pre_o],
tR = 11, gamma = 0.99, and Q*_o is solved by value iteration over the states where pre_o holds
and beta_o does not.

    uv run python -m reprel.rddl.bw_exact --set train     # 4 training layouts, 6x6, 2 boxes
    uv run python -m reprel.rddl.bw_exact --set new6      # held-out 6x6 layouts
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from collections import deque
from pathlib import Path

from reprel.core.atoms import Atom, Literal
from reprel.core.state import State
from reprel.domains.boxworld import AGENT, GEM, BoxWorldDomain, loc_name
from reprel.domains.boxworld_planning import BOXWORLD_OPERATORS
from reprel.planning.operators import OperatorInstance, OperatorSpec

from .boxworld import INSTANCE_DIR, layout_state, make_env
from .taxi_exact import GAMMA, TERMINAL_REWARD, ExactModel, OperatorQ, merge

OUT = Path("results/boxworld")
# the whole task as one operator, for the methods without operators: no precondition, ends on
# own(gem), the same terminal reward
TASK = OperatorSpec(name="task", params=(("K", "key"),), preconditions=(),
                    add=(Atom("own", ("K",)),), delete=(), termination=(Literal.parse("own(K)"),))
SIG = BoxWorldDomain.predicates

# name -> (seed, size, boxes)
LAYOUTS: dict[str, tuple[int, int, int]] = {
    **{f"six_b2_s{s}": (s, 6, 2) for s in range(8)},
    **{f"eight_b2_s{s}": (s, 8, 2) for s in range(2)},
    **{f"seven_b3_s{s}": (s, 7, 3) for s in range(2)},
    # seeds no other set uses: the reset scales one draw to the grid, so a seed of the training
    # set would give a stretched copy of a training layout
    "eight_b4_s10": (10, 8, 4),
    "nine_b5_s11": (11, 9, 5),
    "ten_b2_s12": (12, 10, 2),
    "twelve_b2_s13": (13, 12, 2),
    # held-out validation (``same_validate_exact``); no other study uses these maps
    **{f"eight_b2_s{s}": (s, 8, 2) for s in range(14, 18)},
    **{f"seven_b3_s{s}": (s, 7, 3) for s in (20, 21)},
    **{f"eight_b4_s{s}": (s, 8, 4) for s in (22, 23)},
    **{f"ten_b2_s{s}": (s, 10, 2) for s in (24, 25)},
    # the test of ``same_no_feedback``; no other study uses these maps
    **{f"seven_b3_s{s}": (s, 7, 3) for s in range(30, 38)},
    **{f"eight_b4_s{s}": (s, 8, 4) for s in range(40, 48)},
    **{f"ten_b2_s{s}": (s, 10, 2) for s in range(50, 58)},
}
SETS = {
    "train": ["six_b2_s0", "six_b2_s1", "six_b2_s2", "six_b2_s3"],
    "new6": ["six_b2_s4", "six_b2_s5"],
    "eight": ["eight_b2_s0"],
    "three": ["seven_b3_s0"],
    "four": ["eight_b4_s10"],
    "five": ["nine_b5_s11"],
    "ten": ["ten_b2_s12"],
    "twelve": ["twelve_b2_s13"],
    "eight few": [f"eight_b2_s{s}" for s in range(14, 18)],
    "three new": ["seven_b3_s20", "seven_b3_s21"],
    "four new": ["eight_b4_s22", "eight_b4_s23"],
    "ten new": ["ten_b2_s24", "ten_b2_s25"],
    # one map each, so that a set needs little memory and every map has its own result
    **{f"three fresh {k}": [f"seven_b3_s{30 + k}"] for k in range(8)},
    **{f"four fresh {k}": [f"eight_b4_s{40 + k}"] for k in range(8)},
    **{f"ten fresh {k}": [f"ten_b2_s{50 + k}"] for k in range(8)},
}


def start_states(name: str) -> tuple[list[State], int]:
    seed, size, boxes = LAYOUTS[name]
    base = layout_state(seed, size, boxes)
    occupied = {a.args[1] for a in base.atoms_with("at")
                if a.args[0] not in (AGENT, "k1")}
    fixed = frozenset(a for a in base.atoms
                      if not (a.pred == "at" and a.args[0] in (AGENT, "k1")))
    cells = [loc_name((r, c)) for r in range(size) for c in range(size)]
    free = [c for c in cells if c not in occupied]
    out = []
    for agent in free:
        for key in free:
            if key == agent:
                continue
            atoms = set(fixed) | {Atom("at", (AGENT, agent)), Atom("at", ("k1", key))}
            out.append(State(frozenset(atoms), base.objects))
    return out, size


def build(name: str) -> ExactModel:
    starts, size = start_states(name)
    env = make_env(starts[0], size, INSTANCE_DIR / f"{name}.rddl")
    model = ExactModel(name, 0, [], {})
    todo: deque[State] = deque()
    for s in starts:
        if s not in model.index:
            model.index[s] = len(model.states)
            model.states.append(s)
            todo.append(s)
    t0 = time.time()
    while todo:
        s = todo.popleft()
        i = model.index[s]
        while len(model.moves) <= i:
            model.moves.append([])
        if s.holds(Atom("own", (GEM,))):
            continue
        for a in env.legal_in(s):
            nxt, r, done = env.transition(s, a)
            if nxt not in model.index:
                model.index[nxt] = len(model.states)
                model.states.append(nxt)
                todo.append(nxt)
            model.moves[i].append((a, model.index[nxt], r, done))
    while len(model.moves) < len(model.states):
        model.moves.append([])
    print(f"  {name}: {len(model.states)} states, {time.time() - t0:.0f}s", flush=True)
    return model


def operator_instances(model: ExactModel) -> list[OperatorInstance]:
    s0 = model.states[0]
    keys = sorted(o.name for o in s0.objects if o.type == "key")
    locks = sorted(o.name for o in s0.objects if o.type == "lock")
    out = []
    for spec in BOXWORLD_OPERATORS:
        for x in (keys if spec.name == "pick_key" else locks):
            out.append(spec.instantiate((x,)))
    return [*out, TASK.instantiate((GEM,))]


def operator_transitions(
    model: ExactModel, op: OperatorInstance, terminal_reward: float = TERMINAL_REWARD
) -> tuple[list[int], dict[int, list[tuple[str, int, float, bool]]]]:
    """The operator's states (pre_o, not beta_o, some move) and its transitions
    (a, j, reward, terminal) with the HTN wrapper's terminal reward (+ on beta_o, - on leaving
    pre_o); as taxi_exact.operator_transitions with Box World's signature."""
    beta = [op.is_terminated(s, signature=SIG) for s in model.states]
    pre = [op.precondition_holds(s, signature=SIG) for s in model.states]
    dom_states = [i for i in range(len(model.states)) if pre[i] and not beta[i]
                  and model.moves[i]]
    live = set(dom_states)
    trans = {}
    for i in dom_states:
        rows = []
        for a, j, r, done in model.moves[i]:
            rew = r + (terminal_reward if beta[j] else 0.0)
            if not beta[j] and not pre[j]:
                rew -= terminal_reward
            terminal = beta[j] or not pre[j] or done or j not in live
            rows.append((a, j, rew, terminal))
        trans[i] = rows
    return dom_states, trans


def q_star(model: ExactModel, op: OperatorInstance, gamma: float = GAMMA,
           terminal_reward: float = TERMINAL_REWARD, tol: float = 1e-10) -> OperatorQ:
    dom_states, trans = operator_transitions(model, op, terminal_reward)
    V = {i: 0.0 for i in dom_states}
    for _ in range(100_000):
        delta = 0.0
        for i in dom_states:
            best = max(rew + (0.0 if term else gamma * V[j]) for _, j, rew, term in trans[i])
            delta = max(delta, abs(best - V[i]))
            V[i] = best
        if delta < tol:
            break
    q = {i: {a: rew + (0.0 if term else gamma * V[j]) for a, j, rew, term in trans[i]}
         for i in dom_states}
    return OperatorQ(str(op), dom_states, q)


def add_task(path: Path) -> None:
    with open(path, "rb") as f:
        saved = pickle.load(f)
    oq = q_star(saved["model"], TASK.instantiate((GEM,)))
    saved["q"][oq.op] = oq
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(saved, f)
    tmp.replace(path)
    print(path, oq.op, len(oq.states), "states", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", default="train", choices=list(SETS))
    ap.add_argument("--out", default=str(OUT / "models"))
    ap.add_argument("--add-task", action="store_true",
                    help="only add Q* of the whole task to a saved model")
    a = ap.parse_args(argv)
    if a.add_task:
        add_task(Path(a.out) / a.set / "model.pkl")
        return 0
    layouts = SETS[a.set]
    out = Path(a.out) / a.set
    out.mkdir(parents=True, exist_ok=True)
    models = [build(n) for n in layouts]
    model = merge(models, a.set)
    model.layouts = layouts  # type: ignore[attr-defined]
    off, bounds = 0, []
    for n, m in zip(layouts, models):
        bounds.append((off, off + len(m.states), n))
        off += len(m.states)
    model.bounds = bounds  # type: ignore[attr-defined]
    summary = {"set": a.set, "layouts": layouts, "states": len(model.states),
               "transitions": sum(len(m) for m in model.moves), "operators": {}}
    qs = {}
    for op in operator_instances(model):
        oq = q_star(model, op)
        qs[oq.op] = oq
        summary["operators"][oq.op] = {"states": len(oq.states)}
    with open(out / "model.pkl", "wb") as f:
        pickle.dump({"model": model, "q": qs}, f)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    from reprel.rddl import bw_exact as _module

    raise SystemExit(_module.main())
