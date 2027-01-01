"""Exact model of an RDDL Taxi instance type and exact Q* of each operator grounding.

An instance type is a layout and a number of passengers. Its start states are every taxi cell
times every (pickup depot, destination depot) pair per passenger (pickup != destination;
two passengers may share a depot). Every state reachable from them under the legal ground
actions Â(s) is enumerated with the RDDL simulator (``RDDLEnv.transition``), so the model
is exact for the deterministic domain.

The HTN wrapper's reward for an operator grounding o (RePReL ``subtask_step``, tR = 11):
    r_o(s, a, s') = r_env(s, a) + tR [s' |= beta_o] - tR [s' |/= beta_o and s' |/= pre_o],
and the subtask ends on beta_o, on a broken precondition, or when the episode ends. Q*_o is
solved by value iteration over the states where pre_o holds and beta_o does not.

Usage:
    uv run python -m reprel.rddl.taxi_exact --layout five --passengers 2
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import pickle
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from reprel.core.atoms import Atom
from reprel.core.state import State
from reprel.domains.taxi import TAXI, TaxiDomain, loc_name, passenger_name
from reprel.domains.taxi_planning import TAXI_OPERATORS
from reprel.planning.operators import OperatorInstance

from .taxi import INSTANCE_DIR, make_env, write_taxi_instance

TERMINAL_REWARD = 11.0
GAMMA = 0.99
OUT = Path("results/taxi")
# the training sets of ``same_sampled``: sampled states and learned Q-values, not all and exact ones
SUFFIX = "_sampled" if os.environ.get("SAME_SAMPLED") else ""
TASK = "task(all)"


@dataclass
class ExactModel:
    layout: str
    passengers: int
    states: list[State]
    index: dict[State, int]
    # per state: list of (action, next state index, env reward, episode done)
    moves: list[list[tuple[str, int, float, bool]]] = field(default_factory=list)


def start_states(dom: TaxiDomain, tasks: int | None = None) -> list[State]:
    base = dom.reset(np.random.default_rng(0))
    static = frozenset(a for a in base.atoms if a.pred == "wall")
    depots = [loc_name(dom.grid.depots[k]) for k in sorted(dom.grid.depots)]
    pairs = [(a, b) for a in depots for b in depots if a != b]
    cells = [loc_name(c) for c in sorted(dom.grid.free_cells)]
    out, n = [], dom.cfg.num_passengers
    if tasks is None:
        combos = list(itertools.product(pairs, repeat=n))
    else:
        rng = np.random.default_rng([ord(c) for c in dom.cfg.layout])
        combos = [tuple(pairs[int(k)] for k in rng.integers(len(pairs), size=n))
                  for _ in range(tasks)]
    for taxi in cells:
        for combo in combos:
            atoms = set(static) | {Atom("at", (TAXI, taxi))}
            for i, (pick, dest) in enumerate(combo, start=1):
                p = passenger_name(i)
                atoms |= {Atom("at", (p, pick)), Atom("dest", (p, dest))}
            out.append(State(frozenset(atoms), base.objects))
    return out


def successors(dom: TaxiDomain, s: State) -> list[tuple[str, State, float, bool]]:
    """(action, next state, reward, episode done) of every legal action, as the RDDL simulator gives
    them for a taxi that neither slips nor is fickle, in its order (``tests/test_taxi_sizes.py``).
    About 300 times faster, which the maps larger than 6 x 6 need."""
    taxi = TaxiDomain._taxi_location(s)
    here = tuple(int(x) for x in taxi.split("_")[1:])
    step, illegal, carried = dom.cfg.step_reward, dom.cfg.illegal_reward, dom._carried(s)
    out = []
    for c in sorted(n for d in dom.actions[:4] if not dom.grid.is_blocked(
            n := dom.grid.neighbour(here, d))):
        out.append((f"move({loc_name(c)})", s.with_atoms(
            add=[Atom("at", (TAXI, loc_name(c)))], remove=[Atom("at", (TAXI, taxi))]), step, False))
    people = sorted(s.objects_of_type("passenger"), key=lambda p: int(p[1:]))
    for p in people:
        at = Atom("at", (p, taxi))
        ok = carried is None and s.holds(at) and not s.holds(Atom("delivered", (p,)))
        t = s.with_atoms(add=[Atom("in", (p, TAXI))], remove=[at]) if ok else s
        out.append((f"pickup({p})", t, step if ok else step + illegal, False))
    for p in people:
        ok = carried == p and s.holds(Atom("dest", (p, taxi)))
        t = s.with_atoms(add=[Atom("delivered", (p,)), Atom("at", (p, taxi))],
                         remove=[Atom("in", (p, TAXI))]) if ok else s
        out.append((f"drop({p})", t, step if ok else step + illegal, dom.is_success(t)))
    return out


def build(layout: str, passengers: int, log_every: int = 5000, fast: bool = False,
          tasks: int | None = None) -> ExactModel:
    """``fast``: with ``successors`` in place of the RDDL simulator. ``tasks``: with this many random
    choices of where the passengers wait and want to go, instead of all."""
    dom = TaxiDomain(num_passengers=passengers, layout=layout)
    starts = start_states(dom, tasks)
    path = INSTANCE_DIR / f"{layout}_{passengers}p.rddl"
    if fast:
        write_taxi_instance(dom, starts[0], path)  # ``taxi_propose.coords`` reads the cells there
    env = None if fast else make_env(dom, starts[0], path)
    model = ExactModel(layout, passengers, [], {})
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
        if dom.is_success(s):
            continue
        for a, nxt, r, done in successors(dom, s) if fast else (
                (a, *env.transition(s, a)) for a in env.legal_in(s)):
            if nxt not in model.index:
                model.index[nxt] = len(model.states)
                model.states.append(nxt)
                todo.append(nxt)
            model.moves[i].append((a, model.index[nxt], r, done))
        if log_every and i % log_every == 0:
            print(f"  {i} expanded, {len(model.states)} found, {time.time() - t0:.0f}s", flush=True)
    while len(model.moves) < len(model.states):
        model.moves.append([])
    return model


def four_wall_layouts(k: int = 6, walls: int = 2, seed: int = 0) -> list[str]:
    """Register ``k`` 4 x 4 layouts with ``walls`` wall cells each (corners = depots, free
    cells connected) as ``four_w0`` ... in ``taxi_layouts.LAYOUTS``; return their names."""
    from reprel.domains.taxi_layouts import LAYOUTS, parse_layout

    rng = np.random.default_rng(seed)
    corners = {(0, 0), (0, 3), (3, 0), (3, 3)}
    inner = [(r, c) for r in range(4) for c in range(4) if (r, c) not in corners]
    names: list[str] = []
    seen: set[frozenset] = set()
    while len(names) < k:
        pick = frozenset(inner[int(i)] for i in rng.choice(len(inner), walls, replace=False))
        free = {(r, c) for r in range(4) for c in range(4)} - pick
        todo, reach = [(0, 0)], {(0, 0)}
        while todo:
            r, c = todo.pop()
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                n = (r + dr, c + dc)
                if n in free and n not in reach:
                    reach.add(n)
                    todo.append(n)
        if reach != free or pick in seen:
            continue
        seen.add(pick)
        label = {(0, 0): "R", (0, 3): "G", (3, 0): "Y", (3, 3): "B"}
        rows = ["w" * 6] + [
            "w" + "".join("w" if (r, c) in pick else label.get((r, c), " ") for c in range(4))
            + "w" for r in range(4)] + ["w" * 6]
        name = f"four_w{len(names)}"
        LAYOUTS[name] = parse_layout("\n".join(rows) + "\n")
        names.append(name)
    return names


SIX_OPEN = """\
wwwwwwww
wR    Gw
w      w
w      w
w      w
w      w
wY    Bw
wwwwwwww
"""
SIX_WALLS = """\
wwwwwwww
wR    Gw
w  w   w
w  w w w
w    w w
w w    w
wY w  Bw
wwwwwwww
"""


def register_test_layouts() -> list[str]:
    """Held-out maps for generalization: 6 x 6 open and 6 x 6 with walls."""
    from reprel.domains.taxi_layouts import LAYOUTS, parse_layout

    LAYOUTS["six_open"] = parse_layout(SIX_OPEN)
    LAYOUTS["six_walls"] = parse_layout(SIX_WALLS)
    return ["six_open", "six_walls"]


def merge(models: list[ExactModel], name: str) -> ExactModel:
    """One model over several layouts (state indices offset; no transitions between them)."""
    out = ExactModel(name, models[0].passengers, [], {})
    for m in models:
        off = len(out.states)
        out.states += m.states
        out.moves += [[(a, j + off, r, d) for a, j, r, d in mv] for mv in m.moves]
    out.index = {s: i for i, s in enumerate(out.states)}
    return out


class WholeTask:
    """The whole task as one operator, for the methods without operators: no precondition, ends
    when every passenger is delivered, the operators' terminal reward."""

    name = "task"

    def __str__(self) -> str:
        return TASK

    def is_terminated(self, state: State, *, signature=None) -> bool:  # noqa: ANN001, ARG002
        return len(state.atoms_with("delivered")) == len(state.objects_of_type("passenger"))

    def precondition_holds(self, state: State, *, signature=None) -> bool:  # noqa: ANN001, ARG002
        return True


def operator_instances(model: ExactModel) -> list[OperatorInstance]:
    ps = [passenger_name(i) for i in range(1, model.passengers + 1)]
    return [*(spec.instantiate((p,)) for spec in TAXI_OPERATORS for p in ps), WholeTask()]


def task_q(set_dir: Path, model: ExactModel) -> dict[str, OperatorQ]:
    """Exact Q* of the whole task, solved once and kept next to the model."""
    f = set_dir / "task_q.pkl"
    if not f.exists():
        oq = q_star(model, WholeTask())
        tmp = f.with_suffix(".tmp")
        with open(tmp, "wb") as h:
            pickle.dump({TASK: oq}, h)
        tmp.replace(f)
    with open(f, "rb") as h:
        return pickle.load(h)


@dataclass
class OperatorQ:
    op: str
    states: list[int]  # model indices where pre_o holds and beta_o does not
    q: dict[int, dict[str, float]]

    def v(self, s: int) -> float:
        return max(self.q[s].values())

    def optimal(self, s: int, tol: float = 1e-6) -> set[str]:
        best = self.v(s)
        return {a for a, x in self.q[s].items() if x >= best - tol}


def operator_transitions(
    model: ExactModel, op: OperatorInstance, terminal_reward: float = TERMINAL_REWARD
) -> tuple[list[int], dict[int, list[tuple[str, int, float, bool]]]]:
    """The operator's states (pre_o, not beta_o) and its transitions (a, j, reward, terminal),
    with the HTN wrapper's terminal reward (+ on beta_o, - on leaving pre_o)."""
    sig = TaxiDomain.predicates
    beta = [op.is_terminated(s, signature=sig) for s in model.states]
    pre = [op.precondition_holds(s, signature=sig) for s in model.states]
    dom_states = [i for i in range(len(model.states)) if pre[i] and not beta[i]]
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--layout", default="five")
    ap.add_argument("--passengers", type=int, default=2)
    ap.add_argument("--out", default=str(OUT / "models"))
    ap.add_argument("--wall-layouts", type=int, default=0,
                    help="instead of --layout: four_open + this many random 4x4 wall layouts")
    ap.add_argument("--layouts", default="",
                    help="instead of --layout: merge these layouts (four_w<k> registered up "
                    "to k=7) into the set --name")
    ap.add_argument("--name", default="four_new")
    a = ap.parse_args(argv)
    register_test_layouts()
    if a.wall_layouts:
        layouts = ["four_open", *four_wall_layouts(a.wall_layouts)]
        a.layout = "four_walls"
    elif a.layouts:
        four_wall_layouts(8)
        layouts = a.layouts.split(",")
        a.layout = a.name
    out = Path(a.out) / f"{a.layout}_{a.passengers}p"
    out.mkdir(parents=True, exist_ok=True)
    if a.wall_layouts or a.layouts:
        for name in layouts:
            print(name + "\n" + "\n".join(
                "".join("#" if (r, c) not in __import__("reprel.domains.taxi_layouts",
                        fromlist=["LAYOUTS"]).LAYOUTS[name].free_cells else "."
                        for c in range(4)) for r in range(4)), flush=True)
        model = merge([build(n, a.passengers, log_every=0) for n in layouts], a.layout)
        model.layouts = layouts  # type: ignore[attr-defined]
    else:
        model = build(a.layout, a.passengers)
    n_moves = sum(len(m) for m in model.moves)
    summary = {"layout": a.layout, "passengers": a.passengers, "states": len(model.states),
               "transitions": n_moves, "operators": {}}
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
    # run through the package module so pickled classes resolve as reprel.rddl.taxi_exact.*
    from reprel.rddl import taxi_exact as _module

    raise SystemExit(_module.main())
