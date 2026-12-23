"""Where an operator starts when a plan reaches it, on the larger instances.

    python -m reprel.rddl.planning_starts blocksworld put_on     # how many distinct starts

A few-shot learner on a larger instance cannot be put into a state of its choice. It can reset the
problem and act. An episode of operator o therefore starts where the plan of a freshly reset
problem hands over to o:

1. Reset a problem (``reset``). Blocksworld: a random configuration with an empty hand, the goal
   another one. Hanoi: every disk on one rod, the goal every disk on another rod. Logistics: the
   truck and each box in a random city, the truck empty and undocked, the goal every box at its
   destination.
2. Ask the planner for the next operator, record its (grounding, state), and execute it with a
   fewest-steps policy (ties at random). Repeat until the goal holds.

The fewest-steps policy comes from the exact solver. It only decides which start states are drawn:
the learner under test never sees its values. ``starts`` keeps repetitions, so drawing uniformly
from the list follows the frequencies above.
"""

from __future__ import annotations

import random
import sys
from collections.abc import Iterator

import numpy as np

from reprel.core.atoms import Atom, Literal
from reprel.core.state import State

from .planning_domains import DOMS, RODS
from .planning_exact import _graph, solve
from .planning_features import Data

PROBLEMS = 1_000


def reset(name: str, states: list[State], rng: random.Random) -> tuple[int, tuple[Literal, ...]]:
    """(index of the start state, goal)."""
    if name == "blocksworld":
        free = [i for i, s in enumerate(states) if not s.atoms_with("holding")]
        i, g = rng.choice(free), states[rng.choice(free)]
        goal = [a for a in g.atoms_with("on")]
    elif name == "hanoi":
        r, target = rng.sample(RODS, 2)
        i = next(i for i, s in enumerate(states)
                 if {a.args[1] for a in s.atoms_with("on-rod")} == {r})
        goal = [Atom("on-rod", (a.args[0], target)) for a in states[i].atoms_with("on-rod")]
    else:
        free = [i for i, s in enumerate(states)
                if not s.atoms_with("in") and not s.atoms_with("docked")]
        i = rng.choice(free)
        goal = [Atom("at", a.args) for a in states[i].atoms_with("dest")]
    return i, tuple(Literal(a) for a in sorted(goal, key=str))


def visits(name: str, inst: str, seed: int, problems: int = PROBLEMS
           ) -> Iterator[tuple[object, int]]:
    """(operator grounding, state index) at every operator start of ``problems`` problems."""
    dom, (states, _) = DOMS[name], _graph(name, inst)
    rng, planner = random.Random(seed), dom.planner()
    policy: dict = {}
    for _ in range(problems):
        s, goal = reset(name, states, rng)
        while plan := planner.plan(states[s], goal):
            op = plan[0]
            if op not in policy:
                live, _, rows = solve(name, inst, op)
                policy[op] = dict(zip(live.tolist(), rows, strict=True))
            yield op, s
            while row := policy[op].get(s):
                top = max(q for _, _, q in row)
                s = rng.choice([j for _, j, q in row if q >= top - 1e-6])


def starts(data: Data, seed: int = 0, problems: int = PROBLEMS) -> np.ndarray:
    """Members of ``data`` at which its operator starts, with repetitions."""
    where = {(str(op), inst, i): m for m, (op, inst, i) in enumerate(data.members)}
    insts = list(dict.fromkeys(inst for _, inst, _ in data.members))
    found = [where.get((str(op), inst, s)) for inst in insts
             for op, s in visits(data.dom.name, inst, seed, problems)]
    return np.array([m for m in found if m is not None])


def main(dom_name: str, op_name: str) -> int:
    from .planning_features import load, optimal_steps
    from .planning_practice import SETS

    for t in SETS[dom_name]:
        data = load(dom_name, op_name, DOMS[dom_name].sets[t])
        x = starts(data)
        n = optimal_steps(data)[x]
        print(t, "starts", len(x), "distinct", len(set(x.tolist())), "of", data.n,
              f"fewest steps mean {n.mean():.1f} max {n.max()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
