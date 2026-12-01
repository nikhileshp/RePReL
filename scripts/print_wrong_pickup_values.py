"""Exact action values in one wrong-pickup state under the default subtask.

Default subtask of RePReL: environment reward plus terminal reward 10, no failure
termination. For ``pickup(p1)`` in a state where the taxi stands on the other passenger's
cell, this prints the optimal value of every action, the greedy action sequence from there
until the subtask ends, and, over both operator instances, in how many in-scope states the
pickup that boards the other passenger is strictly the best action, tied, or not best.
Two passengers, ``eight`` layout, distinct depots, discount 0.99, exact value iteration.

    uv run python scripts/print_wrong_pickup_values.py \
        > results/taxi_ground/wrong_pickup_values.txt
"""

from __future__ import annotations

import numpy as np

from reprel.config import load_config, parse_overrides
from reprel.execution.executor import ExecutorConfig
from reprel.scripts.common import build_domain, build_planner, find_operator
from reprel.verification.adapter import make_adapter
from reprel.verification.counters import Counters
from reprel.verification.ground import OPTIMALITY_TOLERANCE, ExactSolutions

# The state looked at, as the adapter describes it: the taxi is on p2's cell, p1 is elsewhere.
STATE = "taxi at l_0_0; p1 waiting at l_0_7 (to l_7_5); p2 waiting at l_0_0 (to l_7_5)"


def main() -> None:
    """Solve ``pickup`` exactly under the default subtask and print the values."""
    # The exact-check config with the default subtask: distinct depots, terminal reward 10.
    # The executor block is left at its defaults (environment reward, no failure).
    overrides = parse_overrides(["domain.distinct_pickups=true", "agent.terminal_reward=10.0"])
    cfg = load_config("reprel/configs/taxi_ground.yaml", overrides)
    domain, planner = build_domain(cfg), build_planner(cfg)
    adapter = make_adapter(domain)
    semantics = ExecutorConfig(**vars(cfg.executor)).semantics
    print(f"semantics: {semantics}; gamma {cfg.agent.gamma}")
    solutions = ExactSolutions(
        domain, adapter, planner.operator_specs, semantics, cfg.agent.gamma, Counters()
    )
    spec = find_operator(planner, "pickup")
    sol = solutions.solution(spec.instantiate(("p1",)))
    names = [str(a) for a in sol.actions]
    # Row of the chosen state in the solution's tables.
    start = next(k for k, s in enumerate(sol.states) if adapter.describe(s) == STATE)

    # ---- value of every action in the chosen state
    q = sol.q[start]
    best = float(q.max())
    print(f"operator pickup(p1); state: {STATE}")
    for a, name in enumerate(names):
        mark = "  <- best" if best - float(q[a]) <= OPTIMALITY_TOLERANCE else ""
        print(
            f"  {name:<8} Q = {float(q[a])!r:<20} below best by {best - float(q[a])!r:<22} "
            f"subtask reward {float(sol.reward[start, a])!r}{mark}"
        )

    # ---- greedy sequence from the chosen state until the subtask ends
    print("greedy sequence (first best action; all best actions in brackets):")
    k, total, discount = start, 0.0, 1.0
    for step in range(1, 201):
        row = sol.q[k]
        a = int(row.argmax())
        ties = [names[b] for b in range(len(names)) if row.max() - row[b] <= OPTIMALITY_TOLERANCE]
        total += discount * float(sol.reward[k, a])
        discount *= cfg.agent.gamma
        ending = " -> completes" if sol.terminated[k, a] else ""
        ending += " -> fails" if sol.failed[k, a] else ""
        print(
            f"  {step:>2}. {adapter.describe(sol.states[k])} | {names[a]} {ties} "
            f"reward {float(sol.reward[k, a])!r}{ending}"
        )
        # -1 marks a step that ends the subtask.
        if sol.next_index[k, a] < 0:
            break
        k = int(sol.next_index[k, a])
    print(f"discounted sum along the sequence {total!r}; optimal value of the state {best!r}")

    # ---- the same question over every in-scope state where pickup boards the other passenger
    pickup = names.index("pickup")
    strict = tied = worse = 0
    smallest = float("inf")
    for args in (("p1",), ("p2",)):
        other = solutions.solution(spec.instantiate(args))
        for k in range(len(other.states)):
            if not (other.touches[k, pickup] and other.in_scope[k]):
                continue
            # Advantage of the wrong pickup over the best of the other five actions.
            lead = float(other.q[k, pickup] - np.delete(other.q[k], pickup).max())
            smallest = min(smallest, lead)
            if lead > OPTIMALITY_TOLERANCE:
                strict += 1
            elif lead >= -OPTIMALITY_TOLERANCE:
                tied += 1
            else:
                worse += 1
    print(
        f"in-scope states where pickup boards the other passenger, both instances: strictly "
        f"best {strict}, tied {tied}, not best {worse}; smallest lead over the next action "
        f"{smallest!r}"
    )


if __name__ == "__main__":
    main()
