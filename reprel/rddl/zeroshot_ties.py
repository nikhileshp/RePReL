"""Strict zero-shot success with an explicit tie rule, shared by Taxi and Box World.

``choice`` maps every covered test state to the ground moves its abstract action groups there,
in sorted order, each (next state, terminal, succeeded). A state without an entry (unseen
abstract state, or no available action) fails. The tie rules:
  random  a uniformly random move of the group at every visit (as the few-shot learner acts):
          one rollout from every test state per seed, and the exact expectation
  first   the first move in sorted order (the rule of the tables before Dec 21, 2026)
"""

from __future__ import annotations

import numpy as np

SEEDS = (0, 1, 2, 3, 4)


def _rollout(choice: dict, start: tuple, max_steps: int, rng: np.random.Generator) -> bool:
    cur = start
    for _ in range(max_steps):
        moves = choice.get(cur)
        if not moves:
            return False
        cur, term, ok = moves[rng.integers(len(moves))] if len(moves) > 1 else moves[0]
        if term:
            return ok
    return False


def expected(choice: dict, states: list, max_steps: int) -> float:
    """Exact success probability within max_steps, averaged over the start states."""
    v: dict = {}
    for _ in range(max_steps):
        v = {s: sum(float(ok) if term else v.get(s2, 0.0) for s2, term, ok in moves) / len(moves)
             for s, moves in choice.items()}
    return sum(v.values()) / len(states)


def tie_success(choice: dict, states: list, max_steps: int,
                seeds: tuple[int, ...] = SEEDS) -> dict:
    choice = {s: m for s, m in choice.items() if m}
    runs = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        runs.append(sum(_rollout(choice, s, max_steps, rng) for s in states) / len(states))
    first = {s: m[:1] for s, m in choice.items()}
    return {"success_random": float(np.mean(runs)), "success_random_sd": float(np.std(runs)),
            "success_random_per_seed": runs, "seeds": list(seeds),
            "success_random_exact": expected(choice, states, max_steps),
            "success_first_move": expected(first, states, max_steps),
            "coverage": len(choice) / len(states),
            "states_with_ties": sum(len(m) > 1 for m in choice.values()) / len(states)}


def fewest_steps(moves: dict) -> dict:
    """{state: fewest steps to success}; ``moves`` holds every ground move of every state as
    (next state, terminal, succeeded). A state that cannot succeed has no entry."""
    back: dict = {}
    dist = {}
    for s, ms in moves.items():
        for s2, term, ok in ms:
            if term:
                if ok:
                    dist[s] = 1
            else:
                back.setdefault(s2, []).append(s)
    layer = list(dist)
    while layer:
        new = []
        for s2 in layer:
            for s in back.get(s2, []):
                if s not in dist:
                    dist[s] = dist[s2] + 1
                    new.append(s)
        layer = new
    return dist


def within_twice(choice: dict, moves: dict) -> float:
    """Exact probability of success within twice the fewest steps, averaged over the start
    states; ``choice`` as in tie_success (uniform over the group's moves at every visit)."""
    best = fewest_steps(moves)
    if len(best) < len(moves):
        raise ValueError(f"{len(moves) - len(best)} states cannot succeed")
    choice = {s: m for s, m in choice.items() if m}
    v: dict = {}
    total = 0.0
    for h in range(1, 2 * max(best.values()) + 1):
        v = {s: sum(float(ok) if term else v.get(s2, 0.0) for s2, term, ok in ms) / len(ms)
             for s, ms in choice.items()}
        total += sum(v.get(s, 0.0) for s, d in best.items() if 2 * d == h)
    return total / len(moves)
